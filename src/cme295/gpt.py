"""A small GPT with the parts modern LLMs use.

Pre-norm RMSNorm, rotary positions (RoPE), grouped-query attention (GQA) and a
SwiGLU feed-forward layer. Notebook 02a builds each part from scratch.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GPTConfig:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2  # n_heads gives MHA, 1 gives MQA, anything between is GQA
    max_len: int = 256
    causal: bool = True  # False lets every token see the whole sequence (BERT, diffusion)


def rotate(x, cos, sin):
    """Apply RoPE: rotate each pair of features by an angle set by the position."""
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1)
    return rotated.flatten(-2)


class Attention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_heads, self.n_kv_heads = config.n_heads, config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.causal = config.causal
        self.query = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.key = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.value = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = self.key(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)

        if cache is not None:
            if cache:  # reuse the keys and values of earlier tokens
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        repeats = self.n_heads // self.n_kv_heads  # each key/value head serves a group of queries
        k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)

        mask = None
        if self.causal:
            past = k.shape[2] - T
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(diagonal=past)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        hidden = 8 * d_model // 3  # about the parameter count of a 4x ReLU layer
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1, self.attention = nn.RMSNorm(config.d_model), Attention(config)
        self.norm2, self.feed_forward = nn.RMSNorm(config.d_model), SwiGLU(config.d_model)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attention(self.norm1(x), cos, sin, cache)
        return x + self.feed_forward(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.d_model % config.n_heads or config.n_heads % config.n_kv_heads:
            raise ValueError("d_model must divide by n_heads, and n_heads by n_kv_heads")
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = nn.RMSNorm(config.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)

        head_dim = config.d_model // config.n_heads
        speeds = 10_000 ** (-torch.arange(0, head_dim, 2) / head_dim)
        angles = torch.arange(config.max_len)[:, None] * speeds  # (max_len, head_dim / 2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def new_cache(self) -> list[dict]:
        """One empty key/value store per layer."""
        return [{} for _ in self.blocks]

    def forward(self, ids, cache=None):
        """Map token ids (B, T) to next-token logits (B, T, V)."""
        start = cache[0]["k"].shape[2] if cache and cache[0] else 0
        stop = start + ids.shape[1]
        if stop > self.config.max_len:
            raise ValueError(f"sequence of {stop} tokens is longer than max_len={self.config.max_len}")
        cos, sin = self.cos[start:stop], self.sin[start:stop]
        x = self.embed(ids)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache[i] if cache is not None else None)
        return self.norm(x) @ self.embed.weight.T  # output layer shares the embedding weights

    @torch.no_grad()
    def generate(self, ids, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        """Extend each prompt in (B, T). Finished rows are filled with eos_id."""
        cache, step_input = self.new_cache(), ids
        finished = torch.zeros(len(ids), dtype=torch.bool)
        for _ in range(min(max_new_tokens, self.config.max_len - ids.shape[1])):
            logits = self(step_input, cache)[:, -1]
            if temperature == 0:
                new = logits.argmax(-1)
            else:
                logits = logits / temperature
                if top_k is not None:
                    smallest_kept = logits.topk(top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < smallest_kept, float("-inf"))
                new = torch.multinomial(logits.softmax(-1), 1)[:, 0]
            if eos_id is not None:
                new = torch.where(finished, eos_id, new)
                finished |= new == eos_id
            step_input = new[:, None]
            ids = torch.cat([ids, step_input], dim=1)
            if finished.all():
                break
        return ids
