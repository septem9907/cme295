import pytest
import torch

from cme295 import GPT, GPTConfig


def make_model(**overrides):
    torch.manual_seed(0)
    settings = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_len=32)
    return GPT(GPTConfig(**{**settings, **overrides})).eval()


def two_sequences_with_different_last_token():
    ids = torch.randint(0, 50, (1, 10), generator=torch.Generator().manual_seed(1))
    changed = ids.clone()
    changed[0, -1] = (ids[0, -1] + 1) % 50
    return ids, changed


@torch.no_grad()
def test_causal_model_ignores_future():
    model = make_model()
    ids, changed = two_sequences_with_different_last_token()
    assert torch.allclose(model(ids)[:, :-1], model(changed)[:, :-1], atol=1e-5)


@torch.no_grad()
def test_noncausal_model_sees_future():
    model = make_model(causal=False)
    ids, changed = two_sequences_with_different_last_token()
    assert not torch.allclose(model(ids)[:, 0], model(changed)[:, 0], atol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
@pytest.mark.parametrize("prefill", [1, 5])
def test_cache_matches_full_forward(n_kv_heads, prefill):
    model = make_model(n_kv_heads=n_kv_heads)
    ids, _ = two_sequences_with_different_last_token()
    cache = model.new_cache()
    steps = [model(ids[:, :prefill], cache)]
    steps += [model(ids[:, t : t + 1], cache) for t in range(prefill, 10)]
    assert torch.allclose(torch.cat(steps, dim=1), model(ids), atol=1e-4)


@torch.no_grad()
def test_position_changes_the_output():
    model = make_model(causal=False)
    ids = torch.tensor([[7, 8, 9]])
    swapped = torch.tensor([[8, 7, 9]])
    assert not torch.allclose(model(ids)[:, 2], model(swapped)[:, 2], atol=1e-5)


def test_generate_extends_prompt():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = model.generate(prompt, max_new_tokens=5)
    assert out.shape == (2, 8)
    assert torch.equal(out[:, :3], prompt)


def test_generate_stops_at_eos():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3]])
    first = model.generate(prompt, max_new_tokens=1, temperature=0.0)[0, -1].item()
    out = model.generate(prompt, max_new_tokens=5, temperature=0.0, eos_id=first)
    assert out.shape == (1, 4)


def test_too_long_input_is_explained():
    with pytest.raises(ValueError, match="max_len"):
        make_model()(torch.zeros(1, 33, dtype=torch.long))
