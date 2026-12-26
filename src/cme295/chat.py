"""Load a small chat model and talk to it."""

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

_DOWNLOAD_MB = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": 270,
    "HuggingFaceTB/SmolLM2-360M-Instruct": 720,
    "Qwen/Qwen2.5-0.5B-Instruct": 990,
}


def load_chat_model(name: str = "HuggingFaceTB/SmolLM2-135M-Instruct"):
    """Return (tokenizer, model), ready for inference on the CPU."""
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    if not isinstance(try_to_load_from_cache(name, "config.json"), str):
        size = f"about {_DOWNLOAD_MB[name]} MB, " if name in _DOWNLOAD_MB else ""
        print(f"Downloading {name} ({size}first time only)...")
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    return tokenizer, model


@torch.no_grad()
def chat(tokenizer, model, messages, max_new_tokens: int = 100, temperature: float = 0.0) -> str:
    """Send a prompt (a string or a list of role/content dicts) and return the reply."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id, **sampling
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
