"""TinyStories text and a small tokenizer trained on it."""

from functools import lru_cache

from huggingface_hub import hf_hub_download, try_to_load_from_cache
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[MASK]", "[UNK]"]  # ids 0 to 4

_REPO, _FILE = "roneneldan/TinyStories", "TinyStories-valid.txt"


def tiny_stories(max_chars: int = 2_000_000) -> list[str]:
    """Return short children's stories, up to `max_chars` characters in total."""
    if not isinstance(try_to_load_from_cache(_REPO, _FILE, repo_type="dataset"), str):
        print("Downloading TinyStories (about 20 MB, first time only)...")
    path = hf_hub_download(_REPO, _FILE, repo_type="dataset")
    stories, used = [], 0
    with open(path, encoding="utf-8") as file:
        for story in file.read(max_chars + 20_000).split("<|endoftext|>"):
            story = story.strip()
            if used + len(story) > max_chars:
                break
            if story:
                stories.append(story)
                used += len(story)
    return stories


@lru_cache
def story_tokenizer(vocab_size: int = 1024) -> Tokenizer:
    """Train a byte-level BPE tokenizer on TinyStories (a second or two)."""
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(tiny_stories(), trainer)
    return tokenizer
