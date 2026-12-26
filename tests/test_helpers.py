import torch

from cme295 import COLORS, heatmap, setup, story_tokenizer, tiny_stories


def test_setup_is_reproducible():
    setup(3)
    first = torch.rand(4)
    setup(3)
    assert torch.equal(first, torch.rand(4))


def test_tiny_stories_respects_limit():
    stories = tiny_stories(max_chars=20_000)
    assert len(stories) > 5
    assert sum(map(len, stories)) <= 20_000
    assert not any("<|endoftext|>" in story for story in stories)


def test_story_tokenizer_roundtrip():
    tokenizer = story_tokenizer(vocab_size=600)
    text = "Once upon a time, a teddy bear read a book."
    assert tokenizer.decode(tokenizer.encode(text).ids) == text
    specials = ["[PAD]", "[BOS]", "[EOS]", "[MASK]", "[UNK]"]
    assert [tokenizer.token_to_id(s) for s in specials] == [0, 1, 2, 3, 4]
    assert tokenizer.get_vocab_size() == 600


def test_heatmap_labels_axes():
    ax = heatmap([[0.1, 0.9], [0.5, 0.5]], ["a", "b"], ["c", "d"], title="demo")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    assert ax.get_title(loc="left") == "demo"
    assert len(COLORS) == 8
