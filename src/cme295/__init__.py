"""Shared helpers for the CME 295 notebooks.

Notebooks show the mechanisms they teach in their own cells. This package only
holds what would otherwise be repeated: plot style, data, chat models, and the
small GPT that notebook 02a builds piece by piece.
"""

import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub.utils import logging as _hub_logging

_hub_logging.set_verbosity_error()  # no reminder about anonymous downloads

from cme295.chat import chat, load_chat_model
from cme295.data import SPECIAL_TOKENS, story_tokenizer, tiny_stories
from cme295.gpt import GPT, GPTConfig
from cme295.style import COLORS, heatmap, setup

__all__ = [
    "COLORS",
    "GPT",
    "GPTConfig",
    "SPECIAL_TOKENS",
    "chat",
    "heatmap",
    "load_chat_model",
    "setup",
    "story_tokenizer",
    "tiny_stories",
]
