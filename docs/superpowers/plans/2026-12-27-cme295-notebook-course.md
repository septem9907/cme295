# CME 295 Notebook Course Implementation Plan

> **For agentic workers:** Task 1 is done first. Tasks 2-10 touch separate folders and run in parallel, one agent per lecture. Tasks 11-12 come last.

**Goal:** 18 runnable worked-example notebooks plus a study plan covering Stanford CME 295 (Fall 2026).

**Architecture:** A small helper package (`src/cme295`) holds the plot style, data loading, chat-model loading and one reusable GPT. Notebooks import it but show every mechanism they teach in their own cells. A runner script executes notebooks and saves their outputs.

**Tech Stack:** Python 3.12, uv, CPU PyTorch, transformers, matplotlib, JupyterLab, nbclient, jupytext, pytest.

**Spec:** `docs/superpowers/specs/2026-12-27-cme295-notebook-course-design.md`

## Global Constraints

- CPU only; 12 GB RAM machine. Each notebook: at most 4 minutes with 4 threads (first-time downloads excluded) and under 4 GB of memory.
- Worked examples: all code is complete. No blanks, no TODO cells, no `assert` cells, no auto-grading.
- No paid APIs, API keys or `!pip install`. Use only the dependencies in `pyproject.toml`.
- Allowed downloads: `HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`, `distilbert/distilbert-base-uncased`, `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, TinyStories (through `cme295.tiny_stories`).
- Every notebook stands alone: it never needs files produced by another notebook, and never depends on the working directory. Temporary files go in `tempfile`.
- Text never claims a result the output does not show. If a number comes from a seeded run, print it in code and describe the pattern in words; do not hard-code it in markdown.
- Simulations (flash attention, multi-GPU, human raters, tool backends) are labelled as simulations where they appear.
- Course material is paraphrased and cited by slide number, never copied at length. No slide images.

## Notebook Format

1. **Title cell:** lecture and notebook title; one paragraph on what you will build and why it matters in practice; links to the lecture video and slides PDF; a table mapping each section to slide numbers; approximate time to work through.
2. **Setup cell:** imports, then `setup()`.
3. **Sections**, each in this order: the idea in plain words, with a tiny example small enough to follow by hand; the formula in LaTeX with every symbol defined; code implementing exactly that formula; an experiment (plot or printed table) and what to notice; **Change it**, two or three specific edits (variable, new value) and what to look for.
4. **Recap:** at most six bullets. **Further reading:** the papers cited on the slides, with arXiv links only when certain.
5. The second notebook of each lecture ends with **Check your understanding**: five questions about why things work and what to choose in a real project (not exam practice), answers folded in `<details>`.
6. Each notebook has an **In practice** note where it fits best: when a person building with LLMs meets this idea, and what decision it informs.

Writing: short sentences, plain words, every abbreviation expanded on first use. Code: short cells (about 25 lines at most), tensor shapes in comments, clear names. Use the teddy bear examples from the course where they fit.

## Review Focus

- First run on a fresh clone with nothing downloaded: notebooks fetch what they need and say what they are fetching.
- Rerunning with a different seed or thread count: the text must still be true.
- Opening a notebook from any folder, in JupyterLab or VS Code: imports still work.
- Running cells twice or out of order within a section: no silently corrupted state.
- Small models giving wrong answers: the text treats this as expected and explains it.

---

### Task 1: Project setup and helpers

**Files:** Create `pyproject.toml`, `uv.lock`, `.python-version`, `src/cme295/__init__.py`, `src/cme295/style.py`, `src/cme295/data.py`, `src/cme295/chat.py`, `src/cme295/gpt.py`, `scripts/run_notebooks.py`, `tests/test_gpt.py`, `tests/test_helpers.py`

**Interfaces (produces), all importable from `cme295`:**
- `setup(seed: int = 0) -> None`: seeds Python, NumPy and PyTorch; applies the plot style.
- `COLORS: list[str]`; `heatmap(matrix, xlabels=None, ylabels=None, title="", ax=None, annotate=False, diverging=False) -> Axes`
- `tiny_stories(max_chars: int = 2_000_000) -> list[str]` (one string per story); `story_tokenizer(vocab_size: int = 1024) -> tokenizers.Tokenizer` with special tokens `[PAD] [BOS] [EOS] [MASK] [UNK]` as ids 0-4.
- `load_chat_model(name: str = "HuggingFaceTB/SmolLM2-135M-Instruct") -> tuple[tokenizer, model]`; `chat(tokenizer, model, messages, max_new_tokens=100, temperature=0.0) -> str` where `messages` is a string or a list of role/content dicts.
- `GPTConfig(vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, max_len=256, causal=True)`; `GPT(config)`; `GPT.forward(ids, cache=None) -> logits` (B, T, V); `GPT.new_cache() -> list`; `GPT.generate(ids, max_new_tokens, temperature=1.0, top_k=None, eos_id=None) -> ids`. Pre-norm RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings.

**Tests:**
- `test_causal_model_ignores_future`: changing the last token leaves earlier logits unchanged.
- `test_noncausal_model_sees_future`: with `causal=False` earlier logits do change.
- `test_cache_matches_full_forward`: token-by-token logits with a cache equal the full forward pass (atol 1e-4).
- `test_generate_extends_prompt` and `test_generate_stops_at_eos`.
- `test_story_tokenizer_roundtrip`: decode(encode(text)) equals text; special ids are 0-4.
- `test_setup_is_reproducible`: same seed, same random tensor.

- [x] Write tests, see them fail, implement, see them pass
- [x] `uv run python scripts/run_notebooks.py --help` works; options: paths, `--jobs` (default 3), `--write` (save outputs)
- [x] Commit

### Tasks 2-10: One lecture each

Each task creates two notebooks and is finished when both run cleanly from a fresh kernel within the limits, every figure has been looked at, and every syllabus topic listed is covered.

**Task 2, Lecture 1, `notebooks/01_transformers/`**
- `01a_tokens_and_embeddings.ipynb`: NLP task types; word, character and subword tokenizers; BPE from scratch; special tokens and padding; one-hot against learned embeddings; word2vec (CBOW and skip-gram) trained and visualised; RNN and LSTM cells from scratch; vanishing gradients measured.
- `01b_attention_and_transformer.ipynb`: query, key, value by hand; scaled dot-product attention and why divide by sqrt(d_k); causal and padding masks; multi-head attention; sinusoidal positions; LayerNorm, residuals, dropout, label smoothing; full encoder-decoder trained on a small synthetic English-to-French grammar; one sentence traced end to end; cross-attention map.

**Task 3, Lecture 2, `notebooks/02_large_language_models/`**
- `02a_inside_an_llm.ipynb`: encoder-only, decoder-only, encoder-decoder; BERT masked-word prediction with DistilBERT; scaling laws and Chinchilla arithmetic; learned, sinusoidal, T5 bias, ALiBi and RoPE positions; sliding-window attention and its receptive field; MHA, GQA, MQA; pre-norm, post-norm, RMSNorm; sparse mixture of experts with routing collapse and the auxiliary loss; the pieces assembled into the `cme295.GPT` design.
- `02b_decoding_and_prompting.ipynb`: greedy, beam, top-k, top-p, temperature; why determinism is hard (floating-point addition order); guided JSON decoding; context length and context rot; zero-shot and few-shot; chain of thought; self-consistency.

**Task 4, Lecture 3, `notebooks/03_llm_training/`**
- `03a_pretraining_and_finetuning.ipynb`: next-token loss and teacher forcing; cross-entropy to perplexity and bits per byte; data mixtures; concatenate-and-chunk against best-fit packing; pretraining a small GPT on TinyStories; mid-training and long context (RoPE scaling idea behind YaRN); instruction tuning with a masked loss; LoRA from scratch, swapping adapters; model collapse.
- `03b_preferences_reasoning_distillation.ipynb`: preference data; Bradley-Terry and a reward model; best-of-N; DPO from scratch; RLHF overview; reasoning format and reasoning/answer tokens; catastrophic forgetting; off-policy against on-policy; on-policy distillation overview; self and multi-teacher variants.

**Task 5, Lecture 4, `notebooks/04_reinforcement_learning/`**
- `04a_policy_gradients_to_ppo.ipynb`: notation; RL terms mapped to LLMs; reward types; the log-derivative trick checked numerically; REINFORCE; baseline and variance; credit assignment; value function; PPO ratio, clipping and KL penalty; reward hacking.
- `04b_grpo_and_on_policy_distillation.ipynb`: GRPO with verifiable rewards on a small arithmetic task; group advantage; length bias and the Dr. GRPO and DAPO fixes; difficulty bias; forward against reverse KL; on-policy distillation with token-level signal; self-distillation with a hint; multiple teachers.

**Task 6, Lecture 5, `notebooks/05_llm_systems/`**
- `05a_fitting_and_training.ipynb`: FLOPs, FLOPS and memory arithmetic; incremental softmax and tiled attention (the flash attention idea) with the stable rescaling trick; recompute against store; simulated data parallelism, ZeRO 1-3, tensor, pipeline, context and expert parallelism; communication cost.
- `05b_fast_inference.ipynb`: TTFT, TPOT, TTLT; arithmetic intensity and the roofline; KV cache timed; fragmentation and paged attention; GQA savings; multi-head latent attention; speculative decoding with proof and empirical check, then with SmolLM2 135M drafting for 360M; knowledge distillation; multi-token prediction.

**Task 7, Lecture 6, `notebooks/06_ai_agents/`**
- `06a_retrieval_augmented_generation.ipynb`: chunking and overlap; embedding search; BM25 from scratch; hybrid search; HyDE; contextual retrieval; cross-encoder reranking; NDCG, reciprocal rank, recall and precision at k; grep for code; generation with and without retrieved text.
- `06b_tools_and_agent_harness.ipynb`: function calling in three steps; tool descriptions and conflicts; tool router; MCP (a minimal JSON-RPC server and client written out); prompt caching and prompt order; ReAct thermostat agent; compaction by deletion, sliding window and summary; short-term and long-term memory; skills and AGENTS.md; subagents and A2A; guardrails.

**Task 8, Lecture 7, `notebooks/07_llm_evaluation/`**
- `07a_metrics_and_llm_judges.ipynb`: rater agreement and Cohen's kappa; pass@k and cons@k; BLEU, ROUGE, METEOR and their limits; LLM-as-a-judge prompt and structured output; position, verbosity and self-enhancement bias; calibrating a judge against human labels.
- `07b_agents_and_benchmarks.ipynb`: tool-use failure modes detected from traces; component and trajectory metrics; time horizon; rubric and golden-answer grading with penalties; benchmark overfitting by perturbing tasks; contamination and cheating; Elo; Pareto frontier; P0/P1/P2 evaluation sets and regression detection.

**Task 9, Lecture 8, `notebooks/08_diffusion_llms/`**
- `08a_from_noise_to_masks.ipynb`: why leave autoregression; DDPM on 2-D points; continuous diffusion on token embeddings and its rounding problem; transition matrices; absorbing masks; marginals and the reverse posterior checked by simulation; the ELBO and the reduction to weighted cross-entropy.
- `08b_masked_diffusion_language_model.ipynb`: train a small masked diffusion model with `GPT(causal=False)`; coarse-to-fine sampling; BERT comparison; too few steps; remasking (random, by confidence, by current-context confidence); speed model against autoregression; caching and block diffusion; step distillation; training-signal gap; diffusion as a speculative drafter; infilling.

**Task 10, Lecture 9, `notebooks/09_trending_topics/`**
- `09a_vision_and_multimodality.ipynb`: images as patches; Vision Transformer on generated shapes; CLIP contrastive training on shape captions and zero-shot classification; vision-language models by prefix tokens and by cross-attention; latent-space image generation in brief.
- `09b_decision_models_and_whats_next.ipynb`: structured output, verbalized confidence, self-consistency and logit extraction compared; calibration, reliability diagram, temperature scaling; a mask-slot decision model; looped Transformer and per-token loop counts; neuron interpretability; recursive handling of long context; course recap and how to keep learning.

### Task 11: Study plan and README

**Files:** Create `STUDY_PLAN.md`, `README.md`

- [x] `STUDY_PLAN.md`: 11 weeks (lectures 1-4, project week, lectures 5-9, project week), each with video, slides, notebooks, time split and an outcome to be able to explain; project ideas that use only this repo; the published exams as an optional self-check in an appendix
- [x] `README.md`: how to install, open and rerun notebooks; layout
- [x] Every link returns HTTP 200; commit

### Task 12: Full check

- [x] Fresh reviewer per lecture compares formulas, claims and code with the slides; problems fixed
- [x] Clone into an empty directory, `uv sync --frozen`, run the tests and all 18 notebooks: zero errors, each within the time limit
- [x] Commit
