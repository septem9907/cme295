# Learn Transformers and LLMs by running them

Eighteen worked-example notebooks that follow Stanford's
[CME 295: Transformers & Large Language Models](https://cme295.stanford.edu/syllabus/)
(Fall 2026), two per lecture. Each one builds the lecture's ideas in short, complete
Python cells that you run and change.

**Start with [STUDY_PLAN.md](STUDY_PLAN.md)**, which gives the week-by-week order.

## Set up

You need [uv](https://docs.astral.sh/uv/). It installs the right Python and every package.

```bash
uv sync
```

```bash
uv run jupyter lab
```

In VS Code, open a notebook and pick the `.venv` kernel instead.

No GPU or API key is needed. Notebooks that use a real model or dataset download it the
first time (about 2.5 GB for the whole course, kept in `~/.cache/huggingface`).

Run from top to bottom, a notebook takes between 15 seconds and about 4 minutes on a laptop without a
GPU, and uses up to 4 GB of memory. Shut down a notebook's kernel before you open the next one.

## How to use a notebook

1. Run the cells from top to bottom. The outputs already saved in the notebook show what to expect.
2. Before running an experiment, guess the result.
3. Try the **Change it** edits at the end of each section. This is where most of the learning happens.
4. Answer **Check your understanding** at the end of each lecture's second notebook before opening the answers.

To keep your edits, work on a git branch, or copy the notebook first. To get the original back:

```bash
git restore notebooks/
```

## Layout

| Path | What it is |
|---|---|
| `STUDY_PLAN.md` | 11-week plan with two project weeks |
| `notebooks/` | The course, one folder per lecture |
| `src/cme295/` | Small shared helpers: plot style, data, chat models, and the GPT built in notebook 02a |
| `scripts/run_notebooks.py` | Runs notebooks from top to bottom and reports errors and timings |
| `tests/` | Tests for the helpers |
| `docs/superpowers/` | The design and build plan behind this repo |
| `2026/`, cheatsheet PDF | Stanford's slides, kept on your disk but not in git |

Check that everything still runs, for example after upgrading packages (add `--write` to save new outputs):

```bash
uv run python scripts/run_notebooks.py
```

## Credit

The course, slides and exams are by Afshine Amidi and Shervine Amidi. These notebooks are
independent study notes that point to their slides by number, and are not affiliated with Stanford.
