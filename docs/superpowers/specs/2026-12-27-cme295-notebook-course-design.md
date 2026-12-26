# CME 295 notebook course: design

Approved 2026-12-27.

## Intent

Learn Transformers and LLMs (Stanford CME 295, Fall 2026) by running and changing
code instead of reading slides, well enough to use LLMs in real applications.
Assumed background: calculus, linear algebra, basic machine learning, Python.

## Goals

- A week-by-week study plan covering all nine lectures, with two weeks for small projects.
- Two worked-example notebooks per lecture (18), covering every topic on the
  Fall 2026 syllabus, each linked to its slides and video.
- Every notebook runs from top to bottom on the learner's laptop.
- Managed with git and uv.

## Non-goals

- Exam preparation. The learner's goal is to understand Transformers and LLMs; the
  published exams are an optional self-check, not part of the schedule.
- Fill-in-the-blank exercises, assert cells, auto-grading.
- GPU training, paid APIs, or state-of-the-art results.
- Replacing the lectures: the videos stay part of each week.

## What would make this a failure

- Notebooks that only paraphrase slides, or hide the mechanism behind a library call.
- Code that breaks, or text that claims a result the output does not show.

## Approaches

| Approach | Trade-off |
|---|---|
| Fill in the code, with checks and solutions | Strong recall, slower |
| **Worked examples (chosen)** | Complete code to run and change; faster, less recall |
| Write from scratch against a spec | Strongest recall, about twice the time |

The learner chose worked examples. To keep them active, each section ends with
concrete "Change it" suggestions: what to edit and what to look for.

## Constraints

- Intel i5-1235U, 12 GB RAM, no NVIDIA GPU, so CPU-only PyTorch.
- Measured: a 0.86M-parameter Transformer takes about 95 ms per step at batch 32,
  length 64; SmolLM2-135M writes about 22 tokens/s; Qwen2.5-0.5B about 9 tokens/s.
- Flash attention and multi-GPU training are simulated, and the text says so.
- Small models used as judges or agents make mistakes. Notebooks show and discuss them.

## Decisions made by the builder

- Pace: one lecture per week plus two project weeks, 11 weeks in total.
- Notebooks are committed with their outputs, so results can be compared with a rerun.
- Course PDFs stay on disk but out of git; the study plan links to the originals.
- A short "Check your understanding" with folded answers closes each lecture's second notebook.
