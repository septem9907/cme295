# Study plan: Transformers and Large Language Models

**Goal:** understand how Transformers and LLMs work, well enough to choose, adapt, build with
and evaluate them in real projects.

**Pace:** 11 weeks, about 5 to 6 hours a week: nine lecture weeks and two project weeks. Nothing
depends on the calendar, so go faster or slower as you like.

## How each lecture week works

| Step | Time | What to do |
|---|---|---|
| 1. Notebook A | 1 h 15 min | Run it cell by cell. Guess each result before you run the cell. |
| 2. Video | 1 h 45 min | Watch at your own speed. Having run the code, you will recognise most of it. |
| 3. Notebook B | 1 h 15 min | Same as step 1. |
| 4. Change it | 45 min | Pick at least three "Change it" edits across the two notebooks. |
| 5. Explain it | 30 min | Answer "Check your understanding", then explain the week's question (below) aloud or in writing, without notes. |

The slides are for looking things up. Each notebook lists the slide numbers behind every section.

If a formula does not make sense, put small numbers in it and compute it in a cell. If a whole
section does not make sense, move on and come back after the video.

## The weeks

### Week 1: Transformers

How text becomes numbers, and how attention lets words look at each other.

- [ ] [01a Tokens and embeddings](notebooks/01_transformers/01a_tokens_and_embeddings.ipynb)
- [ ] [Video 1](https://www.youtube.com/watch?v=114i2Kz-LZA) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture1.pdf)
- [ ] [01b Attention and the Transformer](notebooks/01_transformers/01b_attention_and_transformer.ipynb)
- **Refresh first:** matrix multiplication, dot product, softmax.
- **Explain:** why did attention replace recurrent networks, and what do query, key and value each do?

### Week 2: Large language models

What changed between the 2017 Transformer and today's LLMs, and how a model picks its next word.

- [ ] [02a Inside an LLM](notebooks/02_large_language_models/02a_inside_an_llm.ipynb)
- [ ] [Video 2](https://www.youtube.com/watch?v=GaIeu3npx04) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture2.pdf)
- [ ] [02b Decoding and prompting](notebooks/02_large_language_models/02b_decoding_and_prompting.ipynb)
- **Refresh first:** rotation matrices, conditional probability.
- **Explain:** which decoding settings would you use for extracting data from invoices, and which for brainstorming names? Why?

### Week 3: Training an LLM

From a model that continues text to one that follows instructions and preferences.

- [ ] [03a Pretraining and finetuning](notebooks/03_llm_training/03a_pretraining_and_finetuning.ipynb)
- [ ] [Video 3](https://www.youtube.com/watch?v=S3bCDcJhz4s) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture3.pdf)
- [ ] [03b Preferences, reasoning and distillation](notebooks/03_llm_training/03b_preferences_reasoning_distillation.ipynb)
- **Refresh first:** cross-entropy, gradient descent.
- **Explain:** you have a base model and 500 good examples of your task. What would you try first: prompting, LoRA or DPO? What would change your mind?

### Week 4: Reinforcement learning with LLMs

How a model improves from rewards alone. This is the most mathematical week, so take extra time if you need it.

- [ ] [04a Policy gradients to PPO](notebooks/04_reinforcement_learning/04a_policy_gradients_to_ppo.ipynb)
- [ ] [Video 4](https://www.youtube.com/watch?v=3Vaj0Oka_t4) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture4.pdf)
- [ ] [04b GRPO and on-policy distillation](notebooks/04_reinforcement_learning/04b_grpo_and_on_policy_distillation.ipynb)
- **Refresh first:** expected value, derivative of a logarithm, KL divergence.
- **Explain:** why can a model score higher and higher on its reward while getting worse at the real task?

### Week 5: Project, make a small model yours

Pick one. Copy the notebook you start from, so the original stays as it is.

| Project | Start from | Done when |
|---|---|---|
| **Your own tiny GPT.** Train it on text you care about: your notes, a public-domain book, song lyrics you wrote. | 03a | You can show samples before and after training, and say what the model learned and what it did not. |
| **One base, two personalities.** Train two LoRA adapters with different styles and swap them. | 03a | A friend can tell which adapter wrote which reply. |
| **Teach a taste.** Write 50 or more preference pairs (shorter, kinder, no exclamation marks) and run DPO. | 03b | You measured the behaviour before and after on prompts that were not in training. |

Finish by writing half a page: what you tried, what surprised you, what you would do with 100 times the compute.

### Week 6: LLM systems

Why serving and training LLMs is mostly about memory, and the tricks that make it affordable.

- [ ] [05a Fitting and training](notebooks/05_llm_systems/05a_fitting_and_training.ipynb)
- [ ] [Video 5](https://www.youtube.com/watch?v=25KIyaeI_Fg) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture5.pdf)
- [ ] [05b Fast inference](notebooks/05_llm_systems/05b_fast_inference.ipynb)
- **Refresh first:** bytes and gigabytes, floating-point formats.
- **Explain:** why do providers charge more for output tokens than input tokens, and less for cached ones?

### Week 7: AI agents

Giving a model knowledge, tools and a loop to act in.

- [ ] [06a Retrieval-augmented generation](notebooks/06_ai_agents/06a_retrieval_augmented_generation.ipynb)
- [ ] [Video 6](https://www.youtube.com/watch?v=nU2a2lm6vDE) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture6.pdf)
- [ ] [06b Tools and the agent harness](notebooks/06_ai_agents/06b_tools_and_agent_harness.ipynb)
- **Refresh first:** cosine similarity, JSON, Python functions with type hints.
- **Explain:** a support assistant gives a wrong answer. How would you find out whether search, the prompt, a tool or the model is to blame?

### Week 8: LLM evaluation

How to know whether a change made things better.

- [ ] [07a Metrics and LLM judges](notebooks/07_llm_evaluation/07a_metrics_and_llm_judges.ipynb)
- [ ] [Video 7](https://www.youtube.com/watch?v=uoSynlTDyMs) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture7.pdf)
- [ ] [07b Agents and benchmarks](notebooks/07_llm_evaluation/07b_agents_and_benchmarks.ipynb)
- **Refresh first:** precision and recall, confidence intervals.
- **Explain:** a new model tops a public benchmark. What would you check before switching your product to it?

### Week 9: Diffusion LLMs

Writing a whole text at once and refining it, instead of one word after another.

- [ ] [08a From noise to masks](notebooks/08_diffusion_llms/08a_from_noise_to_masks.ipynb)
- [ ] [Video 8](https://www.youtube.com/watch?v=rkByitBwAQo) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture8.pdf)
- [ ] [08b A masked diffusion language model](notebooks/08_diffusion_llms/08b_masked_diffusion_language_model.ipynb)
- **Refresh first:** Bayes' rule, Gaussian distribution.
- **Explain:** where could a diffusion LLM beat an autoregressive one, and what is still harder for it?

### Week 10: Trending topics

Images, decisions, looped models, and how to keep up.

- [ ] [09a Vision and multimodality](notebooks/09_trending_topics/09a_vision_and_multimodality.ipynb)
- [ ] [Video 9](https://www.youtube.com/watch?v=gx4J9WvG1cY) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture9.pdf)
- [ ] [09b Decision models and what's next](notebooks/09_trending_topics/09b_decision_models_and_whats_next.ipynb)
- **Refresh first:** nothing new.
- **Explain:** a model says it is 95% sure. What does that number mean, and how would you test it?

### Week 11: Project, build something useful

Build a small assistant for something you actually do, and measure it.

1. **Choose a task** you can judge yourself, such as answering questions about your own notes or sorting your messages.
2. **Write 20 test cases first**, with the answers you would accept (07b).
3. **Build the simplest version**: a prompt, then search if it needs your documents (06a), then tools if it must act (06b).
4. **Measure, change one thing, measure again.** Do this at least three times and keep a log.
5. **Done when** you can say, with numbers, what each change did, where it still fails, and what it costs in time and tokens.

The small local models from the notebooks are enough to learn the process. If you later use a hosted model, keep the same test cases and compare.

## Short on time?

For building applications first, take this route and come back for the rest: **01b → 02b → 06a → 06b → 07a**, then the week 11 project.
For understanding models first: **01a → 01b → 02a → 03a → 03b → 05b**, then the week 5 project.

## Other material

- [Course cheatsheet](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models): six pages, good for a quick recap at the end of each week.
- [Course syllabus](https://cme295.stanford.edu/syllabus/), with every video and slide deck.
- The course textbook is the [Super Study Guide](https://superstudy.guide). You do not need it for this plan.
- **Optional self-check:** the course publishes its [midterm](https://cme295.stanford.edu/exams/fall26-cme295-midterm.pdf) ([solutions](https://cme295.stanford.edu/exams/fall26-cme295-midterm-solutions.pdf), lectures 1-4) and [final](https://cme295.stanford.edu/exams/fall26-cme295-final.pdf) ([solutions](https://cme295.stanford.edu/exams/fall26-cme295-final-solutions.pdf), lectures 5-8). They are not part of this plan, but the longer questions are good puzzles if you want one.
