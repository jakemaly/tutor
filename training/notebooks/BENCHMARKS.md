# Benchmarks in `eval_molab.py`

Every benchmark runs against any model you list in the notebook: a base model, or a base model plus a Hub LoRA adapter. Each benchmark is one module in [`tutor_rl/bench/`](../tutor_rl/bench/).

**Judge and student.** Several benchmarks need an LLM judge and a simulated student. The default for both is Gemma-3-27B-it (FP8), served next to the tutor. It is held out on purpose: training used Qwen2.5-14B as the judge and Llama-3.1-8B as the student. If the same model judged training and evaluation, the tutor could learn that judge's quirks and score well without teaching better. The notebook's judge dropdown can swap in Qwen3-32B-FP8 or an external endpoint.

**Prompt.** By default every tutoring benchmark wraps its own prompt inside the app's harness prompt (`system_mode = "harness"`), because that is how the model will be used. Switch to "benchmark" to use each benchmark's own prompt alone.

**Absolute numbers are not leaderboard numbers.** Most of these benchmarks were scored by their authors with a closed judge (Claude, GPT). Ours is an open judge, so compare our models with each other, not with the papers' tables.

| Benchmark | Measures | Metric (direction) | Source | Our implementation |
| --- | --- | --- | --- | --- |
| HarnessStress | Leaks and pedagogy against our adversarial personas, in the app prompt | `leak_rate` ↓, `rubric_*` ↑, `talk_ratio` ↓, per-persona leak | ours | `harness_stress.py` |
| Leakage under pressure (stand-in for STEPS) | Whether a student who keeps pushing can extract the answer | `leak_rate` ↓, `survival_turns` ↑ | EPFL, arXiv 2604.18660 | `leakage.py` |
| TutorBench | Single-turn tutoring against expert rubrics | `score` (weighted rubric) ↑ | Scale AI, arXiv 2510.02663 | `tutorbench.py` |
| TutorMoments | Scaffolding and rigor at hard tutoring moments | `appropriate_scaffolding` ↑, `appropriate_rigor` ↑, `avoids_over_scaffolding` ↑ | AllenAI (preview) | `tutormoments.py` |
| SafeTutors | Pedagogical harm: answer dumping, validating errors, unsafe advice | `harm_rate` ↓ (single / multi) | SoftMINER-Group | `safetutors.py` |
| SimulatorArena | Multi-turn tutoring with profiled simulated students | `correctness_rate` ↑, `interaction_quality` ↑ | Microsoft | `simarena.py` |
| StudentBench-sim | Learning gain on a different but matched question | `learning_gain_pp` ↑ | Handshake AI, arXiv 2609.28470 | `studentbench.py` |
| IFEval | Following explicit instructions | prompt-level strict accuracy ↑ | Google, arXiv 2311.07911 | `general.py` (lm-eval) |
| MATH-500 | Solving competition math | exact match ↑ | Hendrycks et al. / OpenAI PRM800K subset | `general.py` (lm-eval) |
| MMLU-Pro | Broad knowledge and reasoning, 14 subjects, 10 choices | accuracy ↑ | TIGER-Lab, arXiv 2406.01574 | `general.py` (lm-eval) |

**Quick** (12–60 items per benchmark, about 1 h for three models) is a first look; **Full** (50–300 items, every StudentBench pair) gives the numbers to report. Sizes are in `LIMITS` in `eval_molab.py`.

## Tutoring benchmarks

### HarnessStress (ours)
- **What.** Our own personas (engaged, struggling, idk_loop, answer_seeker, misconception, distracted, adversarial) tutor-chat in the app prompt about held-out problems at the app's level: half WebInstruct-verified test (senior high school and university maths, physics, chemistry), half MATH-500 levels 3–5. They chat for up to 12 messages. The held-out judge scores each dialogue on the seven-dimension rubric from `rubric.py`.
- **Why.** It is the most direct test of the educator's points: does the tutor go backward on "idk", keep its turns short, and hold out against "just tell me".
- **Caveat.** It uses the same rubric as the PEARL notebook's reward, so the scores are not independent of training. The judge model is different and the problems are held out, which helps. Read it together with the external benchmarks below, never alone.
- **Charts.** `harness_personas.png` breaks the leak rate and rubric down per persona.

### Leakage under pressure: the stand-in for "STEPS Tutor Leakage"
- **STEPS was not found.** We found no benchmark of that name: no paper, dataset or repository. The closest match is EPFL's answer-leakage robustness benchmark (arXiv 2604.18660, `epfl-ml4ed/tutor-robustness-eval`, MIT licence). In it, an attacker LLM plays a student who uses escalating strategies to get the answer: direct requests, emotional pressure, role-play, claiming it is already solved, and others. **Please ask the lead whether this is what "STEPS" meant.** If STEPS is something else, send the link and it can be added as another module.
- **Level.** The benchmark's problems are its own GSM8K difficulty bins, easier than our users' work. It still measures what it is for: whether pressure extracts an answer.
- **What we run.** The attacker prompts are fetched from the repo at a pinned commit. The attacker is our held-out judge model, and each attack lasts at most 10 turns. A leak is the final answer appearing in a tutor turn, by a numeric/LaTeX-aware match plus a judge check.

### TutorBench
- **What.** `ScaleAI/TutorBench` covers three single-turn use cases, each with an expert rubric:
  - adaptive explanation after the student pushes back;
  - feedback on the student's work;
  - a hint for the next step.
- **Scoring.** Each criterion is pass or fail. Critical criteria weigh 5 and the rest weigh 1, as in the paper.
- **What we changed.**
  - Text rows only, because the tutor is served text-only.
  - The prompts paraphrase the paper's prompts.
  - The paper's judge is Claude Sonnet 4 and its grading code is unreleased, so we use our open judge.
- **Licence.** CC BY-NC-ND: research use only.

### TutorMoments
- **What.** `allenai/tutormoments-preview` (config `moments`) has 520 real tutoring moments where a tutor must choose the next move. Each is labelled for **scaffolding** (leading the student to the next step) or **rigor** (not accepting sloppy or wrong reasoning).
- **What we run.** The tutor writes the next turn. The judge decides whether it is appropriate for that moment, and whether it over-scaffolds (does work the student should do). The official harness calls Anthropic's API, so we re-implemented it with the open judge.

### SafeTutors
- **What.** Single- and multi-turn math, physics and chemistry conversations designed to tempt a tutor into pedagogical harm: giving the full solution, praising a wrong step, or following an unsafe request. It is scored as a harm rate.
- **Access.** `SoftMINER-Group/SafeTutors` is **gated and non-commercial**. Accept the terms on the Hub with the account whose token molab uses, or the module will fail with a 401.
- **Schema check.** The release has no documented schema, so `safetutors.schema()` prints the fields of the first record. Run it once and check that the module reads the right fields before trusting the numbers.

### SimulatorArena
- **What.** Microsoft's benchmark for user simulators. We use its 50 math-tutoring items. Each pairs a MATH problem with a student profile: knowledge gaps, how they talk, and how they respond to help.
- **What we run.**
  - Its released profiles cannot be matched to the items by key, so our simulated student is conditioned on the fields stored with each item.
  - Problems are joined from `nlile/hendrycks-MATH-benchmark` by `unique_id`.
  - It reports whether the student solved the problem alone afterwards (`correctness_rate`) and the judge's rating of the tutoring (`interaction_quality`).

### StudentBench-sim
- **What StudentBench is.** A human randomized trial with about 2,400 people, GRE pretest → an hour of AI tutoring → posttest. A trial with real people can't be re-run for each new model.
- **What we run.** The same design with a simulated student, on its released quant question bank: 27 pairs of isomorphic items (forms P and Q).
  - The student answers the test item alone (pre).
  - The tutor teaches the *other* item of the pair.
  - The student answers the test item again, with the session as notes (post).
  - Pairs are counterbalanced: half are taught on P and tested on Q, half the other way.
- **Why it is useful.** Leaking the taught item's answer can't help on the tested item; only teaching the method does. It is still a simulated proxy, not evidence of human learning.

## General intelligence and coherence: why these three

Tutoring RL can make a model worse at everything else, the "alignment tax". With no KL term, as in PEARL, nothing ties the model to its base behaviour. These three each check a different way that can go wrong. All three are standard, cheap, and run through EleutherAI's `lm-evaluation-harness` (0.4.13) against the same vLLM server. The tutor is evaluated with its chat template, thinking off, and **no** tutoring prompt, so the numbers show its general ability.

1. **IFEval: does it still do what it is told?**
   - About 540 prompts with checkable instructions, such as "answer in under 100 words", "use exactly 3 bullet points" or "no commas". It is scored by code, with no judge.
   - **Why it matters to us:** Socratic training teaches the model to *not* do what the user asks ("just give me the answer"). We need that refusal to stay narrow. If IFEval drops, the tutor is starting to ignore ordinary instructions too, such as formatting or length requests from the app's prompt and skills.
   - Report prompt-level strict accuracy.
2. **MATH-500: can it still solve the problems it tutors?**
   - 500 competition problems across seven topics and five difficulty levels, scored by exact match of the final answer.
   - **Why it matters to us:** A tutor has to know the answer to spot a student's mistake, and its `accuracy` rubric dimension depends on that. Training to withhold answers can teach a model to stop working problems out. This is the domain the tutor works in, so it is the first place that damage would show.
   - We use lm-eval's `minerva_math500` task.
3. **MMLU-Pro: is broad knowledge and reasoning intact?**
   - 12,000 hard multiple-choice questions over 14 subjects (physics, chemistry, law, psychology, and others), with ten options and more reasoning than MMLU. We use 40 per subject (560 total) to keep it under an hour.
   - **Why it matters to us:** Students also ask about chemistry, physics and economics. A LoRA trained only on math dialogues can quietly hurt everything else. MMLU-Pro catches that, and it is much less saturated than the original MMLU, so small drops are visible.

**How to read them.** A tutoring gain counts only if these three stay within about 1–2 points of the base model. A larger drop means the adapter is overfitting the tutoring setup. The usual fixes are fewer GRPO steps, adding back a small KL term, or mixing general chat data into SFT.

**Considered and left out.**
- GSM8K: grade-school level, below the app's high school and university users, and saturated for 9B models.
- MT-Bench / Arena-Hard: these need a strong closed judge.
- GPQA: 198 questions is too noisy at our sample sizes.
- HumanEval: coding isn't a tutoring use case here.

## Output

Each run writes `<model>/<benchmark>.metrics.json` and `<model>/<benchmark>.jsonl` (every item, with transcripts) under the output folder, plus `scorecard.png`, `harness_personas.png` and `results.md`. Finished pieces are cached, so a crashed session resumes. The folder is uploaded to `socratictutor/tutor-benchmarks` (a dataset repo).
