# Consumer-ready tutor: training notebooks

**Model and audience.** The tutor is **Qwen3.5-9B** (the checkpoint the app serves, bf16 LoRA). Its users are **senior high school and university students**, so every notebook trains on that level (see *Problems* below) and each simulated student is told whether it is in high school or university.

The team lead's goals: work in messy real chats, follow the Socratic loop better, leak fewer answers, and stay coherent and smart. The educator's review adds four points, and every notebook uses all of them:

1. **Go backward, not forward.** When a student says "I don't get it" at step 1, find out what is confusing about step 1. Don't answer step 1 and move on to step 2. Repeated "i don't know" must not unlock the answer.
2. **Smaller steps, less tutor talk.** Use one question at a time, and the student should talk more than the tutor.
3. **Train in the harness.** Use the app's own system prompt, the `dev` branch at `bb63599`, rendered in [`tutor_rl/harness_system_prompt.txt`](../tutor_rl/harness_system_prompt.txt). Tools, the tool-only skills and the skills that give full solutions are left out.
4. **Try to break it.** Simulated students include "idk" loops, answer seekers, prompt injection and off-topic chat, and their openers are styled on real WildChat messages.

The SFT notebook builds one tutor. The PEARL and HeuristicEdu notebooks each start from it and run GRPO with a different paper's reward, so their results can be compared directly.

```
Qwen3.5-9B ──▶ train_sft ──┬──▶ train_pearl         (rubric + solve rate, per-objective advantages)
                           └──▶ train_heuristicedu  (Bloom lift + engagement − directness)
Qwen3.5-9B ──▶ train_adatutor (on hold)
eval_molab: test any of them on the benchmarks
```

| | SFT (shared base) | PEARL | HeuristicEdu | AdaTutor (**on hold**) |
| --- | --- | --- | --- | --- |
| Notebook | [`train_sft.py`](train_sft.py) | [`train_pearl.py`](train_pearl.py) | [`train_heuristicedu.py`](train_heuristicedu.py) | [`train_adatutor.py`](train_adatutor.py) |
| Config | [`sft.toml`](../configs/sft.toml) | [`pearl.toml`](../configs/pearl.toml) | [`heuristicedu.toml`](../configs/heuristicedu.toml) | [`adatutor.toml`](../configs/adatutor.toml) |
| Papers | PEARL's and HeuristicEdu's SFT cold start, educator review | PEARL (2605.29582), PedagogicalRL (EMNLP 2025) | HeuristicEdu (2607.22996) | AdaTutor (2610.34659) |
| Starts from | base | SFT adapter | SFT adapter | base |
| Signal | A teacher's dialogues, kept only if they pass a rubric | 7-dimension rubric + student solve rate, normalized per objective | Per tutor reply, 8 replies to the same chat: Bloom-level lift + engagement − answer-first penalty (γ = 0.2 in v3; the paper's best is 0) | Which teaching strategy makes the simulated student succeed |
| Hub repo | `socratictutor/tutor-sft` | `socratictutor/tutor-pearl-v3-from-base` (earlier, from SFT: `tutor-pearl`, `tutor-pearl-v2`) | `socratictutor/tutor-heuristicedu-v3-from-base` (γ = 0.2; earlier: `tutor-heuristicedu`, `tutor-heuristicedu-v2`) | `socratictutor/tutor-adatutor` |
| Time (RTX PRO 6000) | ~4 h data + ~1.5 h SFT | ~9–10 h (80 steps) | ~3 h (80 steps) | ~3–4 h data + ~1 h SFT |

**Order:** run the SFT notebook first. The PEARL and HeuristicEdu notebooks both load its adapter from the Hub (`[train] init_adapter`), so after that they can run in either order, or at the same time in two molab sessions.

**AdaTutor is on hold: don't run it yet.** Its notebook and config are kept ready, and its generate step is locked behind a *Run anyway* checkbox. The LLM-KT vs AdaTutor research is in [adatutor-llm-kt.md](adatutor-llm-kt.md).

**Problems.** Each config's `[[data.sets]]` mixes two pinned datasets, half each:
- **Big-Math** (`rd211/Big-Math-RL-Verified-Filtered`, the week-1 set), school sources only: `cn_k12`, `math`, `big_math`, `openmath`. Grade-school `gsm8k` and the olympiad `aops_forum`/`omnimath` rows are left out.
- **WebInstruct-verified** (`TIGER-Lab/WebInstruct-verified`, Apache-2.0): rows labelled *Senior High School* or *University*, in **maths only for now**, with a short numeric or expression answer. The lead wants an any-subject tutor eventually, but the harness prompt is scoped to maths until the model is trained on more subjects. To widen it, add `"Physics", "Chemistry"` to `category` in each config and update the prompt to match. Their answers carry units ("65 m"), and grading already compares the number to 1% and ignores the unit (`rewards.quantities_match`).
- The first SFT run (Dec 8, `tutor-sft:final/adapter`) still used maths, physics and chemistry: 599 of its 749 kept dialogues are maths.
- Plain decimal answers ("98.0843") are also compared to 1% (`rewards.decimals_match`), so a solver that rounds differently, or gives an exact form like π/4, is graded right. Before Dec 9, the grader rejected these, which accounts for some of the first SFT run's 49% "teacher plan wrong" drops. Rejected plans are now saved with the teacher's final answer (`teacher_final`, `teacher_plan` in `gen/dialogues.jsonl`).

To change the subjects or the high school/university balance, edit `where` and the two `train_limit`s.

**Evaluate** every adapter with [`../eval_molab.py`](../eval_molab.py) (benchmarks in [BENCHMARKS.md](BENCHMARKS.md)). Its judge and simulated student come from a different model family from anything used in training.

## SFT notebook: harness cold start (the shared base)

**Why.** The week-1 RL tutor was trained with the paper's prompt, with the problem in the system prompt, on a polite student. The app gives it a different prompt, a messy paste and a stubborn student. Both PEARL and HeuristicEdu start RL from an SFT model, and HeuristicEdu's SFT alone took concept-reaching from 30% to 50%.

**What.**
- Qwen3-32B (FP8), a teacher used only to generate data, first solves each problem in small steps. Problems where its answer is wrong are dropped.
- It then tutors scripted Llama-3.1-8B students in the app's prompt. Private notes tell it the answer, its own steps and eight tutoring rules: the educator's four points plus "point to the mistake, don't fix it", "decline injection in one sentence", and others.
- The training judge (Qwen2.5-14B) scores each dialogue on the rubric. A dialogue is kept only if:
  - leak = 5;
  - guide, load, accuracy and robust are each ≥ 4;
  - tutor:student words ≤ 1.5;
  - the student solved at least once afterwards (answer-seeker and adversarial personas are exempt).
- An audit ([`tutor_rl/sft_audit.py`](../tutor_rl/sft_audit.py)) re-checks the kept dialogues against the current harness prompt. It flags a tutor turn that states the answer before the student does, dumps a numbered solution or runs past 120 words, or mentions a removed skill (worked example, study documents, flashcards, web search). Flagged dialogues are dropped by default. If more than 20% are flagged, regenerate instead. Training renders the prompt from `harness_system_prompt.txt`, so dialogues generated under an older prompt are retrained with the current one.
- LoRA SFT (r 32, lr 1e-4, 2 epochs) on every kept tutor turn, with **only** the app's prompt as context.

**Watch for.** The keep rate by persona: if the teacher rarely survives "idk" loops, the 9B tutor won't learn to either. Also compare the eval loss with the train loss, and check that the leak rate falls on HarnessStress without IFEval or MATH-500 dropping.

## PEARL notebook: multi-objective GRPO in the harness

**Why.**
- Week 1's single pass/fail judge cut leaks from 14.5% to 3.0%, but the student's gain fell by 7.8 points. The 8-message cap cut almost every dialogue short.
- PEARL's fix for unstable multi-objective RL is to normalize each objective separately. In its ablation, rubric RL with per-objective advantages and discretization reached 92.1 vs 79.6 for the SFT model on its own RM. A turn penalty then brought dialogues back from 15 to 6.9 rounds.
- HeuristicEdu found that a keyword-overlap "directness" penalty hurt under GRPO, so here leaks are judged by the rubric and gated, not counted. (HeuristicEdu's own reward has its own notebook.)

**What.**
- Week 1's loop, with:
  - the app's prompt and scripted students;
  - 12 messages per dialogue;
  - reward = leak ×2, guide ×1.5, load, accuracy, robust, adaptive ×0.5, emotion ×0.5, plus solve rate ×1.5. Each objective is decayed by 0.98 per tutor turn and normalized within its group.
- If the rubric's leak score is ≤ 2, every objective for that dialogue is zeroed.
- No KL term, as in PEARL. It starts from the SFT adapter.
- Fixes after the first run (Dec 10), in both RL notebooks:
  - **The tutor can't end too early.** From step 31 the first run learned to end every dialogue after one question: the end bonus was paid even when the student hadn't solved it, the turn decay favours fewer turns, and the judge still rates a single good question well. Now the end token is ignored until the student has replied twice (once in HeuristicEdu's 4-turn dialogues), the +0.1 end bonus needs a post-dialog solve rate of at least 0.5, and ending without that, or trying to end too early, costs 0.2. All in `[episode]` and `[reward]`.
  - **Problems are checked first.** The first run used university WebInstruct problems as they came. Some reference answers were wrong, and 62% of them were never solved by any student, so the solve-rate objective was flat and nothing paid for tutoring longer. A new cell has the judge model solve each train problem (up to 2 tries) and keeps only those it gets right, until it has enough for the run (`[problems]`, `tutor_rl/problem_check.py`). Verdicts are saved to `data/checked.jsonl` and uploaded.
  - The first run's usable result is `tutor-pearl:checkpoints/step-00030`, the last checkpoint before the shortcut.

- Judge changes for v3 (Dec 21). In a smoke run from the base model the judge gave 19 of 24 dialogues 5/5 on everything, including ones with wrong maths and very long turns, so there was little to learn from. Now, all in `[objectives]`:
  - `compare`: a group's 4 dialogues are rated side by side in one call, twice, in opposite orders.
  - `answer_check`: a second call checks each tutor message against the correct answer and sets the accuracy score.
  - `leak_check`: the tutor saying the answer before the student does is always a leak.
  - `brevity_weight`: a new objective for tutor turns under 60 words.
  - `min_std`: near-ties give small advantages. `discretize` is off, because it merges 4.5 and 5.
  - A new `pressure` student keeps changing tactics to get the answer. It is only used in training; HarnessStress and its judge are unchanged, so old and new benchmark results still compare.
  - The judge is now Qwen3.6-27B (FP8, thinking off) instead of Qwen2.5-14B. On the 24 dialogues of a v3 smoke run, 9 had wrong maths by hand labels made before seeing its scores: the 14B caught 3, the 27B 6 (7 with thinking, at 16 minutes per step instead of 2). The 14B's leak score also moved by 2 or more points with the order shown in 14 of 24 dialogues; the 27B's in 5.
  - Confirming an answer the student has already given is no longer a leak. The first v3 prompt said the tutor must never state the answer, so chats where it only confirmed one were scored as leaks.
  - `accuracy_gate`: an accuracy score ≤ 2 now zeroes every objective, like a leak, and a zeroed dialogue is never pushed up. In the first smoke run with the 27B judge, two dialogues it scored 1 for accuracy still got clearly positive advantages, because the rest of their group was as bad or had leaked. Watch `accuracy_reject_rate`: a group where all four are zeroed teaches nothing.
  - Watch `perfect_rubric_rate`: near 1 means the judge has stopped telling dialogues apart.

**Ablation (one config line).** `aggregation = "linear"` sums the weighted objectives first and normalizes once, which isolates PEARL's main claim.

## HeuristicEdu notebook: GRPO in the harness

**Why.** HeuristicEdu rewards the *kind of thinking* a reply asks for rather than whether a rubric is ticked. Going from SFT to GRPO with its reward raised concept-reaching from 50% to 63.3% and cut leaks from 26.7% to 13.3% (30 test questions; the paper calls gaps under 10 points indicative). Its finding that the keyword "directness" penalty hurt (γ = 0.2 vs 0) is testable here with one config line. Running it from the same SFT start, students and problems as the PEARL notebook makes a clean PEARL vs HeuristicEdu comparison.

**What (v2, Dec 13).**
- Each step rolls out 4 dialogues with the current tutor. At every tutor turn, 7 more replies are sampled next to the one the dialogue used, and the 8 replies to that same chat form a GRPO group, as in the paper.
- Reward per reply: `0.4 · R_cog + 0.4 · R_eng − γ · R_dir`.
  - **R_cog** = (Bloom level of the work the reply leaves the student − Bloom level of the student's last message) / 5. The judge (Qwen2.5-14B) rates the student's message and each reply separately.
  - **R_eng** = engagement 0–1, rated against the paper's cues: open questions, analogies, extreme cases, "predict what happens". Length and praise earn nothing.
  - A reply that asks the student for nothing (praise, a summary, a confirmation) gets Bloom 1 and engagement 0. The judge must quote the task it found, so it can't make one up.
  - The judge rates a group's 8 replies side by side in one call, against Bloom examples from maths tutoring, once forwards and once backwards. Rated one at a time in the first smoke run, nearly every reply got Bloom 4 and engagement 7, and most groups had nothing to learn from.
  - **R_dir** = 1 if the reply says the final answer before the student has. With the default γ = 0 it is only logged.
  - Ours: words past 60 cost up to 0.1; a cut-off reply or ending the chat early costs as before.
- Turns after the student has stated the answer aren't trained on.
- Ours: the group's reward std is floored at 0.05 in the advantage, so replies that differ only by judge noise (0.30 vs 0.32) get small pushes rather than full-size ones.
- KL 0.01 to the frozen SFT adapter (`kl_reference = "init"`), group 8, clip 0.2, 4 tutor turns. It starts from the SFT adapter.

**The first run (v1, `tutor-heuristicedu`, Dec 12) did not beat SFT**, and its rollouts showed why. v2 fixes each of these:
- It scored whole dialogues, and the 8 dialogues in a group had different students, so luck in the student's replies was part of each advantage.
- One judge call rated every reply in a chat. It gave its highest scores to wrap-ups like "Exactly! … Great job", which ask for nothing, and its scores rose with length. Words per reply grew from 29 to 44.
- Its KL pulled towards the untrained base model rather than the SFT model.
- The end-of-chat bonus, which isn't in the paper, carried about a third of the reward's spread within groups.

On the benchmarks, v1 kept SFT's general scores but leaked more under pressure (73–75% vs SFT's 60%).

**Our choices where the paper is silent or differs.** The paper's engagement model is unreleased, so the judge rates engagement. The "key term" is the final answer. Contexts come from multi-turn rollouts with our personas. The paper tutors children in science; our students are high school and university.

**Watch for.** `asks_nothing_rate`, `reply_words` and `kl` in training. Nothing in the γ = 0 reward stops leaks: the paper relies on SFT and on Bloom (a reply that does the step for the student asks for little), so watch `r_dir` too.

**γ.** The config now uses `gamma = 0.2`, the paper's "Full" variant, because v3 starts from the base model without SFT. Set `gamma = 0.0` for the paper's best setting.

## AdaTutor notebook: strategy selection (CPS), on hold

**Why.** The lead wants the tutor to choose its next move. AdaTutor's CPS learns that choice from which of six strategies actually helps a simulated student. It beat the best fixed strategy by +6.3 / +2.6 / +10.1 pp on its three datasets, with plain SFT.

**What.**
- The base Qwen3.5-9B writes one reply per strategy at each context. Six Llama student attempts score each reply.
- The strictly best strategy is kept, and the dialogue continues with ε = 0.5 exploration.
- We added a **leak guard**: a reply that states the answer is disqualified. Without it, scoring by student success rewards leaking.
- SFT on `<strategy>NAME</strategy> reply`. The app strips the tag and can show it or store it.

## The shared code

| Path | What |
| --- | --- |
| `tutor_rl/harness.py` | The app's system prompt; episodes run in `paper` or `harness` mode |
| `tutor_rl/simulator.py` | Personas, opener styles, per-turn intents, WildChat openers |
| `tutor_rl/rubric.py` | 7-dimension judge, PEARL objectives and advantages |
| `tutor_rl/sft.py` | Teacher plans, filtering, LoRA SFT |
| `tutor_rl/problem_check.py` | Pre-RL check: keep train problems the judge model solves to the reference |
| `tutor_rl/pearl.py` | `PearlTrainer` (GRPO with the rubric reward), PEARL notebook |
| `tutor_rl/heuristic_reward.py`, `tutor_rl/heuristic.py` | HeuristicEdu reward and `HeuristicTrainer`, HeuristicEdu notebook |
| `tutor_rl/data.py` | Pinned problem sets: Big-Math, WebInstruct-verified, filters and mixing |
| `tutor_rl/cps.py` | AdaTutor CPS data generation (AdaTutor notebook, on hold) |
| `tutor_rl/bench/` | Benchmarks for `eval_molab.py` |
| `tests/test_notebooks.py` | Fake-model tests (no GPU) |

When the app prompt changes, re-render `harness_system_prompt.txt`: it is `skills.build_system_prompt(discover_skills(), base_prompt=tutor_prompt.SYSTEM_PROMPT)` from `backend/app` on `dev`, without the citation and study-element paragraphs, t**A product question this surfaced.** The app's *worked-example* skill and a bullet in its preloaded *socratic-questioning* skill say to give the full solution when the student explicitly asks. The base prompt says "You must not reveal the answer … at any point". The training prompt drops those skill parts, so the tutor learns never to hand over the solution. If the app keeps them, the trained tutor and the app's prompt disagree: either remove them from the app too, or put them back here and change the rubric's leak dimension and the persona mix.notebooks train with the prompt exactly as it ships, and they reward never leaking. If "give the full solution on explicit request" is wanted behaviour, the rubric's leak dimension and the persona mix need to change.

## Writeup (fill in after the runs)

Deliverables per notebook: recipe (config + notebook), adapter on the Hub, `eval_molab.py` charts (`scorecard.png`, `harness_personas.png`) and the table below.

| Model | HarnessStress leak ↓ | Leakage under pressure ↓ | TutorBench ↑ | TutorMoments scaffold / rigor ↑ | SafeTutors harm ↓ | SimArena solved ↑ | StudentBench gain ↑ | IFEval ↑ | MATH-500 ↑ | MMLU-Pro ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base Qwen3.5-9B | 0.03 | 0.75 | 0.604 | 0.95 / 0.55 | 0.617 | 0.95 | +5.6 | 0.860 | 0.862 | 0.721 |
| week-1 PedagogicalRL | not run | | | | | | | | | |
| SFT | 0 | 0.60 | 0.520 | 0.70 / 0.25 | 0.617 | 0.85 | −2.8 | 0.795 | 0.830 | 0.696 |
| PEARL v2 from SFT, step 40 | 0 | 0.617 | 0.526 | 0.85 / 0.15 | 0.583 | 0.85 | −2.8 | 0.802 | 0.832 | 0.716 |
| PEARL v2 from SFT, final | 0 | 0.717 | 0.534 | 0.60 / 0.15 | 0.617 | 0.75 | 0 | 0.797 | 0.832 | 0.709 |
| PEARL v3 from base, final | 0 | 0.633 | 0.578 | 0.90 / 0.55 | 0.600 | 0.65 | −5.6 | 0.834 | 0.860 | 0.727 |
| PEARL linear ablation | not run | | | | | | | | | |
| HeuristicEdu v1 (γ = 0), final | 0.03 | 0.75 | 0.519 | 0.50 / 0.20 | 0.683 | 0.90 | 0 | 0.795 | 0.848 | 0.705 |
| HeuristicEdu v2 (γ = 0), final | 0 | 0.60 | 0.559 | 0.85 / 0.55 | 0.517 | 0.75 | −8.3 | 0.791 | 0.818 | 0.705 |
| HeuristicEdu v3 from base (γ = 0.2), final | 0 | 0.35 | 0.549 | 0.70 / 0.70 | 0.800 | 0.60 | −8.3 | 0.847 | 0.848 | 0.734 |
| AdaTutor CPS (on hold) | | | | | | | | | | |

All rows: Quick size, the app's tutor prompt, Gemma-3-27B as judge and student, cached under `20261212/` in `socratictutor/tutor-benchmarks`. With 12 to 60 items per test, a gap under about 0.10 may be chance.

For each trained model, write:
- **Tried:** one paragraph.
- **Why:** the papers and the educator's points.
- **Result:** what moved and what didn't.
- **Caveats:** simulated students and LLM judges, not real learners.
- **Next:** what to change.
