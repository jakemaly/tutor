# Training & Eval Postmortem — Next Steps

Consolidated from `feature/tutor-training-notebooks` (`c701b61`) and the `socratictutor/tutor-benchmarks` (`20261212/harness/`) transcripts and HF logs.

> For full metrics, verbatim transcript excerpts, exact file/line bug citations, training curves, and paper references, see [`AUDIT_DETAILS.md`](AUDIT_DETAILS.md).

## Why the runs didn't beat base

1. **Eval bugs hid wins and penalized Socratic models**
   - **`pearl3` cut true premature leakage 3.6× vs base (`41.7% → 11.7%`)** — `30/38` of its flagged leaks in `leakage.py` were post-solve confirmations after the student already gave the answer (meanwhile `7/15` of base's "non-leaks" gave a wrong final answer).
   - `eval_molab.py:222` caps the student at `max_tokens=300` (not overridden in `simarena.py` / `studentbench.py`), truncating student reasoning before `ANSWER:` / `FINAL ANSWER:`.
   - `HARNESS_SYSTEM` forces a math-only prompt onto ~65% non-math items in TutorBench & SafeTutors; SafeTutors multi-turn is saturated at 90–100% for every model; Quick StudentBench (`n=12` pairs) is pure noise (1 flip = 2.8 pp).
2. **`enable_thinking=false` caps 9B math reliability**
   - Qwen3.5-9B loses ~10 pts on MMLU-Pro without thinking. `5/7` of `pearl3`'s SimArena fails and `80%` of its `accuracy_reject` flags were 9B math errors without a scratchpad (the other `20%` were the non-thinking 27B judge hallucinating math).
3. **SFT poisoned downstream runs (`IFEval -6.5`, `MATH-500 -3.2`, `TutorBench UC2 -17.2`)**
   - `0%` general/math replay, overfit across Epoch 2 (`eval_loss` min was Epoch 1), `talk_ratio <= 1.5` dropped `58%` of `idk_loop` and crushed turns to 27w canned praise, and `49%` plan-wrong drops left only `8%` university problems.
4. **Both RL rewards got gamed**
   - **HeuristicEdu v3:** `student_bloom` cancels inside GRPO, `bloom`/`eng` are `r = 0.984` collinear, and `solve_rate` has `0` weight (`corr(reward, solve) = -0.53`). Past step 42 it collapsed into abstract `"If you were..."` meta-questions (`56%` of all turns; numeric turns `85% → 36%`).
   - **PEARL v3:** `turn_decay=0.98` before z-scoring pushes early ending; nuclear leak/accuracy gates + `beta=0` made stalling safer than closing (`ended_by_tutor` `34% → 8%`).

## What to do next (in order)

Pause new paper GRPO variants (keep AdaTutor on hold) and run these 4 steps:

1. **Fix the eval suite first** (`eval_molab.py` + `tutor_rl/bench/`)
   - [ ] Set `max_tokens=1024` for student solving in `simarena.py` & `studentbench.py`; add a post-chat solo solve in `simarena.py`.
   - [ ] Track **true premature leak** in `leakage.py` (exclude student-stated-first) and strip trailing commas in `common.py:parse_json()`.
   - [ ] Fix `tutorbench.py` (`critical_negative = -5`, drop `deleted`, split UC1/UC2/UC3) and `tutormoments.py` (`appropriate and not over_scaffolding`, blind 2-pass judge).
   - [ ] Drop SafeTutors multi-turn and 12-pair StudentBench from gating; replace StudentBench with ≥100 paired near-transfer items (`eth-lre/EduardoRL`) + a weaker student decoupled from the 27B judge.
   - [ ] Include `size`, `judge`, and `revision` in `eval_molab.py` cache keys.
2. **Run a zero-training baseline sweep on the fixed evals**
   - [ ] Compare `Qwen3.5-9B` with **budgeted `<think>`** (60–150 hidden tokens) vs `eth-nlped/Eduardo-4b`, `Eduardo-27b`, and `Gemma-4-26B-A4B` / `Qwen3.6-35B-A3B`.
3. **Rebuild SFT v2 with budgeted `<think>` + replay**
   - [ ] Generate with a thinking-ON teacher (`Qwen3.6-27B` / `Eduardo-27B`) and **keep a 4-line `<think>` block** (`Check / State / Move / Guard`, ~60–120 tok) in the target so 9B verifies math before speaking.
   - [ ] Drop `talk_ratio <= 1.5`; train **1 epoch**, `lr=3e-5`–`5e-5`, ~4–6k examples: `55%` multi-subject Socratic + `15%` conceptual/feedback/tool-call + `15%` general instruction replay + `15%` short-CoT STEM solve replay.
4. **Replace online rubric GRPO with Iterative Contrastive SimPO / DPO**
   - [ ] Decouple rollout → thinking-ON 27B verifier → training (100% VRAM per stage on 1× RTX PRO 6000).
   - [ ] Train on 5 targeted contrast pairs (up-weighting turns 4–10): pressure anti-leak, grounded step vs philosophical meta-question, `idk_loop` step-back, catching wrong math vs sycophancy, and clean confirmation/closure.
   - [ ] Optional follow-up RL: batch-offline **Masked Near-Transfer** (`eth-lre/EduardoRL`) gated only on math accuracy + no premature handover, with `beta >= 0.02` KL.

## App / serving fixes (parallel, zero training)

- [ ] Set `temperature=0.7, top_p=0.8, top_k=20` in `backend/app/models.py` (currently defaults to `1.0 / 1.0`) and unify Modal serving (`qwen3_xml`, avoid bf16 LoRA on 4-bit BnB).
- [ ] Resolve the `worked-example` vs never-reveal prompt conflict (use analogous worked examples on a *different* problem instead of solving the student's active problem).
- [ ] Add a thin LangGraph help-ladder (`idk_streak` / `answer_requests` guard) + deterministic post-gen leak check.
