# Choosing the next move: LLM knowledge tracing vs AdaTutor

The lead asked us to research this now and leave implementation for later. The questions:
- How could LLM-based knowledge tracing (KT) drive the tutor?
- Should it live in the main model or a second process?
- Should the calls be sequential or parallel?
- How does it compare with AdaTutor?
- Should the state be shown to the student?

The AdaTutor notebook ([`train_adatutor.py`](train_adatutor.py)) builds the AdaTutor half, so it can be compared with a KT design. **It is on hold**: the AdaTutor notebook is not being run yet.

## The two ideas in one paragraph each

**AdaTutor / CPS (arXiv 2610.34659)** learns *which move to make* without ever modelling the student explicitly.
- At each point in a dialogue it tries six strategies and lets several simulated students react to each.
- It keeps the strategy that most improves their success, then fine-tunes the tutor to write `<strategy>…</strategy> reply`.
- The student model is implicit, inside the tutor's weights. There is nothing to inspect, store or show.

**Knowledge tracing** estimates *what the student knows*. It gives a probability of mastery per skill (knowledge component, KC), updated after every student action.
- Classic KT (BKT, DKT, IRT) predicts the next response from response history.
- LLM-KT uses a language model to read raw dialogue instead of clean right/wrong logs.
- The tutor, or a policy above it, then chooses the next move from that state.

They answer different questions: AdaTutor answers "what should I do next?" and KT answers "where is this student?". They can be combined (see the recommendation).

## What the literature says (2024–2026)

| Paper | Finding | What it means for us |
| --- | --- | --- |
| **LLMKT**, Scarlatos et al., arXiv 2409.16490 | A Llama-3-8B LoRA reads tutoring dialogues and predicts per-KC mastery and the correctness of the next student turn. It beats DKT-style baselines **on dialogue data**, where there are no clean right/wrong logs. | KT can run on our chats directly, with no exercise logs needed. |
| Scarlatos et al., arXiv 2503.06424 | Uses an LLMKT-style student model to score candidate tutor turns, then trains the tutor with DPO on those preferences. | Same loop as CPS, but the "simulated student" is a *trained* predictor, not a prompted LLM. That is cheaper and more calibrated. |
| Difficulty-aware KT, arXiv 2605.01097 | A 1-parameter IRT model (ability θ vs item difficulty d) on top of LLM features. Separating "is it hard?" from "does the student know it?" improves prediction and interpretability. | A tiny, explainable state: one θ per skill and one d per problem. |
| Eedi, arXiv 2603.02830 | On real school data, specialised KT models beat general LLMs on accuracy, and are about **600–12,000× cheaper** with **<0.25 s** latency vs seconds. | Don't ask the 9B tutor to do KT in its head. Use a small dedicated model. |
| Hooshyar et al., arXiv 2512.23036 | DKT AUC 0.83 vs LLM 0.69 zero-shot and 0.77 fine-tuned. Their recommendation: use KT for mastery and the LLM for explanation. | Same conclusion: split the job. |
| Adak et al. survey, arXiv 2610.15692 | Only 22.7% of LLM tutoring systems model learner state at all. "The real test is whether inferred state changes what the tutor does." | Measure *behaviour change*, not KT AUC alone. |

## Architecture options

### A. In the main model (single call)
The tutor writes a hidden block first (`<state>fractions: shaky; asked for answer 3×</state><strategy>step_back</strategy>`), then the reply. The app strips the block.
- **Pros:** one call, no new service, and CPS training already produces the `<strategy>` half.
- **Cons:**
  - It costs tokens and latency on every turn.
  - The state is regenerated from the transcript each time, not accumulated, so it drifts.
  - It is not calibrated, it can't be inspected outside the chat, and it is the weakest predictor in the table above.
  - It couples KT changes to tutor retraining.

### B. A second process, sequential
Student message → KT model updates the state → policy picks a strategy → the tutor is called with the state and strategy in its system prompt.
- **Pros:** the tutor's prompt is always conditioned on the latest state, and the state is stored, calibrated and inspectable.
- **Cons:** adds the KT latency to every turn. That is ~50–250 ms for a small model, much less than one 9B generation, so it is acceptable.

### C. A second process, parallel (lagged by one turn)
The tutor call and the KT update run at the same time on each student message. The tutor uses the state from the *previous* turn, and the new state is ready for the next.
- **Pros:** zero added latency.
- **Cons:**
  - The tutor misses the newest signal.
  - That is exactly the moment the educator cares about, e.g. a third "idk", when it should go backward *now*.
  - A cheap fix: run a fast rule (regex/classifier for "idk", "just tell me", injection) sequentially, and leave the full KT update in parallel.

### LangGraph shape (fits options B/C)

```
student_msg ─▶ [classify_intent] ─┬─▶ [kt_update] ──────────┐   (parallel branch in C)
                 fast, sequential │                         ▼
                                  └─▶ [select_strategy] ─▶ [tutor_generate] ─▶ [strip_tags] ─▶ reply
                                         reads state           system prompt + state + strategy
state: {kc_mastery: {kc: p}, theta, idk_streak, answer_requests, last_strategy}
```

- Each node is a small function, and the graph state is persisted per conversation through the LangGraph checkpointer.
- `select_strategy` can be:
  - rules first, e.g. `idk_streak ≥ 2 → step_back`;
  - then the CPS-trained tutor's own `<strategy>` choice;
  - later a learned policy.
- The tutor model is unchanged, apart from accepting a "Student state: …" line in its system prompt.

## Show it to the student?

Not raw. Probabilities like "fractions: 0.42" read as a grade and discourage people. Low-risk uses:
- Show the **strategy as a gentle label** ("Let's go back a step"), which helps the "go backward" behaviour feel intentional.
- Show a **progress view** at the end of a session ("you worked out common denominators on your own").
- Give **teachers or parents** the full state.

Keep the KT state as internal by default, and log it for evaluation.

## AdaTutor vs LLM-KT

| | AdaTutor CPS | LLM-KT + policy |
| --- | --- | --- |
| What it learns | Which move helps, implicitly | What the student knows, explicitly |
| Training signal | Simulated students' success after each candidate | Student response prediction (needs dialogue data with outcomes) |
| Runtime cost | None extra (strategy tag in the reply) | One small model call per turn |
| Inspectable state | No | Yes (per-skill mastery, θ) |
| Persists across sessions | No | Yes, a natural fit for a student profile |
| Main risk | Rewards leaking (we added a leak guard); bounded by simulator realism | Calibration on our data; state has to actually change behaviour |
| Data we have now | Enough (simulated) | Little: needs real dialogues with outcomes, or simulated ones to start |

## Recommendation

1. **When AdaTutor is un-paused:** run the AdaTutor notebook (CPS) for the strategy tag. It needs no new service and makes the tutor's choice visible in logs.
2. **Possible now, no training needed:**
   - Add a LangGraph wrapper with **option B**: a fast intent classifier plus a tiny state (`idk_streak`, `answer_requests`, last strategy). Rules on that state enforce "go backward" directly, without waiting for training.
   - Keep the full KT update **parallel/lagged** (option C) once it exists.
3. **Then KT proper:**
   - Train an LLMKT-style predictor: a small model, e.g. Qwen3-1.7B or a 1PL-IRT head on frozen embeddings.
   - Start from our simulated dialogues and their outcomes (every dialogue from the training notebooks logs whether the student solved it afterwards), and move to real app logs once they exist.
   - Use it two ways, as in 2503.06424:
     - online, to fill in the state;
     - offline, as a cheaper, better-calibrated replacement for the simulated students in CPS scoring.
4. **Measure behaviour, not AUC:** per the survey, compare tutor actions with and without the state. For example, does the HarnessStress `idk_loop` persona's guide score rise when `idk_streak` is passed in?

Do not put KT inside the 9B tutor (option A). Every source above finds dedicated KT more accurate and orders of magnitude cheaper, and it keeps tutor retraining separate from student-model changes.
