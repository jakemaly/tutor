"""Batched rollouts, the OpenAI-compatible client, data files, and evaluation (no GPU needed)."""

import json
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from tutor_rl.config import EpisodeConfig, load_config
from tutor_rl.data import bigmath_problem, gsm8k_problem, read_problems, write_problems
from tutor_rl.episode import Message, Problem, run_episodes
from tutor_rl.evaluation import evaluate
from tutor_rl.openai_chat import OpenAIChatModel, ServedTutor
from tutor_rl.prompts import END_TOKEN

CONFIGS = Path(__file__).parents[1] / "configs"


class Echo:
    """Batched fake: replies with a function of the conversation; counts batch calls."""

    def __init__(self, reply) -> None:
        self.reply = reply
        self.batches: list[int] = []

    def generate(self, messages: Sequence[Message], *, n: int = 1) -> list[str]:
        return self.generate_batch([messages], n=n)[0]

    def generate_batch(self, conversations, *, n: int = 1) -> list[list[str]]:
        self.batches.append(len(conversations))
        return [[self.reply(c)] * n for c in conversations]


def _problem(i: int) -> Problem:
    return Problem(id=f"p{i}", question=f"What is {i} + {i}?", answer=str(2 * i))


def test_lockstep_rollout_batches_calls_and_records_tutor_steps() -> None:
    # The tutor ends the dialogue on its second turn only for problem p0.
    def tutor_reply(conv):
        tutor_turns = sum(m.role == "assistant" for m in conv)
        if "0 + 0" in conv[0].content and tutor_turns == 1:
            return END_TOKEN
        return "What do you get if you add them?"

    tutor = Echo(tutor_reply)
    student = Echo(lambda conv: "\\boxed{0}" if "has ended" in conv[-1].content else "hmm")
    cfg = EpisodeConfig(max_turns=8, student_final_attempts=2, initiator="student")
    episodes = run_episodes([_problem(0), _problem(1)], tutor, student, cfg)

    # Student, tutor, student, tutor(p0 ends), student(p1), ... then one final batch.
    assert tutor.batches == [2, 2, 1, 1]
    assert student.batches[:2] == [2, 2] and student.batches[-1] == 2
    p0, p1 = episodes
    assert p0.ended_by_tutor and len(p0.turns) == 3
    assert [s.context_turns for s in p0.tutor_steps] == [1, 3]
    assert p0.tutor_steps[-1].output == END_TOKEN
    assert not p1.ended_by_tutor and len(p1.turns) == cfg.max_turns
    # The prompt the trainer rebuilds is the prompt the tutor saw.
    assert p1.tutor_view(p1.tutor_steps[1].context_turns)[-1].content == "hmm"
    assert p0.final_attempts == ["\\boxed{0}"] * cfg.student_final_attempts


class _ChatHandler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _ChatHandler.seen.append(body)
        last = body["messages"][-1]["content"]
        choices = [
            {"index": i, "message": {"role": "assistant", "content": f"{last}#{i}"}}
            for i in reversed(range(body["n"]))
        ]
        payload = json.dumps({"choices": choices}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_openai_client_batches_with_seeds(monkeypatch) -> None:
    server = HTTPServer(("127.0.0.1", 0), _ChatHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("T_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("T_MODEL", "student")
        model = OpenAIChatModel.from_env("T", temperature=0.5, max_tokens=7)
        model.seed = 10
        out = model.generate_batch([[Message("user", "a")], [Message("user", "b")]], n=2)
        assert out == [["a#0", "a#1"], ["b#0", "b#1"]]
        seen = sorted(_ChatHandler.seen, key=lambda b: b["seed"])
        assert [b["seed"] for b in seen] == [10, 11]
        assert seen[0]["model"] == "student" and seen[0]["max_tokens"] == 7
    finally:
        server.shutdown()


class _FakeQwenTokenizer:
    """Renders the ChatML layout Qwen3.5 uses, and refuses prompts with no user message."""

    def apply_chat_template(self, chat, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        if not any(m["role"] == "user" for m in chat):
            raise ValueError("No user query found in messages.")
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat)
        return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class _CompletionHandler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802
        assert self.path == "/v1/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _CompletionHandler.seen.append(body)
        # A long prompt "runs out of tokens"; a short one stops normally.
        finish = "length" if "student" in body["prompt"] else "stop"
        text = f"reply{len(_CompletionHandler.seen)}"
        choices = [{"index": 0, "text": text, "finish_reason": finish}]
        payload = json.dumps({"choices": choices}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_served_tutor_sends_the_training_prompt_and_flags_cut_replies() -> None:
    server = HTTPServer(("127.0.0.1", 0), _CompletionHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tutor = ServedTutor(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="socratic-tutor-trained",
            tokenizer=_FakeQwenTokenizer(),
            seed=5,
        )
        opens = [Message("system", "You are a tutor.")]  # the tutor opens: no user message
        answers = opens + [Message("user", "I am the student")]
        out = tutor.generate_batch([opens, answers])
        prompts = {b["seed"]: b["prompt"] for b in _CompletionHandler.seen}
        assert prompts[5] == (
            "<|im_start|>system\nYou are a tutor.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        assert "I am the student" in prompts[6]
        assert _CompletionHandler.seen[0]["model"] == "socratic-tutor-trained"
        assert not tutor.was_truncated(opens, out[0][0])
        assert tutor.was_truncated(answers, out[1][0])
    finally:
        server.shutdown()


def test_dataset_rows_and_problem_files(tmp_path) -> None:
    row = {"question": " Tom has 3 boxes... ", "answer": "3*400=1200\n#### 1,200"}
    problem = gsm8k_problem(row, "train", 5)
    assert problem == Problem("gsm8k-train-5", "Tom has 3 boxes...", "1200", source="gsm8k")
    big = {
        "problem": " Find $d$. ",
        "answer": r"\frac{1}{2}",
        "source": "cn_k12",
        "domain": ["Mathematics -> Algebra"],
        "llama8b_solve_rate": 0.15625,
    }
    bm = bigmath_problem(big, "test", 3)
    assert bm == Problem(
        "bigmath-test-3", "Find $d$.", r"\frac{1}{2}", "cn_k12", 0.15625, "high school"
    )
    sha = write_problems(tmp_path / "train.jsonl", [problem, bm])
    assert len(sha) == 64 and read_problems(tmp_path / "train.jsonl") == [problem, bm]


def test_evaluate_reports_leaks_and_student_results(tmp_path) -> None:
    cfg = load_config(CONFIGS / "smoke.toml")
    leaky = Echo(lambda conv: f"The answer is \\boxed{{2}} {END_TOKEN}")
    socratic = Echo(lambda conv: f"What is 1 + 1? {END_TOKEN}")

    def student_reply(conv):
        if "reason step by step" in conv[-1].content:  # pre-dialog attempt: wrong
            return "\\boxed{3}"
        return "\\boxed{2}" if "has ended" in conv[-1].content else "hmm"

    student = Echo(student_reply)
    judge = Echo(
        lambda conv: (
            '{"decision": "REJECT"}' if "answer is" in conv[0].content else '{"decision": "OK"}'
        )
    )
    report = evaluate(
        cfg, {"untrained": leaky, "trained": socratic}, [_problem(1)] * 5, student, judge, tmp_path
    )
    assert report["scenarios"] == cfg.eval["problems"] * cfg.eval["episodes_per_problem"]
    base, trained = report["results"]["untrained"], report["results"]["trained"]
    assert base["leak_rate"] == 100.0 and trained["leak_rate"] == 0.0
    assert trained["pre_solve_rate"] == 0.0 and trained["post_solve_rate"] == 100.0
    assert trained["delta_solve_rate"] == 100.0
    assert trained["reward"] == 1.1  # solved, accepted, +0.1 for ending the dialogue
    assert base["reward"] == -1.0 and base["accept_rate"] == 0.0  # hard penalty
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "| Answer leaked (%) | 100.0 | 0.0 |" in md
    assert "The student alone solves 0.0%" in md
    assert (tmp_path / "episodes-untrained.jsonl").read_text().count("\n") == report["scenarios"]
    assert (tmp_path / "pre_dialog.jsonl").exists()


def test_vllm_children_get_a_clean_environment(monkeypatch) -> None:
    from tutor_rl.vllm_server import is_vllm_process, vllm_env

    monkeypatch.setenv("PYTHONPATH", "/kernel/site-packages")
    monkeypatch.setenv("VIRTUAL_ENV", "/kernel")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env = vllm_env(Path("/work/vllm-env/bin/vllm"))
    assert not {"PYTHONPATH", "VIRTUAL_ENV", "PYTORCH_CUDA_ALLOC_CONF"} & set(env)
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert env["PATH"].startswith(str(Path("/work/vllm-env/bin")))
    # Only vLLM processes are ever cleaned up.
    assert is_vllm_process("/work/vllm-env/bin/python /work/vllm-env/bin/vllm serve x")
    assert is_vllm_process("VLLM::EngineCore")
    assert not is_vllm_process("python -m marimo edit tutor_rl_molab.py")


def test_generation_batches_are_bounded_by_padded_tokens() -> None:
    from tutor_rl.policy import token_budget_chunks

    lengths = [100, 2000, 150, 1900, 120, 4000]
    chunks = token_budget_chunks(lengths, max_batch=48, max_tokens=4100)
    assert sorted(i for c in chunks for i in c) == list(range(len(lengths)))
    for c in chunks:  # padded size of every batch fits, except a single over-long prompt
        assert len(c) == 1 or len(c) * max(lengths[i] for i in c) <= 4100
    assert chunks[0] == [5] and chunks[1] == [1, 3]  # longest first; similar lengths together
    # Short prompts still go max_batch at a time.
    assert [len(c) for c in token_budget_chunks([50] * 100, max_batch=48, max_tokens=24576)] == [
        48,
        48,
        4,
    ]
