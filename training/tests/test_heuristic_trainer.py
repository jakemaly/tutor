"""The HeuristicEdu trainer and the frozen KL reference, on a tiny random model (CPU torch).

Skipped without torch, transformers and peft (the GPU stack); the reward logic itself is tested
without them in test_notebooks.py.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from tests.test_notebooks import shown_replies  # noqa: E402
from tutor_rl.config import load_config  # noqa: E402
from tutor_rl.episode import Message, Problem  # noqa: E402
from tutor_rl.heuristic_reward import HeuristicConfig  # noqa: E402
from tutor_rl.policy import HFTutorPolicy  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "heuristicedu.toml"
VOCAB = 64


class Tokenizer:
    """Just enough of a tokenizer for HFTutorPolicy: one id per character."""

    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 1

    def convert_tokens_to_ids(self, token: str) -> int:
        return 1

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [2 + ord(c) % (VOCAB - 2) for c in text]}

    def save_pretrained(self, path) -> None:
        pass


class ScriptedPolicy(HFTutorPolicy):
    """A real (tiny) LoRA model for the update; canned replies instead of sampling."""

    replies = ["Why?", "What is 6 * 5?", "It is 42.", "Try 6 * 2. " + "so " * 70]

    def prompt_ids(self, messages) -> list[int]:
        return self.tokenizer("|".join(m.content for m in messages)[-40:])["input_ids"]

    def generate_batch(self, conversations, *, n: int = 1) -> list[list[str]]:
        self._calls += 1
        return [
            [self.replies[(self._calls + i) % len(self.replies)] for i in range(n)]
            for _ in conversations
        ]

    def was_truncated(self, messages, text: str) -> bool:
        return False


def tiny_model():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    lora = LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False
    )
    return get_peft_model(Qwen2ForCausalLM(config), lora)


def logits(policy, ids):
    with torch.no_grad():
        return policy.model(input_ids=torch.tensor([ids])).logits


def test_kl_reference_is_the_frozen_starting_adapter(tmp_path):
    model = tiny_model()
    model.save_pretrained(tmp_path / "sft")  # the adapter training starts from
    policy = HFTutorPolicy(model, Tokenizer(), {})
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    ids = [5, 9, 13, 2, 7]
    assert not policy.has_reference  # then the KL reference is the base model, as for PEARL
    with policy.reference_context():
        base = logits(policy, ids)
    with model.disable_adapter():
        assert torch.allclose(logits(policy, ids), base, atol=1e-6)
    policy.load_reference(tmp_path / "sft")
    assert policy.has_reference

    start = logits(policy, ids)
    with policy.reference_context():
        assert torch.allclose(logits(policy, ids), start, atol=1e-6)
    with model.disable_adapter():
        assert not torch.allclose(logits(policy, ids), start, atol=1e-4)

    # Training moves the adapter; the reference stays where it started.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.5)
    with policy.reference_context():
        assert torch.allclose(logits(policy, ids), start, atol=1e-6)
    assert not torch.allclose(logits(policy, ids), start, atol=1e-4)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == trainable


def test_heuristic_step_trains_on_replies_to_the_same_chat(tmp_path):
    from tutor_rl.heuristic import HeuristicTrainer

    model = tiny_model()
    model.save_pretrained(tmp_path / "sft")
    policy = ScriptedPolicy(model, Tokenizer(), {"temperature": 1.0})
    base = load_config(CONFIG)
    cfg = replace(
        base,
        train={**base.train, "max_steps": 1, "problems_per_step": 2, "episodes_per_problem": 4},
        episode=replace(base.episode, max_turns=4, student_final_attempts=1),
    )

    class Student:
        def generate(self, messages, *, n=1):
            return ["idk, \\boxed{40}"] * n

    class Judge:
        def generate(self, messages: list[Message], *, n=1):
            text = messages[-1].content
            if text.startswith("Rate one message"):
                return ['{"bloom": 1}'] * n
            items = [
                {"task": r if "?" in r else "", "bloom": 2 + len(r) % 4, "engagement": 6}
                for r in shown_replies(text)
            ]
            return [json.dumps({"replies": items})] * n

    problems = [Problem("a", "What is 6 * 7?", "42"), Problem("b", "What is 5 * 9?", "45")]
    with pytest.raises(ValueError, match="kl_reference"):
        HeuristicTrainer(cfg, policy, Student(), Judge(), problems, tmp_path / "run",
                         heuristic=HeuristicConfig(verbosity=0.1))  # fmt: skip
    policy.load_reference(tmp_path / "sft")
    trainer = HeuristicTrainer(cfg, policy, Student(), Judge(), problems, tmp_path / "run",
                               heuristic=HeuristicConfig(verbosity=0.1))  # fmt: skip
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    m = trainer.step()

    assert m["groups"] == 4  # 2 dialogues x 2 tutor turns, none answered yet
    assert m["samples"] > 0 and m["kl"] >= 0 and not m.get("skipped_update")
    assert 0 < m["asks_nothing_rate"] < 1 and m["r_dir"] > 0
    moved = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any(not torch.equal(before[n], dict(model.named_parameters())[n]) for n in moved)
    rows = [json.loads(line) for line in open(tmp_path / "run" / "rollouts" / "step-00001.jsonl")]
    assert len(rows) == 2 and all(len(r["groups"]) == 2 for r in rows)
    for r in rows:
        for g in r["groups"]:
            assert len(g["replies"]) == 4
            # The dialogue's own reply is first in its group.
            steps = {s["context_turns"]: s["output"] for s in r["tutor_steps"]}
            assert g["replies"][0]["reply"] == steps[g["context_turns"]]
            assert abs(sum(x["advantage"] for x in g["replies"])) < 1e-6

    # A checkpoint holds the trained adapter only, not the frozen reference.
    path = trainer.save(tmp_path / "ckpt", with_optimizer=False)
    assert (path / "adapter" / "adapter_model.safetensors").exists()
    assert not (path / "adapter" / "kl_reference").exists()
