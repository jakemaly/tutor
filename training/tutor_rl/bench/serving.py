"""Serve any set of models under test through one vLLM server per base model.

A model is written one per line as

    name = base_model[@revision] [+ hub_repo:subfolder[@revision]]

for example

    base     = Qwen/Qwen3.5-9B
    pedrl    = Qwen/Qwen3.5-9B + socratictutor/tutor-rl-qwen35-9b-bigmath:final/adapter
    sft = Qwen/Qwen3.5-9B + socratictutor/tutor-sft:final/adapter

Models sharing a base are served together: the base under its own name and each adapter as a
LoRA under its name, so one server answers for all of them.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from tutor_rl.vllm_server import VLLMServer, served_models, start_server


@dataclass(frozen=True)
class ModelSpec:
    name: str
    base: str
    base_revision: str | None = None
    adapter_repo: str | None = None
    adapter_subfolder: str = ""
    adapter_revision: str | None = None

    @property
    def is_adapter(self) -> bool:
        return self.adapter_repo is not None


_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _split_rev(text: str) -> tuple[str, str | None]:
    text = text.strip()
    if "@" in text:
        ref, rev = text.rsplit("@", 1)
        return ref.strip(), rev.strip() or None
    return text, None


def parse_models(text: str) -> list[ModelSpec]:
    """Parse the notebook's model list (see module docstring); '#' starts a comment."""
    specs = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"expected 'name = base [+ repo:subfolder]', got {raw!r}")
        name, rhs = (s.strip() for s in line.split("=", 1))
        if not _NAME.match(name):
            raise ValueError(f"model name {name!r}: use letters, digits, '.', '_' or '-'")
        base_part, _, adapter_part = rhs.partition("+")
        base, base_rev = _split_rev(base_part)
        if not adapter_part.strip():
            specs.append(ModelSpec(name, base, base_rev))
            continue
        adapter, adapter_rev = _split_rev(adapter_part)
        repo, _, sub = adapter.partition(":")
        specs.append(
            ModelSpec(name, base, base_rev, repo.strip(), sub.strip().strip("/"), adapter_rev)
        )
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"model names must be unique: {names}")
    return specs


def group_by_base(specs: list[ModelSpec]) -> dict[tuple[str, str | None], list[ModelSpec]]:
    groups: dict[tuple[str, str | None], list[ModelSpec]] = {}
    for s in specs:
        groups.setdefault((s.base, s.base_revision), []).append(s)
    return groups


def fetch_adapter(spec: ModelSpec, dest: Path, token: str | None = None) -> Path:
    """Download an adapter folder from the Hub and put it in the layout vLLM expects."""
    from huggingface_hub import snapshot_download

    pattern = f"{spec.adapter_subfolder}/*" if spec.adapter_subfolder else None
    local = snapshot_download(
        spec.adapter_repo,
        revision=spec.adapter_revision,
        allow_patterns=pattern,
        token=token,
        local_dir=dest / "hub" / spec.name,
    )
    folder = Path(local) / spec.adapter_subfolder
    if not (folder / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"{spec.adapter_repo}:{spec.adapter_subfolder} has no adapter_config.json"
        )
    if "qwen3.5" in spec.base.lower():
        # Our trainers load Qwen3.5 text-only; vLLM serves the VL checkpoint (export.py).
        from tutor_rl.export import adapter_for_vllm

        return adapter_for_vllm(folder, dest / "vllm" / spec.name)
    return folder


def start_models_server(
    specs: list[ModelSpec],
    vllm_bin: Path,
    work_dir: Path,
    *,
    port: int = 8103,
    gpu_memory_utilization: float = 0.30,
    max_model_len: int = 16384,
    quantization: str | None = None,
    token: str | None = None,
) -> VLLMServer:
    """One server for models that share a base: the base model (if listed) and every adapter.

    The base is always loaded; it answers under the base spec's name, or under
    `<first adapter name>-base` if no plain base was listed (it is then unused).
    """
    base, revision = specs[0].base, specs[0].base_revision
    assert all((s.base, s.base_revision) == (base, revision) for s in specs)
    plain = [s for s in specs if not s.is_adapter]
    adapters = [s for s in specs if s.is_adapter]
    served_name = plain[0].name if plain else f"{adapters[0].name}-base"
    wanted = {served_name, *(a.name for a in adapters)}
    base_url = f"http://127.0.0.1:{port}/v1"
    if set(served_models(base_url) or []) == wanted:
        return VLLMServer(
            "models", None, base_url, served_name, work_dir / "logs" / "vllm-models.log"
        )

    lora_args: list[str] = []
    if adapters:
        paths = {a.name: fetch_adapter(a, work_dir / "adapters", token) for a in adapters}
        ranks = [json.loads((p / "adapter_config.json").read_text())["r"] for p in paths.values()]
        lora_args = [
            "--enable-lora",
            "--lora-modules", *(f"{n}={p}" for n, p in paths.items()),
            "--max-lora-rank", str(max(ranks)),
            "--max-loras", str(len(paths)),
        ]  # fmt: skip
    section = {
        "model": base,
        "revision": revision or "main",
        "port": port,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": 64,
    }
    extra = [
        *lora_args,
        # Thinking off, as the app serves it (Qwen3/3.5 templates; ignored by others).
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
    ]
    if "qwen3.5" in base.lower():
        extra += ["--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})]
    if quantization:
        extra += ["--quantization", quantization]
    server = start_server(
        vllm_bin, "models", section, work_dir / "logs", served_name=served_name, extra_args=extra
    )
    got = set(served_models(base_url) or [])
    if not wanted <= got:
        server.stop()
        raise RuntimeError(
            f"server lists {sorted(got)}, expected {sorted(wanted)}:\n{server.log_tail()}"
        )
    return server
