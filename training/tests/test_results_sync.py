from pathlib import Path

import huggingface_hub

from tutor_rl.bench import results_sync


def test_push_then_pull_round_trips_through_a_fake_hub(tmp_path, monkeypatch):
    hub = tmp_path / "hub"

    def fake_upload(*, folder_path, path_in_repo, **_):
        for p in Path(folder_path).rglob("*"):
            if p.is_file() and "samples_" not in p.name:
                dest = hub / path_in_repo / p.relative_to(folder_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(p.read_bytes())

    def fake_download(repo_id, *, local_dir, allow_patterns, **_):
        prefix = allow_patterns[0].removesuffix("/**")
        for p in (hub / prefix).rglob("*"):
            dest = Path(local_dir) / p.relative_to(hub)
            if p.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(p.read_bytes())
        return local_dir

    monkeypatch.setattr(huggingface_hub, "create_repo", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "upload_folder", fake_upload)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)

    out = tmp_path / "a" / "results" / "20261211" / "harness"
    (out / "sft").mkdir(parents=True)
    (out / "sft" / "leakage.metrics.json").write_text('{"leak_rate": 0.1}')
    (out / "lm-eval" / "x").mkdir(parents=True)
    (out / "lm-eval" / "x" / "samples_ifeval.jsonl").write_text("big")
    assert results_sync.push("org/bench", "20261211/harness", out, "tok", "msg")

    fresh = tmp_path / "b" / "results"
    assert results_sync.pull("org/bench", "20261211/harness", fresh, "tok") == 1
    assert (
        fresh / "20261211" / "harness" / "sft" / "leakage.metrics.json"
    ).read_text() == '{"leak_rate": 0.1}'


def test_hub_failures_never_stop_a_run(tmp_path, monkeypatch):
    from huggingface_hub.errors import RepositoryNotFoundError

    def missing(*a, **k):
        raise RepositoryNotFoundError("nope", response=None)

    def broken(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    assert results_sync.pull("org/bench", "p", tmp_path, "tok") == 0
    monkeypatch.setattr(huggingface_hub, "snapshot_download", broken)
    assert results_sync.pull("org/bench", "p", tmp_path, "tok") == 0
    monkeypatch.setattr(huggingface_hub, "create_repo", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "upload_folder", broken)
    assert results_sync.push("org/bench", "p", tmp_path, "tok", "m") is False
