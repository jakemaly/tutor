"""Keep benchmark results on the Hub as they finish, so a dropped session loses nothing.

The eval notebook writes results to ``<work>/results/<label>/<mode>/<model>/<bench>.*``
and mirrors them to ``<label>/<mode>/...`` in a dataset repo. ``pull`` restores what an
earlier session already uploaded (the notebook then skips those runs); ``push`` uploads
after every finished run. Both only log on failure: a Hub hiccup must not stop a run.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

IGNORE = ["lm-eval/**/samples_*"]


def pull(repo_id: str, prefix: str, results_root: Path, token: str | None) -> int:
    """Download ``prefix`` from the dataset repo into ``results_root``; returns files restored."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        path = snapshot_download(
            repo_id, repo_type="dataset", local_dir=str(results_root), token=token,
            allow_patterns=[f"{prefix}/**"], ignore_patterns=IGNORE,
        )  # fmt: skip
    except RepositoryNotFoundError:
        return 0
    except Exception as e:  # noqa: BLE001
        log.warning("could not restore results from %s: %s", repo_id, e)
        return 0
    return sum(1 for p in (Path(path) / prefix).rglob("*") if p.is_file())


def push(repo_id: str, prefix: str, out_dir: Path, token: str | None, message: str) -> bool:
    """Upload ``out_dir`` to ``prefix`` in the dataset repo (unchanged files are skipped)."""
    from huggingface_hub import create_repo, upload_folder

    try:
        create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True, token=token)
        upload_folder(
            repo_id=repo_id, repo_type="dataset", folder_path=str(out_dir), path_in_repo=prefix,
            token=token, commit_message=message, ignore_patterns=IGNORE,
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001
        log.warning("could not upload results to %s: %s", repo_id, e)
        return False
    return True
