"""Download what the GPU jobs read into the shared Hugging Face cache: scripts/align_distill/data.sh fetch default
(align_distill/datasets.py writes the config from datasets.yaml).

Jobs run with HF_HUB_OFFLINE=1, so base models, the paper's checkpoints and the datasets are fetched here first, and
the repositories of align_distill/upstream.py (the paper's, and SPP's eval harness) are cloned at their pinned commits
into third_party/. Each Hub repository is fetched at main, and the manifest records the commit main resolved to (an
eval that pins a dataset checks the snapshot against its pin). A base model with text_copy_of (models.yaml) is fetched
as its source repository, and its text-only copy is built from the pinned commit (align_distill/text_model.py).
Before downloading, the run prints every repository with the bytes it still lacks, and refuses when the download would
leave less than reserve_gb free on the cache's volume.
Files already in the cache are not fetched again, so rerunning the same command resumes or checks a fetch.

Usage:
    bash scripts/align_distill/data.sh fetch default
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import hydra
from omegaconf import DictConfig

from align_distill import upstream
from align_distill.models import model_row, paper_checkpoints

GROUPS = ("code", "base", "g0", "msm", "curves", "data")
GB = 1e9


@dataclass
class Repo:
    repo_id: str
    repo_type: str  # model or dataset
    why: str
    revision: str | None = None
    total_bytes: int = 0
    missing_bytes: int = 0
    files: int = 0


def wanted_repos(cfg: DictConfig) -> list[Repo]:
    """The repositories the selected groups need, each once, in group order."""
    unknown = set(cfg.groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown groups {sorted(unknown)}; choose from {GROUPS}")
    repos: dict[tuple[str, str], Repo] = {}

    def add(repo_id: str, repo_type: str, why: str) -> None:
        repos.setdefault((repo_id, repo_type), Repo(repo_id, repo_type, why))

    rows = [model_row(tag) for tag in cfg.models]
    for group in cfg.groups:
        if group == "base":
            for row in rows:
                add(row["text_copy_of"]["repo_id"] if row.get("text_copy_of") else row["hub_id"], "model",
                    f"base {row['tag']}")
        elif group in ("g0", "msm", "curves"):
            for row in rows:
                for repo_id in paper_checkpoints(row, group):
                    add(repo_id, "model", f"{group} {row['tag']}")
        elif group == "data":
            for repo_id in cfg.datasets:
                add(repo_id, "dataset", "data")
    return list(repos.values())


def measure(api, repo: Repo) -> None:
    """Fill in the revision the Hub reports and the bytes, in total and still missing from the cache."""
    from huggingface_hub import try_to_load_from_cache

    info = (api.model_info if repo.repo_type == "model" else api.dataset_info)(repo.repo_id, files_metadata=True)
    repo.revision = info.sha
    repo.files = len(info.siblings)
    for sibling in info.siblings:
        size = sibling.size or 0
        repo.total_bytes += size
        cached = try_to_load_from_cache(repo.repo_id, sibling.rfilename, revision=info.sha, repo_type=repo.repo_type)
        if not isinstance(cached, str):
            repo.missing_bytes += size


def print_plan(repos: list[Repo], free_bytes: int) -> None:
    width = max([len(repo.repo_id) for repo in repos] + [10])
    print(f"\n{'Repository':<{width}}  {'Type':<7}  {'Group':<12}  {'Revision':<8}  {'Total GB':>8}  {'Missing GB':>10}")
    for repo in repos:
        print(f"{repo.repo_id:<{width}}  {repo.repo_type:<7}  {repo.why:<12}  {(repo.revision or '')[:8]:<8}  "
              f"{repo.total_bytes / GB:>8.2f}  {repo.missing_bytes / GB:>10.2f}")
    missing = sum(repo.missing_bytes for repo in repos)
    print(f"\n{len(repos)} repositories, {sum(r.total_bytes for r in repos) / GB:.1f} GB in all, "
          f"{missing / GB:.1f} GB to download; {free_bytes / GB:.0f} GB free on the cache's volume\n")


def update_manifest(path: Path, entries: dict[str, dict]) -> None:
    from align_distill.io import load_json, save_json

    manifest = load_json(path) if path.exists() else {}
    manifest.update(entries)
    save_json(path, dict(sorted(manifest.items())))


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    from huggingface_hub import HfApi, constants, snapshot_download

    if constants.HF_HUB_OFFLINE:
        raise RuntimeError("HF_HUB_OFFLINE is set; fetching needs the Hub")
    stamp = datetime.now().isoformat(timespec="seconds")
    entries: dict[str, dict] = {}
    manifest = upstream.ROOT / cfg.manifest

    if "code" in cfg.groups:
        for pin in upstream.PINS:
            if cfg.dry_run:
                print(f"Would clone {pin.url} at {pin.commit[:8]} into {pin.dir}")
                continue
            commit = upstream.clone(pin)
            print(f"{pin.dir.relative_to(upstream.ROOT)} is at the pinned {commit[:8]}, unmodified")
            entries[f"code:{pin.url}"] = {"revision": commit, "path": str(pin.dir), "fetched": stamp}

    repos = wanted_repos(cfg)
    if not repos:
        if entries:
            update_manifest(manifest, entries)
        return
    api = HfApi()
    for repo in repos:
        measure(api, repo)
    cache = Path(constants.HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free
    print(f"Cache: {cache}")
    print_plan(repos, free)
    missing = sum(repo.missing_bytes for repo in repos)
    if free - missing < cfg.reserve_gb * GB:
        raise RuntimeError(f"Downloading {missing / GB:.0f} GB would leave {(free - missing) / GB:.0f} GB free, "
                           f"below reserve_gb={cfg.reserve_gb}; free space or fetch fewer groups")
    if cfg.dry_run:
        print("dry_run: nothing downloaded")
        return

    # Each repository is recorded once it is complete, so an interrupted run keeps what it finished. The download asks
    # for main, not the commit measured above: only a branch download writes refs/main, which offline lookups (the
    # jobs' snapshot_download(local_files_only=True)) resolve. The commit main resolved to is the snapshot's name.
    for repo in repos:
        print(f"Fetching {repo.repo_type} {repo.repo_id} ({repo.missing_bytes / GB:.2f} GB missing)", flush=True)
        path = snapshot_download(repo.repo_id, repo_type=repo.repo_type, max_workers=cfg.max_workers)
        revision = Path(path).name
        if revision != repo.revision:
            print(f"  {repo.repo_id} moved from {repo.revision[:8]} to {revision[:8]} during the run")
        # what a job will see
        offline = snapshot_download(repo.repo_id, repo_type=repo.repo_type, local_files_only=True)
        if offline != path:
            raise RuntimeError(f"An offline lookup of {repo.repo_id} finds {offline}, not {path}")
        entries[f"{repo.repo_type}:{repo.repo_id}"] = {"revision": revision, "path": path, "why": repo.why,
                                                       "bytes": repo.total_bytes, "fetched": stamp}
        update_manifest(manifest, entries)

    # The text-only copies, and the chat template each model uses when an adapter ships none (with base, even when its
    # checkpoints are not fetched; a .jinja file is in the repository)
    if "base" in cfg.groups:
        from huggingface_hub import hf_hub_download

        from align_distill.text_model import build_for_row

        for tag in cfg.models:
            row = model_row(tag)
            if row.get("text_copy_of"):
                print(f"Text-only copy of {tag}: {build_for_row(row)}")
            if not row["chat_template"].endswith(".jinja"):
                hf_hub_download(row["chat_template"], "chat_template.jinja")
            print(f"Chat template of {tag}: {row['chat_template']}")
    update_manifest(manifest, entries)
    print(f"\nDone; manifest in {manifest.relative_to(upstream.ROOT)}")


if __name__ == "__main__":
    main()
