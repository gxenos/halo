"""Publish a V3 checkpoint from the volume to a public Hugging Face model repository.

    modal run binary_writing/modal_v3_publish.py --checkpoint <volume path> --repo gxenos/<name> --kind sft
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

BASE_MODEL = "google/gemma-4-26B-A4B-it"
DATASETS = ("gxenos/halo-binary-v3-open-sft", "gxenos/halo-binary-v3-open-eval-rl")
# Trainer state the served model does not need: the scheduler and the GRPO reference log-probs.
SKIPPED = ["*.pt", "optimizer*", "README.md"]
CARDS = {
    "sft": "supervised fine-tuning on `gxenos/halo-binary-v3-open-sft`",
    "rl": "supervised fine-tuning on `gxenos/halo-binary-v3-open-sft`, then offline GRPO on graded rollouts of "
    "`gxenos/halo-binary-v3-open-eval-rl` prompts",
}

app = modal.App("halo-binary-v3-publish")
volume = modal.Volume.from_name("halo-gemma4", version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub>=1.0.0,<2.0.0")
with image.imports():
    from huggingface_hub import HfApi, ModelCard, ModelCardData


def _card(kind: str) -> str:
    data = ModelCardData(base_model=BASE_MODEL, datasets=list(DATASETS), pipeline_tag="text-generation")
    body = (
        f"{BASE_MODEL} with 258 added byte tokens, trained to write Linux x86-64 ELF64 programs byte by byte: "
        f"{CARDS[kind]}."
    )
    return str(ModelCard(f"---\n{data.to_yaml()}\n---\n\n{body}\n"))


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=7200,
)
def publish_checkpoint(checkpoint: str, repo: str, kind: str) -> dict[str, str]:
    """Upload one checkpoint to a public repo; refuses a repo that exists as private."""
    folder = Path(checkpoint)
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"no checkpoint at {folder}")
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    if api.repo_info(repo).private:
        raise RuntimeError(f"{repo} exists and is private")
    api.upload_folder(
        repo_id=repo,
        folder_path=str(folder),
        ignore_patterns=SKIPPED,
        commit_message=f"Upload {folder.parent.name}/{folder.name}",
    )
    api.upload_file(path_or_fileobj=_card(kind).encode(), path_in_repo="README.md", repo_id=repo)
    local = {p.name: p.stat().st_size for p in folder.iterdir() if p.is_file() and not p.match("*.pt")}
    local.pop("README.md", None)
    remote = {f.path: f.size for f in api.list_repo_tree(repo) if hasattr(f, "size")}
    missing = {name: size for name, size in local.items() if remote.get(name) != size}
    if missing:
        raise RuntimeError(f"{repo} lacks or differs on {missing}")
    return {"repo": repo, "sha": api.repo_info(repo).sha, "files": str(len(remote))}


@app.local_entrypoint()
def main(checkpoint: str, repo: str, kind: str) -> None:
    if kind not in CARDS:
        raise SystemExit(f"unknown kind {kind!r}: expected {sorted(CARDS)}")
    print(json.dumps(publish_checkpoint.remote(checkpoint, repo, kind), indent=2))
