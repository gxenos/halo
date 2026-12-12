"""Train the V3 checkpoints on Modal: the byte bridge from the base model, then inline-byte SFT from the bridge.

modal run --detach binary_writing/modal_v3_sft.py --stage bridge
modal run --detach binary_writing/modal_v3_sft.py --stage sft
modal run --detach binary_writing/modal_v3_sft.py --stage sft_epoch2   # resumes a run stopped after epoch 1
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

LOCAL_PKG_DIR = Path(__file__).resolve().parent
TEMPLATE_LOCAL_PATH = LOCAL_PKG_DIR.parent / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
TEMPLATE_REMOTE_PATH = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

BASE_DIR = Path("/mnt/halo/models/gemma4-26b-byte258-init")
CHECKPOINTS = Path("/mnt/halo/checkpoints")
BRIDGE_DIR = CHECKPOINTS / "gemma4-26b-byte258-v3-bridge"
SFT_DIR = CHECKPOINTS / "gemma4-26b-byte258-v3-sft"
SFT_EPOCH2_DIR = CHECKPOINTS / "gemma4-26b-byte258-v3-sft-epoch2"
BRIDGE_DATA = Path("/mnt/halo/datasets/v3_open_bridge/hf_dataset")
SFT_DATA = Path("/mnt/halo/datasets/v3_open_sft/hf_dataset")
# 262,144 base tokens and the 258 byte tokens, padded to a multiple of 64.
BYTE_VOCAB_SIZE = 262464

app = modal.App("halo-binary-v3-sft")
volume = modal.Volume.from_name("halo-gemma4", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(LOCAL_PKG_DIR, remote_path="/workspace/binary_writing", ignore=["**/__pycache__"])
    .add_local_file(TEMPLATE_LOCAL_PATH, remote_path=TEMPLATE_REMOTE_PATH)
)
with image.imports():
    import whitehalo as wh


def _saved_checkpoints(out_dir: Path) -> list[Path]:
    """Complete epoch checkpoints, oldest first."""
    steps = [p for p in out_dir.glob("checkpoint-*") if (p / "config.json").is_file()]
    return sorted(steps, key=lambda p: int(p.name.rpartition("-")[2]))


def _verify_checkpoint(path: Path) -> None:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (size := config["text_config"]["vocab_size"]) != BYTE_VOCAB_SIZE:
        raise RuntimeError(f"{path}: vocab_size {size}, expected {BYTE_VOCAB_SIZE}")
    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    if missing := {name for name in index["weight_map"].values() if not (path / name).is_file()}:
        raise RuntimeError(f"{path}: missing shards {sorted(missing)}")


def _train(start: Path, dataset: Path, out_dir: Path, *, ranks: int, **settings: Any) -> list[str]:
    """Full-parameter EP SFT from `start`; returns the saved checkpoints. Refuses to train over an earlier run."""
    volume.reload()
    if not (start / "config.json").is_file() or not dataset.is_dir():
        raise FileNotFoundError(f"need a checkpoint at {start} and a dataset at {dataset}")
    if _saved_checkpoints(out_dir):
        raise FileExistsError(f"{out_dir} already holds checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    config = {
        "conversation_field": "messages",
        "moe_balancing": "none",
        "expert_parallel_size": ranks,
        "fp32_experts": False,
        "use_grouped_gemm": True,
        "use_liger_kernel": True,
        "attn_implementation": "sdpa",
        "bf16": True,
        "packing": True,
        "eval_packing": True,
        "max_length": 4096,
        "train_on_completions_only": True,
        "assistant_message_template": "<|turn>model\n",
        "pad_token": "<pad>",
        "use_peft": False,
        "gradient_checkpointing": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "logging_steps": 10,
        "logging_first_step": True,
        "save_total_limit": 2,
        "save_only_model": True,
        "save_sharded_ep": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "seed": 42,
        "average_tokens_across_devices": True,
        **settings,
    }
    started = time.monotonic()
    result = wh.sft(
        wh.InlineConfig(
            model_name_or_path=str(start),
            output_dir=out_dir,
            dataset=(str(dataset),),
            extra=tuple(wh.ConfigEntry(key=key, value=value) for key, value in config.items()),
        ),
        nproc=ranks,
    )
    if result.returncode != 0:
        raise RuntimeError(f"SFT exited with {result.returncode}")
    saved = _saved_checkpoints(out_dir)
    for path in saved:
        _verify_checkpoint(path)
    volume.commit()
    print(f"[v3] {out_dir.name}: {[p.name for p in saved]} in {time.monotonic() - started:.0f}s", flush=True)
    return [str(p) for p in saved]


@app.function(image=image, gpu="B200:2", volumes={"/mnt/halo": volume}, timeout=3600)
def train_bridge() -> list[str]:
    return _train(
        BASE_DIR,
        BRIDGE_DATA,
        BRIDGE_DIR,
        ranks=2,
        num_train_epochs=1.0,
        learning_rate=1.5e-5,
        gradient_accumulation_steps=4,
        warmup_steps=32,
    )


@app.function(image=image, gpu="B200:4", volumes={"/mnt/halo": volume}, timeout=7200)
def train_sft() -> list[str]:
    volume.reload()
    return _train(
        _saved_checkpoints(BRIDGE_DIR)[-1],
        SFT_DATA,
        SFT_DIR,
        ranks=4,
        num_train_epochs=2.0,
        learning_rate=1.0e-5,
        gradient_accumulation_steps=2,
        warmup_steps=45,
        chat_template=TEMPLATE_REMOTE_PATH,
        force_chat_template=True,
    )


@app.function(image=image, gpu="B200:4", volumes={"/mnt/halo": volume}, timeout=5400)
def train_sft_epoch2() -> list[str]:
    """The second SFT epoch from the first epoch's weights, at the decaying half of the two-epoch schedule."""
    return _train(
        SFT_DIR / "checkpoint-805",
        SFT_DATA,
        SFT_EPOCH2_DIR,
        ranks=4,
        num_train_epochs=1.0,
        learning_rate=5.0e-6,
        gradient_accumulation_steps=2,
        warmup_steps=10,
        seed=43,
        chat_template=TEMPLATE_REMOTE_PATH,
        force_chat_template=True,
    )


@app.function(image=image, gpu="B200:4", volumes={"/mnt/halo": volume}, timeout=3900)
def train_v4() -> list[str]:
    """One full-parameter continuation with a midpoint and final checkpoint."""
    volume.reload()
    data = Path("/mnt/halo/datasets/v4_a")
    source = Path("/mnt/halo/models/v3_sft")
    _verify_checkpoint(source)
    manifest = json.loads((data / "manifest.json").read_text())
    dev = json.loads(Path("/mnt/halo/datasets/v4_dev/manifest.json").read_text())
    if manifest["development_sha256"] != dev["sha256"] or manifest["train_rows"] != 9550:
        raise ValueError("unverified development or training split")
    Path("/scratch").mkdir(exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/scratch"
    return _train(
        source,
        data / "hf_dataset",
        CHECKPOINTS / "gemma4-26b-byte258-v4-a",
        ranks=4,
        num_train_epochs=1.0,
        learning_rate=2.0e-6,
        gradient_accumulation_steps=2,
        warmup_steps=20,
        save_strategy="steps",
        save_steps=0.5,
        chat_template=TEMPLATE_REMOTE_PATH,
        force_chat_template=True,
    )


@app.function(image=image, gpu="B200:4", volumes={"/mnt/halo": volume}, timeout=4800)
def train_v5() -> list[str]:
    """Continue the verified midpoint/final V4 experiment with compositional examples."""
    volume.reload()
    data = Path("/mnt/halo/datasets/v5_a")
    source = CHECKPOINTS / "gemma4-26b-byte258-v4-a/checkpoint-840"
    _verify_checkpoint(source)
    manifest = json.loads((data / "manifest.json").read_text())
    if (
        manifest["development_sha256"] != "2acb93f4b4da1d219a295184ff7954d4ebf7b8c7ccaef9ea1d18e16f895f15ec"
        or manifest["train_rows"] != 14550
        or manifest["train_sha256"] != "0a783c7c110f3a41d467b8feadd122ff0be8826720431c927dbba88e08fe057c"
        or manifest["fresh"] != 10000
        or manifest["replay"] != 1050
        or len(manifest["fresh_families"]) != 4
    ):
        raise ValueError("unexpected transfer data")
    Path("/scratch").mkdir(exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/scratch"
    return _train(
        source,
        data / "hf_dataset",
        CHECKPOINTS / "gemma4-26b-byte258-v5-a",
        ranks=4,
        num_train_epochs=1.0,
        learning_rate=3.0e-6,
        gradient_accumulation_steps=2,
        warmup_steps=40,
        save_strategy="steps",
        save_steps=0.5,
        chat_template=TEMPLATE_REMOTE_PATH,
        force_chat_template=True,
    )


@app.function(image=image, gpu="B200:4", volumes={"/mnt/halo": volume}, timeout=2400)
def train_v6(stage: str, digest: str) -> list[str]:
    """Use separate epoch runs so packing or shuffling cannot mix the curriculum stages."""
    volume.reload()
    data = Path("/mnt/halo/datasets/v6")
    paths = {
        "basic": CHECKPOINTS / "gemma4-26b-byte258-v5-a/checkpoint-1265",
        "advanced": CHECKPOINTS / "gemma4-26b-byte258-v6-basic",
        "retention": CHECKPOINTS / "gemma4-26b-byte258-v6-advanced",
    }
    source = paths[stage]
    if stage != "basic":
        (source,) = _saved_checkpoints(source)
    _verify_checkpoint(source)
    stats = json.loads((data / stage / "manifest.json").read_text())
    if stage != "retention" and stats != json.loads((data / "manifest.json").read_text())[stage]:
        raise ValueError("stage manifest changed")
    if len(digest) != 64 or digest != stats["train_sha256"] or stats["train_rows"] != (6500 if stage == "retention" else 10000):
        raise ValueError("unverified curriculum")
    Path("/scratch").mkdir(exist_ok=True)
    os.environ["HALO_SCRATCH"] = "/scratch"
    return _train(
        source,
        data / stage / "hf_dataset",
        CHECKPOINTS / f"gemma4-26b-byte258-v6-{stage}",
        ranks=4,
        num_train_epochs=1.0,
        learning_rate={"basic": 2.5e-6, "advanced": 2.0e-6, "retention": 1.5e-6}[stage],
        gradient_accumulation_steps=2,
        warmup_steps=30,
        chat_template=TEMPLATE_REMOTE_PATH,
        force_chat_template=True,
    )


@app.local_entrypoint()
def main(stage: str, digest: str = "") -> None:
    if stage in ("basic", "advanced", "retention"):
        print(json.dumps(train_v6.remote(stage, digest), indent=2))
        return
    train = {"bridge": train_bridge, "sft": train_sft, "sft_epoch2": train_sft_epoch2, "v4": train_v4, "v5": train_v5}[stage]
    print(json.dumps(train.remote(), indent=2))
