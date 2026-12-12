"""Iterative offline GRPO on Modal: sample rollouts on one GPU, grade them on CPU, train on four GPUs.

    modal run --detach binary_writing/modal_v3_grpo.py --stage rollout --round 1 --start <checkpoint>
    modal run --detach binary_writing/modal_v3_grpo.py --stage grade --round 1
    modal run binary_writing/modal_v3_grpo.py --stage regroup --round 1 --groups groups_pass --require-pass
    modal run --detach binary_writing/modal_v3_grpo.py --stage train --round 1 --start <checkpoint>
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

LOCAL_PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = LOCAL_PKG_DIR.parent
for root in (str(REPO_ROOT), "/workspace"):
    if root not in sys.path:
        sys.path.append(root)

from binary_writing.eval_official import run_with_managed_vllm  # noqa: E402
from binary_writing.eval_stage2b import extract_byte_token_elf, grade_elf_candidate  # noqa: E402
from binary_writing.grpo_v3 import build_group, summarize_rollouts  # noqa: E402
from binary_writing.jsonl_io import read_jsonl  # noqa: E402

CONFIG_PATH = "/workspace/configs/v3_offline_grpo.yaml"
# The checkpoints' own template may open a turn without thinking; sampling and training both pin the SFT one.
TEMPLATE = Path("jinja-templates/gemma4/gemma4-reasoning-effort.jinja")
PROMPTS = Path("/mnt/halo/datasets/v3_open_eval_rl/rl_train.jsonl")
ROUNDS_DIR = Path("/mnt/halo/datasets/v3_grpo")
CHECKPOINTS = Path("/mnt/halo/checkpoints")
MAX_COMPLETION_TOKENS = 4096
# Groups held back only because the training script wants a test split.
TEST_GROUPS = 8

app = modal.App("halo-binary-v3-grpo")
volume = modal.Volume.from_name("halo-gemma4", version=2)


def _with_code(image: modal.Image) -> modal.Image:
    return (
        image.add_local_dir(LOCAL_PKG_DIR, remote_path="/workspace/binary_writing", ignore=["**/__pycache__"])
        .add_local_file(REPO_ROOT / "configs" / "v3_offline_grpo.yaml", remote_path=CONFIG_PATH)
        .add_local_file(REPO_ROOT / TEMPLATE, remote_path=f"/workspace/{TEMPLATE}")
    )


vllm_image = _with_code(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "which python >/dev/null 2>&1 || ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"PYTHONPATH": "/workspace", "VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
)
grade_image = _with_code(modal.Image.debian_slim(python_version="3.12").env({"PYTHONPATH": "/workspace"}))
data_image = _with_code(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets>=5.0.1,<6.0.0")
    .env({"PYTHONPATH": "/workspace"})
)
train_image = _with_code(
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
)
with data_image.imports():
    from datasets import Dataset, DatasetDict
with train_image.imports():
    import whitehalo as wh
    import yaml


def _practice(round_index: int):
    rows = read_jsonl(PROMPTS)
    if round_index != 6:
        return rows
    path = Path("/mnt/halo/datasets/v6/practice.jsonl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != "96531e48768ba8c773642ce8483851441ba6dc90953a06ab599f2d04250881e7":
        raise ValueError("practice pool changed")
    rows = read_jsonl(path) + random.Random(6032).sample(rows, 500)
    if len({r["id"] for r in rows}) != 1300 or any(r["split"] != "rl_train" for r in rows):
        raise ValueError("unexpected practice pool")
    return rows


def _sample_prompt(url: str, model: str, prompt: str, *, samples: int, temperature: float) -> list[dict[str, Any]]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": samples,
        "temperature": temperature,
        "max_tokens": MAX_COMPLETION_TOKENS,
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        choices = json.load(response)["choices"]
    return [
        {
            "content": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or "",
            "finish_reason": choice["finish_reason"],
        }
        for choice in choices
    ]


def _write_groups(path: Path, rows: list[dict[str, Any]], round_index: int, *, require_pass: bool) -> dict[str, Any]:
    """Save a round's offline GRPO groups as a test/train DatasetDict; returns their counts."""
    built = ((r, build_group(r["prompt"], r["samples"], require_pass=require_pass)) for r in rows)
    kept = [(r, g) for r, g in built if g is not None]
    random.Random(round_index).shuffle(kept)
    groups = [g for _, g in kept]
    splits = {"test": groups[:TEST_GROUPS], "train": groups[TEST_GROUPS:]}
    DatasetDict({name: Dataset.from_list(part) for name, part in splits.items()}).save_to_disk(str(path))
    return {
        "groups": len(groups),
        "rl_only_groups": sum(r["ood_family"] for r, _ in kept),
        "train_rows": sum(len(g["rewards"]) for g in groups[TEST_GROUPS:]),
    }


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=5400)
def sample_rollouts(
    start: str, round_index: int, *, prompts: int, samples: int, temperature: float, budget_sec: int
) -> dict[str, Any]:
    """Sample completions for the RL prompts; once `budget_sec` has passed, keep what is finished."""
    volume.reload()
    rows = _practice(round_index)
    if round_index == 6 and (ROUNDS_DIR / "round6/rollouts.jsonl").exists():
        raise FileExistsError("V6 rollouts already saved")
    # RL-only families first in each prefix would skew a partial run, so the order is shuffled once per round.
    random.Random(round_index).shuffle(rows)
    rows = rows[:prompts]
    local = Path("/tmp/checkpoint")
    shutil.copytree(start, local, ignore=shutil.ignore_patterns("*.pt"))
    done: list[dict[str, Any]] = []

    def collect(url: str, model: str) -> float:
        started = time.monotonic()
        pool = ThreadPoolExecutor(max_workers=32)
        futures = {
            pool.submit(_sample_prompt, url, model, row["prompt"], samples=samples, temperature=temperature): row
            for row in rows
        }
        try:
            for future in as_completed(futures, timeout=budget_sec):
                row = futures[future]
                done.append(
                    {
                        "id": row["id"],
                        "family": row["family"],
                        "ood_family": row["ood_family"],
                        "prompt": row["prompt"],
                        "samples": future.result(),
                    }
                )
                if len(done) % 100 == 0:
                    print(f"[v3] {len(done)}/{len(rows)} prompts, {time.monotonic() - started:.0f}s", flush=True)
        except TimeoutError:
            print(f"[v3] budget spent with {len(done)}/{len(rows)} prompts finished", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return time.monotonic() - started

    seconds = run_with_managed_vllm(
        str(local),
        collect,
        served_model_name="v3",
        chat_template=f"/workspace/{TEMPLATE}",
        max_model_len=5632,
        max_num_seqs=256,
    )
    out = ROUNDS_DIR / f"round{round_index}"
    out.mkdir(parents=True, exist_ok=True)
    if round_index == 6:
        (out / "parent.json").write_text(json.dumps({"start": start, "temperature": temperature, "samples": samples}))
    (out / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in done), encoding="utf-8")
    volume.commit()
    return {"prompts": len(done), "samples": sum(len(r["samples"]) for r in done), "seconds": round(seconds)}


@app.function(image=grade_image, cpu=1, memory=1024, block_network=True, timeout=1800, max_containers=60)
def grade_chunk(jobs: list[tuple[str, str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """Run model-written programs against their tests, without network, secrets or the volume."""
    graded = []
    for content, reasoning, tests in jobs:
        result = grade_elf_candidate(extract_byte_token_elf(content, reasoning)["elf_bytes"], tests)
        graded.append({"reward": result["reward"], "pass_all": result["pass_all"]})
    return graded


@app.function(image=data_image, cpu=2, memory=16384, volumes={"/mnt/halo": volume}, timeout=3600)
def grade_rollouts(round_index: int) -> dict[str, Any]:
    """Grade a round's rollouts and write its offline GRPO dataset."""
    volume.reload()
    out = ROUNDS_DIR / f"round{round_index}"
    rows = read_jsonl(out / "rollouts.jsonl")
    tests = {r["id"]: r["tests"] for r in _practice(round_index)}
    flat = [(row, sample) for row in rows for sample in row["samples"]]
    chunks = [flat[i : i + 80] for i in range(0, len(flat), 80)]
    results = grade_chunk.map([[(s["content"], s["reasoning"], tests[r["id"]]) for r, s in c] for c in chunks])
    for chunk, grades in zip(chunks, results, strict=True):
        for (_, sample), grade in zip(chunk, grades, strict=True):
            sample.update(grade)
    selected = rows
    if round_index == 6:
        selected = [r for r in rows if any(not s["pass_all"] and s["finish_reason"] == "stop" for s in r["samples"])]
    summary = {
        **summarize_rollouts(rows),
        **_write_groups(out / "groups", selected, round_index, require_pass=round_index == 6),
    }
    (out / "graded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return summary


@app.function(image=data_image, cpu=2, memory=16384, volumes={"/mnt/halo": volume}, timeout=1800)
def regroup(round_index: int, name: str, *, require_pass: bool) -> dict[str, Any]:
    """Rebuild a graded round's groups into `round<N>/<name>` under another filter, without regrading."""
    volume.reload()
    out = ROUNDS_DIR / f"round{round_index}"
    if name == "groups" or (out / name).exists():
        raise FileExistsError(f"{out / name} exists or is the round's own groups")
    summary = _write_groups(out / name, read_jsonl(out / "graded.jsonl"), round_index, require_pass=require_pass)
    volume.commit()
    return summary


@app.function(image=train_image, gpu="B200:4", volumes={"/mnt/halo": volume}, timeout=4800)
def train_round(
    start: str,
    round_index: int,
    *,
    attempt: str = "",
    max_steps: int = -1,
    groups_name: str = "groups",
    overrides: str = "",
) -> str:
    """One epoch of offline GRPO over a round's groups; returns the checkpoint. `attempt` names a retrain, and
    `overrides` (a JSON object) replaces recipe keys for a probe."""
    volume.reload()
    groups = ROUNDS_DIR / f"round{round_index}" / groups_name
    out_dir = CHECKPOINTS / f"gemma4-26b-byte258-v3-grpo-round{round_index}{attempt}"
    if round_index == 6:
        out_dir = CHECKPOINTS / f"gemma4-26b-byte258-v6-grpo{attempt}"
        parent = json.loads((groups.parent / "parent.json").read_text())
        stats = json.loads((groups.parent / "summary.json").read_text())
        if start != parent["start"] or groups_name != "groups" or stats["groups"] < 64 + TEST_GROUPS:
            raise ValueError("parent mismatch or insufficient mixed groups")
    if not (Path(start) / "config.json").is_file() or not groups.is_dir():
        raise FileNotFoundError(f"need a checkpoint at {start} and groups at {groups}")
    if list(out_dir.glob("checkpoint-*")):
        raise FileExistsError(f"{out_dir} already holds checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Left unset, whitehalo takes the largest mount as scratch; on some Modal hosts that is the read-only debug shell.
    scratch = Path("/scratch")
    scratch.mkdir(exist_ok=True)
    os.environ["HALO_SCRATCH"] = str(scratch)
    os.chdir("/workspace")
    settings = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))
    settings["max_steps"] = max_steps
    extra = json.loads(overrides) if overrides else {}
    unknown = set(extra) - set(settings)
    if unknown:
        raise KeyError(f"overrides name keys the recipe does not set: {sorted(unknown)}")
    settings |= extra
    print(f"[v3] recipe overrides {extra}, groups {groups}", flush=True)
    started = time.monotonic()
    result = wh.grpo(
        wh.InlineConfig(
            model_name_or_path=start,
            output_dir=out_dir,
            dataset=(str(groups),),
            extra=tuple(wh.ConfigEntry(key=key, value=value) for key, value in settings.items()),
        ),
        mode=wh.GrpoMode.OFFLINE,
        nproc=settings["expert_parallel_size"],
    )
    if result.returncode != 0:
        raise RuntimeError(f"offline GRPO exited with {result.returncode}")
    saved = [p for p in out_dir.glob("checkpoint-*") if (p / "config.json").is_file()]
    if len(saved) != 1:
        raise RuntimeError(f"expected one checkpoint in {out_dir}, found {saved}")
    volume.commit()
    print(f"[v3] round {round_index}: {saved[0]} in {time.monotonic() - started:.0f}s", flush=True)
    return str(saved[0])


@app.local_entrypoint()
def main(
    stage: str,
    round: int,
    start: str = "",
    prompts: int = 1600,
    samples: int = 8,
    temperature: float = 1.0,
    budget_sec: int = 2700,
    max_steps: int = -1,
    attempt: str = "",
    groups: str = "groups",
    require_pass: bool = False,
    overrides: str = "",
) -> None:
    if stage == "rollout":
        result: Any = sample_rollouts.remote(
            start, round, prompts=prompts, samples=samples, temperature=temperature, budget_sec=budget_sec
        )
    elif stage == "grade":
        result = grade_rollouts.remote(round)
    elif stage == "regroup":
        result = regroup.remote(round, groups, require_pass=require_pass)
    elif stage == "train":
        result = train_round.remote(
            start, round, attempt=attempt, max_steps=max_steps, groups_name=groups, overrides=overrides
        )
    else:
        raise SystemExit(f"unknown stage {stage!r}: expected rollout, grade, regroup or train")
    print(json.dumps(result, indent=2))
