"""Build the V3 SFT and eval/RL datasets on Modal CPU, gate them, and publish the result.

modal run binary_writing/modal_v3_datasets.py::main --stage tasks
modal run binary_writing/modal_v3_datasets.py::main --stage datasets
modal run binary_writing/modal_v3_datasets.py::publish_app.push_datasets
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import modal

LOCAL_PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = LOCAL_PKG_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binary_writing import training_v5, training_v6, transfer_pairs  # noqa: E402
from binary_writing.development import DEV_ROOT, development_candidates, load_development, select_development  # noqa: E402
from binary_writing.jsonl_io import read_jsonl  # noqa: E402
from binary_writing.replay_v3 import (  # noqa: E402
    REPLAY_SHARES,
    gsm8k_conversations,
    instruct_conversations,
    oasst_conversations,
    select_replay,
)
from binary_writing.task_a_compiler import compile_and_verify_task  # noqa: E402
from binary_writing.task_a_cot import build_deterministic_cot_plan, build_task_a_sft_row  # noqa: E402
from binary_writing.task_a_procedural_v3 import (  # noqa: E402
    EVAL_ONLY_FAMILIES,
    RL_ONLY_FAMILIES,
    SEED_RANGE_V3_EVAL,
    SEED_RANGE_V3_RL,
    SEED_RANGE_V3_SFT_TRAIN,
    SEED_RANGE_V3_SFT_VAL,
    SFT_FAMILIES,
    family_capacity,
    generate_v3_tasks,
    interleave_by_family,
)
from binary_writing.training_v4 import candidates, distinct_training_tasks  # noqa: E402
from binary_writing.validate_stage1 import (  # noqa: E402
    normalize_prompt_text,
    row_user_prompt_key,
    validate_stage1_dataset,
)
from binary_writing.validate_step1c import build_step1c_row  # noqa: E402
from binary_writing.validate_v3 import (  # noqa: E402
    V3_MAX_ELF_BYTES,
    V3_MAX_TOKENS,
    V3_SFT_ORIGIN,
    behavior_fingerprint,
    validate_eval_rl,
    validate_sft,
    validate_tiers,
)

TEMPLATE_LOCAL_PATH = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
TEMPLATE_REMOTE_PATH = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
TOKENIZER_DIR = "/mnt/halo/models/gemma4-26b-byte258-init"
GSM8K_PROBE = Path("/mnt/halo/evals/gsm8k_test100.jsonl")
DATA_ROOT = Path("/mnt/halo/datasets")
TASKS_PATH = DATA_ROOT / "v3_open_tasks" / "tasks.json"
SFT_DIR = DATA_ROOT / "v3_open_sft"
BRIDGE_SOURCE = DATA_ROOT / "stage1_byte_bridge"
BRIDGE_DIR = DATA_ROOT / "v3_open_bridge"
EVAL_RL_DIR = DATA_ROOT / "v3_open_eval_rl"
SFT_REPO = "gxenos/halo-binary-v3-open-sft"
EVAL_RL_REPO = "gxenos/halo-binary-v3-open-eval-rl"

# Rows per tier; the rest of the SFT rows is replay.
TARGETS = {"eval_ood": 192, "eval_id": 48, "rl_only": 400, "rl_id": 1200, "sft_val": 340, "sft_train": 8500}
REPLAY_TARGETS = {"val": 60, "train": 1500}
# A family joins eval, RL and SFT validation only if this many of 200 draws differ, so training keeps enough of it.
WIDE_CAPACITY = 120

app = modal.App("halo-binary-v3-datasets")
volume = modal.Volume.from_name("halo-gemma4", version=2)
# Every test run forks its process, so the verifying containers carry no Python packages.
compile_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("nasm", "binutils")
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(LOCAL_PKG_DIR, remote_path="/workspace/binary_writing", ignore=["**/__pycache__"])
)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc", "nasm", "binutils", "libc6-dev", "coreutils")
    .pip_install(
        "datasets>=5.0.1,<6.0.0",
        "tokenizers>=0.23.1,<0.24.0",
        "transformers>=5.24.1,<5.25.0",
        "huggingface-hub>=1.0.0,<2.0.0",
        "pyarrow",
        "jinja2",
        "sentencepiece",
        "protobuf",
    )
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets"})
    .add_local_dir(LOCAL_PKG_DIR, remote_path="/workspace/binary_writing", ignore=["**/__pycache__"])
    .add_local_file(TEMPLATE_LOCAL_PATH, remote_path=TEMPLATE_REMOTE_PATH)
)
with image.imports():
    from datasets import Dataset, DatasetDict, load_dataset
    from huggingface_hub import DatasetCard, HfApi, snapshot_download
    from transformers import AutoTokenizer


def _verify_candidate(task: dict[str, Any]) -> dict[str, Any]:
    """Compile and test one candidate; a failure comes back with `ok` False and its error."""
    result = compile_and_verify_task(task)
    if not result["ok"]:
        return {**result, "family": task["family"]}
    if result["file_size"] > V3_MAX_ELF_BYTES:
        return {"ok": False, "task_id": task["task_id"], "family": task["family"], "error": "oversize"}
    fingerprint = behavior_fingerprint(base64.b64decode(result["elf_b64"]))
    return {**result, "ood_family": task["ood_family"], "cot_plan": task.get("cot_plan"), "fingerprint": fingerprint}


@app.function(image=compile_image, cpu=1, memory=1024, timeout=1800, max_containers=80)
def verify_chunk(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_verify_candidate(task) for task in tasks]


def _candidates() -> dict[str, list[dict[str, Any]]]:
    """Candidate tasks per tier; held-out tiers draw their parameters first."""
    wide = [(name, fn) for name, fn in SFT_FAMILIES if family_capacity(fn) >= WIDE_CAPACITY]
    print(f"[v3] {len(wide)}/{len(SFT_FAMILIES)} SFT families are wide enough to share with eval and RL", flush=True)
    used: set[tuple[str, str]] = set()

    def halves(seed_range: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        lo, hi = seed_range
        return (lo, (lo + hi) // 2), ((lo + hi) // 2, hi)

    eval_lo, eval_hi = halves(SEED_RANGE_V3_EVAL)
    rl_lo, rl_hi = halves(SEED_RANGE_V3_RL)
    plan = (
        ("eval_ood", EVAL_ONLY_FAMILIES, "eval", eval_lo, 16, True, "procedural"),
        ("eval_id", wide, "eval", eval_hi, 3, False, "procedural"),
        ("rl_only", RL_ONLY_FAMILIES, "rl_train", rl_lo, 80, True, "procedural"),
        ("rl_id", wide, "rl_train", rl_hi, 40, False, "procedural"),
        ("sft_val", wide, "val", SEED_RANGE_V3_SFT_VAL, 12, False, V3_SFT_ORIGIN),
        ("sft_train", SFT_FAMILIES, "train", SEED_RANGE_V3_SFT_TRAIN, 195, False, V3_SFT_ORIGIN),
    )
    return {
        tier: generate_v3_tasks(
            families,
            split=split,
            seed_range=seeds,
            per_family=per_family,
            ood_family=ood,
            used_params=used,
            origin=origin,
        )
        for tier, families, split, seeds, per_family, ood, origin in plan
    }


def _select(tier: str, verified: list[dict[str, Any]], target: int, seen: dict[str, set[str]]) -> list[dict[str, Any]]:
    """Take `target` tasks spread over families, dropping any whose binary, behavior or spec was taken already."""
    chosen: list[dict[str, Any]] = []
    duplicates: Counter[str] = Counter()
    for task in interleave_by_family(verified):
        keys = {
            "elf_sha256": task["elf_sha256"],
            "fingerprint": task["fingerprint"],
            "spec": normalize_prompt_text(task["spec"]),
        }
        if any(value in seen[name] for name, value in keys.items()):
            duplicates[task["family"]] += 1
            continue
        if len(chosen) == target:
            break
        for name, value in keys.items():
            seen[name].add(value)
        chosen.append(task)
    counts = Counter(t["family"] for t in chosen)
    print(
        f"[v3 {tier}] {len(chosen)}/{target} from {len(verified)} verified, {len(counts)} families "
        f"(largest {counts.most_common(3)}), duplicates dropped {duplicates.most_common(8)}",
        flush=True,
    )
    if len(chosen) < target:
        raise RuntimeError(f"{tier}: {len(chosen)} < {target} tasks")
    return chosen


@app.function(image=compile_image, cpu=2, memory=16384, volumes={"/mnt/halo": volume}, timeout=3600)
def build_tasks(dry_run: bool = False) -> dict[str, Any]:
    """Generate, compile, natively verify and select every Task A program, then store them on the volume."""
    started = time.monotonic()
    candidates = _candidates()
    seen: dict[str, set[str]] = {"elf_sha256": set(), "fingerprint": set(), "spec": set()}
    tiers: dict[str, list[dict[str, Any]]] = {}
    failures: Counter[str] = Counter()
    oversize: Counter[str] = Counter()
    samples: dict[str, str] = {}
    flat = [(tier, task) for tier, tasks in candidates.items() for task in tasks]
    print(f"[v3] verifying {len(flat)} candidates ({time.monotonic() - started:.0f}s)", flush=True)
    # Striding mixes cheap and expensive families in every chunk.
    n_chunks = -(-len(flat) // 100)
    chunks = [flat[start::n_chunks] for start in range(n_chunks)]
    verified: dict[str, list[dict[str, Any]]] = {tier: [] for tier in candidates}
    order = {task["task_id"]: rank for rank, (_, task) in enumerate(flat)}
    results = verify_chunk.map([[task for _, task in chunk] for chunk in chunks])
    for chunk, outcomes in zip(chunks, results, strict=True):
        for (tier, _), outcome in zip(chunk, outcomes, strict=True):
            verified[tier].append(outcome)
    for outcomes in verified.values():
        outcomes.sort(key=lambda outcome: order[outcome["task_id"]])
    for outcomes in verified.values():
        for result in outcomes:
            if result["ok"]:
                continue
            if result["error"] == "oversize":
                oversize[result["family"]] += 1
            else:
                failures[result["family"]] += 1
                samples.setdefault(result["family"], f"{result['task_id']}: {result['error']}")
    print(f"[v3] failures {dict(failures)}\n[v3] oversize {dict(oversize)}", flush=True)
    for family, sample in samples.items():
        print(f"  {family}: {sample}", flush=True)
    if failures:
        raise RuntimeError(f"{sum(failures.values())} candidates failed native verification")
    for tier, target in TARGETS.items():
        tiers[tier] = _select(tier, [r for r in verified[tier] if r["ok"]], target, seen)

    separation = validate_tiers(
        tiers["eval_ood"] + tiers["eval_id"], tiers["rl_only"] + tiers["rl_id"], tiers["sft_val"] + tiers["sft_train"]
    )
    print(f"[v3] {separation} in {time.monotonic() - started:.0f}s", flush=True)
    if not dry_run:
        TASKS_PATH.parent.mkdir(parents=True, exist_ok=True)
        TASKS_PATH.write_text(json.dumps({"tiers": tiers, "separation": separation}), encoding="utf-8")
        volume.commit()
    return {**separation, **{tier: len(tasks) for tier, tasks in tiers.items()}}


def _load_tokenizer(folder: str = TOKENIZER_DIR) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(folder)
    if len(tokenizer) != 262402:
        raise RuntimeError(f"expected 262402 tokens, got {len(tokenizer)}")
    tokenizer.chat_template = Path(TEMPLATE_REMOTE_PATH).read_text(encoding="utf-8")
    return tokenizer


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _save(out: Path, splits: dict[str, list[dict[str, Any]]], manifest: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()}).save_to_disk(str(out / "hf_dataset"))
    for name, rows in splits.items():
        _write_jsonl(out / f"{name}.jsonl", rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _load_replay_sources() -> dict[str, dict[str, list[tuple[str, list[str]]]]]:
    """Replay conversations per split and source; the first 100 GSM8K test items stay out, as the retention probe."""

    def gsm8k(split: str) -> list[tuple[str, list[str]]]:
        return list(gsm8k_conversations(load_dataset("openai/gsm8k", "main", split=split), split))

    def oasst(split: str) -> list[tuple[str, list[str]]]:
        return list(oasst_conversations(load_dataset("OpenAssistant/oasst2", split=split)))

    instruct = list(
        instruct_conversations(load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train"))
    )
    return {
        "val": {"oasst2": oasst("validation"), "gsm8k": gsm8k("test")[100:], "self_oss_instruct": instruct[:500]},
        "train": {"oasst2": oasst("train"), "gsm8k": gsm8k("train"), "self_oss_instruct": instruct[500:]},
    }


@app.function(image=image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, timeout=3600)
def build_bridge() -> dict[str, Any]:
    """Rebuild the Stage 1 byte-bridge data around its programmatic rows, with replay no proprietary model answered."""
    volume.reload()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    sources = _load_replay_sources()
    probe = [row["question"] for row in read_jsonl(GSM8K_PROBE)]
    seen = {normalize_prompt_text(p) for p in probe}

    def fits(messages: list[dict[str, Any]]) -> bool:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return len(tokenizer.encode(text, add_special_tokens=False)) <= 3800

    def load_split(name: str) -> tuple[list[dict[str, Any]], int]:
        # Iterating the file splits on "\n" alone; str.splitlines would cut rows at the Unicode separators they hold.
        with (BRIDGE_SOURCE / f"{name}.jsonl").open(encoding="utf-8") as lines:
            rows = [json.loads(line) for line in lines]
        kept = [r for r in rows if r["category"] != "general_replay"]
        seen.update(normalize_prompt_text(row_user_prompt_key(r)) for r in kept)
        return kept, len(rows) - len(kept)

    splits: dict[str, list[dict[str, Any]]] = {}
    loaded = {name: load_split(name) for name in ("validation", "train")}
    for (name, (kept, dropped)), split, seed in zip(loaded.items(), ("val", "train"), (311, 312), strict=True):
        fresh = select_replay(
            sources[split], dropped, split=f"bridge_{split}", seen_prompts=seen, fits=fits, seed=seed
        )
        rows = [
            {
                **{key: row[key] for key in ("id", "category", "subcategory", "source_id", "token_count")},
                "messages": [{"role": m["role"], "content": m["content"]} for m in row["messages"]],
            }
            for row in kept + fresh
        ]
        random.Random(seed).shuffle(rows)
        splits[name] = rows
    manifest = validate_stage1_dataset(
        splits["train"],
        splits["validation"],
        tokenizer,
        min_byte_count=500,
        target_train=25_000,
        target_val=1_000,
        max_tokens=V3_MAX_TOKENS,
        check_token_budget=False,
    )
    manifest["replay_counts"] = dict(
        Counter(r["subcategory"] for rows in splits.values() for r in rows if r["category"] == "general_replay")
    )
    if set(manifest["replay_counts"]) != set(REPLAY_SHARES):
        raise RuntimeError(f"unexpected replay sources {manifest['replay_counts']}")
    _save(BRIDGE_DIR, splits, manifest)
    volume.commit()
    return manifest


@app.function(image=image, cpu=16, memory=65536, volumes={"/mnt/halo": volume}, timeout=3600)
def build_datasets() -> dict[str, Any]:
    """Render the stored tasks into both datasets, add replay, run every gate and save to the volume."""
    volume.reload()
    stored = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tiers, separation = stored["tiers"], stored["separation"]
    tasks_by_id = {t["task_id"]: t for tasks in tiers.values() for t in tasks}
    tokenizer = _load_tokenizer()

    eval_tasks = tiers["eval_ood"] + tiers["eval_id"]
    rl_tasks = interleave_by_family(tiers["rl_only"] + tiers["rl_id"])
    eval_rows = [build_step1c_row(t, split="eval", prompt_idx=i) for i, t in enumerate(eval_tasks)]
    rl_rows = [build_step1c_row(t, split="rl_train", prompt_idx=i) for i, t in enumerate(rl_tasks)]
    eval_rl_manifest = {**validate_eval_rl(eval_rows, rl_rows, tasks_by_id), **separation}

    def count_tokens(messages: list[dict[str, Any]]) -> int:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return len(tokenizer.encode(text, add_special_tokens=False))

    def sft_rows(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for index, task in enumerate(tasks):
            plan = task["cot_plan"] or build_deterministic_cot_plan(task)
            rows.append(build_task_a_sft_row(task, plan, prompt_idx=index))
        return rows

    held_out_prompts = {r["prompt"] for r in eval_rows + rl_rows}
    probe = [row["question"] for row in read_jsonl(GSM8K_PROBE)]
    val_rows, train_rows = sft_rows(tiers["sft_val"]), sft_rows(tiers["sft_train"])
    reserved = {normalize_prompt_text(p) for p in probe}
    seen = reserved | {normalize_prompt_text(row_user_prompt_key(r)) for r in val_rows + train_rows}

    sources = _load_replay_sources()

    def fits(messages: list[dict[str, Any]]) -> bool:
        return count_tokens(messages) <= V3_MAX_TOKENS

    for split, rows, seed in (("val", val_rows, 301), ("train", train_rows, 302)):
        rows += select_replay(
            sources[split], REPLAY_TARGETS[split], split=split, seen_prompts=seen, fits=fits, seed=seed
        )
    random.Random(303).shuffle(train_rows)
    random.Random(304).shuffle(val_rows)
    sft_manifest = {
        **validate_sft(
            train_rows,
            val_rows,
            tokenizer,
            tasks_by_id=tasks_by_id,
            held_out_tasks=eval_tasks + rl_tasks,
            held_out_prompts=held_out_prompts,
            reserved_replay_prompts=set(probe),
            check_token_budget=True,
        ),
        **separation,
        "replay_counts": dict(Counter(r["family"] for r in train_rows + val_rows if r["category"] != "task_a")),
    }
    _save(EVAL_RL_DIR, {"eval": eval_rows, "rl_train": rl_rows}, eval_rl_manifest)
    _save(SFT_DIR, {"train": train_rows, "validation": val_rows}, sft_manifest)
    _write_jsonl(SFT_DIR / "verified_tasks.jsonl", (t for tier in ("sft_val", "sft_train") for t in tiers[tier]))
    volume.commit()
    return {"sft": sft_manifest, "eval_rl": eval_rl_manifest}


def _card(repo: str, body: str) -> str:
    return f"""---
license: apache-2.0
language:
- en
tags:
- halo
- white-circle-halo-competition
- gemma4
- binary-writing
- elf64
---

# {repo}

{body}

Made for the White Circle **Halo Competition** (`ft-gemma`), with Halo 1.3.0. Generation code: `binary_writing/` of the
submission.
"""


def _sft_card(m: dict[str, Any]) -> str:
    counts = m["train_category_counts"]
    sizes = m["train_elf_size_stats"]
    return _card(
        SFT_REPO,
        f"""\
SFT data that teaches `google/gemma-4-26B-A4B-it`, extended with 258 byte tokens, to write Linux x86-64 ELF64 programs
byte by byte. Every Task A row comes from a deterministic Python/NASM generator, and no language model was sampled for a
task, a solution or a reasoning trace. The generator code was written with coding agents (Gemini and Claude).

- **Train:** {m["train_rows"]:,} rows ({counts["task_a"]:,} Task A, {counts["general_replay"]:,} general replay), {m["total_train_tokens"]:,} tokens, {m["train_unique_families"]} Task A families
- **Validation:** {m["val_rows"]:,} rows, {m["total_val_tokens"]:,} tokens
- **Programs:** {sizes["min"]} to {sizes["max"]} bytes, median {sizes["median"]}; {m["reexecution_verified_rows"]:,} re-executed natively against all their tests, and {m["inline_byte_verified_rows"]:,} reasoning traces rebuild their binary bit for bit
- **Replay:** {", ".join(f"`{k}` {v:,}" for k, v in m["replay_counts"].items())}. Sources: `OpenAssistant/oasst2` (human turns, Apache-2.0), `openai/gsm8k` (human-written solutions, MIT; its annotators could start from GPT-3-generated seed questions) and `bigcode/self-oss-instruct-sc2-exec-filter-50k` (StarCoder2 output, ODC-BY)
- **Overlap with the eval and RL sets:** none in id, binary, test behavior, specification, prompt or parameters, and no program behaves like an eval or RL program on a fixed set of probe inputs""",
    )


def _eval_rl_card(m: dict[str, Any]) -> str:
    return _card(
        EVAL_RL_REPO,
        f"""\
Held-out evaluation tasks and RL prompts for writing Linux x86-64 ELF64 programs byte by byte. Every task comes from a
deterministic Python/NASM generator with exact oracles, and no language model was sampled for it. The generator code was
written with coding agents (Gemini and Claude).

- **eval:** {m["eval_rows"]} tasks. {m["eval_ood_counts"]["ood"]} ({m["eval_ood_fraction"]:.0%}) belong to {m["eval_ood_families"]} families that occur in neither the SFT data nor `rl_train`
- **rl_train:** {m["rl_rows"]:,} prompts from {m["rl_unique_families"]} families, {m["rl_ood_counts"]["ood"]} of them from families that SFT never saw
- **Tests:** {m["eval_test_count_range"][0]} to {m["eval_test_count_range"][1]} per task, split into public and hidden; {m["reexecution_verified_rows"]:,} reference binaries re-executed natively
- **Separation:** the eval's held-out families share no specification wording and no instruction sequence (constants masked) with training data, and no eval program behaves like a training program on a fixed set of probe inputs
- **Fresh items:** `python binary_writing/task_a_procedural_v3.py --count 48 --seed 4000000 --out fresh.jsonl`""",
    )


publish_app = modal.App("halo-binary-v3-datasets-publish")


@publish_app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def publish() -> dict[str, str]:
    """Upload both validated datasets to public Hub repositories."""
    volume.reload()
    api = HfApi()
    commits = {}
    for repo, folder, card in ((SFT_REPO, SFT_DIR, _sft_card), (EVAL_RL_REPO, EVAL_RL_DIR, _eval_rl_card)):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if not manifest["gates_passed"]:
            raise RuntimeError(f"{folder} did not pass its gates")
        api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
        if api.repo_info(repo, repo_type="dataset").private:
            raise RuntimeError(f"{repo} exists and is private")
        DatasetDict.load_from_disk(str(folder / "hf_dataset")).push_to_hub(repo, private=False)
        for name, content in (
            ("manifest.json", (folder / "manifest.json").read_bytes()),
            ("README.md", _merge_card(api, repo, card(manifest))),
        ):
            api.upload_file(path_or_fileobj=content, path_in_repo=name, repo_id=repo, repo_type="dataset")
        commits[repo] = api.repo_info(repo, repo_type="dataset").sha
    return commits


def _merge_card(api: Any, repo: str, card: str) -> bytes:
    """Carry over the split metadata that push_to_hub wrote into the Hub's card."""
    hub_card = DatasetCard.load(api.hf_hub_download(repo, "README.md", repo_type="dataset")).data.to_dict()
    merged = DatasetCard(card)
    for key in ("dataset_info", "configs"):
        merged.data[key] = hub_card[key]
    return str(merged).encode()


def _verify_batches(tasks: list[dict[str, Any]], prior: set[str]) -> list[dict[str, Any]]:
    chunks = [tasks[i : i + 80] for i in range(0, len(tasks), 80)]
    verified = []
    for results in verify_chunk.map(chunks):
        for result in results:
            if not result["ok"] and result["error"] == "oversize" and result["task_id"] not in prior:
                continue
            if not result["ok"]:
                raise ValueError(f"{result['task_id']}: {result['error']}")
            verified.append(result)
    return verified


@app.function(image=image, cpu=2, memory=16384, volumes={"/mnt/halo": volume}, timeout=1800)
def build_development() -> dict[str, Any]:
    """Reconstruct the published corpus by ID and verify binaries before checking development overlap."""
    volume.reload()
    if (DEV_ROOT / "manifest.json").exists():
        raise FileExistsError("development split already frozen")
    prior = {}
    prompts = set()
    revisions = {
        SFT_REPO: "de54f6bf048610e7cb8bb29b72e243778fcf038b",
        EVAL_RL_REPO: "ddd8f1671c26689ad6faf53b3cfb411e998c2ea3",
    }
    for repo, revision in revisions.items():
        data = load_dataset(repo, revision=revision, token=False)
        for split in data.values():
            for row in split:
                prompt = row["prompt"] if "prompt" in row else row_user_prompt_key(row)
                prompts.add(normalize_prompt_text(prompt))
                if row.get("elf_sha256"):
                    prior[row["id"]] = row["elf_sha256"]
    if len(prior) != 10680:
        raise ValueError(f"expected 10680 verified V3 tasks, got {len(prior)}")

    previous = [task for tier in _candidates().values() for task in tier if task["task_id"] in prior]
    if {t["task_id"] for t in previous} != prior.keys():
        raise ValueError("published IDs differ from V3 generator")
    verified = _verify_batches(previous, set(prior))
    if {t["task_id"]: t["elf_sha256"] for t in verified} != prior:
        raise ValueError("reconstructed binaries differ from published V3")
    dev_tasks = _verify_batches(development_candidates(verified), set())
    rows = select_development(verified, dev_tasks)
    if any(normalize_prompt_text(r["prompt"]) in prompts for r in rows):
        raise ValueError("development prompt overlaps a published split")
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    # Reserve both prior and development examples when generating any subsequent training split.
    reserved = DEV_ROOT / "reserved.jsonl"
    selected = {r["id"] for r in rows}
    keys = ("task_id", "family", "params_key", "fingerprint", "spec", "behavior_sig", "elf_sha256", "insns", "split")
    _write_jsonl(
        reserved,
        ({k: t[k] for k in keys} for t in verified + dev_tasks if t["task_id"] in prior or t["task_id"] in selected),
    )
    path = DEV_ROOT / "dev.jsonl"
    _write_jsonl(path, rows)
    manifest = {
        "revisions": revisions,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "reserved_sha256": hashlib.sha256(reserved.read_bytes()).hexdigest(),
        "verified_prior": len(verified),
        "verified_candidates": len(dev_tasks),
        "families": dict(Counter(r["family"] for r in rows)),
        "unseen": sum(r["ood_family"] for r in rows),
        "total": len(rows),
    }
    (DEV_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    volume.commit()
    return manifest


@app.function(image=image, cpu=4, memory=24576, volumes={"/mnt/halo": volume}, timeout=2400)
def prepare_v4(dev_sha256: str, transfer: bool = False) -> dict[str, Any]:
    """Build the supervised continuation entirely on Modal. No teacher calls or generated replay."""
    volume.reload()
    dev = load_development(dev_sha256)
    meta = json.loads((DEV_ROOT / "manifest.json").read_text())
    reserved_path = DEV_ROOT / "reserved.jsonl"
    if (
        meta["sha256"] != dev_sha256
        or hashlib.sha256(reserved_path.read_bytes()).hexdigest() != meta["reserved_sha256"]
    ):
        raise ValueError("reservation index mismatch")
    reserved = read_jsonl(reserved_path)
    output = DATA_ROOT / ("v5_a" if transfer else "v4_a")
    if (output / "manifest.json").exists():
        raise FileExistsError("V4 data already prepared")
    model = Path("/mnt/halo/models/v3_sft")
    snapshot_download(
        "gxenos/gemma4-26b-byte258-v3-sft",
        revision="e032557cd233d7dfdf8f7bd5d1282435a1de6bbf",
        local_dir=model,
        token=False,
        ignore_patterns=["*.pt", "optimizer*"],
    )
    volume.commit()
    tokenizer = _load_tokenizer(str(model))
    data = load_dataset(SFT_REPO, revision=meta["revisions"][SFT_REPO], token=False)
    train = list(data["train"])
    val = [r for r in data["validation"] if r["family"] != "self_oss_instruct"]
    rng = random.Random(4901)
    rng.shuffle(train)
    previous = [r for r in train if r["category"] == "task_a"][:3500]
    replay = [r for r in train if r["category"] == "general_replay" and r["family"] in {"gsm8k", "oasst2"}]
    if len(previous) != 3500 or len(replay) != 1050:
        raise ValueError(f"unexpected V3 mix: {len(previous)} tasks and {len(replay)} replay")
    prompts = {row_user_prompt_key(r) for r in train + val}
    prompts.update(normalize_prompt_text(r["prompt"]) for r in dev)
    for split in ("eval", "rl_train"):
        prompts.update(normalize_prompt_text(r["prompt"]) for r in read_jsonl(EVAL_RL_DIR / f"{split}.jsonl"))
    probe = {normalize_prompt_text(row["question"]) for row in read_jsonl(GSM8K_PROBE)}
    if probe & prompts:
        raise ValueError("GSM8K probe overlap")
    prompts.update(probe)
    target = 10000 if transfer else 5000
    raw = training_v5.candidates() if transfer else candidates(reserved)
    verified = _verify_batches(raw, set())
    fresh = []
    selected = (
        distinct_training_tasks(reserved, verified, training_v5.FAMILIES)
        if transfer else distinct_training_tasks(reserved, verified)
    )
    for task in selected:
        plan = task["cot_plan"] or build_deterministic_cot_plan(task)
        row = build_task_a_sft_row(task, plan, prompt_idx=len(fresh))
        key = row_user_prompt_key(row)
        if key in prompts:
            continue
        row["token_count"] = len(tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False))
        if row["token_count"] > V3_MAX_TOKENS:
            continue
        prompts.add(key)
        fresh.append(row)
        if len(fresh) == target:
            break
    if len(fresh) != target:
        raise RuntimeError(f"only {len(fresh)} verified new examples survived")
    rows = previous + fresh + replay
    rng.shuffle(rows)
    for key in ("id", "source_id"):
        if len({r[key] for r in rows + val}) != len(rows) + len(val):
            raise ValueError(f"duplicate {key}")
    manifest = {
        "development_sha256": dev_sha256,
        "v3_sft_revision": meta["revisions"][SFT_REPO],
        "train_rows": len(rows),
        "val_rows": len(val),
        "train_tokens": sum(r["token_count"] for r in rows),
        "fresh": len(fresh),
        "previous": len(previous),
        "replay": len(replay),
        "fresh_families": dict(Counter(r["family"] for r in fresh)),
        "train_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    _save(output, {"train": rows, "validation": val}, manifest)
    volume.commit()
    return manifest


@app.function(image=compile_image, cpu=3, memory=16384, volumes={"/mnt/halo": volume}, timeout=1800)
def freeze_pairs():
    volume.reload()
    root = transfer_pairs.ROOT
    if root.exists():
        raise FileExistsError(root)
    reserved = DEV_ROOT / "reserved.jsonl"
    if hashlib.sha256(reserved.read_bytes()).hexdigest() != "beba68d83d17a11b1c63bf33a5e7b564bf416d57ad4d452a18b6361a6c82c745":
        raise ValueError("unexpected prior split")
    prior = read_jsonl(reserved)
    # Rebuild scalar references from the previous continuations to exclude equivalent behavior.
    scalar = [t for t in candidates(prior) + training_v5.candidates()
              if t["family"] in ("chain_expression", "quotient_affine")]
    groups = list(transfer_pairs.generate())
    checked = _verify_batches(scalar + [t for _, pair in groups for t, _ in pair], set())
    prior.extend(t for t in checked if t["family"] != "five_operations")
    for name in ("v4_a", "v5_a"):
        with (DATA_ROOT / name / "train.jsonl").open() as lines:
            for line in lines:
                row = json.loads(line)
                prior.append({k: row.get(k) for k in ("elf_sha256", "behavior_sig")})
    rows = transfer_pairs.select(groups, checked, prior)
    root.mkdir()
    manifest = {}
    for split, subset in (("screen", rows[:600]), ("confirm", rows[600:])):
        path = root / f"{split}.jsonl"
        _write_jsonl(path, subset)
        manifest[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest))
    volume.commit()
    return manifest


@app.function(image=image, cpu=4, memory=24576, volumes={"/mnt/halo": volume}, timeout=2400)
def prepare_v6():
    """Freeze the two supervised stages and a separate pool of prompts for practice."""
    volume.reload()
    root = DATA_ROOT / "v6"
    if (root / "manifest.json").exists():
        raise FileExistsError(root)
    load_development("2acb93f4b4da1d219a295184ff7954d4ebf7b8c7ccaef9ea1d18e16f895f15ec")
    prior = DEV_ROOT / "reserved.jsonl"
    if hashlib.sha256(prior.read_bytes()).hexdigest() != "beba68d83d17a11b1c63bf33a5e7b564bf416d57ad4d452a18b6361a6c82c745":
        raise ValueError("unexpected prior index")
    reserved = read_jsonl(prior)
    tokenizer = _load_tokenizer("/mnt/halo/models/v3_sft")
    val = read_jsonl(DATA_ROOT / "v5_a/validation.jsonl")
    old = read_jsonl(DATA_ROOT / "v5_a/train.jsonl")
    previous = [r for r in old if r["category"] == "task_a" and not r["family"].startswith("chain_")]
    chains = [r for r in old if r["family"].startswith("chain_")]
    replay = [r for r in old if r["category"] == "general_replay" and r["family"] in {"gsm8k", "oasst2"}]
    if (len(previous), len(chains), len(replay), len(val)) != (3500, 10000, 1050, 382):
        raise ValueError("parent mixture changed")
    prompts = {row_user_prompt_key(r) for r in old + val}
    excluded = {r["elf_sha256"] for r in old + val}
    for path in (DATA_ROOT / "v4_a/train.jsonl", transfer_pairs.ROOT / "screen.jsonl",
                 transfer_pairs.ROOT / "confirm.jsonl", DEV_ROOT / "dev.jsonl",
                 EVAL_RL_DIR / "eval.jsonl", EVAL_RL_DIR / "rl_train.jsonl"):
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                prompts.add(normalize_prompt_text(row["prompt"]) if "prompt" in row else row_user_prompt_key(row))
                excluded.add(row["elf_sha256"])
    raw = training_v6.candidates(False) + training_v6.candidates(True)
    verified = _verify_batches(raw, set())
    families = training_v6.families(False) + training_v6.families(True)
    stages = {"basic": [], "advanced": []}
    practice = []
    rng = random.Random(6031)
    for task in distinct_training_tasks(reserved, verified, families):
        if task["elf_sha256"] in excluded:
            continue
        hard = task["family"].startswith("curriculum_1_")
        rows = stages["advanced" if hard else "basic"]
        if len(rows) >= 6500 and (not hard or len(practice) >= 800):
            continue
        row = build_task_a_sft_row(task, task["cot_plan"], prompt_idx=len(rows) + len(practice))
        key = row_user_prompt_key(row)
        if key in prompts:
            continue
        row["token_count"] = len(tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False))
        if row["token_count"] > V3_MAX_TOKENS:
            continue
        if len(rows) < 6500:
            rows.append(row)
        else:
            try:
                practice.append(build_step1c_row(task, split="rl_train", prompt_idx=len(rows) + len(practice)))
            except ValueError:
                continue
        prompts.add(key)
        excluded.add(task["elf_sha256"])
    counts = [len(v) for v in stages.values()] + [len(practice)]
    if counts != [6500, 6500, 800]:
        raise ValueError(f"insufficient examples {counts}")
    manifest = {}
    for name, rows in stages.items():
        stats = {"fresh_families": dict(Counter(r["family"] for r in rows))}
        if len(stats["fresh_families"]) != 7:
            raise ValueError(stats)
        rows.extend(rng.sample(previous, 2000) + rng.sample(chains, 900) + rng.sample(replay, 600))
        rng.shuffle(rows)
        if len({r["id"] for r in rows + val}) != len(rows) + len(val):
            raise ValueError("duplicate IDs")
        stats.update(train_rows=len(rows), train_tokens=sum(r["token_count"] for r in rows),
                     train_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
        _save(root / name, {"train": rows, "validation": val}, stats)
        manifest[name] = stats
    _write_jsonl(root / "practice.jsonl", practice)
    manifest["practice_sha256"] = hashlib.sha256((root / "practice.jsonl").read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    volume.commit()
    return manifest


@app.function(image=image, cpu=2, memory=16384, volumes={"/mnt/halo": volume}, timeout=600)
def prepare_retention():
    volume.reload()
    root = DATA_ROOT / "v6"
    out = root / "retention"
    if out.exists():
        raise FileExistsError(out)
    sources = (
        (DATA_ROOT / "v5_a", "0a783c7c110f3a41d467b8feadd122ff0be8826720431c927dbba88e08fe057c"),
        (root / "basic", "31dc1f6856892ea2c09a49b2aabd42527849784a2bb56959dcc7b795c6f0ac91"),
        (root / "advanced", "e808318f3d05b7fd089f1da2c53e0df90158255a555d01ae70a21117a4e1500c"),
    )
    parts = []
    for path, digest in sources:
        part = read_jsonl(path / "train.jsonl")
        if hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest() != digest:
            raise ValueError("replay source mismatch")
        parts.append(part)
    rows = training_v6.retention_mix(*parts)
    val = read_jsonl(root / "advanced/validation.jsonl")
    stats = {
        "train_rows": len(rows),
        "train_tokens": sum(r["token_count"] for r in rows),
        "train_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    _save(out, {"train": rows, "validation": val}, stats)
    volume.commit()
    return stats


@app.local_entrypoint()
def main(stage: str, dry_run: bool = False, dev_sha256: str = "") -> None:
    if stage == "retention":
        result = prepare_retention.remote()
    elif stage == "v6":
        result = prepare_v6.remote()
    elif stage == "pairs":
        result = freeze_pairs.remote()
    elif stage in ("v4", "v5"):
        if len(dev_sha256) != 64:
            raise SystemExit("V4 preparation requires the frozen --dev-sha256")
        result = prepare_v4.remote(dev_sha256, stage == "v5")
    elif stage == "development":
        result = build_development.remote()
    elif stage == "tasks":
        result = build_tasks.remote(dry_run=dry_run)
    elif stage == "bridge":
        result = build_bridge.remote()
    elif stage == "datasets":
        result = build_datasets.remote()
    else:
        raise SystemExit(f"unknown stage {stage!r}: expected retention, v6, pairs, v5, v4, development, tasks, bridge or datasets")
    print(json.dumps(result, indent=2))


@publish_app.local_entrypoint()
def push_datasets() -> None:
    print(json.dumps(publish.remote(), indent=2))
