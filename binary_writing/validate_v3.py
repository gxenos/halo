"""V3 dataset gates: tier separation, behavior fingerprints, seed ranges, and the composed SFT and eval/RL checks."""

from __future__ import annotations

import base64
import hashlib
import random
import re
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from binary_writing.task_a_compiler import _limit_child_resources
from binary_writing.task_a_procedural_v3 import (
    EVAL_ONLY_FAMILIES,
    RL_ONLY_FAMILIES,
    SEED_RANGE_V3_EVAL,
    SEED_RANGE_V3_FRESH,
    SEED_RANGE_V3_RL,
    SEED_RANGE_V3_SFT_TRAIN,
    SEED_RANGE_V3_SFT_VAL,
    SFT_FAMILIES,
)
from binary_writing.validate_stage1 import normalize_prompt_text
from binary_writing.validate_stage2c import validate_stage2c_dataset
from binary_writing.validate_step1c import validate_step1c_dataset

V3_SFT_ORIGIN = "procedural_v3"
V3_MAX_ELF_BYTES = 380
V3_MAX_TOKENS = 3968

_HEX_NUMBER_RE = re.compile(r"0x[0-9a-f]+|\b[0-9a-f]*[0-9][0-9a-f]*\b")
_DIGITS_RE = re.compile(r"0x[0-9a-f]+|\d+|'.'")


def _probe_inputs() -> tuple[bytes, ...]:
    """Fixed stdin streams that tell differently parameterized programs apart."""
    rng = random.Random(20261211)
    skewed = [b for b in range(256) for _ in range(1 + b * 7 % 3 // 2)]
    rng.shuffle(skewed)
    letters = bytes(rng.choice(b"NSEWUDLRxyzw+-<>^v") for _ in range(200))
    words = b"The quick, brown fox (42) jumps: 7 dogs!\n\nkey=value; 100 200 300\n  tail 0x1F #end\nAAA bb C\n"
    return (
        b"",
        bytes(skewed[:380]),
        words * 3,
        letters,
        b"12 7 300 45 8 1000 64 3 999 2\n",
        b"4095 18\n",
        b"97",
        b"6\n",
        b"\x80\xff\x00!\n",
    )


_PROBES = _probe_inputs()


def behavior_fingerprint(elf_bytes: bytes) -> str:
    """Hash of the program's outputs and exit codes on the fixed probe inputs."""
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.elf"
        path.write_bytes(elf_bytes)
        path.chmod(0o755)
        for probe in _PROBES:
            run = subprocess.run(
                [str(path)], input=probe, capture_output=True, env={}, timeout=5, preexec_fn=_limit_child_resources
            )
            digest.update(b"%d:%d:" % (run.returncode, len(run.stdout)) + run.stdout)
    return digest.hexdigest()


def code_template(insns: Iterable[list[Any]]) -> str:
    """The instruction sequence with every constant, offset and address masked."""
    return "\n".join(_HEX_NUMBER_RE.sub("#", asm) for _, _, asm in insns)


def spec_template(spec: str) -> str:
    """The specification with numbers and quoted characters masked."""
    return _DIGITS_RE.sub("#", normalize_prompt_text(spec))


def validate_tiers(
    eval_tasks: list[dict[str, Any]], rl_tasks: list[dict[str, Any]], sft_tasks: list[dict[str, Any]]
) -> dict[str, Any]:
    """Raise unless the held-out tier shares no family, spec wording, code shape or behavior with RL and SFT."""
    held_out = {name for name, _ in EVAL_ONLY_FAMILIES}
    rl_only = {name for name, _ in RL_ONLY_FAMILIES}
    sft = {name for name, _ in SFT_FAMILIES}
    for left, right in ((held_out, rl_only), (held_out, sft), (rl_only, sft)):
        if left & right:
            raise AssertionError(f"family tiers overlap: {sorted(left & right)}")

    def families(tasks: list[dict[str, Any]]) -> set[str]:
        return {t["family"] for t in tasks}

    if leaked := families(rl_tasks) & held_out | families(sft_tasks) & (held_out | rl_only):
        raise AssertionError(f"held-out families leaked into training data: {sorted(leaked)}")
    for task in eval_tasks:
        if task["ood_family"] != (task["family"] in held_out):
            raise AssertionError(f"{task['task_id']}: ood_family={task['ood_family']} contradicts {task['family']}")

    ood = [t for t in eval_tasks if t["ood_family"]]
    training = rl_tasks + sft_tasks
    for what, project in (
        ("spec template", lambda t: spec_template(t["spec"])),
        ("code template", lambda t: code_template(t["insns"])),
    ):
        trained = {project(t): t["family"] for t in training}
        if shared := {(t["family"], trained[project(t)]) for t in ood if project(t) in trained}:
            raise AssertionError(
                f"a held-out {what} also occurs in training data (held out, trained): {sorted(shared)}"
            )
    for name, tasks in (("rl_train", rl_tasks), ("sft", sft_tasks)):
        if shared := {t["fingerprint"] for t in eval_tasks} & {t["fingerprint"] for t in tasks}:
            raise AssertionError(f"{len(shared)} eval behaviors also occur in {name}")
    if shared := {t["fingerprint"] for t in rl_tasks} & {t["fingerprint"] for t in sft_tasks}:
        raise AssertionError(f"{len(shared)} RL behaviors also occur in SFT")
    return {
        "eval_ood_families": len(families(ood)),
        "eval_ood_fraction": round(len(ood) / len(eval_tasks), 4),
        "behavior_fingerprint_overlaps": 0,
        "held_out_spec_template_overlaps": 0,
        "held_out_code_template_overlaps": 0,
        "held_out_family_overlaps": 0,
    }


def _require_seeds(tasks: list[dict[str, Any]], seed_range: tuple[int, int], split: str) -> None:
    lo, hi = seed_range
    if bad := [t["task_id"] for t in tasks if not lo <= t["seed_idx"] < hi]:
        raise AssertionError(f"{split}: {len(bad)} seeds outside [{lo}, {hi}): {bad[:3]}")


def _param_pair(task: dict[str, Any]) -> tuple[str, str]:
    family, _, params = task["params_key"].partition(":")
    return family, params


def _seed_ranges() -> dict[str, list[int]]:
    return {
        "sft_train": list(SEED_RANGE_V3_SFT_TRAIN),
        "sft_val": list(SEED_RANGE_V3_SFT_VAL),
        "eval": list(SEED_RANGE_V3_EVAL),
        "rl_train": list(SEED_RANGE_V3_RL),
        "fresh": list(SEED_RANGE_V3_FRESH),
    }


def validate_eval_rl(
    eval_rows: list[dict[str, Any]], rl_rows: list[dict[str, Any]], tasks_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Raise unless the eval and RL rows pass every schema, overlap and native re-execution gate."""
    for row in eval_rows + rl_rows:
        size = len(base64.b64decode(tasks_by_id[row["id"]]["elf_b64"]))
        if size > V3_MAX_ELF_BYTES:
            raise AssertionError(f"{row['id']}: reference ELF has {size} bytes")
    manifest = validate_step1c_dataset(
        eval_rows,
        rl_rows,
        target_eval=len(eval_rows),
        target_rl=len(rl_rows),
        verified_tasks_by_id=tasks_by_id,
        verify_execution=True,
        eval_seed_range=SEED_RANGE_V3_EVAL,
        rl_seed_range=SEED_RANGE_V3_RL,
        generated_with=[],
    )
    return {**manifest, "reserved_seed_ranges": _seed_ranges()}


def validate_sft(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    tasks_by_id: dict[str, dict[str, Any]],
    held_out_tasks: list[dict[str, Any]],
    held_out_prompts: set[str],
    reserved_replay_prompts: set[str],
    check_token_budget: bool,
) -> dict[str, Any]:
    """Raise unless the SFT rows pass every inline-byte, overlap, seed and native re-execution gate."""
    train = [tasks_by_id[r["id"]] for r in train_rows if r["category"] == "task_a"]
    val = [tasks_by_id[r["id"]] for r in val_rows if r["category"] == "task_a"]
    _require_seeds(train, SEED_RANGE_V3_SFT_TRAIN, "sft train")
    _require_seeds(val, SEED_RANGE_V3_SFT_VAL, "sft val")
    pairs = [_param_pair(t) for t in train + val + held_out_tasks]
    if len(set(pairs)) != len(pairs):
        raise AssertionError("a (family, params) pair occurs twice across sft, rl and eval")
    prints = [t["fingerprint"] for t in train + val]
    if len(set(prints)) != len(prints):
        raise AssertionError("two sft programs behave identically on the probe inputs")

    manifest = validate_stage2c_dataset(
        train_rows,
        val_rows,
        tokenizer,
        max_tokens=V3_MAX_TOKENS,
        max_elf_bytes=V3_MAX_ELF_BYTES,
        min_replay_ratio=0.12,
        max_replay_ratio=0.18,
        check_token_budget=check_token_budget,
        min_train_tokens=10_000_000,
        max_train_tokens=30_000_000,
        stage1_val_prompts=reserved_replay_prompts,
        step1c_forbidden={
            "task_ids": {t["task_id"] for t in held_out_tasks},
            "shas": {t["elf_sha256"] for t in held_out_tasks},
            "bsigs": {t["behavior_sig"] for t in held_out_tasks},
            "specs": {t["spec"] for t in held_out_tasks},
            "prompts": held_out_prompts,
        },
        verified_tasks_by_id=tasks_by_id,
        verify_execution=True,
        generated_with=[],
    )
    manifest["eval_rl_contamination_overlaps"] = manifest.pop("step1c_contamination_overlaps")
    return {**manifest, "reserved_seed_ranges": _seed_ranges()}
