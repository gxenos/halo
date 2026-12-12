"""Modal orchestration for Phase 4 (Step 5): Official 3-Seed Evaluation & Fresh/Disasm Benchmarks.

Reuses the cached Halo 1.3.0 `vllm-0.32.0-1.3.0` GPU container (`B200:1`, ZERO secrets) and a
network-blocked, volume-less, secret-less Linux x86-64 grader container (with `binutils` for
optional 2-turn `objdump -d` disassembly feedback).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import modal

LOCAL_PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = LOCAL_PKG_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binary_writing.development import load_development, outcome_summary  # noqa: E402
from binary_writing.jsonl_io import read_jsonl  # noqa: E402
from binary_writing.transfer_pairs import load_pairs  # noqa: E402

TEMPLATE_LOCAL_PATH = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
TEMPLATE_REMOTE_PATH = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

VOLUME_NAME = "halo-gemma4"
EVAL_JSONL = "/mnt/halo/datasets/v3_open_eval_rl/eval.jsonl"
GSM8K_PROBE_JSONL = "/mnt/halo/evals/gsm8k_test100.jsonl"
OFFICIAL_OUT_DIR = "/mnt/halo/evals/official_v3"

DEFAULT_OFFICIAL_MODELS: tuple[dict[str, str], ...] = (
    {
        "slug": "base_hex",
        "label": "Base (google/gemma-4-26B-A4B-it, hex)",
        "model": "google/gemma-4-26B-A4B-it",
        "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "mode": "auto",
    },
    {
        "slug": "v3_sft",
        "label": "V3 SFT (inline-byte CoT)",
        "model": "gxenos/gemma4-26b-byte258-v3-sft",
        "revision": "e032557cd233d7dfdf8f7bd5d1282435a1de6bbf",
        "mode": "auto",
    },
    {
        "slug": "v3_rl",
        "label": "V3 offline GRPO",
        "model": "gxenos/gemma4-26b-byte258-v3-rl",
        "revision": "383c093f2ef9f772bb533fb1785d9b05366f2247",
        "mode": "auto",
    },
)

app = modal.App("halo-binary-eval-official")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Exact same base + run_commands layers as the SFT job so Modal hits the warm cache.
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "which python >/dev/null 2>&1 || ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(LOCAL_PKG_DIR, remote_path="/workspace/binary_writing")
    .add_local_file(TEMPLATE_LOCAL_PATH, remote_path=TEMPLATE_REMOTE_PATH)
)

# Isolated, secret-less, volume-less, network-blocked Linux x86-64 container for untrusted ELFs.
grader_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("binutils")
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(LOCAL_PKG_DIR, remote_path="/workspace/binary_writing")
)


def _grade_one_worker(
    item: tuple[str, bytes | None, list[dict[str, Any]], list[dict[str, Any]] | None],
) -> tuple[str, dict[str, Any]]:
    from binary_writing.eval_stage2c import grade_step1c_candidate

    task_id, elf_bytes, tests, hidden_tests = item
    return task_id, grade_step1c_candidate(elf_bytes, tests, hidden_tests)


def _inspect_public_worker(
    item: tuple[str, bytes | None, list[dict[str, Any]]],
) -> tuple[str, dict[str, Any]]:
    from binary_writing.eval_official import inspect_public_execution_with_disasm

    task_id, elf_bytes, pub_tests = item
    return task_id, inspect_public_execution_with_disasm(elf_bytes, pub_tests)


@app.function(
    image=grader_image,
    cpu=8,
    memory=8192,
    block_network=True,
    timeout=900,
)
def grade_elf_batch(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Grade candidate ELF64 binaries inside a network-blocked, volume-less Linux x86-64 container."""
    if "/workspace" not in sys.path:
        sys.path.append("/workspace")
    if not candidates:
        return []
    jobs = [(c["id"], c.get("elf_bytes"), c["tests"], c.get("hidden_tests")) for c in candidates]
    mp_ctx = multiprocessing.get_context("spawn")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
        for task_id, res in pool.map(_grade_one_worker, jobs, chunksize=8):
            results.append({"id": task_id, **res})
    return results


@app.function(
    image=grader_image,
    cpu=8,
    memory=8192,
    block_network=True,
    timeout=900,
)
def inspect_public_batch(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run public sample tests + `objdump -d` disassembly inside a network-blocked Linux x86-64 container."""
    if "/workspace" not in sys.path:
        sys.path.append("/workspace")
    if not candidates:
        return []
    jobs = [(c["id"], c.get("elf_bytes"), c["public_tests"]) for c in candidates]
    mp_ctx = multiprocessing.get_context("spawn")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
        for task_id, res in pool.map(_inspect_public_worker, jobs, chunksize=8):
            results.append({"id": task_id, **res})
    return results


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    # ZERO secrets attached: verifies 100% token-free public download & evaluation.
    timeout=5400,
)
def eval_single_model_official(
    spec: dict[str, str],
    *,
    seeds: list[int],
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 5120,
    max_samples: int = 0,
    gsm8k_count: int = 100,
    fresh_count: int = 50,
    fresh_seed: int = 4_000_000,
    disasm_turns: int = 1,
    out_subdir: str = OFFICIAL_OUT_DIR,
    dev_sha256: str = "",
    pair_screen: bool = False,
) -> dict[str, Any]:
    """Copy a volume checkpoint or a public HF model (zero tokens) to local NVMe and run the multi-seed evaluation."""
    if "/workspace" not in sys.path:
        sys.path.append("/workspace")
    from huggingface_hub import snapshot_download

    from binary_writing.eval_official import (
        build_fresh_procedural_rows,
        detect_eval_mode,
        evaluate_model_on_server,
        load_eval_rows,
        load_gsm8k_rows,
        resolve_chat_template,
        run_with_managed_vllm,
    )

    t0 = time.time()
    volume.reload()
    out_dir = Path(out_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)

    slug = spec["slug"]
    model_id = spec["model"]
    revision = spec.get("revision") or "main"
    req_mode = spec.get("mode") or "auto"

    if dev_sha256:
        eval_rows = load_pairs(dev_sha256) if pair_screen else load_development(dev_sha256)
    else:
        dataset_src = EVAL_JSONL if Path(EVAL_JSONL).is_file() else "gxenos/halo-binary-v3-open-eval-rl"
        eval_rows = load_eval_rows(dataset_src, split="eval", max_samples=max_samples)
    gsm_src = GSM8K_PROBE_JSONL if Path(GSM8K_PROBE_JSONL).is_file() else None
    gsm8k_rows = load_gsm8k_rows(gsm8k_count, gsm8k_jsonl=gsm_src)
    fresh_rows = (
        build_fresh_procedural_rows(fresh_count, seed=fresh_seed, eval_rows=eval_rows)
        if fresh_count > 0
        else []
    )

    local_dir = Path(f"/tmp/vllm_official_{slug}")
    if local_dir.exists():
        shutil.rmtree(local_dir, ignore_errors=True)

    print(f"\n=== [{slug}] Fetching {model_id}@{revision} (zero token) ===", flush=True)
    t_dl = time.time()
    try:
        if Path(model_id).is_dir():
            shutil.copytree(model_id, local_dir, ignore=shutil.ignore_patterns("*.pt", "optimizer*"))
        else:
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                local_dir=str(local_dir),
                token=False,
                ignore_patterns=["*.pt", "optimizer*"],
            )
        print(f"[{slug}] Fetched {model_id}@{revision} in {time.time() - t_dl:.1f}s", flush=True)

        mode = detect_eval_mode(str(local_dir), requested=req_mode)
        chat_tmpl = resolve_chat_template(str(local_dir), mode)
        print(f"[{slug}] Resolved mode={mode}, chat_template={chat_tmpl or '(model built-in)'}", flush=True)

        preds_dir = out_dir / f"preds_{slug}"

        def _run_on_vllm(url: str, served_name: str) -> dict[str, Any]:
            return evaluate_model_on_server(
                url,
                served_name,
                model_id=model_id,
                mode=mode,
                eval_rows=eval_rows,
                seeds=seeds,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                max_workers=16,
                gsm8k_rows=gsm8k_rows,
                fresh_rows=fresh_rows,
                disasm_turns=disasm_turns,
                preds_dir=preds_dir,
                grader_fn=grade_elf_batch.remote,
                public_inspector_fn=inspect_public_batch.remote,
            )

        report = run_with_managed_vllm(
            str(local_dir),
            _run_on_vllm,
            served_model_name=f"official-{slug}",
            chat_template=chat_tmpl,
            port=8000,
            max_model_len=12288 if disasm_turns >= 2 else 8192,
            max_num_seqs=32,
            moe_backend="triton",
            log_path=Path(f"/tmp/vllm_official_{slug}.log"),
        )
    finally:
        shutil.rmtree(local_dir, ignore_errors=True)

    report["slug"] = slug
    if dev_sha256:
        report["development_sha256"] = dev_sha256
        report["paired"] = {
            str(seed): outcome_summary(eval_rows, read_jsonl(preds_dir / f"seed_{seed}.jsonl")) for seed in seeds
        }
    report["label"] = spec.get("label") or model_id
    report["revision"] = revision
    report["modal_wall_sec"] = round(time.time() - t0, 1)

    per_out = out_dir / f"{slug}.json"
    per_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"[{slug}] Saved report to {per_out} (wall={report['modal_wall_sec']}s)", flush=True)
    return report


CLI_INPUTS = "public_cli_inputs"


@app.function(image=vllm_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=1800)
def stage_cli_inputs() -> None:
    """Resolve public inputs separately so the command can execute samples with networking disabled."""
    from huggingface_hub import snapshot_download

    from binary_writing.eval_official import load_eval_rows, load_gsm8k_rows

    root = Path("/mnt/halo") / CLI_INPUTS
    root.mkdir(exist_ok=True)
    for name, rows in (("eval", load_eval_rows()), ("gsm8k", load_gsm8k_rows())):
        if len(rows) != {"eval": 240, "gsm8k": 100}[name]:
            raise ValueError(f"incomplete public {name} split")
        with (root / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    for spec in DEFAULT_OFFICIAL_MODELS:
        if spec["slug"] in ("base_hex", "v3_rl"):
            snapshot_download(
                spec["model"], revision=spec["revision"], token=False,
                local_dir=root / spec["slug"], ignore_patterns=["*.pt", "optimizer*"],
            )
    volume.commit()


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/inputs": volume.with_mount_options(read_only=True, sub_path=CLI_INPUTS)},
    block_network=True,
    timeout=1800,
)
def verify_clean_cli_rerun(
    model: str,
    max_samples: int = 8,
    seeds: str = "42",
    gsm8k_count: int = 4,
) -> dict[str, Any]:
    """Exercise the CLI in an isolated worker with only the staged public inputs mounted read-only."""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PYTHONPATH")}
    env["HF_HOME"] = "/tmp/clean_hf_home"
    env["HF_HUB_OFFLINE"] = "1"
    env["TMPDIR"] = "/tmp"
    if model not in ("base_hex", "v3_rl"):
        raise ValueError("unexpected verification model")
    local = Path("/tmp") / model
    shutil.copytree(Path("/inputs") / model, local, dirs_exist_ok=True)
    out_json = Path("/tmp/clean_cli_verify.json")
    if out_json.exists():
        out_json.unlink()

    cmd = [
        "python3",
        "binary_writing/eval_official.py",
        "--model",
        str(local),
        "--dataset",
        "/inputs/eval.jsonl",
        "--gsm8k-jsonl",
        "/inputs/gsm8k.jsonl",
        "--fresh-count",
        "2",
        "--seeds",
        seeds,
        "--max-samples",
        str(max_samples),
        "--gsm8k-count",
        str(gsm8k_count),
        "--out",
        str(out_json),
    ]
    print("Clean-CLI command:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd="/workspace",
        env=env,
        capture_output=True,
        text=True,
    )
    print(proc.stdout[-4000:], flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-4000:], flush=True)
        raise RuntimeError(f"Clean CLI verification failed (rc={proc.returncode})")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    expected_mode = "hex" if model == "base_hex" else "byte_tokens"
    if data["mode"] != expected_mode or data["eval_count"] != max_samples or data["fresh_unseen"]["count"] != 2:
        raise ValueError("CLI verification used unexpected mode or task count")
    return {
        "ok": True,
        "elapsed_sec": round(time.time() - t0, 1),
        "model": data["model"],
        "mode": data["mode"],
        "eval_count": data["eval_count"],
        "pass_at_1": data["summary"]["pass_at_1"],
        "token_efficiency": data["token_efficiency"],
        "gsm8k": data["gsm8k"],
    }


def _compact_row(rep: dict[str, Any]) -> dict[str, Any]:
    s = rep["summary"]
    te = rep["token_efficiency"]
    k = s["num_seeds"]
    row = {
        "slug": rep.get("slug"),
        "label": rep.get("label"),
        "model": rep["model"],
        "mode": rep["mode"],
        "sampling": rep["sampling"],
        "pass_at_1": s["pass_at_1"],
        **({f"pass_at_{k}": s["pass_at_k"]["overall"][f"pass_at_{k}"]} if k > 1 else {}),
        "procedural_pass_at_1": s["procedural_pass_at_1"],
        "procedural_id_pass_at_1": s["procedural_id_pass_at_1"],
        "procedural_ood_pass_at_1": s["procedural_ood_pass_at_1"],
        "valid_format_rate": s["valid_format_rate"],
        "valid_elf64_rate": s["valid_elf64_rate"],
        "exec_clean_rate": s["exec_clean_rate"],
        "hidden_exec_clean_rate": s["hidden_exec_clean_rate"],
        "mean_pass_frac": s["mean_pass_frac"],
        "mean_rl_reward": s["mean_rl_reward"],
        "truncation_rate": s["truncation_rate"],
        "cot_strict_exact_copy_given_both_valid": s["cot_strict_exact_copy_given_both_valid"],
        "emitted_binary_block_tok_per_byte": s["emitted_binary_block_tok_per_byte"],
        "native_tok_per_byte": te.get("native_format_tok_per_byte"),
        "compression_vs_hex": te.get("compression_vs_hex"),
        "gsm8k_accuracy": rep["gsm8k"].get("accuracy"),
        "modal_wall_sec": rep.get("modal_wall_sec"),
    }
    if "paired" in rep:
        row["paired"] = rep["paired"]
    if rep.get("fresh_unseen"):
        fs = rep["fresh_unseen"]["summary"]
        row["fresh_unseen"] = {
            "count": rep["fresh_unseen"]["count"],
            "pass_at_1": fs["pass_at_1"],
            **({f"pass_at_{k}": fs["pass_at_k"]["overall"][f"pass_at_{k}"]} if k > 1 else {}),
            "valid_elf64_rate": fs["valid_elf64_rate"],
            "exec_clean_rate": fs["exec_clean_rate"],
            "mean_rl_reward": fs["mean_rl_reward"],
        }
    if rep.get("disasm_2turn_bonus"):
        db = rep["disasm_2turn_bonus"]
        row["disasm_2turn_bonus"] = {
            "seed": db["seed"],
            "retried_count": db["retried_count"],
            "recovered_pass_count": db["recovered_pass_count"],
            "recovered_pass_rate": db["recovered_pass_rate"],
            "recovered_exec_clean_count": db["recovered_exec_clean_count"],
            "turn1_pass_at_1": db["turn1"]["overall"]["pass_at_1"],
            "turn2_pass_at_1": db["turn2"]["overall"]["pass_at_1"],
            "turn1_exec_clean": db["turn1"]["overall"]["exec_clean_rate"],
            "turn2_exec_clean": db["turn2"]["overall"]["exec_clean_rate"],
            "turn1_obj": db["turn1"]["overall"]["mean_rl_reward"],
            "turn2_obj": db["turn2"]["overall"]["mean_rl_reward"],
        }
    return row


@app.local_entrypoint()
def main(
    models: str = "all",
    seeds: str = "42,43,44",
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 5120,
    max_samples: int = 0,
    gsm8k_count: int = 100,
    fresh_count: int = 50,
    fresh_seed: int = 4_000_000,
    disasm_slug: str = "v3_rl",
    out_subdir: str = OFFICIAL_OUT_DIR,
    dev_sha256: str = "",
    pair_screen: bool = False,
    verify_cli: bool = False,
    local_out: str = "",
) -> None:
    """Run official 3-seed Modal evaluation across selected models (or clean-CLI verification)."""
    if pair_screen:
        if not dev_sha256 or gsm8k_count or seeds != "42,43":
            raise ValueError("use the frozen pair digest, seeds 42,43 and no math probe")
        out_subdir = f"/mnt/halo/evals/v4_dev/pairs/{dev_sha256}"
    if dev_sha256:
        if not seeds or any(not token.isdigit() for token in seeds.split(",")):
            raise ValueError("invalid development seeds")
        if verify_cli or max_samples or fresh_count or disasm_slug != "none" or local_out:
            raise ValueError("development requires --fresh-count 0 --disasm-slug none, all rows, and remote output only")
        if len(dev_sha256) != 64 or any(c not in "0123456789abcdef" for c in dev_sha256):
            raise ValueError("expected lowercase SHA-256 of dev.jsonl")
        if out_subdir == OFFICIAL_OUT_DIR:
            out_subdir = f"/mnt/halo/evals/v4_dev/{dev_sha256}/{seeds.replace(',', '_')}"
        elif not Path(out_subdir).resolve().is_relative_to("/mnt/halo/evals/v4_dev"):
            raise ValueError("use a dedicated development output directory")
    if verify_cli:
        stage_cli_inputs.remote()
        checks = [
            verify_clean_cli_rerun.spawn(
                model=slug, max_samples=max_samples or 8, seeds=seeds.split(",")[0].strip(), gsm8k_count=min(gsm8k_count, 4)
            )
            for slug in ("base_hex", "v3_rl")
        ]
        res = [check.get() for check in checks]
        print("Clean CLI Verification:\n" + json.dumps(res, indent=2))
        return

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    if models.strip().lower() == "all":
        selected = list(DEFAULT_OFFICIAL_MODELS)
    else:
        wanted = {m.strip() for m in models.split(",") if m.strip()}
        by_slug = {m["slug"]: m for m in DEFAULT_OFFICIAL_MODELS}
        by_repo = {m["model"]: m for m in DEFAULT_OFFICIAL_MODELS}
        selected = []
        for w in wanted:
            if w in by_slug:
                selected.append(by_slug[w])
            elif w in by_repo:
                selected.append(by_repo[w])
            else:
                safe = w.split("/")[-1].replace("-", "_")
                selected.append({"slug": safe, "label": w, "model": w, "revision": "main", "mode": "auto"})

    # Launch all selected models concurrently on separate B200:1 containers!
    handles = []
    for spec in selected:
        turns = 2 if (disasm_slug and spec["slug"] == disasm_slug) else 1
        print(
            f"Spawning Modal B200 eval for [{spec['slug']}] {spec['model']} "
            f"(seeds={seed_list}, temp={temperature}, fresh={fresh_count}, disasm_turns={turns})"
        )
        h = eval_single_model_official.spawn(
            spec,
            seeds=seed_list,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            max_samples=max_samples,
            gsm8k_count=gsm8k_count,
            fresh_count=fresh_count,
            fresh_seed=fresh_seed,
            disasm_turns=turns,
            out_subdir=out_subdir,
            dev_sha256=dev_sha256,
            pair_screen=pair_screen,
        )
        handles.append((spec["slug"], h))

    reports = [h.get() for _, h in handles]
    compact = [_compact_row(r) for r in reports]
    combined = {
        "seeds": seed_list,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "fresh_count": fresh_count,
        "fresh_seed": fresh_seed,
        "models": compact,
    }
    print("Development comparison" if dev_sha256 else "Official evaluation comparison")
    if dev_sha256:
        combined["development_sha256"] = dev_sha256
    print(json.dumps(combined, indent=2))

    if local_out:
        out_p = Path(local_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"summary": combined, "full_reports": reports}, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote combined local report to {out_p}")
