"""Verifiable ELF64 binary-writing environment for Halo environmental GRPO."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import Mapping
from typing import Any

from binary_writing.elf64 import PT_LOAD, parse_elf64
from binary_writing.eval_stage2b import extract_byte_token_elf
from binary_writing.task_a_compiler import MAX_TASK_A_ELF_BYTES
from halo.config_validation import require_bool, require_finite, require_int
from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    LAST_TURN_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

logger = logging.getLogger(__name__)

# Self-contained stdlib-only runner executed inside the configured Halo sandbox
# (e.g., Modal gVisor network-blocked sandbox). Reads one JSON payload on stdin
# and writes one JSON summary on stdout.
_ELF_RUNNER_HARNESS = """\
import base64
import json
import math
import os
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

def _signal_name(sig):
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"SIG{sig}"

def _cap_limit(kind, limit):
    soft, hard = resource.getrlimit(kind)
    target = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
    resource.setrlimit(kind, (target, target))

def _limit_child(timeout_sec):
    _cap_limit(resource.RLIMIT_CPU, max(1, math.ceil(timeout_sec) + 1))
    _cap_limit(resource.RLIMIT_FSIZE, 16 * 1024 * 1024)
    _cap_limit(resource.RLIMIT_CORE, 0)
    _cap_limit(resource.RLIMIT_NOFILE, 16)
    _cap_limit(resource.RLIMIT_AS, 256 * 1024 * 1024)

def main():
    payload = json.loads(sys.stdin.read())
    elf_bytes = base64.b64decode(payload["elf_b64"])
    tests = payload["tests"]
    timeout_sec = float(payload.get("timeout_sec", 2.0))

    passed = 0
    fatal_errors = 0
    consecutive_fatals = 0
    first_failure = ""
    cases = []

    with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmpdir:
        bin_path = Path(tmpdir) / "candidate.elf"
        bin_path.write_bytes(elf_bytes)
        os.chmod(bin_path, 0o700)

        for idx, tc in enumerate(tests):
            stdin_b = base64.b64decode(tc.get("stdin_b64", ""))
            exp_stdout = base64.b64decode(tc.get("stdout_b64", ""))
            exp_rc = int(tc.get("exit_code", 0))
            try:
                proc = subprocess.run(
                    [str(bin_path)],
                    input=stdin_b,
                    capture_output=True,
                    env={},
                    cwd=tmpdir,
                    timeout=timeout_sec,
                    preexec_fn=lambda: _limit_child(timeout_sec),
                )
            except subprocess.TimeoutExpired:
                fatal_errors += 1
                consecutive_fatals += 1
                msg = f"test[{idx}] timed out"
                if not first_failure:
                    first_failure = msg
                cases.append(
                    {
                        "idx": idx,
                        "ok": False,
                        "stdin_repr": repr(stdin_b[:64]),
                        "signal": "TIMEOUT",
                        "signal_name": "TIMEOUT",
                        "exit_code": None,
                        "expected_rc": exp_rc,
                        "expected_repr": repr(exp_stdout[:64]),
                    }
                )
                if consecutive_fatals >= 2:
                    break
                continue
            except OSError as exc:
                fatal_errors += 1
                consecutive_fatals += 1
                msg = f"test[{idx}] exec error: {exc}"
                if not first_failure:
                    first_failure = msg
                cases.append(
                    {
                        "idx": idx,
                        "ok": False,
                        "stdin_repr": repr(stdin_b[:64]),
                        "signal": "OSError",
                        "signal_name": "OSError",
                        "exit_code": None,
                        "expected_rc": exp_rc,
                        "expected_repr": repr(exp_stdout[:64]),
                    }
                )
                if consecutive_fatals >= 2:
                    break
                continue

            if proc.returncode < 0:
                fatal_errors += 1
                consecutive_fatals += 1
                sig = -proc.returncode
                sig_name = _signal_name(sig)
                msg = f"test[{idx}] killed by {sig_name} (signal {sig})"
                if not first_failure:
                    first_failure = msg
                cases.append(
                    {
                        "idx": idx,
                        "ok": False,
                        "stdin_repr": repr(stdin_b[:64]),
                        "signal": sig,
                        "signal_name": sig_name,
                        "exit_code": proc.returncode,
                        "expected_rc": exp_rc,
                        "expected_repr": repr(exp_stdout[:64]),
                    }
                )
                if consecutive_fatals >= 2:
                    break
                continue

            consecutive_fatals = 0
            ok = proc.returncode == exp_rc and proc.stdout == exp_stdout
            if ok:
                passed += 1
            elif not first_failure:
                first_failure = (
                    f"test[{idx}] mismatch: got rc={proc.returncode} stdout={proc.stdout[:48]!r}, "
                    f"expected rc={exp_rc} stdout={exp_stdout[:48]!r}"
                )
            cases.append(
                {
                    "idx": idx,
                    "ok": ok,
                    "stdin_repr": repr(stdin_b[:64]),
                    "signal": None,
                    "signal_name": None,
                    "exit_code": proc.returncode,
                    "expected_rc": exp_rc,
                    "stdout_preview": proc.stdout[:128].decode("utf-8", errors="replace"),
                    "expected_preview": exp_stdout[:128].decode("utf-8", errors="replace"),
                    "stdout_repr": repr(proc.stdout[:64]),
                    "expected_repr": repr(exp_stdout[:64]),
                }
            )

    failing_cases = [c for c in cases if not c.get("ok")]
    selected_cases = (failing_cases[:5] if failing_cases else cases[:5])
    out = {
        "exec_clean": fatal_errors == 0,
        "passed": passed,
        "total": len(tests),
        "first_failure": first_failure,
        "cases": selected_cases,
    }
    sys.stdout.write(json.dumps(out))

if __name__ == "__main__":
    main()
"""

_MIN_ELF64_BYTES = 120
_VALID_GRADE_SPLITS = ("hidden", "all")


def _parse_answer_payload(raw_answer: Any) -> dict[str, Any] | None:
    """Decode a row's ``answer`` payload into a dict holding ``public_tests`` / ``hidden_tests`` / ``tests``."""
    if raw_answer is None:
        return None
    if isinstance(raw_answer, str):
        stripped = raw_answer.strip()
        if not stripped:
            return None
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return decoded if isinstance(decoded, dict) else None
    if isinstance(raw_answer, Mapping):
        return dict(raw_answer)
    return None


def _select_tests(payload: dict[str, Any] | None, grade_split: str) -> list[dict[str, Any]]:
    """Select the unit tests for grading (``hidden`` or ``all``)."""
    if payload is None:
        return []
    if grade_split == "hidden":
        tests = payload.get("hidden_tests")
        if isinstance(tests, list) and tests:
            return tests
    tests = payload.get("tests")
    return list(tests) if isinstance(tests, list) else []


def _select_public_tests(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Select public sample tests for multi-turn feedback."""
    if payload is None:
        return []
    tests = payload.get("public_tests")
    if isinstance(tests, list) and tests:
        return tests
    tests = payload.get("tests")
    return list(tests[:3]) if isinstance(tests, list) else []


def _format_public_feedback(eval_result: dict[str, Any]) -> str:
    """Render concise public-test execution feedback for multi-turn revisions."""
    if not eval_result.get("valid_format"):
        return (
            "Your previous response did not contain a valid <bytes_start>...<bytes_end> block. "
            "Emit the complete compiled ELF64 executable inside <bytes_start>...<bytes_end>."
        )
    if not eval_result.get("valid_elf64"):
        summary = {
            "loaded": False,
            "emitted_bytes": int(eval_result.get("file_size", 0)),
            "error": eval_result.get("first_failure", "invalid ELF64"),
        }
        return (
            "ELF64 header/segment validation failed:\n"
            f"{json.dumps(summary, ensure_ascii=False)}\n\n"
            "Fix the ELF64 header, program headers, entry address, or size, and emit the complete "
            "executable inside <bytes_start>...<bytes_end>."
        )

    failed_cases: list[dict[str, Any]] = []
    for case in eval_result.get("cases") or []:
        if case.get("ok"):
            continue
        sig = case.get("signal")
        sig_name = case.get("signal_name")
        sig_str = f"{sig_name} ({sig})" if isinstance(sig, int) and sig_name else sig
        failed_cases.append(
            {
                "idx": case.get("idx"),
                "stdin": case.get("stdin_repr", ""),
                "signal": sig_str,
                "got_rc": case.get("exit_code"),
                "expected_rc": case.get("expected_rc"),
                "got_stdout": case.get("stdout_repr", case.get("stdout_preview", "")),
                "expected_stdout": case.get("expected_repr", case.get("expected_preview", "")),
            }
        )
        if len(failed_cases) >= 3:
            break

    summary = {
        "loaded": True,
        "elf_bytes": int(eval_result.get("file_size", 0)),
        "e_entry": eval_result.get("e_entry"),
        "exec_clean": bool(eval_result.get("exec_clean")),
        "public_passed": int(eval_result.get("passed", 0)),
        "public_total": int(eval_result.get("total", 0)),
        "first_failure": eval_result.get("first_failure", ""),
        "failed_cases": failed_cases,
    }
    return (
        "Public sample test execution result:\n"
        f"{json.dumps(summary, ensure_ascii=False)}\n\n"
        "Diagnose the exact bug (ELF header/size, jump/call relative offset, register/stack clobber, "
        "syscall arguments, or edge case) and output the complete revised ELF64 executable inside "
        "<bytes_start>...<bytes_end>."
    )


class BinaryWritingEnvironment(AsyncEnvironmentBase):
    """Single-turn (and extensible multi-turn) verifiable RL environment for ELF64 binary synthesis.

    Hierarchical verifiable reward in ``[0, 1]``:
    - ``+0.10``: valid ELF64 x86-64 header + loadable ``PT_LOAD`` segment & in-bounds ``e_entry``
    - ``+0.10``: executes cleanly inside the sandbox without ``SIGSEGV`` / ``SIGILL`` / timeout / ``OSError``
    - ``+0.70 * (passed / total)``: byte-for-byte stdout + exit-code match across target tests
    - ``+0.10``: compactness bonus (awarded only when 100% of tests pass and ``file_size <= compactness_max_bytes``)
    """

    DEFAULT_MAX_TURNS: int = 1
    requires_answer: bool = True

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn reached the length limit before emitting a complete <bytes_start>...<bytes_end> "
        "ELF64 binary. Output the complete binary directly inside <bytes_start>...<bytes_end>."
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE
    EMPTY_TURN_NUDGE = (
        "Your previous turn produced no visible <bytes_start>...<bytes_end> ELF64 binary. "
        "Emit the complete compiled ELF64 binary inside <bytes_start>...<bytes_end>."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE

    def __init__(
        self,
        timeout_per_test: float = 2.0,
        max_elf_bytes: int = 8192,
        compactness_max_bytes: int = MAX_TASK_A_ELF_BYTES,
        grade_split: str = "hidden",
        feedback_on_public_tests: bool = False,
        stop_on_public_pass: bool = True,
        system_prompt: str | None = None,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict[str, Any] | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, gt=0, timeout_per_test=timeout_per_test)
        require_int(
            type(self).__name__,
            ge=_MIN_ELF64_BYTES,
            max_elf_bytes=max_elf_bytes,
            compactness_max_bytes=compactness_max_bytes,
        )
        require_bool(
            type(self).__name__,
            feedback_on_public_tests=feedback_on_public_tests,
            stop_on_public_pass=stop_on_public_pass,
        )
        if grade_split not in _VALID_GRADE_SPLITS:
            raise ValueError(f"grade_split must be one of {_VALID_GRADE_SPLITS}, got {grade_split!r}")

        self.timeout_per_test = float(timeout_per_test)
        self.max_elf_bytes = int(max_elf_bytes)
        self.compactness_max_bytes = int(compactness_max_bytes)
        self.grade_split = grade_split
        self.feedback_on_public_tests = feedback_on_public_tests
        self.stop_on_public_pass = stop_on_public_pass
        self.system_prompt = system_prompt

        self.sandbox = sandbox or build_sandbox(backend=sandbox_backend, url=sandbox_url, **(sandbox_options or {}))
        self._owns_sandbox = sandbox is None
        warn_if_unisolated(self.sandbox, type(self).__name__)

        super().__init__(**kwargs)

    def close(self) -> None:
        """Close owned sandbox resources before tearing down external reward clients."""
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

    def verify_backend(self) -> None:
        """Verify the sandbox executes Python cleanly before training begins."""
        probe = self.sandbox.run("print('ok')", timeout=15.0, language="python")
        if probe.error is not None or probe.returncode != 0 or probe.stdout.strip() != "ok":
            raise RuntimeError(
                f"{type(self).__name__} sandbox probe failed "
                f"(error={probe.error!r}, returncode={probe.returncode}, stdout={probe.stdout!r}, stderr={probe.stderr!r})"
            )
        super().verify_backend()

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        extra_info: dict[str, Any] = {}
        slices: dict[str, str] = {}
        for key in ("origin", "difficulty"):
            val = ctx.get(key)
            if isinstance(val, str) and val:
                slices[key] = val
        if slices:
            extra_info[EPISODE_SLICES_KEY] = slices
        return self._init_trajectory(prompt, ctx, system_prompt=self.system_prompt, extra_info=extra_info)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        """Synchronous fallback that evaluates the candidate ELF directly."""
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not (action or "").strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        payload = _parse_answer_payload((trajectory.info.get(CONTEXT_KEY) or {}).get(ANSWER_KEY))
        reasoning = trajectory.last_assistant_message().thinking or ""

        public_tests = _select_public_tests(payload) if self.feedback_on_public_tests else []
        if (
            self.feedback_on_public_tests
            and not last_turn
            and trajectory.num_turns < self.max_turns
            and public_tests
        ):
            pub_eval = self._evaluate_elf(action, reasoning, public_tests)
            if pub_eval.get("infra_error"):
                trajectory.info[SANDBOX_FAULT_KEY] = SANDBOX_FAULT_INFRA
                trajectory.info["_eval_result"] = pub_eval
                return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
            trajectory.info.setdefault("multiturn_history", []).append(
                {
                    "turn": trajectory.num_turns,
                    "valid_format": bool(pub_eval["valid_format"]),
                    "valid_elf64": bool(pub_eval["valid_elf64"]),
                    "exec_clean": bool(pub_eval["exec_clean"]),
                    "passed": int(pub_eval["passed"]),
                    "total": int(pub_eval["total"]),
                    "pass_all": bool(pub_eval["pass_all"]),
                }
            )
            if self.stop_on_public_pass and pub_eval.get("pass_all"):
                trajectory.info["early_exit"] = True
            else:
                trajectory.add_message(Message.user(_format_public_feedback(pub_eval)))
                return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

        target_tests = _select_tests(payload, self.grade_split)
        eval_result = self._evaluate_elf(action, reasoning, target_tests)
        if eval_result.get("infra_error"):
            trajectory.info[SANDBOX_FAULT_KEY] = SANDBOX_FAULT_INFRA
            trajectory.info["_eval_result"] = eval_result
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

        trajectory.info["_eval_result"] = eval_result
        trajectory.info["binary_eval"] = {
            "valid_format": eval_result["valid_format"],
            "valid_elf64": eval_result["valid_elf64"],
            "exec_clean": eval_result["exec_clean"],
            "passed": eval_result["passed"],
            "total": eval_result["total"],
            "pass_all": eval_result["pass_all"],
            "file_size": eval_result["file_size"],
            "fallback_in_reasoning": eval_result["fallback_in_reasoning"],
            "first_failure": eval_result["first_failure"],
        }
        trajectory.info[COMPLETED_KEY] = True
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        """Offload blocking sandbox execution onto a worker thread."""
        return await asyncio.to_thread(self._step_single, trajectory, action, context)

    def _validate_elf_candidate(
        self, action: str, reasoning: str
    ) -> tuple[bytes | None, dict[str, Any]]:
        decoded = extract_byte_token_elf(action, reasoning)
        elf_bytes: bytes | None = decoded["elf_bytes"]
        valid_format = bool(decoded["valid_format"])
        fallback_in_reasoning = bool(decoded["fallback_in_reasoning"])

        if elf_bytes is None:
            return None, {
                "valid_format": False,
                "valid_elf64": False,
                "exec_clean": False,
                "passed": 0,
                "total": 0,
                "pass_all": False,
                "file_size": 0,
                "fallback_in_reasoning": fallback_in_reasoning,
                "first_failure": "missing or invalid byte sequence",
                "cases": [],
            }

        file_size = len(elf_bytes)
        if not (_MIN_ELF64_BYTES <= file_size <= self.max_elf_bytes):
            return None, {
                "valid_format": valid_format,
                "valid_elf64": False,
                "exec_clean": False,
                "passed": 0,
                "total": 0,
                "pass_all": False,
                "file_size": file_size,
                "fallback_in_reasoning": fallback_in_reasoning,
                "first_failure": f"ELF size {file_size} outside [{_MIN_ELF64_BYTES}, {self.max_elf_bytes}]",
                "cases": [],
            }

        try:
            parsed = parse_elf64(elf_bytes, strict=True)
        except ValueError as exc:
            return None, {
                "valid_format": valid_format,
                "valid_elf64": False,
                "exec_clean": False,
                "passed": 0,
                "total": 0,
                "pass_all": False,
                "file_size": file_size,
                "fallback_in_reasoning": fallback_in_reasoning,
                "first_failure": f"invalid ELF64: {exc}",
                "cases": [],
            }

        e_entry = parsed["ehdr"]["e_entry"]
        in_pt_load = any(
            ph["p_type"] == PT_LOAD and ph["p_vaddr"] <= e_entry < ph["p_vaddr"] + ph["p_filesz"]
            for ph in parsed["phdrs"]
        )
        if not in_pt_load:
            return None, {
                "valid_format": valid_format,
                "valid_elf64": False,
                "exec_clean": False,
                "passed": 0,
                "total": 0,
                "pass_all": False,
                "file_size": file_size,
                "fallback_in_reasoning": fallback_in_reasoning,
                "first_failure": f"e_entry {hex(e_entry)} not covered by PT_LOAD",
                "cases": [],
            }

        return elf_bytes, {
            "valid_format": valid_format,
            "valid_elf64": True,
            "file_size": file_size,
            "e_entry": hex(e_entry),
            "fallback_in_reasoning": fallback_in_reasoning,
        }

    def _evaluate_elf(
        self, action: str, reasoning: str, tests: list[dict[str, Any]]
    ) -> dict[str, Any]:
        elf_bytes, base = self._validate_elf_candidate(action, reasoning)
        if elf_bytes is None:
            base["total"] = len(tests)
            return base
        if not tests:
            return {
                **base,
                "exec_clean": False,
                "passed": 0,
                "total": 0,
                "pass_all": False,
                "first_failure": "no unit tests provided",
                "cases": [],
            }

        payload = {
            "elf_b64": base64.b64encode(elf_bytes).decode("ascii"),
            "tests": tests,
            "timeout_sec": self.timeout_per_test,
        }
        batch_timeout = max(15.0, len(tests) * self.timeout_per_test + 10.0)
        sandbox_res = self.sandbox.run(
            _ELF_RUNNER_HARNESS,
            stdin=json.dumps(payload),
            timeout=batch_timeout,
            language="python",
        )
        if sandbox_res.error is not None or sandbox_res.timed_out or sandbox_res.returncode != 0:
            detail = sandbox_res.error or sandbox_res.stderr.strip() or f"returncode={sandbox_res.returncode}"
            return {
                **base,
                "infra_error": f"sandbox execution failed: {detail}",
                "exec_clean": False,
                "passed": 0,
                "total": len(tests),
                "pass_all": False,
                "first_failure": detail,
                "cases": [],
            }

        try:
            runner_out = json.loads(sandbox_res.stdout)
        except json.JSONDecodeError as exc:
            return {
                **base,
                "infra_error": f"sandbox runner returned invalid JSON: {exc}",
                "exec_clean": False,
                "passed": 0,
                "total": len(tests),
                "pass_all": False,
                "first_failure": str(exc),
                "cases": [],
            }

        exec_clean = bool(runner_out.get("exec_clean"))
        passed = int(runner_out.get("passed", 0))
        total = int(runner_out.get("total", len(tests)))
        pass_all = exec_clean and total > 0 and passed == total
        return {
            **base,
            "exec_clean": exec_clean,
            "passed": passed,
            "total": total,
            "pass_all": pass_all,
            "first_failure": str(runner_out.get("first_failure") or ""),
            "cases": list(runner_out.get("cases") or []),
        }

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        eval_result = trajectory.info.get("_eval_result")
        if SANDBOX_FAULT_KEY in trajectory.info:
            reason = (eval_result or {}).get("infra_error", "sandbox infra fault")
            return self._invalid_grade(trajectory, reason)

        payload = _parse_answer_payload((trajectory.info.get(CONTEXT_KEY) or {}).get(ANSWER_KEY))
        if not _select_tests(payload, self.grade_split):
            return self._null_answer_grade(trajectory)

        if not trajectory.info.get(COMPLETED_KEY) or not isinstance(eval_result, dict):
            return EpisodeGrade(0.0)

        if not eval_result.get("valid_elf64"):
            return EpisodeGrade(0.0)

        total = int(eval_result.get("total", 0))
        passed = int(eval_result.get("passed", 0))
        exec_clean = bool(eval_result.get("exec_clean"))
        pass_all = bool(eval_result.get("pass_all"))
        file_size = int(eval_result.get("file_size", 0))

        reward = 0.10
        if exec_clean:
            reward += 0.10
        if total > 0:
            reward += 0.70 * (passed / total)
        if pass_all and file_size <= self.compactness_max_bytes:
            reward += 0.10

        objective = min(1.0, max(0.0, round(reward, 6)))
        return EpisodeGrade(objective=objective)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        for msg in reversed(trajectory.messages):
            if msg.role == "assistant":
                return msg.content
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Expose per-episode binary synthesis diagnostics alongside Halo base metrics."""
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info.get("binary_eval") or {}
        total = int(info.get("total") or 0)
        passed = int(info.get("passed") or 0)
        pass_all = bool(info.get("pass_all"))
        file_size = int(info.get("file_size") or 0)

        metrics[SOLVE_RATE_KEY] = 1.0 if pass_all else 0.0
        metrics["outcome/valid_format"] = 1.0 if info.get("valid_format") else 0.0
        metrics["outcome/valid_elf64"] = 1.0 if info.get("valid_elf64") else 0.0
        metrics["outcome/exec_clean"] = 1.0 if info.get("exec_clean") else 0.0
        metrics["outcome/pass_frac"] = (passed / total) if total > 0 else 0.0
        metrics["outcome/compact_pass"] = 1.0 if (pass_all and file_size <= self.compactness_max_bytes) else 0.0
        metrics["outcome/elf_bytes"] = float(file_size)
        metrics["outcome/fallback_in_reasoning"] = 1.0 if info.get("fallback_in_reasoning") else 0.0
        metrics["outcome/turns_used"] = float(trajectory.num_turns)
        metrics["outcome/early_exit"] = 1.0 if trajectory.info.get("early_exit") else 0.0

        history = trajectory.info.get("multiturn_history") or []
        if history:
            first = history[0]
            turn1 = first if first.get("turn") == 1 else None
            t1_total = int(turn1.get("total", 0)) if turn1 else 0
            t1_passed = int(turn1.get("passed", 0)) if turn1 else 0
            t1_pass_all = bool(turn1 and turn1.get("pass_all"))
            metrics["outcome/turn1_valid_elf64"] = 1.0 if (turn1 and turn1.get("valid_elf64")) else 0.0
            metrics["outcome/turn1_exec_clean"] = 1.0 if (turn1 and turn1.get("exec_clean")) else 0.0
            metrics["outcome/turn1_public_pass_frac"] = (t1_passed / t1_total) if t1_total > 0 else 0.0
            metrics["outcome/turn1_public_pass_all"] = 1.0 if t1_pass_all else 0.0
            metrics["outcome/public_pass_all"] = 1.0 if any(h.get("pass_all") for h in history) else 0.0
            metrics["outcome/recovered_after_feedback"] = 1.0 if (pass_all and not t1_pass_all) else 0.0
        return metrics


def build_binary_writing_environment(env_config: dict[str, Any]) -> BinaryWritingEnvironment:
    """Top-level factory so Ray actors unpickle ``binary_writing`` cleanly."""
    return BinaryWritingEnvironment(**env_config)


register_environment("binary_writing", build_binary_writing_environment, override=True)
