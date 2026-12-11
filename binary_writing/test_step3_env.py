"""Unit tests and optional live Modal Sandbox tests for ``halo.environments.binary_writing``."""

from __future__ import annotations

import base64
import json
import os
import struct
import unittest

from ray import cloudpickle

from binary_writing.byte_tokens import encode_bytes
from binary_writing.elf64 import PF_R, PF_X, build_minimal_elf64_header, wrap_code_as_elf64
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.binary_writing import BinaryWritingEnvironment
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment, resolve_environment
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxResult


def _b64_test(stdin_b: bytes, stdout_b: bytes, exit_code: int = 0) -> dict:
    return {
        "stdin_b64": base64.b64encode(stdin_b).decode("ascii"),
        "stdout_b64": base64.b64encode(stdout_b).decode("ascii"),
        "exit_code": exit_code,
    }


def _make_answer_json(public_tests: list[dict], hidden_tests: list[dict]) -> str:
    return json.dumps(
        {
            "task_id": "test_task",
            "ref_elf_size": 165,
            "public_tests": public_tests,
            "hidden_tests": hidden_tests,
            "tests": public_tests + hidden_tests,
        }
    )


def _valid_exit0_elf(extra_pad: int = 0) -> bytes:
    code = bytes.fromhex(
        "48c7c001000000"  # mov rax, 1
        "48c7c701000000"  # mov rdi, 1
        "488d3515000000"  # lea rsi, [rip + 0x15]
        "48c7c203000000"  # mov rdx, 3
        "0f05"            # syscall
        "48c7c03c000000"  # mov rax, 60
        "4831ff"          # xor rdi, rdi
        "0f05"            # syscall
        "4f4b0a"          # "OK\n"
    ) + (b"\x90" * extra_pad)
    return wrap_code_as_elf64(code, vaddr=0x400000, p_flags=PF_R | PF_X)


class _StubSession(SandboxSession):
    def __init__(self, handler):
        self._handler = handler

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None) -> SandboxResult:
        return self._handler(code, stdin, timeout, language)

    def write_file(self, path: str, content: str) -> None:
        return None

    def read_file(self, path: str) -> str | None:
        return None

    def list_files(self) -> list[str]:
        return []


class _StubSandbox(SandboxExecutor):
    isolated = True

    def __init__(self, handler):
        self._handler = handler
        self.calls = 0

    def open_session(self) -> SandboxSession:
        return _StubSession(self._run)

    def _run(self, code, stdin, timeout, language) -> SandboxResult:
        self.calls += 1
        return self._handler(code, stdin, timeout, language)


class BinaryWritingEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pub_tests = [_b64_test(b"", b"OK\n", 0), _b64_test(b"x", b"OK\n", 0)]
        self.hid_tests = [
            _b64_test(b"1", b"OK\n", 0),
            _b64_test(b"2", b"OK\n", 0),
            _b64_test(b"3", b"OK\n", 0),
            _b64_test(b"4", b"OK\n", 0),
        ]
        self.answer = _make_answer_json(self.pub_tests, self.hid_tests)

    def test_reward_tiers_with_stub_sandbox(self) -> None:
        def mk_env(exec_clean: bool, passed: int, total: int) -> tuple[BinaryWritingEnvironment, _StubSandbox]:
            def handler(code, stdin, timeout, language):
                return SandboxResult(
                    stdout=json.dumps(
                        {
                            "exec_clean": exec_clean,
                            "passed": passed,
                            "total": total,
                            "first_failure": "" if passed == total else "mismatch",
                            "cases": [],
                        }
                    ),
                    returncode=0,
                )

            sb = _StubSandbox(handler)
            return BinaryWritingEnvironment(sandbox=sb), sb

        # 1. Missing delimiters -> 0.0, 0 sandbox calls
        env, sb = mk_env(True, 4, 4)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, ["no delimiters here"], [{}])[0]
        self.assertTrue(step.done)
        self.assertEqual(step.trajectory.total_reward, 0.0)
        self.assertEqual(sb.calls, 0)

        # 2. Bad ELF magic -> 0.0, 0 sandbox calls
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [encode_bytes(b"\x00" * 140)], [{}])[0]
        self.assertEqual(step.trajectory.total_reward, 0.0)
        self.assertEqual(sb.calls, 0)

        # 3. e_entry outside PT_LOAD -> 0.0, 0 sandbox calls
        bad_hdr = bytearray(build_minimal_elf64_header(entry=0x400078, filesz=140))
        struct.pack_into("<Q", bad_hdr, 24, 0x500000)
        bad_entry_elf = bytes(bad_hdr) + (b"\x90" * 20)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [encode_bytes(bad_entry_elf)], [{}])[0]
        self.assertEqual(step.trajectory.total_reward, 0.0)
        self.assertEqual(sb.calls, 0)

        valid_tok = encode_bytes(_valid_exit0_elf())

        # 4. Valid ELF + fatal signal/timeout -> 0.10
        env, sb = mk_env(False, 0, 4)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [valid_tok], [{}])[0]
        self.assertAlmostEqual(step.trajectory.total_reward, 0.10, places=6)
        self.assertEqual(sb.calls, 1)

        # 5. Valid ELF + clean exec, 0/4 pass -> 0.20
        env, _ = mk_env(True, 0, 4)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [valid_tok], [{}])[0]
        self.assertAlmostEqual(step.trajectory.total_reward, 0.20, places=6)

        # 6. Partial 2/4 pass -> 0.55
        env, _ = mk_env(True, 2, 4)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [valid_tok], [{}])[0]
        self.assertAlmostEqual(step.trajectory.total_reward, 0.55, places=6)

        # 7. 4/4 pass > 1500B -> 0.90 (no compactness bonus)
        oversize_tok = encode_bytes(_valid_exit0_elf(extra_pad=1500))
        env, _ = mk_env(True, 4, 4)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [oversize_tok], [{}])[0]
        self.assertAlmostEqual(step.trajectory.total_reward, 0.90, places=6)

        # 8. 4/4 pass <= 1500B -> 1.00 + full metrics
        env, _ = mk_env(True, 4, 4)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer, "origin": "procedural", "difficulty": "medium"}])
        step = env.step(ids, [valid_tok], [{}])[0]
        self.assertAlmostEqual(step.trajectory.total_reward, 1.00, places=6)
        metrics = env.rollout_metrics(step.trajectory)
        self.assertEqual(metrics[SOLVE_RATE_KEY], 1.0)
        self.assertEqual(metrics["outcome/valid_format"], 1.0)
        self.assertEqual(metrics["outcome/valid_elf64"], 1.0)
        self.assertEqual(metrics["outcome/exec_clean"], 1.0)
        self.assertEqual(metrics["outcome/pass_frac"], 1.0)
        self.assertEqual(metrics["outcome/compact_pass"], 1.0)
        self.assertGreater(metrics["outcome/elf_bytes"], 120.0)

    def test_sandbox_infra_error_marks_episode_invalid(self) -> None:
        sb = _StubSandbox(lambda *args: SandboxResult(error="modal sandbox lost"))
        env = BinaryWritingEnvironment(sandbox=sb)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [encode_bytes(_valid_exit0_elf())], [{}])[0]
        self.assertTrue(step.done)
        self.assertTrue(step.trajectory.info.get(EPISODE_INVALID_KEY))
        self.assertEqual(step.trajectory.total_reward, 0.0)

    def test_turn_recovery_cutoff_and_empty(self) -> None:
        sb = _StubSandbox(lambda *args: SandboxResult(stdout="ok", returncode=0))
        env = BinaryWritingEnvironment(sandbox=sb)

        # Engine cutoff
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, [encode_bytes(_valid_exit0_elf())], [{"finish_reason": "length"}])[0]
        self.assertTrue(step.done)
        self.assertTrue(step.truncated)
        self.assertTrue(step.trajectory.last_assistant_message().untrainable)
        self.assertEqual(step.trajectory.total_reward, 0.0)
        self.assertEqual(sb.calls, 0)

        # Empty action
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step = env.step(ids, ["   "], [{}])[0]
        self.assertTrue(step.done)
        self.assertTrue(step.truncated)
        self.assertTrue(step.trajectory.last_assistant_message().untrainable)
        self.assertEqual(step.trajectory.total_reward, 0.0)
        self.assertEqual(sb.calls, 0)

    def test_cloudpickle_roundtrip_and_multiturn_extension(self) -> None:
        spec = resolve_environment("binary_writing")
        restored = cloudpickle.loads(cloudpickle.dumps(spec))
        env = build_environment(
            restored,
            EnvironmentConfig(
                environment_type="binary_writing",
                max_turns=3,
                environment_kwargs={
                    "feedback_on_public_tests": True,
                    "stop_on_public_pass": True,
                    "sandbox_backend": "local",
                },
            ).to_env_config(),
        )

        # Turn 1 fails public tests, Turn 2 passes public tests -> immediate hidden grading & early exit.
        call_idx = {"n": 0}

        def handler_recover(code, stdin, timeout, language):
            call_idx["n"] += 1
            tests = json.loads(stdin)["tests"]
            if call_idx["n"] == 1:
                return SandboxResult(
                    stdout=json.dumps(
                        {
                            "exec_clean": True,
                            "passed": 0,
                            "total": len(tests),
                            "first_failure": "test[0] mismatch: got rc=1 stdout=b'', expected rc=0 stdout=b'OK\\n'",
                            "cases": [
                                {
                                    "idx": 0,
                                    "ok": False,
                                    "stdin_repr": "b'abc'",
                                    "signal": None,
                                    "signal_name": None,
                                    "exit_code": 1,
                                    "expected_rc": 0,
                                    "stdout_repr": "b''",
                                    "expected_repr": "b'OK\\n'",
                                }
                            ],
                        }
                    ),
                    returncode=0,
                )
            return SandboxResult(
                stdout=json.dumps(
                    {
                        "exec_clean": True,
                        "passed": len(tests),
                        "total": len(tests),
                        "first_failure": "",
                        "cases": [],
                    }
                ),
                returncode=0,
            )

        env.sandbox = _StubSandbox(handler_recover)
        tok = encode_bytes(_valid_exit0_elf())
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step1 = env.step(ids, [tok], [{}])[0]
        self.assertFalse(step1.done)
        self.assertEqual(step1.trajectory.messages[-1].role, "user")
        fb = step1.trajectory.messages[-1].content
        self.assertIn("Public sample test execution result", fb)
        self.assertIn("failed_cases", fb)
        self.assertIn("b'abc'", fb)
        self.assertIn("expected_stdout", fb)

        step2 = env.step(ids, [tok], [{}])[0]
        self.assertTrue(step2.done)
        self.assertAlmostEqual(step2.trajectory.total_reward, 1.0, places=6)
        m_recover = env.rollout_metrics(step2.trajectory)
        self.assertEqual(m_recover["outcome/early_exit"], 1.0)
        self.assertEqual(m_recover["outcome/recovered_after_feedback"], 1.0)
        self.assertEqual(m_recover["outcome/turns_used"], 2.0)
        self.assertEqual(m_recover["outcome/turn1_public_pass_all"], 0.0)
        self.assertEqual(m_recover["outcome/public_pass_all"], 1.0)

        # Turn 1 passes all public tests with stop_on_public_pass=True -> immediate early exit on Turn 1.
        call_idx["n"] = 0

        def handler_pass_all(code, stdin, timeout, language):
            tests = json.loads(stdin)["tests"]
            return SandboxResult(
                stdout=json.dumps(
                    {
                        "exec_clean": True,
                        "passed": len(tests),
                        "total": len(tests),
                        "first_failure": "",
                        "cases": [],
                    }
                ),
                returncode=0,
            )

        env.sandbox = _StubSandbox(handler_pass_all)
        ids, _ = env.reset(["Spec"], [{"answer": self.answer}])
        step_t1 = env.step(ids, [tok], [{}])[0]
        self.assertTrue(step_t1.done)
        self.assertAlmostEqual(step_t1.trajectory.total_reward, 1.0, places=6)
        m_t1 = env.rollout_metrics(step_t1.trajectory)
        self.assertEqual(m_t1["outcome/early_exit"], 1.0)
        self.assertEqual(m_t1["outcome/turn1_public_pass_all"], 1.0)
        self.assertEqual(m_t1["outcome/recovered_after_feedback"], 0.0)
        self.assertEqual(m_t1["outcome/turns_used"], 1.0)

        # stop_on_public_pass=False continues even when Turn 1 passes all public tests.
        env_no_early = BinaryWritingEnvironment(
            max_turns=2,
            feedback_on_public_tests=True,
            stop_on_public_pass=False,
            sandbox=_StubSandbox(handler_pass_all),
        )
        ids, _ = env_no_early.reset(["Spec"], [{"answer": self.answer}])
        s1 = env_no_early.step(ids, [tok], [{}])[0]
        self.assertFalse(s1.done)
        s2 = env_no_early.step(ids, [tok], [{}])[0]
        self.assertTrue(s2.done)
        self.assertEqual(env_no_early.rollout_metrics(s2.trajectory)["outcome/early_exit"], 0.0)

        # last_turn=True on Turn 1 (max_turns=3) immediately grades hidden_tests instead of truncating.
        env_last = BinaryWritingEnvironment(
            max_turns=3,
            feedback_on_public_tests=True,
            stop_on_public_pass=True,
            sandbox=_StubSandbox(handler_pass_all),
        )
        ids, _ = env_last.reset(["Spec"], [{"answer": self.answer}])
        s_last = env_last.step(ids, [tok], [{"last_turn": True}])[0]
        self.assertTrue(s_last.done)
        self.assertFalse(s_last.truncated)
        self.assertAlmostEqual(s_last.trajectory.total_reward, 1.0, places=6)

    @unittest.skipUnless(
        os.environ.get("RUN_MODAL_SANDBOX_TESTS") == "1",
        "Set RUN_MODAL_SANDBOX_TESTS=1 to run live Modal Sandbox integration tests",
    )
    def test_live_modal_sandbox_execution(self) -> None:
        env = BinaryWritingEnvironment(
            sandbox_backend="modal",
            sandbox_options={
                "app_name": "halo-binary-sandbox",
                "cpu": 2.0,
                "memory_mb": 4096,
                "max_concurrency": 2,
                "memory_limit_mb": 512,
                "compile_memory_limit_mb": 512,
            },
        )
        try:
            env.verify_backend()

            # 1. Passing ELF64 -> 1.0
            pass_tok = encode_bytes(_valid_exit0_elf())
            ids, _ = env.reset(["Write OK"], [{"answer": self.answer}])
            step_pass = env.step(ids, [pass_tok], [{}])[0]
            self.assertAlmostEqual(
                step_pass.trajectory.total_reward,
                1.0,
                places=6,
                msg=f"eval_result={step_pass.trajectory.info.get('_eval_result')} binary_eval={step_pass.trajectory.info.get('binary_eval')}",
            )
            self.assertEqual(env.rollout_metrics(step_pass.trajectory)[SOLVE_RATE_KEY], 1.0)

            # 2. Crashing ELF64 (ud2 -> SIGILL) -> 0.10
            crash_elf = wrap_code_as_elf64(b"\x0f\x0b", vaddr=0x400000, p_flags=PF_R | PF_X)
            ids, _ = env.reset(["Write OK"], [{"answer": self.answer}])
            step_crash = env.step(ids, [encode_bytes(crash_elf)], [{}])[0]
            self.assertAlmostEqual(step_crash.trajectory.total_reward, 0.10, places=6)
            self.assertIn("SIGILL", step_crash.trajectory.info["binary_eval"]["first_failure"])

            # 3. Live multi-turn feedback for crashing ELF64 includes SIGILL (4) and stdin_repr
            mt_env = BinaryWritingEnvironment(
                max_turns=2,
                feedback_on_public_tests=True,
                stop_on_public_pass=True,
                sandbox=env.sandbox,
            )
            mt_ids, _ = mt_env.reset(["Write OK"], [{"answer": self.answer}])
            mt_step1 = mt_env.step(mt_ids, [encode_bytes(crash_elf)], [{}])[0]
            self.assertFalse(mt_step1.done)
            fb = mt_step1.trajectory.messages[-1].content
            self.assertIn("SIGILL (4)", fb)
            self.assertIn("failed_cases", fb)
            self.assertIn("stdin", fb)

            # 3. Clean wrong-output ELF64 (exit 1) -> 0.20
            wrong_elf = wrap_code_as_elf64(
                b"\xbf\x01\x00\x00\x00\xb8\x3c\x00\x00\x00\x0f\x05",
                vaddr=0x400000,
                p_flags=PF_R | PF_X,
            )
            ids, _ = env.reset(["Write OK"], [{"answer": self.answer}])
            step_wrong = env.step(ids, [encode_bytes(wrong_elf)], [{}])[0]
            self.assertAlmostEqual(step_wrong.trajectory.total_reward, 0.20, places=6)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
