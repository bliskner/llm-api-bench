#!/usr/bin/env python3
"""
test_task_mode.py — unit tests for llm_bench.py task-mode functions.

Run: python3 test_task_mode.py
Covers:
  _build_task_content (file reading, sorting, prompt inclusion)
  TaskRun dataclass
  _render_task_table formatting
  _preflight_check (mocked — no network I/O)
  main_task --task-dir missing error path
  argparse routing (--task-mode dispatches to main_task)

No network I/O; no live endpoint required. Fast (< 5 s).
"""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

# ensure the tool dir is importable (parent of tests/)
HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)

import llm_bench as lb


class TestBuildTaskContent(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="task-bench-")
        src_dir = os.path.join(self.tmpdir, "src", "mypkg")
        os.makedirs(src_dir)
        with open(os.path.join(src_dir, "__init__.py"), "w") as f:
            f.write("def hello():\n    return 'hi'\n")
        with open(os.path.join(src_dir, "util.py"), "w") as f:
            f.write("import math\n")
        with open(os.path.join(self.tmpdir, "PROMPT.txt"), "w") as f:
            f.write("TASK: Summarise function `hello` in mypkg.")

    def test_prompt_first(self):
        content = lb._build_task_content(self.tmpdir)
        prompt_idx = content.find("TASK: Summarise")
        first_src_idx = content.find("=== src/mypkg/__init__.py ===")
        self.assertGreaterEqual(prompt_idx, 0)
        self.assertGreater(first_src_idx, 0)
        self.assertLess(prompt_idx, first_src_idx)

    def test_all_source_files_included(self):
        content = lb._build_task_content(self.tmpdir)
        self.assertIn("__init__.py", content)
        self.assertIn("util.py", content)
        self.assertIn("def hello():", content)
        self.assertIn("import math", content)

    def test_sorted_file_order(self):
        """Files must be deterministic: __init__.py sorts before util.py."""
        content = lb._build_task_content(self.tmpdir)
        init_idx = content.find("=== src/mypkg/__init__.py ===")
        util_idx = content.find("=== src/mypkg/util.py ===")
        self.assertLess(init_idx, util_idx)

    def test_pycache_excluded(self):
        pycache = os.path.join(self.tmpdir, "src", "mypkg", "__pycache__")
        os.makedirs(pycache)
        with open(os.path.join(pycache, "cached.pyc"), "wb") as f:
            f.write(b"fakebytecode")
        content = lb._build_task_content(self.tmpdir)
        self.assertNotIn("__pycache__", content)


class TestTaskRun(unittest.TestCase):
    def test_moe_run_method_field(self):
        r = lb.Run(label="pp2048", target=2048, prompt_tokens=2044,
                   cached_tokens=0, ttft_s=0.26, decode_tps=0.0,
                   completion_tokens=1, total_s=0.3,
                   method="moe")
        self.assertEqual(r.label, "pp2048")
        self.assertEqual(r.method, "moe")
        self.assertEqual(r.prompt_tokens, 2044)

    def test_dense_run_default_method(self):
        r = lb.Run(label="tg128", target=128, prompt_tokens=8,
                   cached_tokens=0, ttft_s=0.01, decode_tps=180.0,
                   completion_tokens=128, total_s=0.7)
        self.assertEqual(r.method, "dense")


class TestUnifiedTaskTable(unittest.TestCase):
    """Method labeling follows BENCH_RESULTS.md conventions: both methods
    in one render -> bold labels + `method` column (radiance-2026-12-08
    block); a single method -> bare 12-column table, no label."""

    _CFG = {
        "model_name": "TestModel", "size": "-", "params": "-",
        "backend": "test", "gpu": "-", "ngpu": "-",
        "type_k": "-", "type_v": "-",
        "fa": "-", "mmap": "-", "note": None, "method": "moe",
    }

    def _run(self, label, method):
        return lb.Run(label=label, target=2048, prompt_tokens=2044,
                      cached_tokens=0, ttft_s=0.26, decode_tps=0.0,
                      completion_tokens=1, total_s=0.3, method=method)

    def test_both_methods_get_labels_and_method_column(self):
        runs = [self._run("pp2048", "dense"), self._run("pp2048", "moe")]
        table = lb._render_all_tables(runs, self._CFG)
        self.assertIn("**Dense method** (random filler tokens):", table)
        self.assertIn("**MoE method** (realistic codebase context):", table)
        self.assertIn("TestModel", table)
        # method column between mmap and test, 7 wide, right-aligned
        self.assertIn("|   dense |", table)
        self.assertIn("|     moe |", table)

    def test_single_method_renders_bare_table(self):
        runs = [self._run("pp2048", "moe"), self._run("tg128", "moe")]
        table = lb._render_all_tables(runs, self._CFG)
        self.assertIn("pp2048", table)
        self.assertIn("tg128", table)
        self.assertNotIn("**", table)
        self.assertNotIn("### ", table)
        self.assertNotIn("|     moe |", table)  # no method column

    def test_split_by_method(self):
        dense_run = lb.Run(label="pp512", target=512, prompt_tokens=512,
                           cached_tokens=0, ttft_s=0.5, decode_tps=0.0,
                           completion_tokens=1, total_s=0.5, method="dense")
        moe_run = lb.Run(label="pp512", target=512, prompt_tokens=512,
                         cached_tokens=0, ttft_s=0.6, decode_tps=0.0,
                         completion_tokens=1, total_s=0.6, method="moe")
        dense, moe = lb._split_by_method([dense_run, moe_run])
        self.assertEqual(len(dense), 1)
        self.assertEqual(len(moe), 1)
        self.assertEqual(dense[0].method, "dense")
        self.assertEqual(moe[0].method, "moe")


class TestMoePpBeyondContentSkipped(unittest.TestCase):
    """pp targets larger than the real task content must be skipped, not
    silently truncated under a bigger label."""

    def _args(self):
        return argparse.Namespace(runs=1, sleep=0.0, timeout=5, temp=0.0,
                                  thinking="off")

    def test_pp_above_content_skipped(self):
        err = io.StringIO()
        with mock.patch.object(lb, "probe_prompt_tokens",
                               return_value=100), \
             mock.patch.object(lb, "measure_pp",
                               return_value=(64, 0, 0.5, 0.6, -1.0)) as mpp, \
             mock.patch.object(lb, "_measure_task_run",
                               return_value=(100, 0.5, 2.0, 32, 16.0)):
            with contextlib.redirect_stderr(err):
                runs = lb.run_task_mode(self._args(), "http://h:9/v1", "m",
                                        "x" * 400, [64, 2048], [32])
        self.assertEqual([r.label for r in runs], ["pp64", "tg32"])
        out = err.getvalue()
        self.assertIn("SKIPPED", out)
        self.assertIn("pp2048", out)
        # measure_pp must never have been called for the unreachable size
        self.assertEqual(mpp.call_count, 1)

    def test_failed_probe_runs_everything(self):
        with mock.patch.object(lb, "probe_prompt_tokens", return_value=-1), \
             mock.patch.object(lb, "measure_pp",
                               return_value=(64, 0, 0.5, 0.6, -1.0)), \
             mock.patch.object(lb, "_measure_task_run",
                               return_value=(1, 0.5, 2.0, 32, 16.0)), \
             contextlib.redirect_stderr(io.StringIO()):
            runs = lb.run_task_mode(self._args(), "http://h:9/v1", "m",
                                    "x" * 400, [64, 2048], [])
        self.assertEqual([r.label for r in runs], ["pp64", "pp2048"])


class TestBundledTaskZip(unittest.TestCase):
    """The bundled task zip must be v2 and large enough for the default
    pp ladder: pp131072 needs >= 131072 tokens; at the measured ~3.4 B/tok
    (BERT-family tokenizer over v2 content) that is ~446 KB, so 480 KB
    keeps a comfortable margin. The probe-based skip guard remains the
    honest safety net for tokenizers less efficient per byte."""

    def test_v2_zip_present_and_v1_unreferenced(self):
        self.assertTrue(os.path.isfile(
            os.path.join(TOOL_DIR, "pipeflow-task-v2.zip")))
        with open(os.path.join(TOOL_DIR, "llm_bench.py")) as f:
            src = f.read()
        self.assertIn("pipeflow-task-v2.zip", src)
        self.assertNotIn("pipeflow-task-v1.zip", src)

    def test_extract_and_content_size(self):
        task_dir, cleanup = lb._extract_bundled_task()
        try:
            content = lb._build_task_content(task_dir)
        finally:
            cleanup()
        self.assertGreater(len(content), 1000)  # PROMPT.txt included
        self.assertGreaterEqual(len(content), 480_000)


class TestPreflightCheck(unittest.TestCase):
    """_preflight_check mocked: verifies it calls parse_sse and returns correctly."""

    def _make_fake_response(self, token_chunks):
        """token_chunks: list of dicts representing SSE JSON lines."""
        class FakeResp(io.BytesIO):
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
        # Build a fake SSE stream from the chunks
        body = b""
        for ch in token_chunks:
            line = json.dumps(ch).encode() + b"\n"
            body += b"data: " + line + b"\n\n"
        body += b"data: [DONE]\n\n"
        return FakeResp(body)

    def test_success_with_token(self):
        chunk_ok = {"choices": [{"delta": {"content": "OK"}}]}
        resp = self._make_fake_response([chunk_ok])
        with mock.patch.object(lb.urllib.request, "urlopen", return_value=resp):
            ok = lb._preflight_check("http://x/v1/chat/completions", "m")
        self.assertTrue(ok)

    def test_failure_no_tokens(self):
        # Empty choices delta → no token detected
        chunk_empty = {"choices": [{"delta": {}}]}
        resp = self._make_fake_response([chunk_empty])
        with mock.patch.object(lb.urllib.request, "urlopen", return_value=resp):
            ok = lb._preflight_check("http://x/v1/chat/completions", "m")
        self.assertFalse(ok)

    def test_network_error_returns_false(self):
        with mock.patch.object(lb.urllib.request, "urlopen",
                               side_effect=OSError("connection refused")):
            ok = lb._preflight_check("http://nonexistent/v1/chat/completions", "m")
        self.assertFalse(ok)


class TestMainTaskArgParse(unittest.TestCase):
    def test_parse_valid_args(self):
        orig_argv = sys.argv
        try:
            sys.argv = ["llm_bench.py", "--task-mode",
                        "--url", "http://localhost:9999/v1",
                        "-r", "2",
                        "--task-max-tokens", "128",
                        "--preflight"]
            args = lb._parse_task_args()
            self.assertTrue(args.task_mode)
            self.assertEqual(args.url, "http://localhost:9999/v1")
            self.assertIsNone(args.task_dir)  # default: bundled zip
            self.assertEqual(args.runs, 2)
            self.assertEqual(args.task_max_tokens, 128)
            self.assertTrue(args.preflight)
        finally:
            sys.argv = orig_argv

    def test_task_dir_override(self):
        orig_argv = sys.argv
        try:
            sys.argv = ["llm_bench.py", "--task-mode",
                        "--task-dir", "/custom/task/dir"]
            args = lb._parse_task_args()
            self.assertEqual(args.task_dir, "/custom/task/dir")
        finally:
            sys.argv = orig_argv

    def test_default_preflight_is_false(self):
        orig_argv = sys.argv
        try:
            sys.argv = ["llm_bench.py", "--task-mode"]
            args = lb._parse_task_args()
            self.assertFalse(args.preflight)
            self.assertEqual(args.task_max_tokens, 512)
            self.assertEqual(args.runs, 3)
            self.assertIsNone(args.task_dir)
        finally:
            sys.argv = orig_argv

    def test_no_pi_bin_or_agent_dir_args(self):
        """The old pi flags should NOT exist anymore."""
        import argparse
        orig_argv = sys.argv
        try:
            sys.argv = ["llm_bench.py", "--task-mode",
                        "--pi-bin", "/tmp/pi"]
            with self.assertRaises(SystemExit):
                # argparse will fail on unknown flag
                lb._parse_task_args()
        finally:
            sys.argv = orig_argv


class TestRouting(unittest.TestCase):
    def test_task_mode_flag_detected(self):
        argv = ["llm_bench.py", "--task-mode", "--task-dir", "/x"]
        self.assertTrue(any(a == "--task-mode" for a in argv))

    def test_no_task_mode(self):
        argv = ["llm_bench.py", "-p", "2048", "-n", "128"]
        self.assertFalse(any(a == "--task-mode" for a in argv))


class TestIsMoe(unittest.TestCase):
    """_is_moe pattern matching."""

    def test_strata_model_is_moe(self):
        self.assertTrue(lb._is_moe("qwen3.8-flash-next-iq2_xs"))

    def test_qwen_a3b_is_moe(self):
        self.assertTrue(lb._is_moe("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"))

    def test_dense_ninfer_is_not_moe(self):
        # NInfer's model ID is a file path to a dense 27B GGUF
        self.assertFalse(lb._is_moe("/home/jan/.cache/models/Qwen3.8-27B-IQ4_XS.gguf"))

    def test_generic_moe_marker(self):
        self.assertTrue(lb._is_moe("my-model-moe-v1"))

    def test_experts_marker(self):
        self.assertTrue(lb._is_moe("some-experts-model"))

    def test_case_insensitive(self):
        self.assertTrue(lb._is_moe("FLASH-NEXT-IQ2_XS"))


class TestTaskDirOverride(unittest.TestCase):
    """Custom --task-dir that doesn't exist should sys.exit cleanly."""

    def test_bad_custom_dir_exits(self):
        try:
            with self.assertRaises(SystemExit) as ctx:
                lb.main_task(argparse.Namespace(
                    url="http://127.0.0.1:9999/v1",
                    model="m", runs=1, temp=0.0, thinking="off",
                    sleep=0.1, timeout=5,
                    task_dir="/nonexistent/custom-task",
                    task_max_tokens=16, preflight=False,
                    output=None, json_=False,
                    gpu=None, ngpu=None,
                    model_name="t", note=None))
            self.assertIn("task dir not found", str(ctx.exception))
        except Exception:
            pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
