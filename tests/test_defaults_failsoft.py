#!/usr/bin/env python3
"""
test_defaults_failsoft.py — unit tests for:

  1. the default -p ladder (2048..131072, agent-scale prefill points), and
  2. fail-soft behavior when a single test size times out (TimeoutError is
     an OSError, not an ApiError/URLError — it must not kill the whole run).

Run: python3 test_defaults_failsoft.py
No network I/O; everything is mocked. Fast (< 5 s).
"""

import argparse
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
TOOL = os.path.join(TOOL_DIR, "llm_bench.py")
sys.path.insert(0, TOOL_DIR)

import llm_bench as lb

NEW_LADDER = "2048,8192,16384,32768,65536,131072"


class TestDefaultPromptSizes(unittest.TestCase):
    def test_help_shows_new_default_ladder(self):
        env = dict(os.environ, COLUMNS="200")  # keep argparse from wrapping
        r = subprocess.run([sys.executable, TOOL, "--help"],
                           capture_output=True, text=True, timeout=30, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        flat = " ".join(r.stdout.split())
        self.assertIn(NEW_LADDER, flat)

    def test_old_default_no_longer_documented(self):
        env = dict(os.environ, COLUMNS="200")
        r = subprocess.run([sys.executable, TOOL, "--help"],
                           capture_output=True, text=True, timeout=30, env=env)
        flat = " ".join(r.stdout.split())
        self.assertNotIn("2048,4096,8192", flat)


class _Args:
    """Minimal args namespace mirroring main()'s parser defaults."""
    url = "http://localhost:9/v1"
    model = "mymodel.gguf"
    prompt_sizes = "512,131072"
    gen_sizes = "32,512"
    runs = 1
    temp = 0.0
    top_p = None
    thinking = "off"
    sleep = 0.0
    timeout = 5
    no_warmup = True
    output = None
    json = False
    task_max_tokens = 512
    model_name = None
    size = None
    params = None
    backend = None
    backend_name = None
    gpu = None
    ngpu = None
    type_k = None
    type_v = None
    fa = None
    mmap = None
    note = None
    task_dir = None
    no_task = True


def _run_main(args, pp_side_effect, tg_side_effect=None, stdout=None,
              stderr=None):
    """Drive lb.main() with mocked pipeline; pp/tg runners use side effects."""
    out, err = stdout or io.StringIO(), stderr or io.StringIO()
    with mock.patch.object(lb.argparse, "ArgumentParser") as ap_cls, \
         mock.patch.object(lb, "detect_backend", return_value="radiance"), \
         mock.patch.object(lb, "_is_moe", return_value=False), \
         mock.patch.object(lb, "filler_token_rate", return_value=(10.0, 0.0)), \
         mock.patch.object(lb, "run_pp_size", side_effect=pp_side_effect), \
         mock.patch.object(lb, "run_tg_size",
                           side_effect=tg_side_effect
                           or (lambda *a, **k: [lb.Run("tg32", 32, -1, -1,
                                                       0.1, 128.0)])), \
         mock.patch.object(lb, "run_task_mode", return_value=[]), \
         mock.patch.object(lb.sys, "stdout", out), \
         mock.patch.object(lb.sys, "stderr", err):
        ap_cls.return_value.parse_args.return_value = args
        try:
            lb.main()
        except SystemExit:
            pass
    return out.getvalue(), err.getvalue()


def _pp_ok(args, url, model, p, rate, overhead):
    return [lb.Run(f"pp{p}", p, p, 0, 0.5, 1024.0)]


class TestFailSoftTimeouts(unittest.TestCase):
    def test_pp_timeout_skips_size_and_continues(self):
        """A timed-out pp size (socket TimeoutError, empty message) must be
        reported as FAILED and the bench must continue with other sizes."""
        def side_effect(args, url, model, p, rate, overhead):
            if p == 131072:
                raise TimeoutError()  # empty message, like a socket timeout
            return _pp_ok(args, url, model, p, rate, overhead)

        out, err = _run_main(_Args(), side_effect)
        self.assertIn("FAILED: TimeoutError", err)   # empty msg -> type name
        self.assertIn("pp512", out)                  # other size survived
        self.assertNotIn("pp131072", out)             # failed size not in table

    def test_tg_timeout_skips_size_and_continues(self):
        def tg_side_effect(args, url, model, n):
            if n == 512:
                raise TimeoutError("timed out")
            return [lb.Run("tg32", 32, -1, -1, 0.1, 128.0)]

        out, err = _run_main(_Args(), _pp_ok, tg_side_effect)
        self.assertIn("FAILED: timed out", err)
        self.assertIn("tg32", out)
        self.assertNotIn("tg512", out)

    def test_apierror_still_reported(self):
        """Pre-existing behavior unchanged: ApiError -> FAILED with message."""
        def side_effect(args, url, model, p, rate, overhead):
            if p == 131072:
                raise lb.ApiError(400, "context length exceeded")
            return _pp_ok(args, url, model, p, rate, overhead)

        _, err = _run_main(_Args(), side_effect)
        # _err_str() prefixes HTTP errors with "HTTP <code>: "
        self.assertIn("FAILED: HTTP 400: context length exceeded", err)


class _TaskArgs:
    runs = 1
    sleep = 0.0
    temp = 0.0
    thinking = "off"
    timeout = 5


class TestTaskModeFailSoft(unittest.TestCase):
    def test_task_mode_survives_timeout(self):
        err = io.StringIO()
        with mock.patch.object(lb, "probe_prompt_tokens", return_value=100), \
             mock.patch.object(lb, "measure_pp", side_effect=TimeoutError()), \
             mock.patch.object(lb, "_measure_task_run",
                               side_effect=TimeoutError()), \
             mock.patch.object(lb.sys, "stderr", err):
            res = lb.run_task_mode(_TaskArgs(), "http://x/v1", "m",
                                   "content " * 500, [64], [8])
        self.assertEqual(res, [])
        self.assertIn("FAILED: TimeoutError", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)