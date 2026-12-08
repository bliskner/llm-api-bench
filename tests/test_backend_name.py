#!/usr/bin/env python3
"""
test_backend_name.py — unit tests for llm_bench's backend-column resolution:

    explicit -bn/--backend-name  >  --backend  >  self-declaration auto-detect
    (/health `service`, else /v1/models `owned_by`, else BACKEND_REGISTRY)
    >  "unknown"

Run: python3 test_backend_name.py
No network I/O; detection is mocked. Fast (< 2 s).
"""

import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)

import argparse

import llm_bench as lb


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------

def _parse(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--backend", default=None)
    p.add_argument("-bn", "--backend-name", dest="backend_name", default=None)
    return p.parse_args(argv)


class TestCliResolution(unittest.TestCase):
    """Precedence of the explicit flags (auto-detect is handled in main())."""

    def test_backend_flag(self):
        ns = _parse(["--backend", "NInfer"])
        self.assertEqual(ns.backend, "NInfer")
        self.assertIsNone(ns.backend_name)

    def test_backend_name_long_form(self):
        ns = _parse(["--backend-name", "Radiance v1.17"])
        self.assertEqual(ns.backend_name, "Radiance v1.17")

    def test_short_form(self):
        ns = _parse(["-bn", "ROCm-HIP"])
        self.assertEqual(ns.backend_name, "ROCm-HIP")

    def test_flags_are_independent_destinations(self):
        ns = _parse(["--backend", "A", "-bn", "B"])
        self.assertEqual(ns.backend, "A")
        self.assertEqual(ns.backend_name, "B")


# ---------------------------------------------------------------------------
# Auto-detection (detect_backend)
# ---------------------------------------------------------------------------

class TestAutoBackendDetection(unittest.TestCase):
    def test_health_service_used(self):
        with mock.patch.object(lb, "_get_json",
                               return_value={"service": "basalt"}):
            self.assertEqual(lb.detect_backend("http://h:9081"), "basalt")

    def test_owned_by_used_when_no_health_service(self):
        def fake_get(url):
            if url.endswith("/health"):
                return {"status": "ok"}          # no "service"
            if url.endswith("/v1/models"):
                return {"data": [{"id": "qwen4exp", "owned_by": "radiance"}]}
            return None
        with mock.patch.object(lb, "_get_json", side_effect=fake_get):
            self.assertEqual(lb.detect_backend("http://h:8081"), "radiance")

    def test_registry_fingerprint_used_when_silent(self):
        def fake_get(url):
            if url.endswith("/health"):
                return {"status": "ok"}
            if url.endswith("/v1/models"):
                return {"data": [{"id": "x"}]}     # no owned_by
            return None
        registry = [("silent-corp", lambda j: j is not None
                                     and j.get("data", [{}])[0].get("id") == "x")]
        with mock.patch.object(lb, "_get_json", side_effect=fake_get), \
             mock.patch.object(lb, "BACKEND_REGISTRY", registry):
            self.assertEqual(lb.detect_backend("http://h:1234"), "silent-corp")

    def test_silent_endpoint_returns_unknown(self):
        with mock.patch.object(lb, "_get_json", return_value={"status": "ok"}):
            self.assertEqual(lb.detect_backend("http://h:1234"), "unknown")

    def test_unreachable_endpoint_returns_unknown(self):
        with mock.patch.object(lb, "_get_json", return_value=None):
            self.assertEqual(lb.detect_backend("http://dead:1"), "unknown")


# ---------------------------------------------------------------------------
# End-to-end main() integration (all network calls mocked)
# ---------------------------------------------------------------------------

class _Args:
    url = "http://localhost:9/v1"
    model = "mymodel.gguf"
    prompt_sizes = "512"
    gen_sizes = "32"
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
    ngl = None
    threads = None
    n_batch = None
    n_ubatch = None
    type_k = None
    type_v = None
    fa = None
    mmap = None
    note = None
    task_dir = None
    no_task = True


def _run_main(args, detect, stdout=None, stderr=None):
    """Drive lb.main() with an injected args namespace + mocked pipeline."""
    with mock.patch.object(lb.argparse, "ArgumentParser") as ap_cls, \
         mock.patch.object(lb, "detect_backend",
                           return_value=detect) as det, \
         mock.patch.object(lb, "_is_moe", return_value=False), \
         mock.patch.object(lb, "filler_token_rate", return_value=(10.0, 0.0)), \
         mock.patch.object(lb, "run_pp_size",
                           return_value=[lb.Run("pp512", 512, 512, 0, 0.5,
                                                1024.0)]), \
         mock.patch.object(lb, "run_tg_size",
                           return_value=[lb.Run("tg32", 32, -1, -1, 0.1,
                                                128.0)]), \
         mock.patch.object(lb, "run_task_mode", return_value=[]), \
         mock.patch.object(lb.sys, "stdout", stdout or __import__("io").StringIO()) as out, \
         mock.patch.object(lb.sys, "stderr", stderr or __import__("io").StringIO()) as err:
        ap_cls.return_value.parse_args.return_value = args
        try:
            lb.main()
        except SystemExit:
            pass
        return det.called, out.getvalue(), err.getvalue()


def _args(**over):
    a = _Args()
    a.backend = None
    a.backend_name = None
    for k, v in over.items():
        setattr(a, k, v)
    return a


class TestMainBackendColumn(unittest.TestCase):
    def test_explicit_backend_name_beats_detection(self):
        called, out, _ = _run_main(_args(backend_name="Custom B"), "radiance")
        self.assertFalse(called)          # detection skipped when explicit
        self.assertIn("Custom B", out)

    def test_explicit_backend_beats_detection(self):
        called, out, _ = _run_main(_args(backend="Engine X"), "radiance")
        self.assertFalse(called)
        self.assertIn("Engine X", out)

    def test_auto_detection_used_when_no_flags(self):
        called, out, _ = _run_main(_args(), "radiance")
        self.assertTrue(called)
        # backend column is width-10 left-aligned
        self.assertRegex(out, r"\| radiance +\|")

    def test_fallback_to_unknown_on_detect_failure(self):
        called, out, _ = _run_main(_args(), "unknown")
        self.assertTrue(called)
        self.assertIn("unknown", out)

    def test_detection_source_noted_on_stderr(self):
        import io
        err = io.StringIO()
        _, _, err_text = _run_main(_args(), "radiance", stderr=err)
        self.assertIn("backend=radiance", err_text)
        self.assertIn("[discovered]", err_text)

    def test_flag_source_noted_on_stderr(self):
        import io
        err = io.StringIO()
        _, _, err_text = _run_main(_args(backend="Engine X"), "radiance", stderr=err)
        self.assertIn("backend=Engine X", err_text)
        self.assertIn("[flag]", err_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
