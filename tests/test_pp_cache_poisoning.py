#!/usr/bin/env python3
"""
test_pp_cache_poisoning.py — unit test for llm_bench.run_pp_size's guard against
recording a cache-polluted measurement when the fresh-salt retry loop is exhausted
(2026-11-15 bugfix, motivated by a real polluted pp16384 data point observed on
Radiance v1.17.0 / `qwen4exp`).

Regression guard: before the fix, exhausting the 3-attempt re-salting loop while
STILL seeing >5% cached tokens silently recorded the corrupted TTFT as a valid run.
This test proves the function now raises ApiError in exactly that situation, and
that a CLEAN (cache-free) sequence of runs does NOT trip the new guard.

No network I/O: measure_pp itself is mocked; run_pp_size's calibration step is also
mocked to return fixed prompt-token counts so units math stays trivial.
Fast (< 2 s). Run: python3 test_pp_cache_poisoning.py
"""

import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)

import llm_bench as lb


class _Args:
    runs = 3
    sleep = 0.0
    timeout = 5
    thinking = "off"
    temp = 0.0


class TestPpCachePoisoningGuard(unittest.TestCase):
    def setUp(self):
        self.args = _Args()
        # rate/overhead chosen so units math resolves to a stable number without
        # needing the real server token-rate probe
        self.rate = 10.0
        self.overhead = 13.0

    def test_clean_runs_pass_through_unchanged(self):
        responses = [
            (16384, 0, 2.1, 2.2, 7800.0),   # prompt_tokens, cached, ttft, total, server_tps
            (16384, 0, 2.1, 2.2, 7800.0),
            (16384, 0, 2.1, 2.2, 7800.0),
        ]
        it = iter(responses)
        with mock.patch.object(lb, "measure_pp", side_effect=lambda *a, **k: next(it)):
            runs = lb.run_pp_size(self.args, "http://fake.test/v1", "m", 16384,
                                  self.rate, self.overhead)
        self.assertEqual(len(runs), 3)
        self.assertTrue(all(r.cached_tokens == 0 for r in runs))

    def test_exhausted_retries_with_still_cached_tokens_raise_apierror(self):
        # Every call returns a cache-hit (>5% cached) regardless of salt -> all 3
        # retries burn through; must end in an explicit ApiError, not a recorded Run.
        always_polluted = lambda *a, **k: (16384, 8192, 0.05, 0.05, 50000.0)
        with mock.patch.object(lb, "measure_pp", side_effect=always_polluted):
            with self.assertRaises(lb.ApiError) as ctx:
                lb.run_pp_size(self.args, "http://fake.test/v1", "m", 16384,
                               self.rate, self.overhead)
        self.assertIn("cached tokens after", str(ctx.exception))

    def test_one_retry_then_clean_is_fine(self):
        # First attempt polluted, second (retry) clean -> success, no error raised.
        seq = [
            (16384, 8192, 0.05, 0.05, 50000.0),  # initial: polluted
            (16384, 0, 2.1, 2.2, 7800.0),         # retry 1: clean -> done
        ] + [(16384, 0, 2.1, 2.2, 7800.0)] * (self.args.runs - 1)
        it = iter(seq)
        with mock.patch.object(lb, "measure_pp", side_effect=lambda *a, **k: next(it)):
            runs = lb.run_pp_size(self.args, "http://fake.test/v1", "m", 16384,
                                  self.rate, self.overhead)
        self.assertEqual(len(runs), self.args.runs)
        self.assertTrue(all(r.cached_tokens == 0 for r in runs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
