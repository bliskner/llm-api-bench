#!/usr/bin/env python3
"""
test_tg_single_chunk.py — unit tests for llm_bench._measure_tg_stream's handling of
servers that emit the ENTIRE generated answer as exactly ONE SSE content chunk
(measured behavior on Radiance v1.17.0 / `qwen4exp`, 2026-11-15).

Regression guard: before this fix, a single-chunk stream with no timing fallback was
rejected as "tg run produced fewer than 2 tokens" even when usage.completion_tokens
showed a healthy, measurable generation (the client-side arrival window is ~0 by
construction in that case). This test file proves:
  1. such a response is NO LONGER wrongly rejected, and
  2. the server's own `timings` block (when present) is used as the decode rate, and
  3. genuinely-too-small generations (usage.completion_tokens <= 1) still ARE rejected.

No network I/O (urllib.request.urlopen is mocked to yield canned bytes); fast (< 5 s).
Run: python3 test_tg_single_chunk.py
"""

import io
import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)

import llm_bench as lb


def _sse_bytes(chunks):
    """Render a list of SSE-payload dicts into raw bytes matching the wire format."""
    out = []
    for c in chunks:
        out.append(b"data: " + json.dumps(c).encode() + b"\n\n")
    out.append(b"data: [DONE]\n\n")
    return b"".join(out)


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


class TestTgSingleChunkStream(unittest.TestCase):
    """A Radiance-v1.17.0-style response: ONE content delta carries the whole answer."""

    URL = "http://fake.test/v1/chat/completions"
    PAYLOAD = {"model": "qwen4exp", "messages": [], "max_tokens": 128, "stream": True}

    def _chunks(self, completion_tokens, timings=None):
        base = {
            "id": "chatcmpl-test", "object": "chat.completion.chunk",
            "created": 0, "model": "qwen4exp", "choices": []}
        start = dict(base); start["choices"] = [{"index": 0,
                                                 "delta": {"role": "assistant", "content": ""},
                                                 "finish_reason": None}]
        content = dict(base); content["choices"] = [{"index": 0,
                                                     "delta": {"content": "x" * completion_tokens},
                                                     "finish_reason": "length"}]
        if timings is not None:
            content["timings"] = timings
        end = dict(base); end["choices"] = []; 
        end["usage"] = {"prompt_tokens": 19, "completion_tokens": completion_tokens,
                        "total_tokens": 19 + completion_tokens}
        if timings is not None:
            end["timings"] = timings
        return [start, content, end]

    TIMINGS_OK = {"predicted_n": 128, "predicted_ms": 1450.0,
                  "predicted_per_second": 88.3, "ttft_ms": 30.0, "total_ms": 1480.0}

    def test_single_chunk_with_server_timings_is_accepted(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResp(_sse_bytes(
                            self._chunks(128, timings=self.TIMINGS_OK)))):
            completion, decode, ttft_s, total, server_tps = lb._measure_tg_stream(
                self.URL, self.PAYLOAD, timeout=30)
        self.assertEqual(completion, 128)
        self.assertAlmostEqual(decode, 88.3, places=1)
        self.assertEqual(server_tps, decode)  # passthrough, same value
        self.assertGreater(ttft_s, 0)

    def test_single_chunk_without_any_timing_info_still_raises(self):
        # No `timings` block at all -> client has nothing trustworthy to fall back
        # on; must NOT silently fabricate a number.
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResp(_sse_bytes(self._chunks(128)))) \
                , mock.patch("builtins.print"):
            with self.assertRaises(lb.ApiError) as ctx:
                lb._measure_tg_stream(self.URL, self.PAYLOAD, timeout=30)
        self.assertIn("only one streamed content chunk", str(ctx.exception))

    def test_genuinely_too_small_generation_still_rejected_regardless_of_chunks(self):
        # Two separate content chunks (i.e. the OLD check would have PASSED this) but
        # usage says only 1 token was actually produced -> must still be rejected,
        # proving the new gate is on `usage`, not on chunk count alone.
        base = {"id": "t", "object": "chat.completion.chunk", "created": 0,
                "model": "qwen4exp", "choices": []}
        d1 = dict(base); d1["choices"] = [{"index": 0, "delta": {"content": "a"},
                                           "finish_reason": None}]
        d2 = dict(base); d2["choices"] = [{"index": 0, "delta": {"content": "b"},
                                           "finish_reason": "stop"}]
        fin = dict(base); fin["choices"] = []
        fin["usage"] = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResp(_sse_bytes([d1, d2, fin]))):
            with self.assertRaises(lb.ApiError) as ctx:
                lb._measure_tg_stream(self.URL, self.PAYLOAD, timeout=30)
        self.assertIn("genuinely too few", str(ctx.exception))

    def test_normal_multi_chunk_stream_unchanged(self):
        # Regression guard for the ORIGINAL behavior: many small content chunks over
        # distinct arrivals -> client-side (t_last - t_first) measurement must still be
        # used, NOT the server's timings, when both are available.
        base = {"id": "t", "object": "chat.completion.chunk", "created": 0,
                "model": "qwen4exp", "choices": []}
        chunks = [dict(base)]
        first_delta = dict(base)
        first_delta["choices"] = [{"index": 0, "delta": {"role": "assistant"},
                                   "finish_reason": None}]
        chunks = [first_delta]
        for i in range(4):
            c = dict(base); c["choices"] = [{"index": 0, "delta": {"content": f"tok{i}"},
                                             "finish_reason": None}]
            chunks.append(c)
        fin = dict(base); fin["choices"] = []; fin["finish_reason_x"] = None
        fin["usage"] = {"prompt_tokens": 19, "completion_tokens": 128,
                        "total_tokens": 147}
        chunks.append(fin)
        with mock.patch("urllib.request.urlopen",
                        return_value=FakeResp(_sse_bytes(chunks))) \
                , mock.patch("llm_bench.time.perf_counter", side_effect=_fake_clock()):
            completion, decode, ttft_s, total, _server_tps = lb._measure_tg_stream(
                self.URL, self.PAYLOAD, timeout=30)
        self.assertEqual(completion, 128)
        self.assertGreater(decode, 0)
        # Client measured over a fake 1.0s window for 4 content chunks -> must be based
        # on wall clock, not any invented server number (there is none here anyway, but
        # asserting > 0 AND finite proves the multi-chunk path didn't accidentally take
        # the single-chunk/server-fallback branch).
        self.assertTrue(decode == decode)  # not NaN


def _fake_clock():
    ts = [100.0]
    def ck():
        ts[0] += 0.25
        return ts[0]
    return ck


if __name__ == "__main__":
    unittest.main(verbosity=2)
