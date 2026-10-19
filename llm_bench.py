#!/usr/bin/env python3
"""
llm_bench.py — tool-agnostic LLM benchmark via the OpenAI-compatible Chat API.

Reproduces the two llama-bench test families over any OpenAI-compatible
endpoint (NInfer, llama.cpp llama-server, vLLM, ...):

  pp<size>   prompt processing: cold prefill of exactly `size` tokens.
             t/s = prompt_tokens / time-to-first-token (TTFT).
  tg<n>      token generation: generate n tokens from a short prompt.
             t/s = n / (t_last_token - t_first_token)  (decode time only).

Methodology notes (read before comparing with real llama-bench numbers):
  * Prompt length is calibrated against the SERVER's own tokenizer using
    usage.prompt_tokens from short probe requests (max_tokens=1, unstreamed).
    The actual token count of every measured run is taken from the response
    `usage`, so results are exact per run.
  * llama-bench builds the raw prompt without a chat template; this tool
    sends chat messages, so prompt_tokens includes the template overhead
    (~10-15 tokens for Qwen3). At pp2048 that is ~0.5%; negligible at 16k+.
  * Each pp run is salted with a different word at the front of the prompt
    so prefix caches (e.g. NInfer's aggressive cache) CANNOT serve the run:
    a full cold prefill is forced. usage.prompt_tokens_details.cached_tokens
    is checked and reported; if a run comes back cached, it is invalidated
    with a fresh salt and repeated (max 3 times).
  * The pp TTFT includes one generated token (max_tokens=1); at typical
    decode speeds that is a few ms, i.e. noise on a 2048-tok prefill.
  * tg decodes are measured from the first to the last token, i.e. n-1
    inter-token intervals; bias vs llama-bench is ~1/n (+0.8% at tg128).
  * Thinking: by default sent with thinking OFF (chat_template_kwargs
    enable_thinking=false) so tg numbers are comparable with llama-bench,
    which never sees reasoning tokens. --thinking on measures the thinking
    path (Qwen3.x hybrid models); on NInfer the per-request opt-in works.
  * Sampling: default temperature 0 (greedy), like llama-bench's default.
    Sampling does not change t/s materially, but greedy is the reference.
  * The endpoint must be idle: these engines are C=1 by default, so live
    traffic contends with the benchmark (and vice versa).
  * tg prompt: a fixed essay prompt that reliably generates past the target
    length under greedy sampling. A *repetitive* filler prompt must not be
    used for tg: spec-decoding engines (NInfer DFlash2) accept drafts at
    ~100% on repeated text, inflating tg ~4-7x vs normal prose (measured:
    916 t/s on repetition vs ~150-230 t/s on prose, same model/hardware).
  * Cross-check: when the server provides its `timings` response extension
    (NInfer, llama.cpp), the server-side t/s is reported next to the
    client-side wire measurement; large divergence indicates network or
    client-side delay rather than engine slowness.

The filler prompt (pp tests) is a fixed repeated sentence. llama-bench's
built-in filler text is not recoverable from the shipped binary; filler
*content* does not affect prefill throughput, so any fixed text works.

Usage:
  llm_bench.py --url http://localhost:8080/v1 \
      --model my-model \
      -p 2048,8192,16384,32768,65536 -n 128,256 -r 3 \
      --output bench.results.txt

Output format matches the llama-bench results table (model/size/params/
backend/ngl/threads/n_batch/n_ubatch/type_k/type_v/fa/mmap/test/t/s, with
mean ± std in t/s) so runs can be appended to bench.results.txt next to
real llama-bench output. Fields that are not part of the Chat API (size,
params, n_batch, ...) show '–' unless provided via --model-name/--size/
--params/--backend/--ngl/--threads/--n-batch/--n-ubatch/--type-k/--type-v
/--fa/--mmap.

Stdlib only, Python >= 3.8. No third-party dependencies. MIT licensed —
see LICENSE.
"""

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

FILLER_UNIT = "The quick brown fox jumps over the lazy dog. "
# tg prompt: an open-ended essay that reliably generates well past 256 tokens
# under greedy sampling (finish_reason=length at 128/256), with content
# unpredictability typical of real traffic. A *repetitive* filler prompt must
# NOT be used for tg: spec-decoding engines (NInfer DFlash2) accept drafts at
# ~100% on repeated text, inflating tg by ~4-7x vs normal prose.
TG_PROMPT = ("Write a detailed 400-word essay about the history of lighthouses. "
             "Cover their origins, notable examples, and modern automation.")
SALT_WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
    "xray", "yankee", "zulu",
]


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------

class ApiError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


def http_post(url, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode("utf-8", "replace"))
    except urllib.error.URLError as e:
        raise ApiError(0, str(e.reason))


def parse_sse(raw):
    """Yield parsed JSON objects from an SSE stream, LAZILY for file-like
    input (timestamps must reflect real arrival times)."""
    if isinstance(raw, str):
        lines = raw.splitlines()
    else:
        lines = (ln.decode("utf-8", "replace") for ln in raw)
    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


# --------------------------------------------------------------------------
# Request builders / measurement primitives
# --------------------------------------------------------------------------

def make_payload(args, model, messages, max_tokens, stream):
    p = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
        "temperature": args.temp,
    }
    if args.top_p is not None:
        p["top_p"] = args.top_p
    if args.thinking != "auto":
        p["chat_template_kwargs"] = {"enable_thinking": args.thinking == "on"}
    return p


def probe_prompt_tokens(args, url, model, content):
    """Non-streaming max_tokens=1 request; returns usage.prompt_tokens.
    Retries once without chat_template_kwargs if the server rejects it."""
    payload = make_payload(args, model,
                           [{"role": "user", "content": content}], 1, stream=False)
    for attempt in (True, False):
        p = dict(payload)
        if not attempt:
            p.pop("chat_template_kwargs", None)
        status, body = http_post(url, p, args.timeout)
        if status == 400 and "chat_template_kwargs" in body:
            if attempt:
                print(f"  (server rejected chat_template_kwargs; "
                      f"thinking mode = server default)", file=sys.stderr)
                continue
        doc = json.loads(body)
        usage = doc.get("usage") or {}
        return int(usage.get("prompt_tokens", -1))
    raise ApiError(400, "prompt probe failed")


@dataclass
class Run:
    label: str
    target: int
    prompt_tokens: int
    cached_tokens: int
    ttft_s: float
    decode_tps: float
    completion_tokens: int = 0
    total_s: float = 0.0
    server_tps: float = -1.0  # from the server's `timings` extension, if present
    std: float = 0.0          # (legacy) kept for JSON consumers


def _post_json(url, payload, timeout):
    status, body = http_post(url, payload, timeout)
    return json.loads(body)


def _measure_pp_stream(url, payload, timeout):
    """Streaming pp measurement. Returns (prompt_tokens, cached, ttft, total,
    server_tps). Raises ApiError(400) when the stream carries no usage block
    (stream_options unsupported) so the caller can fall back to non-stream."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    usage = None
    timings = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for chunk in parse_sse(r):
                choices = chunk.get("choices") or []
                delta = choices[0].get("delta") if choices else None
                if delta and (delta.get("content") or delta.get("reasoning_content")):
                    if t_first is None:
                        t_first = time.perf_counter()
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise ApiError(getattr(e, "code", 0), str(getattr(e, "reason", e)))
    t_end = time.perf_counter()

    if t_first is None:
        raise ApiError(0, "no tokens received (stream ended without content)")
    if not usage:
        raise ApiError(400, "streaming response carried no usage block; "
                            "server does not support stream_options?")
    prompt_tokens = int(usage.get("prompt_tokens", -1))
    cached = int((usage.get("prompt_tokens_details") or {})
                 .get("cached_tokens", 0))
    server_tps = float(timings.get("prompt_per_second", -1.0)) \
        if isinstance(timings, dict) else -1.0
    return prompt_tokens, cached, t_first - t0, t_end - t0, server_tps


def _measure_pp_nonstream(args, url, model, content):
    """Fallback for servers without streaming usage: non-stream request,
    t/s from the server's timings extension when available, else tokens/wall."""
    payload = make_payload(args, model,
                           [{"role": "user", "content": content}], 1, stream=False)
    t0 = time.perf_counter()
    doc = _post_json(url, payload, args.timeout)
    total = time.perf_counter() - t0
    usage = doc.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", -1))
    if prompt_tokens <= 0:
        raise ApiError(0, "non-stream response carried no usage block")
    cached = int((usage.get("prompt_tokens_details") or {})
                 .get("cached_tokens", 0))
    timings = doc.get("timings") or {}
    server_tps = float(timings.get("prompt_per_second", -1.0)) \
        if isinstance(timings, dict) else -1.0
    tps = server_tps if server_tps > 0 else prompt_tokens / total
    # no TTFT available; report wall (includes one decode token, as the
    # streaming variant does)
    return prompt_tokens, cached, total, total, tps


def measure_pp(args, url, model, content):
    """One measured pp run. t/s = prompt_tokens / TTFT (time to first
    generated token); non-stream fallback when the server lacks streaming
    usage support."""
    payload = make_payload(args, model,
                           [{"role": "user", "content": content}], 1, stream=True)
    payload["stream_options"] = {"include_usage": True}
    try:
        return _measure_pp_stream(url, payload, args.timeout)
    except ApiError as e:
        if e.status == 400:
            print(f"  ({e.body}; using non-stream fallback for pp)",
                  file=sys.stderr)
            return _measure_pp_nonstream(args, url, model, content)
        raise


def _measure_tg_stream(url, payload, timeout):
    """Streaming tg measurement. Returns (completion, tps, ttft, total,
    server_tps). Raises ApiError(400) when the stream carries no usage."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    n_content_chunks = 0
    usage = None
    timings = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for chunk in parse_sse(r):
                choices = chunk.get("choices") or []
                delta = choices[0].get("delta") if choices else None
                if delta and (delta.get("content") or delta.get("reasoning_content")):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n_content_chunks += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise ApiError(getattr(e, "code", 0), str(getattr(e, "reason", e)))
    t_end = time.perf_counter()
    if t_first is None or t_last is None or t_last - t_first < 1e-6:
        raise ApiError(0, "tg run produced fewer than 2 tokens")
    if not usage:
        raise ApiError(400, "streaming response carried no usage block; "
                            "server does not support stream_options?")
    completion = int(usage.get("completion_tokens", n_content_chunks))
    decode = completion / (t_last - t_first)
    server_tps = float(timings.get("predicted_per_second", -1.0)) \
        if isinstance(timings, dict) else -1.0
    return completion, decode, t_first - t0, t_end - t0, server_tps


def _measure_tg_nonstream(args, url, model, n):
    """Fallback tg: non-stream, t/s from the server's timings extension
    (decode-only), else completion/wall (includes prefill, biased low)."""
    payload = make_payload(args, model,
                           [{"role": "user", "content": TG_PROMPT}], n, stream=False)
    t0 = time.perf_counter()
    doc = _post_json(url, payload, args.timeout)
    total = time.perf_counter() - t0
    usage = doc.get("usage") or {}
    completion = int(usage.get("completion_tokens", n))
    timings = doc.get("timings") or {}
    server_tps = float(timings.get("predicted_per_second", -1.0)) \
        if isinstance(timings, dict) else -1.0
    tps = server_tps if server_tps > 0 else completion / total
    prompt_ms = float(timings.get("prompt_ms", 0.0)) if isinstance(timings, dict) else 0.0
    return completion, tps, prompt_ms / 1000.0, total, tps


def measure_tg(args, url, model, n):
    """One measured tg run. t/s = completion / (t_last - t_first); non-stream
    fallback when the server lacks streaming usage support."""
    payload = make_payload(args, model,
                           [{"role": "user", "content": TG_PROMPT}], n, stream=True)
    payload["stream_options"] = {"include_usage": True}
    try:
        return _measure_tg_stream(url, payload, args.timeout)
    except ApiError as e:
        if e.status == 400:
            print(f"  ({e.body}; using non-stream fallback for tg)",
                  file=sys.stderr)
            return _measure_tg_nonstream(args, url, model, n)
        raise


# --------------------------------------------------------------------------
# Prompt construction / calibration
# --------------------------------------------------------------------------

def filler_token_rate(args, url, model):
    """Estimate content tokens per FILLER_UNIT via two usage probes."""
    n_small, n_large = 10, 200
    tok_small = probe_prompt_tokens(
        args, url, model, SALT_WORDS[0] + " " + FILLER_UNIT * n_small)
    tok_large = probe_prompt_tokens(
        args, url, model, SALT_WORDS[1] + " " + FILLER_UNIT * n_large)
    if tok_large <= 0 or tok_small <= 0:
        raise ApiError(0, "prompt token probe returned no usage")
    rate = (tok_large - tok_small) / (n_large - n_small)
    # template + salt overhead
    overhead = tok_small - rate * n_small
    return rate, overhead


def tolerance(p):
    return max(16.0, 0.005 * p)


def run_pp_size(args, url, model, p, rate, overhead):
    """Calibrate + measure all repetitions for one pp size. Returns Runs.

    `units` is the current best estimate of filler units needed for a total
    of p prompt tokens (template overhead + salt + units*rate ≈ p). After
    each measured run the estimate is corrected against the server's actual
    token count, so from run 2 on the target is hit without extra probes.
    """
    runs = []
    units = max(1, int(round((p - overhead) / rate)))
    for i in range(args.runs):
        salt = SALT_WORDS[(i * 7) % len(SALT_WORDS)]
        content = f"{salt} " + FILLER_UNIT * units
        prompt_tokens, cached, ttft, total, server_tps = measure_pp(
            args, url, model, content)

        # cached run? re-salt and retry (prefix cache invalidation)
        attempts = 0
        while cached > 0.05 * prompt_tokens and attempts < 3:
            attempts += 1
            salt = SALT_WORDS[(i * 7 + attempts * 3) % len(SALT_WORDS)]
            content = f"{salt} " + FILLER_UNIT * units
            print(f"  pp{p} run{i+1}: {cached} cached tokens — retrying with "
                  f"fresh salt", file=sys.stderr)
            prompt_tokens, cached, ttft, total, server_tps = measure_pp(
                args, url, model, content)

        # length correction (normally only the first run of a size)
        corrections = 0
        while abs(prompt_tokens - p) > tolerance(p) and corrections < 3:
            corrections += 1
            units = max(1, units + int(round((p - prompt_tokens) / rate)))
            salt = SALT_WORDS[(i * 7 + corrections * 2) % len(SALT_WORDS)]
            content = f"{salt} " + FILLER_UNIT * units
            prompt_tokens, cached, ttft, total, server_tps = measure_pp(
                args, url, model, content)

        tps = prompt_tokens / ttft if ttft > 0 else float("nan")
        runs.append(Run(f"pp{p}", p, prompt_tokens, cached, ttft, tps,
                        1, total, server_tps))
        if i < args.runs - 1:
            time.sleep(args.sleep)
    return runs


def run_tg_size(args, url, model, n):
    runs = []
    for i in range(args.runs):
        completion, tps, ttft, total, server_tps = measure_tg(
            args, url, model, n)
        if completion < n:
            print(f"  tg{n} run{i+1}: model stopped early at "
                  f"{completion}/{n} tokens (EOS)", file=sys.stderr)
        runs.append(Run(f"tg{n}", n, -1, -1, ttft, tps, completion, total,
                        server_tps))
        if i < args.runs - 1:
            time.sleep(args.sleep)
    return runs


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Reporting (llama-bench results-table format)
# --------------------------------------------------------------------------

COLUMNS = [
    # (header, width, align) — column layout/widths match real llama-bench
    # output (see README.md for an example)
    ("model", 30, "<"),
    ("size", 10, ">"),
    ("params", 10, ">"),
    ("backend", 10, "<"),
    ("ngl", 3, ">"),
    ("threads", 7, ">"),
    ("n_batch", 7, ">"),
    ("n_ubatch", 8, ">"),
    ("type_k", 6, ">"),
    ("type_v", 6, ">"),
    ("fa", 2, ">"),
    ("mmap", 4, ">"),
    ("test", 15, ">"),
    ("t/s", 20, ">"),
]


def _fmt_cell(text, width, align):
    text = str(text)
    if align == "<":
        return text.ljust(width)
    return text.rjust(width)


def _build_table_rows(header_cells, rows):
    """Build the llama-bench style table: header, separator, rows."""
    def row(cells):
        out = "|"
        for (name, width, align), cell in zip(COLUMNS, cells):
            out += " " + _fmt_cell(cell, width, align) + " |"
        return out

    sep = "|" + "|".join(
        " " + ("-" * (w - 1) + (":" if a == ">" else "-")) + " "
        for (_, w, a) in COLUMNS) + "|"
    return [row(header_cells), sep] + [row(r) for r in rows]


def render_table(results, cfg):
    """llama-bench-compatible results table: one line per test, mean ± std."""
    header = [name for name, _, _ in COLUMNS]
    base = [
        cfg["model_name"], cfg["size"], cfg["params"], cfg["backend"],
        cfg["ngl"], cfg["threads"], cfg["n_batch"], cfg["n_ubatch"],
        cfg["type_k"], cfg["type_v"], cfg["fa"], cfg["mmap"],
    ]
    groups = {}
    for r in results:
        groups.setdefault(r.label, []).append(r)
    rows = []
    for label, rs in groups.items():
        tps = [r.prompt_tokens / r.ttft_s if r.prompt_tokens >= 0 and r.ttft_s > 0
               else r.decode_tps for r in rs]
        std = statistics.pstdev(tps) if len(tps) > 1 else 0.0
        rows.append(base + [label, f"{statistics.mean(tps):10.2f} ± {std:7.2f}"])
    return "\n".join(_build_table_rows(header, rows))


def print_table(results, cfg, stream=sys.stdout):
    print(file=stream)
    print(render_table(results, cfg), file=stream)
    if cfg["note"]:
        print(f"# note: {cfg['note']}", file=stream)
    print(file=stream)


def summarize(runs):
    """Group results by test label -> stats."""
    groups = {}
    for r in runs:
        groups.setdefault(r.label, []).append(r)
    out = []
    for label in sorted(groups, key=lambda l: (
            l[:2], int("".join(ch for ch in l if ch.isdigit()) or 0))):
        rs = groups[label]
        tps = [r.prompt_tokens / r.ttft_s if r.prompt_tokens >= 0 and r.ttft_s > 0
               else r.decode_tps for r in rs]
        out.append({
            "test": label,
            "target_tokens": rs[0].target,
            "actual_prompt_tokens": [r.prompt_tokens for r in rs],
            "tps_mean": statistics.mean(tps),
            "tps_std": statistics.pstdev(tps) if len(tps) > 1 else 0.0,
            "tps_runs": [round(x, 2) for x in tps],
            "ttft_s_runs": [round(r.ttft_s, 4) for r in rs],
            "cached_tokens_runs": [r.cached_tokens for r in rs],
            "completion_tokens_runs": [r.completion_tokens for r in rs],
            "server_tps_runs": [round(r.server_tps, 2)
                                if r.server_tps > 0 else None
                                for r in rs],
        })
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="llama-bench-compatible benchmark over any "
                    "OpenAI-compatible chat endpoint (pp/tg).")
    ap.add_argument("--url", default="http://localhost:8080/v1",
                    help="OpenAI-compatible base URL "
                         "(default: http://localhost:8080/v1, the llama.cpp "
                         "llama-server convention)")
    ap.add_argument("--model", default=None,
                    help="model id to send; default: first id from /v1/models")
    ap.add_argument("-p", "--prompt-sizes", default="2048,8192,16384,32768,65536",
                    help="comma list of pp prompt sizes (default: 2048,8192,16384,32768,65536)")
    ap.add_argument("-n", "--gen-sizes", default="128,256",
                    help="comma list of tg generation lengths (default: 128,256)")
    ap.add_argument("-r", "--runs", type=int, default=3,
                    help="repetitions per test (default: 3)")
    ap.add_argument("--temp", type=float, default=0.0,
                    help="sampling temperature (default 0 = greedy, like "
                         "llama-bench)")
    ap.add_argument("--top-p", type=float, default=None,
                    help="top-p (default: not sent, server default)")
    ap.add_argument("--thinking", choices=["off", "on", "auto"], default="off",
                    help="thinking mode for Qwen3.x hybrid models "
                         "(default: off = comparable with llama-bench)")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="pause between runs in seconds (default 1.0)")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="per-request timeout in seconds (default 600)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the initial warmup request")
    ap.add_argument("--output", default=None,
                    help="append a results table to this file "
                         "(like bench.results.txt)")
    ap.add_argument("--json", action="store_true",
                    help="also print a JSON summary to stdout")
    # ---- display fields for the llama-bench format table ----
    ap.add_argument("--model-name", default=None,
                    help="display name for the model column (default: "
                         "derived from --model)")
    ap.add_argument("--size", default=None,
                    help="model file size, e.g. ' 14.60 GiB' (default '–')")
    ap.add_argument("--params", default=None,
                    help="model params, e.g. '27.32 B' (default '–')")
    ap.add_argument("--backend", default=None,
                    help="engine/backend name (default: 'OpenAI-API')")
    ap.add_argument("--ngl", default=None, help="ngl column (default '–')")
    ap.add_argument("--threads", default=None,
                    help="threads column (default '–')")
    ap.add_argument("--n-batch", default=None,
                    help="n_batch column (default '–')")
    ap.add_argument("--n-ubatch", default=None,
                    help="n_ubatch column (default '–')")
    ap.add_argument("--type-k", default=None, help="type_k column "
                    "(default '–')")
    ap.add_argument("--type-v", default=None, help="type_v column "
                    "(default '–')")
    ap.add_argument("--fa", default=None, help="fa column (default '–')")
    ap.add_argument("--mmap", default=None, help="mmap column (default '–')")
    ap.add_argument("--note", default=None,
                    help="comment line appended after the table")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

    # resolve model id
    model = args.model
    if not model:
        req = urllib.request.Request(url.replace("/chat/completions", "/models"))
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            doc = json.loads(r.read().decode())
        ids = [m["id"] for m in doc.get("data", [])]
        if not ids:
            sys.exit("error: /v1/models returned no models; pass --model")
        model = ids[0]

    pp_sizes = sorted({int(x) for x in args.prompt_sizes.split(",") if x.strip()})
    tg_sizes = sorted({int(x) for x in args.gen_sizes.split(",") if x.strip()})

    # model display name: basename of the id, without extension
    if args.model_name:
        model_name = args.model_name
    else:
        model_name = os.path.basename(model)
        for ext in (".gguf", ".safetensors", ".bin"):
            if model_name.endswith(ext):
                model_name = model_name[:-len(ext)]
                break
        model_name = model_name[:30]

    cfg = {
        "model_name": model_name,
        "size": args.size or "–",
        "params": args.params or "–",
        "backend": args.backend or "OpenAI-API",
        "ngl": args.ngl or "–",
        "threads": args.threads or "–",
        "n_batch": args.n_batch or "–",
        "n_ubatch": args.n_ubatch or "–",
        "type_k": args.type_k or "–",
        "type_v": args.type_v or "–",
        "fa": args.fa or "–",
        "mmap": args.mmap or "–",
        "note": args.note,
    }

    print(f"api_bench: model={model} url={url}", file=sys.stderr)
    print(f"  pp sizes: {pp_sizes}   tg sizes: {tg_sizes}   runs={args.runs}  "
          f"thinking={args.thinking} temp={args.temp}", file=sys.stderr)

    # ---- calibration ----
    print("calibrating prompt-token rate (2 short probes)...", file=sys.stderr)
    rate, overhead = filler_token_rate(args, url, model)
    print(f"  ~{rate:.2f} tokens per filler unit, template+salt overhead "
          f"~{overhead:.0f} tokens", file=sys.stderr)

    # ---- warmup ----
    if not args.no_warmup:
        print("warming up...", file=sys.stderr)
        try:
            measure_tg(args, url, model, 8)
        except ApiError as e:
            print(f"  warmup failed (continuing): {e}", file=sys.stderr)
        time.sleep(args.sleep)

    results = []
    t_start = time.time()

    for p in pp_sizes:
        print(f"[{time.time()-t_start:7.1f}s] pp{p}: "
              f"{args.runs} run(s)...", file=sys.stderr, end=" ")
        try:
            runs = run_pp_size(args, url, model, p, rate, overhead)
            results.extend(runs)
            tps = [x.prompt_tokens / x.ttft_s for x in runs]
            print(f"done -> {statistics.mean(tps):9.2f} ± "
                  f"{statistics.pstdev(tps) if len(tps) > 1 else 0.0:.2f} t/s "
                  f"(actual tokens: {runs[-1].prompt_tokens}, "
                  f"cached: {runs[-1].cached_tokens})", file=sys.stderr)
        except ApiError as e:
            print(f"FAILED: {e}", file=sys.stderr)

    for n in tg_sizes:
        print(f"[{time.time()-t_start:7.1f}s] tg{n}: "
              f"{args.runs} run(s)...", file=sys.stderr, end=" ")
        try:
            runs = run_tg_size(args, url, model, n)
            results.extend(runs)
            tps = [x.decode_tps for x in runs]
            print(f"done -> {statistics.mean(tps):9.2f} ± "
                  f"{statistics.pstdev(tps) if len(tps) > 1 else 0.0:.2f} t/s "
                  f"({runs[-1].completion_tokens} tokens)", file=sys.stderr)
        except ApiError as e:
            print(f"FAILED: {e}", file=sys.stderr)

    # ---- report ----
    # with --json the human table goes to stderr so stdout stays pure JSON
    if results:
        print_table(results, cfg, sys.stderr if args.json else sys.stdout)
    else:
        print("no successful runs", file=sys.stderr)

    if args.output:
        # match the bench.results.txt convention: build line + table, nothing else
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(f"build: llm_bench.py (OpenAI Chat API) @ {args.url}  "
                    f"({time.strftime('%Y-%m-%d %H:%M:%S')})\n")
            f.write(render_table(results, cfg) + "\n")
        print(f"appended to {args.output}", file=sys.stderr)

    if args.json:
        print(json.dumps({"model": model, "url": args.url,
                          "runs": args.runs, "thinking": args.thinking,
                          "temp": args.temp,
                          "summary": summarize(results)}, indent=2))


if __name__ == "__main__":
    main()
