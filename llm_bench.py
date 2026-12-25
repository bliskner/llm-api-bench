#!/usr/bin/env python3
"""
llm_bench.py — tool-agnostic LLM benchmark via the OpenAI-compatible Chat API.

Reproduces the two llama-bench test families over any OpenAI-compatible
endpoint (Strata, Basalt, NInfer, llama.cpp llama-server, Radiance, vLLM, ...):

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
      -p 2048,8192,16384,32768,65536,131072 -n 128,256 -r 3 \
      --output results.txt

Output format matches the llama-bench results table (model/size/params/
backend/gpu/ngpu/type_k/type_v/fa/mmap/test/t/s, with mean ± std
in t/s) so runs can be appended to a results file next to real llama-bench
output (the curated results document for this repo is BENCH_RESULTS.md).
Native-only llama.cpp columns (ngl, threads, n_batch, n_ubatch) are dropped
— an API endpoint cannot report them. Fields that are not part of the Chat
API (size, params, ...) show '–' unless provided via --model-name/--size/
--params/--backend (or -bn/--backend-name)/--type-k/--type-v/--fa/--mmap/
--gpu/--ngpu. The backend name is auto-discovered from the endpoint's
self-declaration (/health `service`, then /v1/models `owned_by`, then the
BACKEND_REGISTRY — e.g. 'basalt', 'radiance', 'llama.cpp', 'vllm'); pass
--backend or --backend-name to force a specific value.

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


def _get_json(url, timeout=3.0):
    """GET and parse JSON; None on any failure (detection is fail-soft)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url),
                                    timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


# Engines that answer NO self-declaration (no /health "service", no
# /v1/models owned_by) get a fingerprint here instead. Standing order (repo
# AGENTS.md, General Development Practices): bench results must name the REAL
# backend — add an entry when a new silent engine arrives, keyed by the exact
# name the fleet uses. Verified fingerprints only; do not guess.
BACKEND_REGISTRY = [
    # (name, predicate(json_dict_or_None)) — first match wins; keyed on a
    # /v1/models document fetched once per detection.
    # example: ("ninfer", lambda j: ...), once a ninfer fingerprint is observed
]


def _resolve_backend(args):
    """(name, source) — explicit flags win; else probe the endpoint.
    Standing order (repo AGENTS.md): results must name the REAL backend."""
    if getattr(args, "backend_name", None):
        return args.backend_name, "flag"
    if getattr(args, "backend", None):
        return args.backend, "flag"
    base = args.url.rstrip("/")
    for suf in ("/chat/completions", "/v1"):
        if base.endswith(suf):
            base = base[:-len(suf)]
    return detect_backend(base), "discovered"


def detect_backend(base):
    """Honest engine name for the OpenAI-compatible endpoint at *base*.

    1. Self-declared: /health {"service": X} (basalt), else /v1/models
       data[0].owned_by (llama.cpp, vllm, strata/radiance, basalt, ...).
       Self-reporting engines need no code here.
    2. BACKEND_REGISTRY fingerprint for silent engines.
    3. "unknown" — a visible gap in the results file, never a silent wrong label.
    """
    h = _get_json(f"{base}/health")
    if isinstance(h, dict) and isinstance(h.get("service"), str) \
            and h["service"].strip():
        return h["service"].strip()
    m = _get_json(f"{base}/v1/models")
    if isinstance(m, dict):
        for d in m.get("data", []):
            if isinstance(d, dict) and isinstance(d.get("owned_by"), str) \
                    and d["owned_by"].strip():
                return d["owned_by"].strip()
    models_doc = m
    for name, predicate in BACKEND_REGISTRY:
        if predicate(models_doc):
            return name
    return "unknown"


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
    method: str = "dense"     # test methodology: dense (filler) or moe (realistic)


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
        # Servers that stream no token deltas for a max_tokens=1 reply (basalt
        # when the whole budget lands inside a thinking block, which Inkling
        # always emits) still close the stream with the usage chunk: that
        # arrival marks the one generated token, same point in time.
        if usage:
            t_first = t_end
        else:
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
    # NB: some servers (measured on Radiance v1.17.0, `qwen4exp`) emit the ENTIRE
    # generated answer as exactly ONE SSE content chunk — in that case the client-side
    # arrival window can be ~0 even for a long real generation. Trust the server's own
    # `timings` block (present on both llama.cpp and Radiance builds) when it carries a
    # positive predicted_per_second + predicted_ms: fall back to server-reported decode
    # instead of wrongly rejecting the run. Only reject on actual zero/near-zero
    # completion_tokens from `usage`, which is unambiguous regardless of how many chunks
    # the server chose to batch them into.
    def _server_decode():
        if isinstance(timings, dict):
            pps = float(timings.get("predicted_per_second") or 0)
            ms = float(timings.get("predicted_ms") or 0)
            n = float(timings.get("predicted_n") or 0)
            if pps > 0 and ms > 0 and n > 0 and abs(pps - n / (ms / 1000.0)) / pps < 0.05:
                return pps
        return None

    if not usage:
        raise ApiError(400, "streaming response carried no usage block; "
                            "server does not support stream_options?")
    usage_completion = int(usage.get("completion_tokens", n_content_chunks))
    if usage_completion <= 1:
        raise ApiError(0, f"tg run produced {usage_completion} token(s) "
                          "(genuinely too few to measure decode)")
    if t_first is None or t_last is None or t_last - t_first < 1e-6:
        server_decode = _server_decode()
        if server_decode is None:
            raise ApiError(0, "tg run produced only one streamed content chunk "
                              "and the server reported no usable timings "
                              "(cannot measure decode rate client-side)")
        print(f"  (single-chunk stream detected; using server timing "
              f"{server_decode:.1f} t/s instead of client-side measurement)",
              file=sys.stderr)
        completion = usage_completion
        decode = server_decode
        ttft_s = (t_first or t0) - t0
        return completion, decode, ttft_s, t_end - t0, server_decode
    completion = usage_completion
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

        # BUGGUARD (2026-11-15): before this check existed, if the retry loop
        # exhausted all 3 attempts and STILL saw cached tokens, the polluted
        # TTFT (measured against prefix-cache-hit speed, not real prefill)
        # was silently recorded as a valid data point — no warning, straight
        # into the mean/std. Observed consequence on Radiance v1.17.0: pp16384
        # std-dev ballooned to ±1913 t/s from a single such poisoned run in
        # an otherwise-tight ~±80 cluster. Fail loudly instead.
        if cached > 0.05 * prompt_tokens:
            raise ApiError(0,
                           f"pp{p} run{i+1}: still saw {cached}/{prompt_tokens} "
                           f"cached tokens after {attempts} fresh-salt retries; "
                           f"cannot produce a clean cold-prefill measurement for "
                           f"this run (aborting whole bench so no contaminated "
                           f"data point slips into the results table)")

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
    # (header, width, align) — llama-bench-style layout (see README.md for
    # an example), trimmed to fields an API endpoint can report; 'gpu'/'ngpu'
    # are llm_bench.py extensions: gpu = GPU model, ngpu = GPU count (the
    # tensor-parallel/pipeline width of the serving instance). Dense and moe
    # runs render as separate tables (see _render_all_tables); when BOTH
    # methods render together, a `method` column is inserted (md legend /
    # radiance-2026-12-08 convention).
    ("model", 30, "<"),
    ("size", 10, ">"),
    ("params", 10, ">"),
    ("backend", 10, "<"),
    ("gpu", 10, "<"),
    ("ngpu", 4, ">"),
    ("type_k", 6, ">"),
    ("type_v", 6, ">"),
    ("fa", 2, ">"),
    ("mmap", 4, ">"),
    ("test", 15, ">"),
    ("t/s", 20, ">"),
]


def _columns_with_method():
    """COLUMNS with the `method` column inserted between mmap and test —
    the BENCH_RESULTS.md radiance-2026-12-08 convention (and the legend's
    documented column) used when ONE render carries both methods."""
    cols = []
    for col in COLUMNS:
        if col[0] == "test":
            cols.append(("method", 7, ">"))
        cols.append(col)
    return cols


def _fmt_cell(value, width, align):
    if value is None or value == -1:
        text = "–"
    elif isinstance(value, float) and value == int(value) and abs(value) < 1e6:
        text = str(int(value))
    else:
        text = str(value)
    if align == "<":
        return text.ljust(width)
    return text.rjust(width)


def _build_table_rows(header_cells, rows, columns=None):
    """Build the llama-bench style table: header, separator, rows."""
    columns = columns or COLUMNS

    def row(cells):
        out = "|"
        for (name, width, align), cell in zip(columns, cells):
            out += " " + _fmt_cell(cell, width, align) + " |"
        return out

    sep = "|" + "|".join(
        " " + ("-" * (w - 1) + (":" if a == ">" else "-")) + " "
        for (_, w, a) in columns) + "|"
    return [row(header_cells), sep] + [row(r) for r in rows]


def render_table(results, cfg, with_method=False):
    """One results table: header, separator, one line per test with
    `mean ± std` in t/s — the format BENCH_RESULTS.md tables use, so tool
    output pastes into the results doc as-is. Both pp/tg runs and task-mode
    runs produce Run objects so they share this renderer; dense vs moe runs
    are split into separate tables by _render_all_tables."""
    groups = {}
    order = []
    for r in results:
        if r.label not in groups:
            order.append(r.label)
        groups.setdefault(r.label, []).append(r)
    columns = _columns_with_method() if with_method else COLUMNS
    header = [name for name, _, _ in columns]
    rows = []
    for label in order:
        rs = groups[label]
        base_row = [
            cfg["model_name"], cfg["size"], cfg["params"], cfg["backend"],
            cfg["gpu"], cfg["ngpu"],
            cfg["type_k"], cfg["type_v"], cfg["fa"], cfg["mmap"],
        ]
        if with_method:
            base_row.append(getattr(rs[0], "method", "dense"))
        # t/s column meaning depends on test type:
        #   pp*  → prefill rate (prompt_tokens / TTFT)
        #   tg*  → decode rate (decode_tps, the sustained token/s)
        #   cold/warm* (task-mode) → decode rate
        is_prefill_test = label.startswith("pp")
        tps = [(r.prompt_tokens / r.ttft_s
                if is_prefill_test and r.prompt_tokens > 0 and r.ttft_s > 0
                else r.decode_tps) for r in rs]
        std = statistics.pstdev(tps) if len(tps) > 1 else 0.0
        rows.append(base_row + [label, f"{statistics.mean(tps):.2f} ± {std:.2f}"])
    return "\n".join(_build_table_rows(header, rows, columns))


def _split_by_method(results):
    """Split results into (dense_runs, moe_runs) based on run.method."""
    dense, moe = [], []
    for r in results:
        if getattr(r, "method", "dense") == "moe":
            moe.append(r)
        else:
            dense.append(r)
    return dense, moe


def _render_all_tables(results, cfg):
    """Render the results as one or two tables, in the BENCH_RESULTS.md
    conventions:
      - BOTH methods present → bold `**Dense method** ...:` /
        `**MoE method** ...:` labels and a `method` column in each table
        (the radiance-2026-12-08 block convention the legend documents);
      - a single method → a bare 12-column table, no label (the convention
        of every single-method block in the doc).
    Returns '' if no runs at all."""
    dense_runs, moe_runs = _split_by_method(results)
    both = bool(dense_runs) and bool(moe_runs)
    parts = []
    if dense_runs:
        table = render_table(dense_runs, cfg, with_method=both)
        if both:
            parts.append("**Dense method** (random filler tokens):\n\n" +
                         table)
        else:
            parts.append(table)
    if moe_runs:
        table = render_table(moe_runs, cfg, with_method=both)
        if both:
            parts.append("**MoE method** (realistic codebase context):\n\n" +
                         table)
        else:
            parts.append(table)
    if cfg.get("note"):
        parts.append(f"> note: {cfg['note']}")
    return "\n\n".join(parts)


def print_table(results, cfg, stream=sys.stdout):
    """Print two tables: one for dense (random-filler pp/tg) and one for moe
    (realistic-context task-mode), so the user can compare directly."""
    out = _render_all_tables(results, cfg)
    if out:
        print(file=stream)
        print(out, file=stream)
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
        is_prefill_test = label.startswith("pp")
        tps = [(r.prompt_tokens / r.ttft_s
                if is_prefill_test and r.prompt_tokens > 0 and r.ttft_s > 0
                else r.decode_tps) for r in rs]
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


def _err_str(e):
    """Exception -> display string. Socket timeouts often carry an empty
    message, so fall back to the type name."""
    s = str(e)
    return s if s else type(e).__name__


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
    ap.add_argument("-p", "--prompt-sizes",
                    default="2048,8192,16384,32768,65536,131072",
                    help="comma list of pp prompt sizes (default: "
                         "2048,8192,16384,32768,65536,131072 — the top "
                         "size covers long agentic workloads; servers with "
                         "a smaller context fail-soft on it)")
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
                    help="append a raw results table to this file "
                         "(the curated document is BENCH_RESULTS.md)")
    ap.add_argument("--json", action="store_true",
                    help="also print a JSON summary to stdout")
    # ---- display fields for the llama-bench format table ----
    ap.add_argument("--no-task", action="store_true",
                    help="skip task-mode runs (only run pp/tg)")
    ap.add_argument("--task-max-tokens", type=int, default=512,
                    help="max_tokens for task-mode runs")
    ap.add_argument("--model-name", default=None,
                    help="display name for the model column (default: "
                         "derived from --model)")
    ap.add_argument("--size", default=None,
                    help="model file size, e.g. ' 14.60 GiB' (default '–')")
    ap.add_argument("--params", default=None,
                    help="model params, e.g. '27.32 B' (default '–')")
    ap.add_argument("--backend", default=None,
                    help="engine/backend name (default: auto-discovered "
                         "from the endpoint's self-declaration — /health "
                         "'service' or /v1/models owned_by — then the "
                         "BACKEND_REGISTRY; 'unknown' if silent)")
    ap.add_argument("-bn", "--backend-name", dest="backend_name", default=None,
                    metavar="NAME",
                    help="override for --backend: the name printed in the results "
                         "table's backend column (highest precedence)")
    ap.add_argument("--type-k", default=None, help="type_k column "
                    "(default '–')")
    ap.add_argument("--type-v", default=None, help="type_v column "
                    "(default '–')")
    ap.add_argument("--fa", default=None, help="fa column (default '–')")
    ap.add_argument("--mmap", default=None, help="mmap column (default '–')")
    ap.add_argument("--gpu", default=None,
                    help="gpu model column (default '–'; e.g. 'R9700', "
                         "'RTX 5090')")
    ap.add_argument("--ngpu", default=None,
                    help="gpu count column (default '–') — the tensor-"
                         "parallel / pipeline width of the serving instance")
    ap.add_argument("--note", default=None,
                    help="comment line appended after the table")
    # task-mode runs alongside pp/tg unless --no-task (auto-detected via task content)
    ap.add_argument("--task-dir", default=None,
                    help="override the default bundled task with a custom "
                         "directory (PROMPT.txt + src/ tree)")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    backend, backend_src = _resolve_backend(args)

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
        "backend": backend,
        "gpu": args.gpu or "–",
        "ngpu": args.ngpu or "–",
        "type_k": args.type_k or "–",
        "type_v": args.type_v or "–",
        "fa": args.fa or "–",
        "mmap": args.mmap or "–",
        "note": args.note,
    }

    print(f"api_bench: model={model} url={url} backend={backend} "
          f"[{backend_src}]", file=sys.stderr)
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
        except (ApiError, OSError) as e:
            print(f"  warmup failed (continuing): {_err_str(e)}",
                  file=sys.stderr)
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
        except (ApiError, OSError) as e:
            print(f"FAILED: {_err_str(e)}", file=sys.stderr)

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
        except (ApiError, OSError) as e:
            print(f"FAILED: {_err_str(e)}", file=sys.stderr)

    # ---- Task-mode: always runs unless --no-task (realistic-context bench) ----
    # Uses real codebase content instead of random filler to measure MoE expert
    # routing + PCIe streaming costs; also valid for dense models.
    if not args.no_task:
        # Resolve task dir: explicit --task-dir > bundled zip next to this script
        task_dir = args.task_dir
        task_cleanup = lambda: None
        if not task_dir:
            task_dir, task_cleanup = _extract_bundled_task()
        try:
            if task_dir and os.path.isdir(task_dir):
                moe_label = "MoE detected" if _is_moe(model) else "Dense model"
                print(f"\n{moe_label} — running moe method (realistic-context expert routing)\n",
                      file=sys.stderr)
                task_content = _build_task_content(task_dir)
                task_runs = run_task_mode(args, url, model, task_content,
                                          pp_sizes, tg_sizes)
                if task_runs:
                    results.extend(task_runs)
            else:
                print(f"\nnote: no task content found; pass --task-dir DIR or ensure "
                      f"pipeflow-task-v2.zip is next to llm_bench.py",
                      file=sys.stderr)
        finally:
            task_cleanup()
    # ---- report (single unified table for all rows) ----
    # with --json the human table goes to stderr so stdout stays pure JSON
    if results:
        print_table(results, cfg, sys.stderr if args.json else sys.stdout)
    else:
        print("no successful runs", file=sys.stderr)

    if args.output and results:
        # markdown-append convention: fenced build line + tables, nothing
        # else — paste-ready for BENCH_RESULTS.md
        with open(args.output, "a", encoding="utf-8") as f:
            f.write("```\nbuild: llm_bench.py (OpenAI Chat API, "
                    f"backend={backend}) @ {args.url}  "
                    f"({time.strftime('%Y-%m-%d %H:%M:%S')})\n```\n")
            out = _render_all_tables(results, cfg)
            if out:
                f.write(out + "\n")
        print(f"appended to {args.output}", file=sys.stderr)

    if args.json:
        print(json.dumps({"model": model, "url": args.url,
                          "runs": args.runs, "thinking": args.thinking,
                          "temp": args.temp,
                          "summary": summarize(results)}, indent=2))


# --------------------------------------------------------------------------
# Task mode (--task-mode): semantically coherent context benchmark
#
# Instead of random filler (pp tests), this mode feeds the LLM a REAL CODEBASE
# and asks it to produce a structured summary. Why:
#   1. Prefill (prompt processing) on real code exercises realistic MoE
#      expert routing — random filler tokens would under-sample the expert
#      distribution that real workloads hit.
#   2. Cold vs warm separation isolates PCIe/RAM expert streaming cost:
#        cold = first call, experts not yet in GPU cache → full stream
#        warm = repeat calls, router hits cached experts → t/s rises
#   3. Bounded decode (max_tokens default 512) keeps the measurement focused
#      on prompt-processing cost rather than long-form generation latency.
#
# Protocol: 1 cold call + N identical repeat calls (same content).
#
# Measurement is pure OpenAI-compatible HTTP (stdlib urllib, streaming SSE).
# No external binaries, no agent dirs, no subprocesses — just curl-equivalent
# requests with precise timing instrumentation.
# --------------------------------------------------------------------------



def _extract_bundled_task():
    """Extract the bundled task zip to a fresh scratch dir.

    Returns (task_dir, cleanup). task_dir is None if the zip is missing or
    extraction fails (a warning is printed to stderr). The caller MUST call
    cleanup() — it removes the scratch dir. Task content is prompt-only
    (PROMPT.txt + src/*.py); the scratch dir is never written to the repo.
    """
    import shutil
    import tempfile
    import zipfile
    scratch = None
    task_dir = None
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        zip_path = os.path.join(here, "pipeflow-task-v2.zip")
        if os.path.isfile(zip_path):
            scratch = tempfile.mkdtemp(prefix="llm-bench-task-")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(scratch)
            candidate = os.path.join(scratch, "task")
            if os.path.isdir(candidate):
                task_dir = candidate
    except Exception as e:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        scratch = None
        print(f"  (warning: failed to extract bundled task: {e})",
              file=sys.stderr)

    def cleanup():
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    return task_dir, cleanup


def _build_task_content(task_dir):
    """Build the task prompt: PROMPT.txt + all .py files from src/.

    The prompt explicitly asks for a STRUCTURAL SUMMARY — not an agent-style
    code edit — because we measure server-side timing, and we want the decode
    phase to stay bounded (max_tokens) while the pp/prefill phase is what
    carries the real context load. Feeding a genuine codebase (not random
    filler) makes prefill exercise realistic expert routing on MoE models,
    which is the point of task-mode vs plain pp."""
    import os as _os
    parts = []
    prompt_path = _os.path.join(task_dir, "PROMPT.txt")
    if _os.path.isfile(prompt_path):
        with open(prompt_path) as fh:
            parts.append(fh.read())
    src_dir = _os.path.join(task_dir, "src")
    if _os.path.isdir(src_dir):
        for root, dirs, files in _os.walk(src_dir):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in sorted(files):
                if f.endswith(".py"):
                    path = _os.path.join(root, f)
                    rel = _os.path.relpath(path, task_dir)
                    with open(path) as fh:
                        parts.append(f"\n=== {rel} ===\n" + fh.read())
    return "\n".join(parts)





def _measure_task_run(url, model, content, max_tokens, timeout,
                       temp=0.0, thinking="off"):
    """One streaming measurement: returns (prompt_tokens, ttft, total,
    completion, decode_tps). Uses usage from the final chunk."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": temp,
    }
    payload["stream_options"] = {"include_usage": True}
    if thinking != "auto":
        payload["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    usage = None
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
                if chunk.get("usage"):
                    usage = chunk["usage"]
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise ApiError(getattr(e, "code", 0), str(getattr(e, "reason", e)))
    t_end = time.perf_counter()
    if t_first is None:
        raise ApiError(0, "task run produced no tokens")
    if not usage:
        raise ApiError(400, "task stream carried no usage block")
    prompt_tokens = int(usage.get("prompt_tokens", -1))
    completion = int(usage.get("completion_tokens", 0))
    decode = completion / (t_last - t_first) if (t_last and t_first and t_last > t_first) else float("nan")
    return prompt_tokens, t_first - t0, t_end - t0, completion, decode





def run_task_mode(args, url, model, task_content, pp_sizes, tg_sizes):
    """Execute moe-method bench: same sizes as dense but with realistic context.

    For each pp size: trim task content to ~that token count, measure TTFT.
    pp sizes larger than the probed task content are skipped with a stderr
    note — the content cannot honestly reach them.
    For each tg size: send full context, generate that many tokens, report decode.
    All runs are 'warm' (no separate cold measurement).
    Returns list of Run objects labeled pp{N} / tg{N}."""
    # Probe full task content to get its actual token count
    print(f"  probing task content token count...", file=sys.stderr, end=" ")
    total_prompt_tokens = probe_prompt_tokens(args, url, model, task_content)
    print(f"done -> {total_prompt_tokens} tokens", file=sys.stderr)
    chars_per_token = len(task_content) / max(total_prompt_tokens, 1)

    # pp targets beyond the real task content are NOT reachable: truncation
    # would silently send the full task content under a bigger label.
    # Skip them loudly instead — BENCH_RESULTS.md footnotes such points as
    # "beyond task-content limit" rather than showing fake rows.
    # (The v2 bundle carries ~150k tok of task content — measured with a
    # BERT-family tokenizer — so the default ladder up to pp131072 fits;
    # this guard stays as the honest safety net for smaller bundles.)
    # A failed probe (-1) means "unknown" -> no guard, run everything.
    if total_prompt_tokens > 0:
        for p in pp_sizes:
            if p > total_prompt_tokens:
                print(f"  pp{p} (moe): SKIPPED — task content is only "
                      f"{total_prompt_tokens} tok, below the {p} target",
                      file=sys.stderr)
        pp_sizes = [p for p in pp_sizes if p <= total_prompt_tokens]
        if not pp_sizes:
            print("  note: no pp target fits the task content; tg sizes "
                  "still run", file=sys.stderr)

    results = []

    # --- pp sizes (prefill speed with realistic context) ---
    for p in pp_sizes:
        # Trim task content to hit this token target
        truncated = task_content[:int(p * chars_per_token)]
        # Cut at a clean boundary
        last_nl = truncated.rfind("\n")
        if last_nl > len(truncated) * 0.85:
            truncated = truncated[:last_nl]

        label = f"pp{p}"
        print(f"[{time.time():.0f}] {label} (moe): {args.runs} run(s)...",
              file=sys.stderr, end=" ")
        run_list = []
        for i in range(args.runs):
            salt = SALT_WORDS[(i * 7) % len(SALT_WORDS)]
            content = f"{salt} {truncated}"
            try:
                p_tok, cached, ttft, total, server_tps = measure_pp(
                    args, url, model, content)
            except (ApiError, OSError) as e:
                print(f"FAILED: {_err_str(e)}", file=sys.stderr)
                break
            # Handle cached retries like dense path
            attempts = 0
            while cached > 0.05 * p_tok and attempts < 3:
                attempts += 1
                salt = SALT_WORDS[(i * 7 + attempts * 3) % len(SALT_WORDS)]
                content = f"{salt} {truncated}"
                print(f"  {label} run{i+1}: {cached} cached — retrying",
                      file=sys.stderr)
                p_tok, cached, ttft, total, server_tps = measure_pp(
                    args, url, model, content)
            if cached > 0.05 * p_tok:
                print(f"FAILED: {label} still cached after retries", file=sys.stderr)
                break
            tps = p_tok / ttft if ttft > 0 else float("nan")
            run_list.append(Run(label, p, p_tok, cached, ttft, tps,
                                1, total, server_tps, method="moe"))
            if i < args.runs - 1:
                time.sleep(args.sleep)
        if run_list:
            results.extend(run_list)
            tps_vals = [r.prompt_tokens / r.ttft_s for r in run_list]
            print(f"done -> {statistics.mean(tps_vals):9.2f} ± "
                  f"{statistics.pstdev(tps_vals) if len(tps_vals)>1 else 0.0:.2f} t/s "
                  f"(actual tokens: {run_list[-1].prompt_tokens})", file=sys.stderr)
        time.sleep(args.sleep)

    # --- tg sizes (decode speed with realistic context) ---
    for n in tg_sizes:
        label = f"tg{n}"
        print(f"[{time.time():.0f}] {label} (moe): {args.runs} run(s)...",
              file=sys.stderr, end=" ")
        run_list = []
        for i in range(args.runs):
            try:
                p_tok, ttft, total, comp, dec = _measure_task_run(
                    url, model, task_content, n, args.timeout,
                    temp=args.temp, thinking=args.thinking)
            except (ApiError, OSError) as e:
                print(f"FAILED: {_err_str(e)}", file=sys.stderr)
                break
            run_list.append(Run(label, n, p_tok, 0, ttft, dec,
                                comp, total, dec, method="moe"))
            if i < args.runs - 1:
                time.sleep(args.sleep)
        if run_list:
            results.extend(run_list)
            dec_vals = [r.decode_tps for r in run_list]
            print(f"done -> {statistics.mean(dec_vals):9.2f} ± "
                  f"{statistics.pstdev(dec_vals) if len(dec_vals)>1 else 0.0:.2f} t/s "
                  f"({run_list[-1].completion_tokens} tokens)", file=sys.stderr)
        time.sleep(args.sleep)

    return results


def _preflight_check(url, model, timeout=10):
    """Fast connectivity check: one max_tokens=1 streaming request.
    Returns True if the endpoint responds with at least one token."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 1,
        "stream": True,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            got_token = False
            for chunk in parse_sse(r):
                choices = chunk.get("choices") or []
                delta = choices[0].get("delta") if choices else None
                if delta and (delta.get("content") or delta.get("reasoning_content")):
                    got_token = True
                    break
        ok = got_token
        print(f"  preflight: {'ok' if ok else 'no tokens'} "
              f"({r.status})", file=sys.stderr)
        return ok
    except Exception as e:
        print(f"  preflight: failed ({e.__class__.__name__}: {e})", file=sys.stderr)
        return False


def _is_moe(model_id):
    """Heuristic: does the model ID look like a Mixture-of-Experts model?

    Known MoE patterns in this deployment:
      - 'flash-next'   → Qwen3.8-Flash-Next IQ2_XS (Strata)
      - 'qwen4exp'     → Radiance's internal arch/model id for the SAME Flash-Next
                         model (the `--model` value its OpenAI-compatible API reports
                         / requires — verified 2026-11-15 on v1.17.0)
      - 'a3b'          → Qwen3.5/3.6-35B-A3B (MoE variant)
      - 'moe'          → generic marker
      - 'experts'      → some naming conventions
    Dense models (e.g. 'Qwen3.8-27B-IQ4_XS') should NOT match.
    """
    lower = model_id.lower()
    moe_markers = ("flash-next", "qwen4exp", "a3b", "moe", "experts")
    return any(m in lower for m in moe_markers)


def main_task(args):
    """Entry point for --task-mode."""
    url = args.url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    backend, backend_src = _resolve_backend(args)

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

    _base = os.path.basename(model)
    if _base.endswith(".gguf"):
        _base = _base[:-len(".gguf")]
    model_name = args.model_name or _base[:30]
    cfg = {
        "model_name": model_name,
        "size": "–", "params": "–",
        "backend": backend,
        "gpu": args.gpu or "–", "ngpu": args.ngpu or "–",
        "type_k": "–", "type_v": "–", "fa": "–", "mmap": "–",
        "note": args.note,
    }

    # load task content (bundled zip default, or --task-dir override)
    task_dir = args.task_dir
    task_cleanup = lambda: None
    if not task_dir:
        here = os.path.dirname(os.path.abspath(__file__))
        zip_path = os.path.join(here, "pipeflow-task-v2.zip")
        if not os.path.isfile(zip_path):
            sys.exit(f"error: no bundled task found (looked for {zip_path}); "
                     f"pass --task-dir DIR")
        task_dir, task_cleanup = _extract_bundled_task()
    try:
        if not task_dir or not os.path.isdir(task_dir):
            sys.exit(f"error: task dir not found: {task_dir!r}")
        task_content = _build_task_content(task_dir)
    finally:
        # task_cleanup must run whether extraction or sys.exit fires; the
        # cleanup lambda is a no-op when the caller passed --task-dir.
        task_cleanup_pending = True  # keep for clarity; cleanup below
        task_cleanup()
    est_tokens = round(len(task_content) / 3.7)
    print(f"task mode: model={model} url={url}", file=sys.stderr)
    print(f"  task content: {len(task_content)} chars (~{est_tokens} tokens estimated)",
          file=sys.stderr)
    print(f"  protocol: 1 cold + {args.runs} warm calls, "
          f"max_tokens={args.task_max_tokens}, thinking={args.thinking}",
          file=sys.stderr)

    # optional preflight check
    if args.preflight:
        ok = _preflight_check(url, model, timeout=args.timeout)
        if not ok:
            sys.exit("error: preflight check failed; endpoint may be down")

    # execute
    t_start = time.time()
    pp_sizes = sorted({int(x) for x in args.prompt_sizes.split(",") if x.strip()})
    tg_sizes = sorted({int(x) for x in args.gen_sizes.split(",") if x.strip()})
    task_runs = run_task_mode(args, url, model, task_content,
                              pp_sizes, tg_sizes)
    run_objs = task_runs  # already Run objects

    # report
    if run_objs:
        print_table(run_objs, cfg, sys.stderr if args.json else sys.stdout)
    else:
        print("no successful task runs", file=sys.stderr)

    if args.output and run_objs:
        with open(args.output, "a", encoding="utf-8") as f:
            f.write("```\nbuild: llm_bench.py task-mode (backend="
                    f"{backend}) @ {args.url} "
                    f"({time.strftime('%Y-%m-%d %H:%M:%S')})\n```\n")
            out = _render_all_tables(run_objs, cfg)
            if out:
                f.write(out + "\n")
        print(f"appended to {args.output}", file=sys.stderr)

    if args.json:
        summary = []
        for r in task_runs:
            summary.append({
                "phase": r.label, "prompt_tokens": r.prompt_tokens,
                "ttft_s": round(r.ttft_s, 4), "total_s": round(r.total_s, 4),
                "completion_tokens": r.completion_tokens,
                "decode_tps": round(r.decode_tps, 2),
            })
        print(json.dumps({"mode": "task", "model": model, "url": args.url,
                          "runs": len(task_runs), "results": summary}, indent=2))


def _parse_task_args():
    """Parse args shared between normal and task modes."""
    ap = argparse.ArgumentParser(description=__doc__, add_help=False)
    # shared fields (same defaults as main() argparse)
    ap.add_argument("--url", default="http://localhost:8080/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("-r", "--runs", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None,
                    help="top-p (default: not sent, server default)")
    ap.add_argument("--thinking", choices=["off", "on", "auto"], default="off")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--output", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--note", default=None)
    ap.add_argument("--backend", default=None,
                    help="engine/backend name (default: auto-discovered "
                         "from the endpoint's self-declaration; 'unknown' if silent)")
    ap.add_argument("-bn", "--backend-name", dest="backend_name", default=None,
                    metavar="NAME",
                    help="override for --backend: the name printed in the results "
                         "table's backend column (highest precedence)")
    ap.add_argument("--gpu", default=None,
                    help="gpu model column (default '–')")
    ap.add_argument("--ngpu", default=None,
                    help="gpu count column (default '–')")
    # sizes: task mode keeps a small default ladder (every run sends real
    # content, so bigger pp targets cost more); the v2 bundle carries ~130k
    # tokens of task content (measured on basalt), so the full main-mode
    # ladder is reachable here via an explicit -p when wanted
    ap.add_argument("-p", "--prompt-sizes", default="2048,8192")
    ap.add_argument("-n", "--gen-sizes", default="128")
    # task-specific
    ap.add_argument("--task-mode", action="store_true")
    ap.add_argument("--task-dir", default=None,
                    help="override the bundled task with a custom directory")
    ap.add_argument("--task-max-tokens", type=int, default=512,
                    help="max generation tokens for each task call (default 512)")
    ap.add_argument("--preflight", action="store_true",
                    help="run a 1-token HTTP check before the timed runs")
    return ap.parse_args()


if __name__ == "__main__":
    _argv = sys.argv
    if any(a == "--task-mode" for a in _argv):
        main_task(_parse_task_args())
    else:
        main()
