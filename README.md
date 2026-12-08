# llm-bench

Benchmark any OpenAI-compatible LLM server the way [`llama-bench`](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
does — `pp<size>` (prompt processing / prefill) and `tg<n>` (token
generation / decode) — but **over the wire, from the client side**,
against any server that speaks the OpenAI Chat Completions API.

- **Single file, Python ≥ 3.8, standard library only.** No dependencies,
  no venv, no build step.
- **Engine-agnostic.** Works against llama.cpp `llama-server`, vLLM,
  [NInfer](https://github.com/Neroued/ninfer), or anything else exposing
  `/v1/chat/completions` with `usage` blocks.
- **Output matches the real `llama-bench` results table** (same columns,
  widths, `mean +- std` t/s), so rows from both tools line up in the same
  results file.

> **Not** the official `llama-bench`. This is a companion tool for
> measuring *serving* stacks (including non-llama.cpp engines) through
> the public API.

## Why

`llama-bench` is the reference tool for LLM inference speed, but it can
only run llama.cpp's native benchmark binary against a GGUF file on the
same machine. It cannot measure:

- non-llama.cpp engines (NInfer, vLLM, …) at all,
- the API/serving layer (HTTP, SSE streaming, request validation) as
  clients experience it,
- a server on another host.

`llm_bench.py` closes that gap: it hits the live endpoint with real chat
requests, calibrates prompt lengths against the **server's own
tokenizer**, busts prefix caches to force genuine cold prefills, and
reports t/s in the familiar `llama-bench` format.

## Quick start

```bash
# smoke test against a local llama-server (default URL :8080):
python3 llm_bench.py -p 2048 -n 128 -r 1

# full reference baseline, display fields filled in, appended to a
# results file:
python3 llm_bench.py --url http://localhost:9081/v1 --model my-model \
    -p 2048,8192,16384,32768,65536 -n 128,256 -r 3 \
    --model-name "qwen3 27B NVFP4 (NInfer)" --size " 22.10 GiB" \
    --params "  27.32 B" --backend NInfer --ngl 99 --threads 16 \
    --type-k nvfp4 --type-v nvfp4 --fa 1 \
    --output bench.results.txt

# scriptable JSON on stdout (human table moves to stderr):
python3 llm_bench.py -n 256 -r 1 --json

# thinking path (Qwen3.x hybrid models) / non-greedy:
python3 llm_bench.py -n 128 --thinking on
python3 llm_bench.py -p 2048 --temp 0.8
```

If `--model` is omitted, the first id from `/v1/models` is used — most
servers advertise exactly one model.

## What it measures

| test | what happens | t/s formula |
|------|--------------|-------------|
| `pp<size>` | streaming request with `max_tokens=1`, prompt calibrated to exactly `size` tokens per the server's tokenizer | `prompt_tokens / TTFT` (time to first generated token) |
| `tg<n>` | generate `n` tokens from a fixed essay prompt | `n / (t_last − t_first)` — decode time only |

Every run's token counts come from the response `usage` block (the
server's truth), so `pp8192` really is ~8192 tokens, and per-run
divergence from target is reported.

### Methodology details (the parts that matter)

1. **Prefix-cache busting.** Engines like NInfer cache prefixes
   aggressively; a naive repeat of the same prompt would measure a cache
   hit, not a prefill. Each `pp` run is salted with a different word at
   the *front* of the prompt, which invalidates the entire prefix cache.
   Runs that still report `cached_tokens > 5%` are re-salted and retried
   (max 3). A valid `pp` result must show `cached: 0`.
2. **Token counts are the server's truth.** Prompt length is calibrated
   against the model's actual tokenizer (`usage.prompt_tokens` from short
   `max_tokens=1` probes), then corrected after the first run of each
   size, so subsequent runs hit the target without extra probes.
3. **`pp` includes one decode token** (`max_tokens=1`) — a few ms of
   noise on a 2k-token prefill.
4. **`tg` measures `n−1` inter-token intervals** (first→last token):
   bias of `+1/n` (~0.8% at `tg128`).
5. **The `tg` prompt is a fixed essay, not repetitive filler.** On
   speculative-decoding engines, a repetitive prompt inflates `tg` by
   ~4–7× (the draft model accepts repeated text at ~100%). The essay
   prompt is deterministic under greedy sampling and reliably generates
   past 256 tokens.
6. **Thinking off by default** (`chat_template_kwargs.enable_thinking=
   false`) so `tg` numbers are comparable with `llama-bench`, which never
   sees reasoning tokens. If the server rejects the field it is dropped
   once with a warning; `--thinking on` measures the thinking path.
7. **Server-side cross-check.** When the server provides a `timings`
   response extension (NInfer, llama.cpp), the server-side t/s is printed
   to stderr next to the client-side wire measurement for every run.
   Locally they agree within ~1.5%; large divergence indicates network or
   client-side delay, not engine slowness.
8. **Non-stream fallback.** If the server rejects `stream_options`
   (streaming usage), `pp`/`tg` fall back to non-streaming requests
   (t/s from the `timings` extension when available). Fallback use is
   printed to stderr.

## Output format

The printed/appended table is the real `llama-bench` layout, one line per
test, `mean +- std` across the `-r` repetitions:

```
=== dense method (random filler tokens) ===
| model                          |       size |     params | backend    | ngl | threads | n_batch | n_ubatch | type_k | type_v | fa | mmap |  method |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ------: | -------: | -----: | -----: | -: | ---: | ------: | --------------: | -------------------: |
| my-model                       |  22.10 GiB |   27.32 B  | NInfer     |  99 |      16 |       – |        – |  nvfp4 |  nvfp4 |  1 |    – |   dense |         pp2048 |   11462.81+-   23.44 |
| my-model                       |  22.10 GiB |   27.32 B  | NInfer     |  99 |      16 |       – |        – |  nvfp4 |  nvfp4 |  1 |    – |   dense |         tg128 |     146.00+-    0.24 |

=== moe method (realistic codebase context) ===
| model                          |       size |     params | backend    | ngl | threads | n_batch | n_ubatch | type_k | type_v | fa | mmap |  method |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ------: | -------: | -----: | -----: | -: | ---: | ------: | --------------: | -------------------: |
| my-model                       |  22.10 GiB |   27.32 B  | NInfer     |  99 |      16 |       – |        – |  nvfp4 |  nvfp4 |  1 |    – |     moe |         pp2048 |   10900.00+-   45.00 |
```

By default every run prints **two** tables — dense (random filler) and moe
(realistic codebase context); `--no-task` prints only the dense one. The table
prints `mean +- std` in t/s and adds a `method` column (`dense` / `moe`).

Fields that are not part of the Chat API (`size`, `params`, `n_batch`, …)
show `–` unless provided via the display flags below. `--output FILE`
appends exactly the `build:` line + table (nothing else), so blocks from
different tools/hosts accumulate in one file. Per-run detail (cached
tokens, TTFT, server t/s, early-stop warnings) is printed to stderr while
the runs happen.

### Backend identification (standing order: results name the REAL engine)

Since 2026-11-25 the backend is **auto-discovered** — blocks no longer say
`OpenAI-API` when nobody passed `--backend`. Resolution order (`detect_backend`,
then the `build:` line and the `backend` column both carry it):

1. `--backend NAME` — explicit override (stderr marks it `[flag]`).
2. Self-declaration: `GET /health` → `"service": X` (basalt), else
   `GET /v1/models` → `data[0].owned_by` (`llama.cpp`, `vllm`, `radiance`/strata,
   `basalt`, …). Self-reporting engines need **no code change here**.
3. `BACKEND_REGISTRY` — a fingerprint list for engines that declare nothing
   (shape: `(name, predicate(models_doc))`, first match wins).
4. `unknown` — deliberately conspicuous in the results file; a silent engine
   shows up as a gap to fix, never as a wrong label. Detection is fail-soft:
   an unreachable endpoint also yields `unknown` and the bench proceeds.

**Maintenance rule** (repo `AGENTS.md`, General Development Practices): when a
new serving engine arrives, verify what it self-declares (`curl -s HOST/health`,
`/v1/models`); if it declares nothing, add ONE verified `(name, predicate)` line
to `BACKEND_REGISTRY` — verified fingerprints only, never guesses. Verified
2026-11-25: basalt→`basalt`, strata(.157)→`radiance`, mock owned_by→as-declared,
fully-silent→`unknown`, dead→`unknown`, `--backend`→`[flag]`, 24/24 unit tests.

## CLI reference

| option | default | description |
|--------|---------|-------------|
| `--url` | `http://localhost:8080/v1` | OpenAI-compatible base URL (`/chat/completions` is appended if missing) |
| `--model` | first id from `/v1/models` | model id to send |
| `-p, --prompt-sizes` | `2048,4096,8192,16384,32768,65536` | comma list of `pp` sizes |
| `-n, --gen-sizes` | `128,256` | comma list of `tg` lengths |
| `-r, --runs` | `3` | repetitions per test (result = mean +- std) |
| `--temp` | `0.0` | temperature (0 = greedy, like llama-bench) |
| `--top-p` | *(not sent)* | top-p |
| `--thinking` | `off` | `off`/`on`/`auto` — Qwen3.x hybrid models; `auto` = server default |
| `--sleep` | `1.0` | pause between runs (s) |
| `--timeout` | `600.0` | per-request timeout (s) |
| `--no-warmup` | — | skip the initial 8-token warmup request |
| `--no-task` | — | skip the moe (realistic context) method; only run dense |
| `--task-mode` | — | standalone moe mode: run ONLY the realistic-context benchmark (no dense pp/tg) |
| `--task-dir` | bundled `pipeflow-task-v1.zip` | override the bundled task with a custom directory (`PROMPT.txt` + `src/` tree) |
| `--task-max-tokens` | `512` | max_tokens for task-mode runs |
| `--preflight` | — | (`--task-mode`) run a 1-token HTTP check before the timed runs |
| `--output FILE` | — | append a results block to FILE |
| `--json` | — | also print a JSON summary to stdout (table moves to stderr) |
| `--model-name` | basename of `--model` | display name for the `model` column |
| `--size` | `–` | e.g. ` 22.10 GiB` |
| `--params` | `–` | e.g. `  27.32 B` |
| `--backend` | *auto-discovered* (see Backend identification) | engine name; overrides discovery, e.g. `--backend NInfer` |
| `-bn`, `--backend-name NAME` | — | explicit backend column value; wins over `--backend` and auto-detection (e.g. `-bn "Radiance v1.17 TP2"`) |
| `--ngl`, `--threads`, `--n-batch`, `--n-ubatch`, `--type-k`, `--type-v`, `--fa`, `--mmap` | `–` | the remaining display columns |
| `--note` | — | comment line appended after the table |

## Interpreting results — where it differs from llama-bench

Read this before putting `llm_bench` rows next to real `llama-bench` rows:

- **Chat template overhead.** `llama-bench` builds a raw prompt without a
  chat template; this tool sends chat messages, so `prompt_tokens`
  includes template overhead (~10–15 tokens for Qwen3). ~0.5% at
  `pp2048`, negligible at 16k+.
- **Client-side measurement.** Times include HTTP/SSE overhead and any
  network latency between client and server (a few ms locally; more on a
  LAN). The server-side `timings` cross-check shows the engine's own
  numbers when available.
- **The endpoint must be idle.** These engines typically run with a
  single slot (C=1); concurrent live traffic contends with the benchmark.
  For an idle reference, quiesce the endpoint first.
- **Sampling.** Default is greedy (`temp 0`) like llama-bench; sampling
  doesn't change t/s materially.

## Example results

Qwen3.8-27B NVFP4 on an NVIDIA RTX 5090, served by NInfer (speculative
decoding, 120k ctx, NVFP4 KV), measured 2026-10-14 with `llm_bench.py`
(r=3, thinking off, temp 0; endpoint under light concurrent load):

| test | client t/s (mean) | server t/s (mean) |
|------|------------------:|------------------:|
| pp2048 | 11 462.81 | ~11 600 |
| pp8192 | 10 788.96 | ~10 800 |
| pp16384 | 9 843.36 | ~9 870 |
| pp32768 | 8 250.48 | ~8 270 |
| pp65536 | 6 173.22 | ~6 190 |
| tg128 | 146.00 | ~144.8 |
| tg256 | 131.46 | ~131.0 |

Client and server measurements agree within ~1.5%; all `pp` runs
verified cold (`cached_tokens = 0`).

## Moe method — realistic context benchmark

By default, every run executes BOTH methods with the same sizes (`-p`, `-n`):

- **dense** — random filler tokens (repeatable unit calibrated to target token count).
- **moe** — the same sizes but filled with **real codebase content** (a genuine
  Python project, ~16k tokens for the bundled task). For each `pp` size, the task
  content is truncated to approximately that token count; for each `tg` size, the
  full context is used as input and generation is bounded to that token count.

This matters because MoE models with RAM-offloaded experts (Radiance tiered,
Strata mmap) route through different experts depending on *what* tokens arrive.
Random filler under-samples real-world expert distributions; real code triggers
the full routing pattern of a coding session.

```
# Both methods run automatically (default):
llm_bench.py --url http://192.168.5.157:8081/v1 --model qwen4exp -p 2048,8192 -n 128

# Skip the moe method:
llm_bench.py --url ... --no-task

# Standalone (only moe, no dense):
llm_bench.py --task-mode --url ... -p 2048 -n 128
```

Both methods produce identically-labeled rows (`pp2048`, `pp8192`, `tg128`) in
separate tables (one per method), making direct comparison trivial.

## Tests

```bash
python3 -m unittest discover -s tests
```

46 unit tests cover backend-name resolution (15), pp cache-poisoning guards
(3), task mode (24) and single-chunk tg streams (4). No network or live
endpoint needed; they run in milliseconds.

## Requirements

- Python ≥ 3.8 (standard library only — `urllib`, `json`, `argparse`,
  `statistics`)
- A server that reports `usage` in chat completions responses (streaming
  via `stream_options.include_usage`, or non-streaming). llama.cpp
  `llama-server` and vLLM support this; if a server rejects
  `stream_options`, the tool falls back to non-streaming automatically.
- A reasonably idle endpoint for meaningful numbers.

## License

MIT — see [LICENSE](LICENSE).
