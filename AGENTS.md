# AGENTS.md — operating manual for llm-api-bench

You (a coding agent) are pointed at a serving endpoint, run `llm_bench.py`
against it, append the block to the results document, and interpret the
numbers. This file holds the standing orders, the methodology gotchas, and
the CLI reference. The tool itself is `llm_bench.py` (single file, stdlib
only, Python ≥ 3.8); curated results live in `BENCH_RESULTS.md`.

## Standing orders

1. **Results must name the real backend.** The `backend` column is
   auto-discovered from the endpoint's self-declaration (`/health`
   `service`, `/v1/models` `owned_by`) or the `BACKEND_REGISTRY` fingerprint
   in `llm_bench.py`. Never hand-write a backend name that the endpoint did
   not self-declare — if detection says `unknown`, report `unknown` (or use
   `-bn` only when the operator *told* you the engine, and say so in a
   `--note`).
2. **The endpoint must be idle.** These engines are C=1: live traffic
   contends with the benchmark (and vice versa). Confirm with the operator
   before a long run; a run against a busy endpoint is invalid, not just
   noisy.
3. **Append, never overwrite.** `--output FILE` appends paste-ready
   Markdown (fenced build line, tables, `>` note). `BENCH_RESULTS.md` is
   chronological, **newest block last**. Never rewrite or reorder existing
   blocks; if a run was wrong, add a corrected block with a note explaining
   what superseded it.
4. **Record hardware columns.** Pass `--gpu` / `--ngpu` (tensor-parallel /
   pipeline width) when known; `–` means "source data did not record it".
   Same for `--size` / `--params` / `--type-k` / `--type-v` when the
   operator provides them.
5. **Every pp ladder gets an explicit pp131072 (128k) row** in the results
   doc — measured value, or the stated reason it was not testable
   (context-window limit, cache cap, OOM). Never silently drop a size.
6. **Run the tests after changing `llm_bench.py`:**
   `python3 -m unittest discover -s tests` (fast, no network needed).

## Methodology gotchas (read before comparing numbers)

- **Prefix-cache busting:** each pp run is salted with a fresh word at the
  front of the prompt; `usage.prompt_tokens_details.cached_tokens` is
  checked and a cached run is re-salted and repeated (max 3). If a run
  still reports cached tokens, the number is suspect — say so in the note.
- **tg prompt matters:** the tg test uses a fixed essay prompt. Never
  substitute repetitive filler: spec-decoding engines (e.g. NInfer
  DFlash2) accept drafts at ~100% on repeated text, inflating tg ~4–7x.
- **Thinking mode:** default OFF (`chat_template_kwargs
  enable_thinking=false`) so tg numbers are llama-bench-comparable.
  `--thinking on` measures the reasoning path — label such rows clearly.
- **Token counts are exact per run** (taken from response `usage`), but
  chat-template overhead (~10–15 tokens) is included in pp prompt_tokens;
  negligible at 16k+, ~0.5% at pp2048.
- **tg bias:** decode is measured first-to-last token (n−1 intervals), so
  tg is ~1/n higher than llama-bench's convention (+0.8% at tg128).
- **Cross-check `timings`:** servers exposing the `timings` extension
  (NInfer, llama.cpp) report server-side t/s next to the client-side wire
  measurement. Large divergence = network/client delay, not engine
  slowness.
- **dense vs moe:** default mode runs `dense` (random filler) and `moe`
  (realistic codebase context from the bundled pipeflow task) as separate
  tables. Moe pp targets beyond the task content's real token count are
  **skipped with a note, never silently truncated** under a bigger label.
- **Fail-soft:** oversized pp targets on small-context servers, missing
  streaming usage, etc. degrade with a note — read the stderr/warnings
  before pasting a block.

## CLI reference (essentials — full detail in `--help`)

```bash
python3 llm_bench.py --url http://host:port/v1 [-p sizes] [-n sizes] [-r runs] \
    [--output FILE] [--json] [label flags]
```

- **Endpoint:** `--url` (default `http://localhost:8080/v1`), `--model`
  (default: first id from `/v1/models`).
- **Test shape:** `-p/--prompt-sizes` (default
  `2048,8192,16384,32768,65536,131072`), `-n/--gen-sizes` (default
  `128,256`), `-r/--runs` (default 3), `--sleep` (default 1.0 s),
  `--timeout` (default 600 s), `--no-warmup`.
- **Sampling:** `--temp` (default 0 = greedy), `--top-p` (default: not
  sent), `--thinking off|on|auto` (default off).
- **Output:** `--output FILE` appends the Markdown block; `--json` prints a
  summary on stdout (human table moves to stderr); `--note` appends a
  comment line after the table.
- **Label flags** (defaults `–`): `--model-name`, `--size`, `--params`,
  `--backend`, `-bn/--backend-name` (highest precedence), `--type-k`,
  `--type-v`, `--fa`, `--mmap`, `--gpu`, `--ngpu`.
- **Task mode (hidden flag):** `--task-mode` runs real-content (moe)
  measurements against the bundled `pipeflow-task-v2.zip` (~130k tokens of
  codebase context; extracted to a fresh scratch dir, cleaned up). Defaults
  there are a smaller ladder (`-p 2048,8192 -n 128`); `--task-dir DIR`
  overrides the bundle (needs `PROMPT.txt` + `src/` tree),
  `--task-max-tokens` (default 512), `--preflight` (1-token HTTP check
  before timed runs). `--no-task` skips task-mode runs in normal mode.

## Results document conventions (`BENCH_RESULTS.md`)

- One `##` section per engine/hardware combination, dated, chronological
  (newest last); `###` subsections for ladders/re-benchmarks within one.
- Each block: fenced build line (tool + endpoint + timestamp), the table(s)
  exactly as `--output` renders them, then `>` notes (methodology, VRAM or
  context limits, superseded numbers).
- A `## How to read a block` legend at the top — keep it intact. (2026-12-25:
  the llama-bench *native* reference section was removed by operator order;
  existing blocks were slimmed to heading + build fence + table(s) +
  footnotes, no prose above the tables.)

## Repo layout

```
llm_bench.py            the tool (single file)
BENCH_RESULTS.md        curated results document (append-only)
pipeflow-task-v1.zip    legacy task bundle (v2 is the default)
pipeflow-task-v2.zip    bundled moe task content (~130k tokens)
tests/                  unittest suite (no network)
assets/logo.png         README logo
```
