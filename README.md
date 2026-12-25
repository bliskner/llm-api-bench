<p align="center">
  <img src="assets/logo.png" alt="llm-api-bench logo" width="640">
</p>

# llm-api-bench — a drop-in `llama-bench` for any OpenAI-compatible API

`llama-bench` is the reference tool for measuring LLM inference speed — but it
can only run against a local GGUF file through llama.cpp's native binary.
**This tool is a drop-in replacement for that workflow**: it produces the same
`pp<size>` / `tg<n>` tests with a near-identical output table, but instead of a
local binary it hits **any server that speaks the OpenAI API** — llama.cpp
`llama-server`, vLLM, NInfer, Basalt, Radiance, Strata, or any hosted
provider — over the wire, from the client side, on any host.

- **`llama-bench`-style output table** (same widths, `mean ± std` t/s)
  trimmed to what an API endpoint can actually report — the native-only
  `ngl`/`threads`/`n_batch`/`n_ubatch` columns are dropped — plus a
  llm_bench.py extension: `gpu`/`ngpu` columns (GPU model, GPU count =
  TP/pipeline width). Dense and moe runs render as separate tables — with
  both methods in one invocation each table carries a `method` column and a
  bold method label (the BENCH_RESULTS.md convention); a single method
  renders as a bare table. `--output` appends paste-ready Markdown (fenced
  build line, tables, `>` note) — the same format as
  [BENCH_RESULTS.md](BENCH_RESULTS.md).
- **Any OpenAI-compatible endpoint** — no build step, no GGUF file, no
  same-machine requirement.
- **Single file, Python ≥ 3.8, standard library only.**

## Try it in 30 seconds

```bash
python3 llm_bench.py --url http://localhost:8080/v1 -p 2048 -n 128 -r 1
```

That's the whole contract: point it at an endpoint, get a `llama-bench`-style
table. `--model` is optional (the first id from `/v1/models` is used);
`--output FILE` appends the table to a results file.

## Example output

```
| model                          |       size |     params | backend    | gpu        | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ---------- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen38 27B NVFP4 (NInfer)      |  22.10 GiB |    27.32 B | NInfer     | RTX 5090   |    1 |  nvfp4 |  nvfp4 |  1 |    – |          pp2048 |   11462.81 ±   23.44 |
| qwen38 27B NVFP4 (NInfer)      |  22.10 GiB |    27.32 B | NInfer     | RTX 5090   |    1 |  nvfp4 |  nvfp4 |  1 |    – |           tg128 |     146.00 ±    0.24 |
| qwen38 27B NVFP4 (NInfer)      |  22.10 GiB |    27.32 B | NInfer     | RTX 5090   |    1 |  nvfp4 |  nvfp4 |  1 |    – |           tg256 |     131.46 ±    0.10 |
```

More real blocks — Qwen3.8-27B on NInfer (RTX 5090), a 177B MoE on AMD Strata
(1 & 2 GPU), vLLM/Radiance TP2, Avalon, basalt, and others — live in
**[BENCH_RESULTS.md](BENCH_RESULTS.md)**: one section per engine/hardware
combination with the measurement notes for each run, an explicit pp131072
(128k) coverage row per block (measured value, or the stated reason it was
not testable — context-window limit, cache cap, OOM), and a llama-bench
native reference ladder up to 500k tokens. The tool renders `dense` (random
filler) and `moe` (realistic codebase context) runs as separate tables —
the moe method runs by default so MoE routing is exercised the way a coding
session would (the bundled task zip carries ~150k tokens of realistic
codebase context, so even the pp131072 row fits; moe pp targets beyond the
task content's real token count are
skipped with a note, never silently truncated under a bigger label) — and
its tables carry `gpu`/`ngpu` columns naming the GPU
model and how many GPUs the serving instance spans (a `–` in the results doc
means the source data did not record it).

## Designed for agents

This tool is primarily run **by coding agents** (pi sessions, headless
workers, …) — that is how its author uses it day to day: an agent is pointed at
a serving endpoint, runs the benchmark, appends the block to a results file,
and interprets the numbers. It's built for that loop:

- **Self-contained** — one stdlib-only Python file, zero install steps, so an
  agent can clone it and run immediately.
- **Machine-parseable** — `--json` emits a summary on stdout (human table
  moves to stderr); the table format itself is stable and grep-friendly.
- **Safety rails for unattended runs** — prefix-cache busting with
  cache-hit validation, backend auto-discovery so results name the real
  engine, fail-soft detection, non-streaming fallback for servers without
  streaming usage.
- **Guarded by tests** — `python3 -m unittest discover -s tests` (50 fast
  unit tests, no network needed).

**If you're an agent reading this repo: your operating manual is
[`AGENTS.md`](AGENTS.md)** — standing orders (results must name the real
backend, endpoints must be idle, append never overwrite), methodology
gotchas, and the full CLI reference live there and in the tool's `--help`.

## License

MIT — see [LICENSE](LICENSE).