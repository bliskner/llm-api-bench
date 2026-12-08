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

- **Same output format as `llama-bench`** (same columns, widths, `mean ± std`
  t/s), so rows from both tools line up in the same results file.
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
| model                          |       size |     params | backend    | ngl | threads | n_batch | n_ubatch | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ------: | -------: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen38 27B NVFP4 (NInfer)      |  22.10 GiB |    27.32 B | NInfer     |  99 |      16 |       – |        – |  nvfp4 |  nvfp4 |  1 |    – |          pp2048 |   11462.81 ±   23.44 |
| qwen38 27B NVFP4 (NInfer)      |  22.10 GiB |    27.32 B | NInfer     |  99 |      16 |       – |        – |  nvfp4 |  nvfp4 |  1 |    – |           tg128 |     146.00 ±    0.24 |
| qwen38 27B NVFP4 (NInfer)      |  22.10 GiB |    27.32 B | NInfer     |  99 |      16 |       – |        – |  nvfp4 |  nvfp4 |  1 |    – |           tg256 |     131.46 ±    0.10 |
```

More real blocks — Qwen3.8-27B on NInfer, a 177B MoE on AMD Strata, basalt,
Radiance TP2, and others — live in **[`bench.results.txt`](bench.results.txt)**.
The table carries a `method` column: `dense` (random filler) and `moe`
(realistic codebase context), run by default so MoE routing is exercised the
way a coding session would.

## Designed for agents

This tool is primarily run **by coding agents** (pi sessions, task-hub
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
- **Guarded by tests** — `python3 -m unittest discover -s tests` (46 fast
  unit tests, no network needed).

**If you're an agent reading this repo: your operating manual is
[`AGENTS.md`](AGENTS.md)** — standing orders (results must name the real
backend, endpoints must be idle, append never overwrite), methodology
gotchas, and the full CLI reference live there and in the tool's `--help`.

## License

MIT — see [LICENSE](LICENSE).