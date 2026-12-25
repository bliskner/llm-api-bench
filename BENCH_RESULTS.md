# Benchmark results

Real results from [llm-api-bench](README.md): blocks appended by
`llm_bench.py --output ...` runs against live OpenAI-compatible endpoints.
**Chronological order, newest block last.**

## How to read a block

| column / label | meaning                                                                                                                                                                  |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `pp<N>`        | prompt (prefill) throughput at an ~`N`-token prompt, t/s                                                                                                                 |
| `tg<N>`        | decode throughput generating `N` tokens, t/s                                                                                                                             |
| `t/s`          | `mean ± std` (population) over the runs of that test                                                                                                                     |
| `method`       | `dense` = fixed random filler prompt · `moe` = realistic codebase context (the bundled pipeflow task), so MoE expert routing is exercised the way a coding session would |
| `gpu` / `ngpu` | GPU model and GPU count — the tensor-parallel / pipeline width of the serving instance (set via `--gpu` / `--ngpu`); `–` where the source data did not record it         |
| `–`            | field not part of the Chat API (size, type_k, fa, …)                                                                                                                     |

Methodology invariants across blocks unless a note says otherwise: `C=1`
idle endpoint, thinking OFF, `temp 0` (greedy), 3 runs per test, prefix
cache busted with fresh salts per run (cold), client-side wire measurement
(server `timings` extension cross-checked where available).

Engines represented: NInfer, Strata, Avalon (llama.cpp fork), vLLM/Radiance,
Radiance TP2, basalt — on Radeon AI PRO R9700 (gfx1201) and RTX 5090 hosts.

---

## Qwen3.8-27B NVFP4: NInfer, RTX 5090 (2026-10-14)

```
build: api_bench.py (OpenAI Chat API — the predecessor of llm_bench.py) @ http://localhost:9081/v1  (2026-10-14 22:09:35)
```

| model                     |       size |     params | backend | gpu      | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------- | ---------: | ---------: | ------- | -------- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |          pp2048 |     11462.81 ± 23.44 |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |          pp8192 |    10788.96 ± 109.29 |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |         pp16384 |      9843.36 ± 39.77 |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |         pp32768 |       8250.48 ± 7.81 |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |         pp65536 |       6173.22 ± 5.29 |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |     pp131072 †1 |                    — |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |           tg128 |        146.00 ± 0.24 |
| qwen38 27B NVFP4 (NInfer) |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |  nvfp4 |  nvfp4 |  1 |    – |           tg256 |        131.46 ± 0.10 |

†1 Not testable at this size: the server's ctx is 120,000 tokens — a 131,072-token
prompt (+ chat template) exceeds the context window.

## Qwen3.8-Flash-Next IQ2_XS (177B MoE): Strata HIP engine, Radeon AI PRO R9700 (2026-10-28)

```
build: llm_bench.py (OpenAI Chat API) @ http://localhost:9080/v1  (2026-10-28 14:45:45)
```

| model                         |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ----------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |          pp2048 |        551.68 ± 1.55 |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |          pp8192 |       1064.39 ± 1.83 |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |         pp16384 |       1263.20 ± 1.37 |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |         pp32768 |       1301.53 ± 1.14 |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |         pp65536 |       1297.07 ± 0.99 |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |     pp131072 †3 |                    — |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |           tg128 |         74.28 ± 3.25 |
| qwen38fn 177B IQ2_XS (Strata) |  68.03 GiB |   177.00 B | Strata  | R9700 |    1 |   int8 |   int8 |  1 |    1 |           tg256 |         73.95 ± 2.53 |

†3 Not testable at this size: a 131,072-token prompt (+ chat template) exceeds the server's 131k context window.

## Qwen3.8-Flash-Next IQ3_KS (177B MoE): Avalon (llama.cpp fork) HIP engine, Radeon AI PRO R9700 (2026-11-05)

```
build: llm_bench.py (OpenAI Chat API) @ http://localhost:8081/v1  (2026-11-05 10:28:54)
```

| model                         |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ----------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |          pp2048 |       590.40 ± 45.58 |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |          pp8192 |     1942.59 ± 217.76 |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |         pp16384 |      2112.08 ± 52.16 |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |         pp32768 |       2156.26 ± 9.76 |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |         pp65536 |      2136.73 ± 38.70 |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |     pp131072 †4 |                    — |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |           tg128 |        75.82 ± 17.20 |
| qwen38fn 177B IQ3_KS (Avalon) |  88.60 GiB |   177.00 B | Avalon  | R9700 |    1 |   q8_0 |   q4_0 |  1 |    1 |           tg256 |         83.92 ± 5.13 |

†4 Not tested in this run (2026-11-05, pre-dates the agent-scale ladder); the server's 256k context window would allow it.

## vLLM-Radiance, mi50 2× R9700 gfx1201 (2026-11-06)

### Cell A — Qwen3.8-27B-FP8

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:8181/v1  (2026-11-06 21:07:52)
```

| model                          |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |          pp2048 |    2856.11 ± 1030.18 |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |          pp8192 |       3008.54 ± 3.45 |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |         pp16384 |      2709.52 ± 92.58 |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |         pp32768 |       1669.19 ± 3.95 |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |     pp131072 †6 |                    — |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |           tg128 |         34.65 ± 0.02 |
| qwen3.8-27b-fp8 (Radiance TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |           tg256 |         33.93 ± 0.01 |

†6 Not tested in this run (pre-dates the agent-scale ladder); the engine's max-model-len was not recorded in the bench notes.

### Cell B — Qwen3.6-35B-A3B-FP8

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:8181/v1  (2026-11-06 21:56:33)
```

| model                         |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ----------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |          pp2048 |    8190.02 ± 3674.90 |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |          pp8192 |    4974.06 ± 2229.78 |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |         pp16384 |     5078.24 ± 956.97 |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |         pp32768 |     3319.76 ± 251.92 |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |     pp131072 †7 |                    — |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |           tg128 |         17.86 ± 1.34 |
| qwen3.6-35b-a3b-fp8 (Rad TP2) |          – |          – | vLLM    | R9700 |    2 |      – |      – |  – |    – |           tg256 |         17.47 ± 2.29 |

†7 Not tested in this run (pre-dates the agent-scale ladder); the engine's max-model-len was not recorded in the bench notes.

## Qwen3.8-Flash-Next IQ2_XS (177B MoE): Strata v0.2.11 HIP engine, DUAL Radeon AI PRO R9700 (2026-11-07)

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:8381/v1  (2026-11-07 09:30 UTC)
```

| model                     |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |          pp2048 |      2339.16 ± 31.59 |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |          pp8192 |      3087.51 ± 21.33 |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |         pp16384 |      3949.31 ± 24.48 |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |         pp32768 |      4523.00 ± 31.95 |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |         pp65536 |       5449.41 ± 6.46 |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |     pp131072 †8 |                    — |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |           tg128 |         98.22 ± 0.61 |
| qwen3.8-flash-next-iq2_xs |          – |          – | Strata  | R9700 |    2 |      – |      – |  – |    – |           tg256 |         96.65 ± 0.46 |

†8 Not testable at this size: a 131,072-token prompt (+ chat template) exceeds the server's 120k context window.

## Radiance TP2 (w4+int8 production recipe), mi50 :8081 — first bench (2026-11-15)

```
build: llm_bench.py (OpenAI Chat API) @ http://localhost:8081/v1  (2026-11-15 15:53 UTC)
```

| model    |       size |     params | backend  | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| -------- | ---------: | ---------: | -------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |          pp2048 |     7042.80 ± 471.85 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |          pp8192 |     7724.72 ± 135.90 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |         pp16384 |      7661.53 ± 25.81 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |     pp32768 †10 |                    — |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |     pp65536 †10 |                    — |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |    pp131072 †11 |                    — |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |           tg128 |         86.46 ± 1.24 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |           tg256 |         88.32 ± 0.24 |

†10 Not cold-testable at this size: the server's ~30.7k-token page-cache cap makes prefix-cache busting impossible by salt alone — any number here would be an upper bound, not cold-prefill throughput.
†11 Not tested in this run; also beyond the †10 page-cache cap.

### 2026-11-17 re-bench: self-converted W4 RTN (replaces broken official GPTQ artifact)

| model    |       size |     params | backend  | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| -------- | ---------: | ---------: | -------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |          pp2048 |      7914.41 ± 22.43 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |          pp8192 |      8061.64 ± 51.74 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |           tg128 |       167.66 ± 16.59 |

**pp coverage:** this was a targeted re-bench (W4-RTN weights + speculative-decode fix) covering pp2048/pp8192/tg128 only. Full-ladder status for this model/engine: see the section above — pp32768/pp65536 are not cold-testable (†10 page-cache cap), pp131072 was not tested (†11).

## basalt, RTX 5090 host (2026-11-24 … 2026-11-25)

### Inkling 2 Mini

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:9085/v1  (2026-11-24 21:01:20)
```

| model          |       size |     params | backend | gpu | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| -------------- | ---------: | ---------: | ------- | --- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |          pp2048 |    17252.68 ± 331.41 |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |          pp8192 |     19778.18 ± 89.00 |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |         pp16384 |    18769.31 ± 105.43 |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |         pp32768 |     16886.50 ± 21.14 |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |         pp65536 |      13789.40 ± 6.79 |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |    pp131072 †12 |                    — |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |           tg128 |        377.42 ± 1.31 |
| Inkling 2 Mini |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |           tg256 |        349.30 ± 1.51 |

†12 Not tested in this run (pre-dates the agent-scale ladder).

### Qwen3.8-27B-IQ4_XS

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:9081/v1  (2026-11-25 06:47:35)
```

| model              |       size |     params | backend | gpu | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------ | ---------: | ---------: | ------- | --- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |          pp2048 |     16932.01 ± 16.77 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |          pp8192 |     16730.00 ± 93.66 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |         pp16384 |     15605.30 ± 74.10 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |         pp32768 |     13717.05 ± 27.82 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |         pp65536 |     11086.05 ± 17.02 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |    pp131072 †14 |                    — |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |           tg128 |        217.95 ± 2.08 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | RTX 5090 |    1 |      – |      – |  – |    – |           tg256 |        195.88 ± 0.48 |

†14 Not tested in this run (pre-dates the agent-scale ladder).

## 2026-12-07: Qwen4-35B-A3B (iq8r-df2, radiance 2.6.0, TP2) — production :8081

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:8081/v1  (2026-12-08 07:26:58)
```

**Dense method** (random filler tokens):

| model                    |       size |     params | backend  | gpu   | ngpu | type_k | type_v | fa | mmap |  method |            test |                  t/s |
| ------------------------ | ---------: | ---------: | -------- | ----- | ---: | -----: | -----: | -: | ---: | ------: | --------------: | -------------------: |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |          pp2048 |     15334.22 ± 44.58 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |          pp4096 |    14828.08 ± 230.50 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |          pp8192 |     15198.87 ± 87.83 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |         pp16384 |      14987.07 ± 4.46 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |         pp32768 |    14602.70 ± 104.98 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |         pp65536 |     14238.20 ± 53.35 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |    pp131072 †15 |                    — |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |           tg128 |        233.33 ± 0.03 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |   dense |           tg256 |        222.56 ± 0.43 |

**MoE method** (realistic codebase context):

| model                    |       size |     params | backend  | gpu   | ngpu | type_k | type_v | fa | mmap |  method |            test |                  t/s |
| ------------------------ | ---------: | ---------: | -------- | ----- | ---: | -----: | -----: | -: | ---: | ------: | --------------: | -------------------: |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |          pp2048 |    12928.20 ± 398.69 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |          pp4096 |      12736.59 ± 2.14 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |          pp8192 |     13229.64 ± 60.13 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |         pp16384 |    13564.60 ± 136.90 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |     pp32768 †16 |                    — |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |     pp65536 †16 |                    — |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |    pp131072 †17 |                    — |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |           tg128 |        348.70 ± 0.34 |
| qwen4-35b (IQ8R+DFlash2) |  54.19 GiB | 35.0 B A3B | radiance | R9700 |    2 |     i8 |     i8 |  1 |    1 |     moe |           tg256 |        326.19 ± 0.12 |

†15 Not tested in this run (pre-dates the agent-scale ladder); the server's max-model-len 200000 would allow it.
†16 Not measurable with this method: the task content is ~16k tokens, so larger sizes reuse the same content and prefix-cache hits make the runs unmeasurable.
†17 Not tested in this run; also beyond the †16 task-content limit.
