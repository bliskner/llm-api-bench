# Benchmark results

Real results from [llm-api-bench](README.md): blocks appended by
`llm_bench.py --output ...` runs against live OpenAI-compatible endpoints,
plus the odd `llama-bench` cross-reference. **Chronological order, newest
block last.**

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
Radiance TP2, basalt — on Radeon AI PRO R9700 (gfx1201) and NVIDIA hosts. The
final section carries llama-bench *native* reference runs (incl. the long-context
pp ladder up to 500k) from the same R9700 hardware.

---

## Qwen3.8-27B: NInfer NVFP4 vs llama.cpp, RTX 5090 (2026-10-07 / 2026-10-14)

> NOT a llama-bench run: NInfer has no llama-bench binary. NInfer rows come from
> the live ninfer-serve :9081 `timings` + journal (DFlash2 K=15, C=1, fp8 KV,
> ctx 120000).
> llama.cpp 79.5 t/s is the 2026-10-07 cutover live-server number (same 160-tok
> thinking prompt, no spec decode, q4_0 KV as in the nvidia-llama-server unit).
> A llama-bench run for the IQ4_XS GGUF is prepared (commented) in run.sh but
> needs nvidia-ninfer stopped first: 14.6 GiB weights + KV won't fit alongside
> NInfer's 26.7 GiB on the 32.6 GiB card — a VRAM limit, so the two engines
> cannot be benched concurrently on this GPU.

### Engine comparison (thinking-mode probes)

| model                         |       size |     params | backend | gpu      | ngpu | type_k | type_v | fa | mmap |                    test |                  t/s |
| ----------------------------- | ---------: | ---------: | ------- | -------- | ---: | -----: | -----: | -: | ---: | ----------------------: | -------------------: |
| qwen38 27B NVFP4 (NInfer)     |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |    fp8 |    fp8 |  1 |    – |           pp30070 (30k) |    9857 (TTFT 3.1 s) |
| qwen38 27B NVFP4 (NInfer)     |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |    fp8 |    fp8 |  1 |    – |   tg160 (think on, K=7) |                189.7 |
| qwen38 27B NVFP4 (NInfer)     |  22.10 GiB |    27.32 B | NInfer  | RTX 5090 |    1 |    fp8 |    fp8 |  1 |    – | tg256 (think off, K=15) |  232.1 ± 17.63 (n=3) |
| qwen38 27B IQ4_XS (llama.cpp) |   14.6 GiB |    27.32 B | CUDA    | RTX 5090 |    1 |   q4_0 |   q4_0 |  1 |    – |  tg160 (think on, live) |                 79.5 |

> Same footing (both thinking ON): 189.7 (NInfer K=7) vs 79.5 (llama.cpp) = 2.4x.
> 232.1 (thinking OFF, K=15): no llama.cpp thinking-off number recorded —
> directional only.
> Prefill 9,857 t/s (NInfer, 30,070 tok) vs llama-bench pp8192 2,519.73 t/s —
> different model (older Qwen3.6-27B Q4_K on the 5090: pp2048 2883.28,
> pp8192 2519.73, pp16384 2272.62, tg128 58.26; llama.cpp pp30070 on the
> IQ4_XS GGUF not yet run — see the VRAM note above).

### Full API ladder (llm_bench.py, 2026-10-14)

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

> NOT a llama-bench run: rows come from the live strata-r9700 :9080 OpenAI API
> (client-side wire measurement, cross-checked against the server's `timings`
> extension; per-run detail on stderr, not written here).
> IQ2_XS (Unsloth GSQ-RCO), attention + hot experts on gfx1201 (RDNA4, 32 GB),
> ~46 GiB of expert weights mmap'd from RAM, cold experts streamed over PCIe
> Gen4 x4 (~7.2 GB/s; Matisse-gen switch in the path is the platform ceiling).
> 131k ctx, int8 KV (32k tokens VRAM-resident), spec 4 + MTP. C=1 idle endpoint,
> thinking OFF, temp 0 (greedy), one run per salt (prefix cache busted per run).
> Salted pp runs are COLD: every run is a fresh prompt, so prefill includes
> streaming routed experts over PCIe (warm agentic traffic instead hits the
> expert cache at ~97-99%).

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

> NOT a llama-bench run: rows come from the live Avalon llama-server :8081
> OpenAI API (llm_bench.py, client-side wire measurement; server `timings`
> cross-checked in the Phase B probes — same shape, IO-bound).
> IQ3_KS (Avalon's custom ~3-bit quant, 88.6 GB), attention + the 49-layer
> expert-cache scaffolding on gfx1201 (RDNA4, 32 GB); the routed-expert bank
> is mmap'd from NVMe (~4.9 GB/s) on a 14.6 GB RAM host (page cache = the RAM
> layer; ~0.3 GB free RAM steady).
> 256k ctx, q8_0 K / q4_0 V KV, MTP draft (2 tokens, ~100% acceptance on short
> gen), C=1 idle endpoint, thinking OFF, temp 0 (greedy), 3 runs per test,
> salts bust the prefix cache (all runs cached: 0).
> Cold prefill is IO-bound: each salted run re-streams most of the expert bank,
> so pp plateaus at ~2.1k t/s from 8k up (NVMe/compute balance) and pp2048
> shows the per-session cold-start floor (~3 s fixed NVMe re-read + kernel
> warmup).
> Warm agentic traffic hits the page-cache hot pages (decode measured 62-84
> t/s here; community ref 86.6 t/s was on a 64 GB RAM R9700 box). Strata
> IQ2_XS on .55 (2026-10-28): pp plateau ~1.3k t/s, tg ~74 t/s.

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

## Qwen3.8-Flash-Next IQ2_XS (177B MoE): Strata v0.1.43 HIP engine, DUAL Radeon AI PRO R9700 (2026-11-06)

> NOT a llama-bench run: rows come from the live Strata serve/server.py :8181
> OpenAI API (llm_bench.py, client-side wire measurement).
> IQ2_XS (GSQ-RCO, 68 GiB: 39.2 GiB experts + 28.8 GiB PLE n-gram table),
> pipeline layer split across BOTH R9700s (auto: layers 0-23 on GPU0,
> 24-47+head on GPU1; each card holds its dense copy + its own 12288-slot
> expert cache, ~16-17 GiB; PCIe link 28.8 GB/s, pcie_frac 0.55, split
> overlap + chunk16k + STRATA_RESIDENT_HEADROOM_GIB=6).
> --resident-experts low-RAM mode: ~48 GiB footprint on a 14.6 GB RAM host
> (expert bank mmap'd from NVMe, hot part locked in RAM; KV int8 in VRAM,
> streaming off).
> 131k ctx, spec 4 + MTP (950 MiB), C=1 idle endpoint, thinking OFF, temp 0
> (greedy), 3 runs per test, salts bust the prefix cache (all runs cached: 0).
> NOTE: RAM page cache was warm (model downloaded minutes before the run; the
> cold restart canary 10 min later gave identical numbers, so the bank stayed
> RAM-resident).
> A true cold NVMe regime (fresh boot, page cache evicted) would be slower on
> the cold leg; NVMe ~4.9 GB/s.
> vs the same model on .55 (2026-10-28, 1-GPU, 62.7 GB RAM, PCIe Gen4 x4
> 7.2 GB/s): pp plateau ~1.3k t/s, tg ~74 t/s -> the dual-R9700 + 28.8 GB/s
> PCIe link + RAM-warm bank dominates (pp32768 2331, pp65536 2733, tg128 81.9).
> vs Avalon IQ3_KS on this box (2026-11-05, 1-GPU, 88.6 GB bank): Strata wins
> cold/short prefill (pp2048 1611 vs 590 = 2.7x), wins long prefill (pp65536
> 2733 vs 2137 = +28%), loses 8-16k (1822/1849 vs 1943/2112 = -6..-12%),
> decode is a wash (tg128 81.9 vs 75.8, tg256 77.1 vs 83.9). Quant quality
> differs (IQ2_XS ~2-bit vs IQ3_KS ~3-bit).

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:8181/v1  (2026-11-06 14:0x)
```

| model                               |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ----------------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |          pp2048 |       1611.40 ± 1.94 |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |          pp8192 |       1821.95 ± 5.22 |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |         pp16384 |       1849.34 ± 2.85 |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |         pp32768 |       2331.59 ± 3.76 |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |         pp65536 |       2733.42 ± 0.83 |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |     pp131072 †5 |                    — |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |           tg128 |         81.94 ± 0.04 |
| qwen38fn 177B IQ2_XS (Strata 2-GPU) |  68.03 GiB |   177.00 B | Strata  | R9700 |    2 |   int8 |   int8 |  1 |    1 |           tg256 |         77.09 ± 0.30 |

†5 Not testable at this size: a 131,072-token prompt (+ chat template) exceeds the server's 131k context window.

## vLLM-Radiance, mi50 2× R9700 gfx1201 (2026-11-06)

> `magiccodingman/vllm-radiance:latest`. Two cells, one evening.

### Cell A — Qwen3.8-27B-FP8

> Official Qwen native FP8 e4m3, 28.77 GiB weights.
> engine: `vllm serve ... -tp 2` (DUAL R9700 tensor-parallel), kv-cache fp8,
> enable-prefix-caching, default gpu-mem-util 0.9, max_num_seqs 192 (GDN/Mamba
> cap).
> single-GPU (TP1) NOT POSSIBLE for this model on a 32 GB card (see
> FINDINGS.md in the source repo).
> bench params: r=3 runs, temp 0, thinking off, C=1 idle, salted/cold
> (cached=0).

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

> Official Qwen MoE fine-grained FP8, 34.92 GiB weights.
> enable-prefix-caching, `--gpu-memory-utilization 0.90 --enforce-eager`
> (default util OOM'd at cudagraph capture; eager also dodged a 25-min compile
> hang on this 14 GB-RAM host).
> single-GPU (TP1) NOT POSSIBLE: 34.9 GiB weights > one 32 GB card (evidenced
> SKIP in FINDINGS.md).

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

> NOT a llama-bench run: rows come from the live Strata server :8381 OpenAI API
> (llm_bench.py, client-side wire measurement). Freshly-built local v0.2.11
> (mi50 ROCm 7.2.4 build), 2-GPU pipeline split, ctx 120k, DISJOINT_ADAPT +
> PROMPT_DIRECT on.
> IQ2_XS (GSQ-RCO, 68 GiB model tree at /home/user/models/strata/).
> C=1 idle endpoint (Avalon down; nothing else on the GPUs), thinking OFF,
> temp 0 (greedy), 3 runs per test, salts bust the prefix cache (all final
> rows cached: 0; one intermediate pp65536 run1 hit 16384 cached tokens and
> was auto-retried with a fresh salt by the tool). No per-request --timeout
> (900s) hits observed.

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

## Strata v0.2.11 UD-Q4_K_XL, RERUN on 60 GB RAM (was 14.6 GB), :8381 throwaway (2026-11-14)

> Same recipe as the 2026-11-19 block in the source repo: native GGUF shards +
> repacked compat pack (/tmp/rad-q4pack, tools/iq_pack.py --compat-bf16). The
> ONLY variable is system RAM: 14.6 GiB -> ~60 GiB usable (+15 GiB swap).
> r=3, thinking off, temp 0, C=1 idle, salted/cold; prod :8081 stopped for the
> run, restored + pong-verified after.
> gpu column: the throwaway ran on the mi50 R9700 host, but this run's GPU
> count (TP/pipeline width) was not recorded in the source data — `ngpu`
> shows `–`.
> RESULT: every expert now lives in the page cache instead of re-streaming
> from NVMe. Decode x3.7-5 vs the 14.6 GB numbers, cold TTFT 4.4x better
> (33.6 s -> 7.5 s), expert-cache hit rate 98.5-99% per request.
> This is exactly the upgrade effect the 2026-11-12 entry predicted ("even
> all-in-RAM stays slower than IQ2_XS" -- confirmed: tg128 66 t/s vs prod
> IQ2_XS 98 t/s measured same box same day).

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:8381/v1  (2026-11-14 19:02 UTC)
```

| model                         |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ----------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |          pp2048 |        669.01 ± 6.75 |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |          pp8192 |      1714.67 ± 17.12 |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |         pp16384 |     2160.19 ± 132.61 |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |         pp32768 |      2427.64 ± 59.80 |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |     pp131072 †9 |                    — |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |           tg128 |         66.06 ± 6.65 |
| qwen3.8-flash-next ud-q4-k-xl |     ~77 GB |     177B M | Strata  | R9700 |    – |      – |      – |  – |    – |           tg256 |         68.28 ± 1.61 |

†9 Not tested in this run (pre-dates the agent-scale ladder).

MoE task-mode (auto): prompt 15,988 tok; was: cold TTFT 33.6 s / warm decode
27→32 t/s at 14.6 GB RAM:

| test  | prompt_tok | TTFT(s) | total(s) | dec_tok | dec(t/s) |
| ----- | ---------: | ------: | -------: | ------: | -------: |
| cold  |      15988 |   7.521 |   13.424 |     464 |    79.39 |
| warm1 |      15988 |   0.116 |    4.761 |     411 |    88.48 |
| warm2 |      15988 |   0.098 |    4.586 |     411 |    91.58 |
| warm3 |      15988 |   0.098 |    5.131 |     452 |    90.54 |

## Radiance TP2 (w4+int8 production recipe), mi50 :8081 — first bench (2026-11-15)

> `qwen3.8-next-flash-fp8-iq4r-moe.rad`, mi50 (192.168.5.157) :8081,
> post-Strata-Q4-cutover.
> r=3, thinking off, temp 0, C=1 idle, salted/cold where measurable.
> NOTE on measurement method: this Radiance build streams the ENTIRE answer as
> ONE SSE content chunk, so tg128/tg256 here are SERVER-reported decode rates
> (radiance's own `timings` block), not client-side arrival timestamps —
> llm_bench.py was patched (2026-11-15) to fall back to that when it detects a
> single-chunk stream; see tests/test_tg_single_chunk.py.
> pp32768/pp65536 are NOT INCLUDED: a ~30.7k-token server-side page-cache cap
> means those sizes cannot be busted cold by swapping only the leading salt
> word (verified deterministically cached=30720 for every distinct salt tried
> at 65k). Treat any number there as an upper bound, not cold-prefill
> throughput — tooling follow-up would need full-content regeneration per run.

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

†10 Not cold-testable at this size: the server's ~30.7k-token page-cache cap makes prefix-cache busting impossible by salt alone (see note above) — any number here would be an upper bound, not cold-prefill throughput.
†11 Not tested in this run; also beyond the †10 page-cache cap.

MoE task-mode (auto-triggered on 'qwen4exp'): prompt 15,988 tok
(pipeflow-task-v1); sustained decode ≈86 t/s pure (total − TTFT). Compare prod
Strata IQ2_XS same box same harness: cold TTFT 4.90 s → 2.25 s here (−54%);
warm decode 76–98 t/s (Strata, from 2026-11-07 era) vs 86 t/s here — in line,
slightly under, consistent with draft_n_accepted=0 observed on every request
(speculative decoding appears inactive/inert at temp 0 greedy on this model,
needs a separate investigation — out of scope for today's bench).

| test  | prompt_tok | TTFT(s) | total(s) | dec_tok |  dec(t/s) |
| ----- | ---------: | ------: | -------: | ------: | --------: |
| cold  |      15988 |   2.246 |    8.227 |     512 |       nan |
| warm1 |      15988 |   0.275 |    6.212 |     512 |       nan |
| warm2 |      15988 |   0.274 |    6.207 |     512 |       nan |
| warm3 |      15988 |   0.273 |    6.203 |     512 |       nan |

(`nan` = known limitation of task-mode's client-side decode calc under
single-chunk streaming; the real sustained rate is total_s − TTFT, computed
above as ~86 t/s.)

Summary vs Strata IQ2_XS prod baseline (same box, same harness, same-day-era
comparisons):

| metric               | Strata IQ2_XS | Radiance w4+int8 |                                                        delta |
| -------------------- | ------------: | ---------------: |                                                        ----: |
| pp2048 (t/s)         |          2339 |             7043 |                                                        +201% |
| pp8192 (t/s)         |          3088 |             7725 |                                                        +150% |
| pp16384 (t/s)        |          3949 |             7662 |                                                         +94% |
| tg128 (t/s)          |            98 |               86 | -12% (server-reported; radiance's spec-decode is inert here) |
| tg256 (t/s)          |            97 |               88 |                                            -9% (same caveat) |
| task-mode cold TTFT  |        4.90 s |           2.25 s |                                                         -54% |

Prefill dominates the win, matching the pre-cutover prediction (see
docs/mi50-ram-upgrade-flash-next.md in the source repo).

### 2026-11-17 re-bench: self-converted W4 RTN (replaces broken official GPTQ artifact)

> Root cause confirmed: the publisher's pre-converted .rad was defective
> (content-loss bug, all tokens decoded but only first fragment returned).
> Fixed by local re-conversion from bf16 checkpoint using qwen4exp-w4.recipe
> (plain Round-To-Nearest). Chat template added via --override-chat-template
> (was missing from initial conversion). MTP spec-decode now active.

| model    |       size |     params | backend  | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| -------- | ---------: | ---------: | -------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |          pp2048 |      7914.41 ± 22.43 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |          pp8192 |      8061.64 ± 51.74 |
| qwen4exp |          – |          – | Radiance | R9700 |    2 |      – |      – |  – |    – |           tg128 |       167.66 ± 16.59 |

**pp coverage:** this was a targeted re-bench (W4-RTN weights + speculative-decode fix) covering pp2048/pp8192/tg128 only. Full-ladder status for this model/engine: see the 2026-11-15 section — pp32768/pp65536 are not cold-testable (†10 page-cache cap), pp131072 was not tested (†11).

Task-mode results — qwen4exp @ 2026-11-17 04:37:09:

| test  | prompt_tok | TTFT(s) | total(s) | dec_tok | dec(t/s) |
| ----- | ---------: | ------: | -------: | ------: | -------: |
| cold  |      15988 |   2.131 |    4.927 |     512 |   183.42 |
| warm1 |      15988 |   0.263 |    2.844 |     512 |   198.41 |
| warm2 |      15988 |   0.264 |    2.846 |     512 |   198.41 |
| warm3 |      15988 |   0.264 |    2.849 |     512 |   198.31 |

Delta vs the previous session's Radiance numbers (official GPTQ, BROKEN):

| metric              | previous | this run |                                            delta |
| ------------------- | -------: | -------: |                                            ----: |
| pp2048 (t/s)        |     7043 |     7914 |                                             +12% |
| pp8192 (t/s)        |     7725 |     8062 |               +4% (previous had higher variance) |
| tg128 (t/s)         |       86 |      168 | +95% (spec decode now active with clean weights) |
| task cold TTFT      |   2.25 s |   2.13 s |                                              -5% |
| task warm decode    |  ~86 t/s |  198 t/s |        +130% (MTP accepting drafts properly now) |

Speculative decoding (draft_n_accepted > 0) is the main driver of the decode
speedup.

## basalt, NVIDIA host (2026-11-24 … 2026-11-25)

Three models, one evening, same host (`:9085` / `:9081`). All rows are
llm_bench.py client-side wire measurements against live OpenAI endpoints.
The source data did not record the GPU model or count for this host, so the
tables' `gpu`/`ngpu` columns show `–`.

### Inkling 2 Mini

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:9085/v1  (2026-11-24 21:01:20)
```

| model          |       size |     params | backend | gpu | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| -------------- | ---------: | ---------: | ------- | --- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |          pp2048 |    17252.68 ± 331.41 |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |          pp8192 |     19778.18 ± 89.00 |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp16384 |    18769.31 ± 105.43 |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp32768 |     16886.50 ± 21.14 |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp65536 |      13789.40 ± 6.79 |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |    pp131072 †12 |                    — |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |           tg128 |        377.42 ± 1.31 |
| Inkling 2 Mini |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |           tg256 |        349.30 ± 1.51 |

†12 Not tested in this run (pre-dates the agent-scale ladder).

### Qwen3.8-27B QUASAR NVFP4

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:9085/v1  (2026-11-24 21:21:55)
```

| model                    |       size |     params | backend | gpu | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------ | ---------: | ---------: | ------- | --- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |          pp2048 |     16963.13 ± 16.16 |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |          pp8192 |    16765.41 ± 103.85 |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp16384 |     15643.49 ± 80.42 |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp32768 |     13767.10 ± 27.95 |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp65536 |     11123.20 ± 15.54 |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |    pp131072 †13 |                    — |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |           tg128 |        216.76 ± 0.91 |
| Qwen3.8-27B QUASAR NVFP4 |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |           tg256 |        195.99 ± 0.47 |

†13 Not tested in this run (pre-dates the agent-scale ladder).

### Qwen3.8-27B-IQ4_XS

```
build: llm_bench.py (OpenAI Chat API) @ http://127.0.0.1:9081/v1  (2026-11-25 06:47:35)
```

| model              |       size |     params | backend | gpu | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------ | ---------: | ---------: | ------- | --- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |          pp2048 |     16932.01 ± 16.77 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |          pp8192 |     16730.00 ± 93.66 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp16384 |     15605.30 ± 74.10 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp32768 |     13717.05 ± 27.82 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |         pp65536 |     11086.05 ± 17.02 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |    pp131072 †14 |                    — |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |           tg128 |        217.95 ± 2.08 |
| Qwen3.8-27B-IQ4_XS |          – |          – | basalt  | –   |    – |      – |      – |  – |    – |           tg256 |        195.88 ± 0.48 |

†14 Not tested in this run (pre-dates the agent-scale ladder).

## 2026-12-07: Qwen4-35B-A3B (iq8r-df2, radiance 2.6.0, TP2) — production :8081

> Official container StillDeadcode/qwen4-35b-a3b-iq8r-rtn (RTN int8,
> Hadamard-rotated) with DFlash2 drafter merged in — 54.19 GiB, NOT a
> self-converted artifact.
> Radiance 2.6.0, single TP2 instance across both R9700s (tp2 wht6),
> kv-cache-dtype i8, checkpoint-slots 32, max-model-len 200000, seqs 16, auto
> speculation from the container's own drafter (block 8, target_layer_ids
> 19/23/27/31/35, mask_token_id 248077, depth auto = 7).
> Same parameters as the 2026-11-17 block: `-p 2048,4096,8192,16384,32768,65536
> -n 128,256 -r 3`, thinking off, task mode on (same 16000-tok pipeflow probe
> prompt). NOT a llama-bench run: numbers come from the live radiance-mi50
> :8081 OpenAI API (client-side wire measurement).
> Note: the moe method (realistic-context) table below only covers
> pp2048-pp16384 + tg128/tg256. The task probe content is 16,000 tokens, so
> pp32768/pp65536 reuse the same 16k content and prefix-cache hits make those
> retries unmeasurable with this engine (the 2026-11-17 block lists moe
> pp32768 from its engine/config at the time).
> Dense-method pp32768/pp65536 below are valid. Prefix cache was deliberately
> left enabled throughout (production setting, not a bench-tuning hack).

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
†16 Not measurable with this method: the task content is ~16k tokens, so larger sizes reuse the same content and prefix-cache hits make the runs unmeasurable (see note above).
†17 Not tested in this run; also beyond the †16 task-content limit.

---

## Reference: llama-bench NATIVE runs — Qwen3.6-35B-A3B Q4_K on R9700 (single & dual GPU)

> Transferred from the rocm-llm bench file: these are **llama-bench native
> binary runs** (ROCm HIP, gfx1201 R9700 32 GB, build 928b486b0 (9108), q4_0 KV,
> mmap off), NOT llm-api-bench API measurements — different engine than the
> Strata/Avalon/Radiance blocks above, same hardware family. They are included
> because they are the only ladder reaching the 128k–500k agent-scale prefill
> points on this GPU, and they bound what the API engines above could reach.
> Model: Qwen3.6-35B-A3B UD-Q4_K_XL GGUF (table name `qwen35moe 35B.A3B
> Q4_K - Medium`, 20.81 GiB, 34.66 B).

### Single GPU (`-b 2048 -ub 2048`)

| model                           |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |          pp2048 |       2995.04 ± 8.24 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |          pp8192 |      2683.09 ± 20.13 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |         pp16384 |       2313.17 ± 3.40 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |         pp32768 |       1877.71 ± 0.93 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |         pp65536 |       1363.47 ± 0.19 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |        pp131072 |        880.49 ± 0.08 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |        pp196608 |        651.30 ± 0.04 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |        pp250000 |        537.53 ± 0.03 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |        pp500000 |        295.66 ± 0.03 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    1 |   q4_0 |   q4_0 |  1 |    0 |     pp750000 †2 |                    — |

†2 Attempted, **failed at context creation** (`main: error: failed to create
context`): the KV cache for a 750k-token prompt does not fit the 32 GB card —
effectively OOM. pp1000000 (next ladder step in run.sh) was never reached.

### Dual GPU, increased batches (`-b 8192 -ub 8192`)

| model                           |       size |     params | backend | gpu   | ngpu | type_k | type_v | fa | mmap |            test |                  t/s |
| ------------------------------- | ---------: | ---------: | ------- | ----- | ---: | -----: | -----: | -: | ---: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |          pp2048 |     2632.14 ± 134.43 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |          pp8192 |       2372.26 ± 2.79 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |         pp16384 |       2619.18 ± 4.24 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |         pp32768 |       2470.45 ± 0.43 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |         pp65536 |       1995.55 ± 0.62 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |        pp130000 |       898.51 ± 20.05 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | ROCm    | R9700 |    2 |   q4_0 |   q4_0 |  1 |    0 |           tg128 |         68.99 ± 0.29 |