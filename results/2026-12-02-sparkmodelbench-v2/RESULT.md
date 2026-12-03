# SparkModelBench v2 · GLM-5.3-Flash quality, recall, and distribution fidelity (2026-12-02)

Backfill of the three [SparkModelBench v2](https://enntity.github.io/sparkmodelbench/) default quality and fidelity lanes (`quality` expanded to 12 tasks, `needles` 24-query 2-hop retrieval across 16K–128K, and `fidelity` teacher-forced prompt-logprob NLL over 46 short chunks + a contiguous ~32K codebase document) on the same idle pair of NVIDIA DGX Sparks (TP=2, dual-rail ConnectX-7 RoCE v2), paired with the December 1 serving measurements from [`2026-12-01-tp2-competitors/RESULT.md`](../2026-12-01-tp2-competitors/RESULT.md).

## Summary

| Metric (`n=1` quality / 24 needles / 47 fidelity chunks) | **SparkGLM v0.3.7** | MiaAI-Lab `1104` (TF 1.3.0) | KindlingAI `gr8 v1.2.0` |
|---|---:|---:|---:|
| Weights / KV cache | NVIDIA NVFP4 (`FP4-Local`) · FP8 KV | EXL3 4-bpw · FP8 KV | `exlr8` ~3.49 bpw · INT4 KV |
| **SparkIndex (0–100)** | **96.6** | 79.7 | 76.2 |
| **RigMark Quality (12 tasks, 300 s)** | **11/12** (431.1 s) | **11/12** (**311.1 s**) | 9/12\* (308.4 s) |
| Failed quality tasks | `statement-redact` | `statement-redact` | `node-idempotency`, `go-worker-pool`, `statement-redact` |
| **2-hop Needles (16K / 32K / 64K / 128K)** | **24/24** (6/6 · 6/6 · 6/6 · 6/6) | **24/24** (6/6 · 6/6 · 6/6 · 6/6) | **24/24** (6/6 · 6/6 · 6/6 · 6/6) |
| Needles wall time (s) | **223.8** | 331.9 | 290.9 |
| **Fidelity · short NLL (22,380 tok, 46 chunks)** | **1.5314** (PPL 4.625, Δ `0.0000`) | **1.5240** (PPL 4.590, Δ `-0.0074`) | 1.5188 (PPL 4.567, Δ `-0.0126`) |
| **Fidelity · 32K NLL (28,868 tok)** | **0.6996** (Δ `0.0000`) | **0.6962** (Δ `-0.0034`) | *capped (>1,024 prompt logprobs)* |
| Prompt-logprob API mode | `echo` | `prompt_logprobs` | `prompt_logprobs` |

\*KindlingAI `gr8 v1.2.0` passed all grading checks on 9 of 12 tasks and failed `node-idempotency` (acceptance), `go-worker-pool` (public tests and acceptance), and `statement-redact` genuinely. Upstream `rigmark-quality` marks `model_match=false` on all 12 tasks solely because its hardcoded Toilgate alias maps literal `glm-5.3-flash` to `nvidia/GLM-5.3-Flash-NVFP4`.

## SparkIndex pillar breakdown

SparkIndex allocates 45 points on absolute scales to quality, long-context recall, and distribution fidelity (`quality` 25, `fidelity` 20) and 55 points normalized within each model family to serving performance (`c4` 20, `prefill` 15, `decode` 12, `concurrency` 8). Distribution fidelity is anchored to the median of the model's highest-tier official checkpoints (`1.5314` short / `0.6996` 32K) with a `±0.015`-nat deadband; length-capped or unsupported buckets receive 45% conservative credit (`1.8/4.0`).

| Contender | Total | Quality (25) | Recall & Fidelity (20) | C4 (20) | Prefill (15) | Decode (12) | Concurrency (8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SparkGLM v0.3.7** | **96.6** | **23.3** | **20.0** | **19.1** | **15.0** | **12.0** | 7.2 |
| MiaAI-Lab `1104` (TF 1.3.0) | 79.7 | **23.3** | **20.0** | 13.6 | 3.9 | 10.9 | **8.0** |
| KindlingAI `gr8 v1.2.0` | 76.2 | 20.0 | 17.8 | 12.7 | 7.2 | 11.2 | 7.3 |

## Observations

- Expanding RigMark Quality from 4 tasks to 12 separates the 3.49-bpw `exlr8` re-quant (`9/12`) from both 4-bit checkpoints (`11/12` on SparkGLM NVFP4 and MiaAI-Lab 4-bpw EXL3). All three stacks failed `statement-redact` at `n=1` with `reasoning_effort=low`.
- All three stacks scored `24/24` on deterministic 2-hop retrieval through 128K tokens.
- Short-context and 32K prompt-logprob NLL across SparkGLM (`echo`) and MiaAI-Lab (`prompt_logprobs`) agree within `0.0074` nats short and `0.0034` nats at 32K across identical token counts (`22,380` short / `28,868` 32K, zero non-finite logprobs). KindlingAI `gr8` rejects prompt-logprob requests past 1,024 tokens, leaving its 32K fidelity unverified.

## Receipts

Unedited `result.json`, `needles.json`, and `fidelity.json` files sit under `raw/` and are covered by `SHA256SUMS`. Interactive charts and per-task drilldowns live on the [SparkModelBench Public Leaderboard](https://enntity.github.io/sparkmodelbench/).
