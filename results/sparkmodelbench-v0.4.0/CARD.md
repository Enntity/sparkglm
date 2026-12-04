<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkGLM v0.4.0 · SparkModelBench

Measured December 3, 2026 on two DGX Sparks (TP=2, dual-rail 200G ConnectX-7 RoCE v2) running SparkGLM v0.4.0 (`ghcr.io/enntity/atlas-sparkglm:dfad72fd0342`, engine `Enntity/atlas` `spark` @ `bb9e2b823`, profile `4x1m`, `util=0.91`, display carveout, 48 GiB NVMe prefix cache) in Spark mode with GLM-5.3-Flash FP4-Local and the opt-in **DSpine2** drafter (`SPARKGLM_DRAFTER=dspine2`, `0xSero/GLM-5.3-Flash-DSpine` @ `2c0a63b9`, `γ=16`). RigMark protocol 1.3.0, RigMark Quality (12-task suite), low reasoning effort. [Measured SparkModelBench revision](https://github.com/enntity/sparkmodelbench/tree/385992b5a9700fec01631c7fc4b869a1b0a843f0).

The default Apache-2.0 DFlash2 drafter (`incoai/GLM-5.3-Flash-DFlash2` @ `6cc6c481`, `γ=8`) remains the default and was verified on the same engine build (`bb9e2b823`): exact token-for-token `T=0` parity against `disable_mtp=true` across prose, code, and structured prompts, and 4/4 C4 batch invariance.

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkglm-v0.4.0-dspine2-tp2` · suite `385992b5a970`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 15.50 | 567 |
| node-idempotency | True | True | 27.10 | 1361 |
| go-worker-pool | True | True | 166.60 | 3378 |
| go-transfer-ledger | True | True | 83.20 | 2213 |
| statement-redact | False | True | 52.10 | 2033 |
| stock-transfer | True | True | 6.00 | 139 |
| payment-recovery | True | True | 8.10 | 254 |
| ticket-routing | True | True | 4.90 | 107 |
| evidence-revisions | True | True | 3.80 | 127 |
| multilingual-evidence | True | True | 3.60 | 145 |
| long-context-retrieval | True | True | 5.70 | 41 |
| security-boundary | True | True | 6.90 | 287 |

11/12 passed in 383.5 s total (v0.3.7 DFlash2: 11/12 in 431.1 s, failing the same `statement-redact` task at `n=1`, low reasoning effort).

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 22,380 | 1.53137 | 4.62 | 0 | 70.93 |
| Long 32K doc | 28,868 | 0.69964 | 2.01 | 0 | 54.03 |
| Overall | 51,248 | 1.06285 | 2.89 | 0 | 124.96 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 222.68 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 13,281 | 6/6 | 17.15 |
| 32768 | 26,436 | 6/6 | 30.57 |
| 65536 | 52,880 | 6/6 | 72.80 |
| 131072 | 100,064 | 6/6 | 102.16 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 71.89 | 29.83 | 2184 | 5/5 |
| prose | 40.06 | 25.84 | 1024 | 5/5 |
| structured | 110.41 | 4.54 | 442 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 52.54 | 60.31 | 0.63 |
| 2 | 66.49 | 39.03 | 1.09 |
| 4 | 81.15 | 24.83 | 2.17 |
| 8 | 82.45 | 23.88 | 6.99 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 42.55 | 5.31, 15.24, 19.83, 7.79 | 2.89 | True |
| 1 | 42.68 | 5.29, 15.29, 19.65, 7.75 | 2.90 | True |
| 2 | 43.72 | 5.30, 15.31, 19.79, 7.83 | 2.89 | True |
| 3 | 42.96 | 5.28, 15.17, 19.66, 7.72 | 2.90 | True |

Median measured wall time **42.96 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 2.72 | 3,012.44 | 0.15 | 54,272.50 | zero cached tokens reported |
| 32768 | 10.06 | 3,256.56 | 0.15 | 216,276.15 | zero cached tokens reported |
| 65536 | 20.07 | 3,265.95 | 0.15 | 422,216.35 | zero cached tokens reported |
| 131072 | 40.93 | 3,202.09 | 0.17 | 783,684.40 | zero cached tokens reported |
| 262144 | 86.37 | 3,035.28 | 0.18 | 1,440,003.52 | zero cached tokens reported |
