<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# glm-5.3-flash-atlas · SparkModelBench

2x NVIDIA DGX Spark (GB10, 128 GB unified memory each) · SparkGLM v0.3.7 (Enntity/atlas spark @ 4d9cccfbb, LLooM profile 4x1m)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds the staggered four-request field guide.

Comparison `glm53-tp2-h2h-20261201` · suite `144d125d42e6`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 17.00 | 526 |
| go-transfer-ledger | True | True | 74.10 | 2159 |
| payment-recovery | True | True | 9.00 | 261 |
| evidence-revisions | True | True | 3.70 | 101 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 68.22 | 32.10 | 2203 | 5/5 |
| prose | 39.57 | 25.99 | 1007 | 5/5 |
| structured | 93.72 | 5.36 | 441 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 51.88 | 58.97 | 0.61 |
| 2 | 66.12 | 38.86 | 1.12 |
| 4 | 81.11 | 24.27 | 1.91 |
| 8 | 80.91 | 22.96 | 6.75 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 43.50 | 5.30, 15.22, 20.37, 7.74 | 3.12 | True |
| 1 | 42.35 | 5.40, 15.18, 19.79, 7.73 | 2.90 | True |
| 2 | 43.32 | 5.30, 15.20, 20.04, 7.73 | 2.91 | True |
| 3 | 43.21 | 5.30, 15.21, 19.70, 7.75 | 2.90 | True |

Median measured wall time **43.21 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 2.71 | 3,017.09 | 0.15 | 55,374.17 | zero cached tokens reported |
| 32768 | 10.08 | 3,251.26 | 0.16 | 202,038.39 | zero cached tokens reported |
| 65536 | 20.13 | 3,255.62 | 0.17 | 392,795.71 | zero cached tokens reported |
| 131072 | 41.03 | 3,194.81 | 0.18 | 737,333.00 | zero cached tokens reported |
| 262144 | 86.72 | 3,022.75 | 0.20 | 1,343,391.28 | zero cached tokens reported |
