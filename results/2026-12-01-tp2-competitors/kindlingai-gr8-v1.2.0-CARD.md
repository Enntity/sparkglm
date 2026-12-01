<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# glm-5.3-flash · SparkModelBench

2x NVIDIA DGX Spark (GB10, 128 GB unified memory each) · KindlingAI gr8 v1.2.0 (kindlingai/recipes @ 04f3e6ed, TUNE=speed)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds the staggered four-request field guide.

Comparison `glm53-tp2-h2h-20261201` · suite `144d125d42e6`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | False | True | 13.50 | 560 |
| go-transfer-ledger | False | True | 93.40 | 2159 |
| payment-recovery | False | True | 7.10 | 287 |
| evidence-revisions | False | True | 3.20 | 96 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 63.77 | 35.02 | 2196 | 5/5 |
| prose | 36.62 | 28.55 | 1031 | 5/5 |
| structured | 88.24 | 5.36 | 437 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 50.13 | 54.09 | 0.41 |
| 2 | 63.98 | 37.17 | 0.76 |
| 4 | 81.92 | 24.16 | 1.56 |
| 8 | 82.19 | 23.94 | 7.71 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 76.88 | 10.41, 51.56, 65.81, 41.57 | 2.33 | True |
| 1 | 76.59 | 10.15, 51.15, —, 41.06 | 2.33 | False |
| 2 | 77.08 | 10.39, 51.99, —, 41.91 | 2.34 | False |
| 3 | 71.77 | 10.22, 39.63, —, 55.89 | 2.34 | False |

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 4.71 | 1,738.29 | 4.71 | 1,737.85 | zero cached tokens reported |
| 32768 | 18.77 | 1,746.17 | 4.96 | 6,612.75 | zero cached tokens reported |
| 65536 | 38.42 | 1,705.58 | 5.26 | 12,464.42 | zero cached tokens reported |
| 131072 | 80.97 | 1,618.85 | 5.86 | 22,350.10 | zero cached tokens reported |

Outside the declared context limit including output reserve: 262144.
