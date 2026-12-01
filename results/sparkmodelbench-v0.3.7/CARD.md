<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkGLM v0.3.7 · SparkModelBench

Measured December 1, 2026 on the released v0.3.7 image (`ghcr.io/enntity/atlas-sparkglm:e7a4ddf3f99e`, engine `Enntity/atlas` `spark` @ `4d9cccfbb`) in Spark mode, with GLM-5.3-Flash FP4-Local and two DGX Sparks (TP=2). RigMark protocol 1.3.0, RigMark Quality v0.0.2, low reasoning effort. [Measured SparkModelBench revision](https://github.com/enntity/sparkmodelbench/tree/2b9ce8ce5ec1ddb495dc94b8b31ec610ef044d80).

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds the staggered four-request field guide.

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 16.50 | 567 |
| go-transfer-ledger | False | True | 84.10 | 2208 |
| payment-recovery | True | True | 8.10 | 254 |
| evidence-revisions | True | True | 3.90 | 127 |

*Note: This release qualification run used SparkModelBench `2b9ce8c` prior to [alexellis/rigmark-quality#8](https://github.com/alexellis/rigmark-quality/pull/8) (empty-account evaluator mismatch in `go-transfer-ledger`). On the updated suite (`144d125`), the same v0.3.7 image passed **4/4** RigMark Quality tasks ([TP2 head-to-head scorecard](../2026-12-01-tp2-competitors/sparkglm-v0.3.7-CARD.md)).*

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 70.04 | 27.51 | 1889 | 5/5 |
| prose | 40.23 | 26.37 | 1030 | 5/5 |
| structured | 93.34 | 5.44 | 446 | 5/5 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 42.43 | 5.36, 15.17, 19.67, 7.64 | 2.90 | True |
| 1 | 42.08 | 5.36, 15.14, 19.68, 7.64 | 2.91 | True |
| 2 | 43.34 | 5.37, 15.17, 19.51, 7.66 | 2.87 | True |
| 3 | 42.77 | 5.25, 15.15, 19.63, 7.63 | 2.88 | True |

Median measured wall time **42.77 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 2.69 | 3,040.47 | 0.15 | 54,626.44 | zero cached tokens reported |
| 32768 | 10.02 | 3,268.96 | 0.15 | 216,544.85 | zero cached tokens reported |
| 65536 | 19.99 | 3,278.01 | 0.15 | 424,607.21 | zero cached tokens reported |
| 131072 | 40.86 | 3,208.12 | 0.17 | 781,763.31 | zero cached tokens reported |
| 262144 | 86.28 | 3,038.36 | 0.19 | 1,405,710.92 | zero cached tokens reported |

![SparkGLM v0.3.7 vs v0.3.6 prefill rate and time to first token on two Sparks](prefill.png)
