<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkGLM v0.3.7 vs KindlingAI gr8 v1.2.0 and MiaAI-Lab 1104 (TensorFold 1.3.0) on two DGX Sparks (2026-12-01)

Three ways to serve **GLM-5.3-Flash** on the same idle pair of NVIDIA DGX Sparks (GB10, 128 GB unified memory each, direct dual-rail ConnectX-7 RoCE v2), measured back-to-back with [SparkModelBench](https://github.com/Enntity/sparkmodelbench) at commit `144d125` (RigMark protocol 1.3.0 @ `946394fa`, RigMark Quality @ `Enntity/rigmark-quality@452be9d` for [alexellis/rigmark-quality#8](https://github.com/alexellis/rigmark-quality/pull/8)), using the same `--comparison-id` and `--trial` salt (`glm53-tp2-h2h-20261201`), `--effort low`, head-node loopback client, and all five lanes (`decode`, `prefill`, `c4`, `quality`, `concurrency`).

![SparkGLM v0.3.7 head-to-head headliner on 2 x DGX Spark](headliner.png)

![GLM-5.3-Flash on 2 x DGX Spark (TP2) SparkModelBench comparison](comparison.png)

## Contenders

This is a **full-stack comparison on identical hardware**, not an identical-checkpoint comparison: each project ships or targets its own weight format and KV representation.

| Contender | Engine & pin | Checkpoint & revision | Weights / KV / Drafter | Context / slots as run |
|---|---|---|---|---|
| **SparkGLM v0.3.7** | `Enntity/atlas` `spark` @ `4d9cccfbb` (`ghcr.io/enntity/atlas-sparkglm@sha256:f4e84be0f37e`, profile `4x1m`) | `nvidia/GLM-5.3-Flash-FP4-Local` @ `76348ddb2be2` | Spark mode: NVFP4 W4A4 routed experts, calibrated FP4 KDA decode & shared experts, checkpoint MXFP8/FP8/BF16 prefill & attention · FP8 KV (TP2 sharded) · DFlash2 + copy drafts | 1,048,576 / 4 slots (48 GB disk prefix cache) |
| **KindlingAI `gr8 v1.2.0`** | `kindlingai/recipes` @ `04f3e6ed`, `ghcr.io/kindlingai/gr8:v1.2.0@sha256:3de05aab8cda` (`TUNE=speed`, `ALLOW_THINKING_OFF=1`) | `kindlingai/glm-5.3-flash-exlr8-k2-k3-k4` @ `901ad084f0af` (`bit349` manifest) | `exlr8 bit349` (~3.49 bpw mixed K3/K4 routed experts) · `int4` KV · DFlash2 @ `bf582e4e` (single-request DFlash2, MTP when concurrent) | 262,144 / 4 slots (2,097,152 KV pool, aligned disk cache) |
| **MiaAI-Lab `1104` (TensorFold 1.3.0)** | `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104` @ `6c55c20d` (TensorFold 1.3.0 @ `81de26f6` + 16 patches, `L2PF=1`, PDL; dual-rail launcher fix below) | `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` @ `76c0b517` | EXL3 4-bit routed experts (`mcg` codebook), Q8 dense, BF16 `lm_head` · FP8 KV (shared 512-row page pool) · DFlash2 @ `bf582e4e` (4-bit linears) + copy drafts | 1,048,576 / 4 slots (2,539,008 KV pool, 5.0 GiB prompt cache) |

## Results

Medians across SparkModelBench repetitions (`n=5` decode, `n=3` pairs per prefill depth, `n=3` measured staggered C4 rounds after warm-up, `n=1` per RigMark Quality task, `n=3` rounds per concurrency level).

| Metric | SparkGLM v0.3.7 | KindlingAI `gr8 v1.2.0` | MiaAI-Lab `1104` (TF 1.3.0) |
|---|---:|---:|---:|
| **Decode · code (tok/s)** | **68.22** | 63.77 | 61.97 |
| **Decode · prose (tok/s)** | **39.57** | 36.62 | 34.49 |
| **Decode · structured (tok/s)** | **93.72** | 88.24 | 89.69 |
| Decode completion gates | 15/15 | 15/15 | 15/15 |
| Median code / prose / struct output tokens | 2,203 / 1,007 / 441 | 2,196 / 1,031 / 437 | 2,045 / 988 / 437 |
| **Cold prefill · 8K (tok/s · TTFT)** | **3,017.1** (2.71 s) | 1,738.3 (4.71 s) | 1,333.1 (6.14 s) |
| **Cold prefill · 32K (tok/s · TTFT)** | **3,251.3** (10.08 s) | 1,746.2 (18.77 s) | 1,393.6 (23.51 s) |
| **Cold prefill · 64K (tok/s · TTFT)** | **3,255.6** (20.13 s) | 1,705.6 (38.42 s) | 1,397.6 (46.89 s) |
| **Cold prefill · 128K (tok/s · TTFT)** | **3,194.8** (41.03 s) | 1,618.9 (80.97 s) | 1,384.0 (94.70 s) |
| **Cold prefill · 256K (tok/s · TTFT)** | **3,022.8** (86.72 s) | *exceeds 262,144 cap* | 1,360.9 (192.62 s) |
| **Warm replay TTFT · 8K / 32K / 64K / 128K / 256K (s)** | **0.15 / 0.16 / 0.17 / 0.18 / 0.20** | 4.71 / 4.96 / 5.26 / 5.86 / — | 6.14 / 23.51 / 46.93 / 94.88 / 192.39 |
| **Staggered C4 · 4×16K cold arrivals (median wall, s)** | **43.21** (4/4 streams) | 76.59* (3/4 visible streams) | 80.03 (4/4 streams) |
| Staggered C4 · worst visible gap across measured rounds (s) | 2.90–2.91 | 2.33–2.34* | **1.93–1.95** |
| **Concurrency · C1 short code (agg / stream tok/s · TTFT)** | **51.88** / 58.97 (0.61 s) | 50.13 / 54.09 (0.41 s) | 50.32 / 54.46 (**0.40 s**) |
| **Concurrency · C2 short code (agg / stream tok/s · TTFT)** | 66.12 / 38.86 (1.12 s) | 63.98 / 37.17 (**0.76 s**) | **68.04** / 39.27 (0.77 s) |
| **Concurrency · C4 short code (agg / stream tok/s · TTFT)** | 81.11 / 24.27 (1.91 s) | 81.92 / 24.16 (1.56 s) | **90.19** / 26.11 (**1.50 s**) |
| **Concurrency · C8 short code (agg / stream tok/s · TTFT)** | 80.91 / 22.96 (6.75 s) | 82.19 / 23.94 (7.71 s) | **89.49** / 25.53 (**6.09 s**) |
| **RigMark Quality · task checks passed (`n=1`/task)** | **4/4** (103.8 s total) | **4/4*** (117.2 s total) | **4/4** (**96.9 s** total) |

## What stands out

- **Single-stream decode:** SparkGLM v0.3.7 leads both competitors on every workload while keeping NVIDIA's QAD-calibrated `FP4-Local` checkpoint and FP8 KV cache rather than dropping to ~3.49 bpw / `int4` KV: **+7.0% code, +8.1% prose, +6.2% structured** over KindlingAI `gr8 v1.2.0`, and **+10.1% code, +14.7% prose, +4.5% structured** over Mia `1104` (TensorFold 1.3.0).
- **Cold prefill:** SparkGLM v0.3.7 is **1.74×–1.97× faster** than KindlingAI `gr8 v1.2.0` across 8K–128K (`3,017–3,256` vs `1,619–1,746 tok/s`, while KindlingAI's `TUNE=speed` default caps context at `262,144` and skips 256K+8) and **2.22×–2.33× faster** than dual-rail Mia `1104` across 8K–256K (`1,333–1,398 tok/s`). Native NVFP4/FP8 weights run directly on GB10 hardware FP4/FP8 Tensor Cores, whereas trellis-quantized `exlr8` and `EXL3` weights software-unpack into FP16/BF16 during compute-bound prefill.
- **Warm immediate replay:** SparkGLM v0.3.7 cached 100% of every prompt (`8,192` through `262,144` cached tokens) and answered in **0.15–0.20 s**. KindlingAI `gr8`'s aligned cache (`FLASH_CACHE=aligned`) re-prefilled the trailing 8,192 tokens on every depth (`0 / 24,576 / 57,344 / 122,880` cached tokens), taking **4.71–5.86 s** (~30× slower). Mia `1104` reported `cached_tokens = 0` on all `/v1/completions` warm replays, taking full cold prefill time (**6.14–192.39 s**).
- **Staggered C4 (`4×16K` cold arrivals 1 s apart, 400 tokens each):** SparkGLM v0.3.7 finished in **43.21 s** median wall time (**1.85× faster** than Mia `1104`'s **80.03 s**). Mia `1104` held a smaller worst visible stall gap (**1.93–1.95 s** vs SparkGLM's **2.90–2.91 s**) because TensorFold interleaves smaller 2,048-row prefill passes with decode (`PREFILL_SHARE=0.68`), trading nearly double the total wall time for shorter individual pauses. KindlingAI `gr8 v1.2.0` completed the warm-up round in `76.88 s`, then on all three measured rounds (`76.59 / 77.08 / 71.77 s`) Stream 2 spent all 400 output tokens in reasoning with zero visible `content` tokens despite `ALLOW_THINKING_OFF=1` and `chat_template_kwargs: {"enable_thinking": false}`.
- **Where competitors lead:** Mia `1104` (TensorFold 1.3.0) leads short-code concurrency aggregate throughput at **C2 (`68.04` vs `66.12`), C4 (`90.19` vs `81.11`, +11.2%), and C8 (`89.49` vs `80.91`, +10.6%)**, with KindlingAI `gr8` edging SparkGLM slightly at C4 (`81.92`) and C8 (`82.19`). At C1 short prompts, both competitors also show lower TTFT (`0.40–0.41 s` vs `0.61 s`). All three configurations ran with 4 active slots (so C8 queues 4+4 on all three).
- **RigMark Quality (`n=1` per task):** All three passed every grading check on all four tasks (`python-expiry`, `go-transfer-ledger`, `payment-recovery`, `evidence-revisions`). On KindlingAI `gr8`, `rigmark-quality`'s summary marks `Checks passed: False` solely because upstream `quality_suite/cli.py` hardcodes a Toilgate alias mapping the literal model ID `glm-5.3-flash` to `nvidia/GLM-5.3-Flash-NVFP4`, flagging `model_match: false` even though `gr8` echoed `glm-5.3-flash` on every turn and passed every task check (`acceptance`, `public_tests`, `regression_test_added`, `gofmt`, etc.).

## Conditions and scope notes

- **Same day, idle pair:** All three contenders ran on December 1, 2026 on the same two DGX Sparks with zero competing workloads (production traffic rerouted off the pair for each run), under the same `300–2200 MHz` GPU clock cap (`gpu-clock-cap.service`).
- **MiaAI-Lab `1104` dual-rail launcher fix:** On our pair, one Spark's two ConnectX-7 PCIe twins exposed their IPv4 RoCE v2 entries at different GID indices (`gid[3]` and `gid[4]`). SparkGLM (Atlas), KindlingAI `gr8`, NCCL 2.30.7, and TensorFold's own `roce_multi_verbs` handle per-HCA GIDs natively, but Mia `1104`'s `scripts/nodes.sh` requires both twins to share rail 0's integer GID index and `start.sh` passes a single scalar `NCCL_IB_GID_INDEX`, which initially dropped rail 1 (single-rail run measured `61.95 / 34.18 / 88.25` decode, `1,289–1,351 tok/s` prefill, `82.23 s` C4). To give Mia `1104` a full dual-rail 200G run, we replaced scalar `NCCL_IB_GID_INDEX` in `start.sh` with `NCCL_IB_ADDR_FAMILY=AF_INET` and `NCCL_IB_ROCE_VERSION_NUM=2` and set `TF_ROCE_HCA=rocep1s0f0,roceP2p1s0f0`. Startup logs confirmed `RoCE all-gather: 2 ranks, 2 HCA(s)` and RDMA counters confirmed symmetric ~2.00 TB transmit traffic across both rails; no engine code, checkpoint, or runtime flags were changed. Note also that Mia `1104` on TensorFold 1.3.0 (`6c55c20d`, 16 patches) runs `2,048`-row prompt passes (`rank0.log`), unlike Mia's older `1.1.9` README table (`1,688–1,812 tok/s`) which used a 4,096-row prompt-chunk patch not ported to `1.3.0`.
- **KindlingAI `ALLOW_THINKING_OFF=1`:** Enabled on top of `TUNE=speed` so `gr8` would accept `SparkModelBench`'s staggered C4 `enable_thinking: false` field instead of rejecting it with HTTP 400; `ALLOW_THINKING_OFF=1` has no effect on `decode`, `prefill`, `quality`, or `concurrency`. KindlingAI's shipped `DEFAULT_PRESENCE_PENALTY` (`greedy=0.2,greedy.thinking=0.5`) was left untouched.
- **Note on `PlusTen-AI/GLM5.3-Flash-TP2` (`Plus 0.1.3`):** Released on 2026-12-01 targeting `nvidia/GLM-5.3-Flash-FP4-Local`; not included in this two-competitor run because its `/v1/completions` SSE handler currently omits the trailing `usage` chunk for `stream_options.include_usage`, which fails RigMark's exact-depth prefill token-count check unmodified.

## Files

- [sparkglm-v0.3.7-CARD.md](sparkglm-v0.3.7-CARD.md) — SparkGLM v0.3.7 five-lane scorecard
- [kindlingai-gr8-v1.2.0-CARD.md](kindlingai-gr8-v1.2.0-CARD.md) — KindlingAI `gr8 v1.2.0` five-lane scorecard
- [mia-1104-tf1.3.0-CARD.md](mia-1104-tf1.3.0-CARD.md) — MiaAI-Lab `1104` (TensorFold 1.3.0) five-lane scorecard
- [headliner.png](headliner.png) — Competitive headliner graphic (single-stream decode, cold prefill, staggered C4, and warm replay)
- [comparison.png](comparison.png) — Four-panel comparative chart across decode, cold prefill, staggered C4, and short-code concurrency
- [SHA256SUMS](SHA256SUMS) — Checksums for every published file in this directory

Complete unedited run directories (`rigmark.json`, `prefill-*.json`, `c4-*.json`, `concurrency.json`, `quality/*.json`, `result.json`, and each run's `SHA256SUMS`) are archived in private research storage (`sparkglm-research/experiments/2026-12-01-tp2-h2h-competitors/`).
