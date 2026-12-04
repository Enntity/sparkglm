<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# The engine

SparkGLM runs [Atlas](https://github.com/Atlas-Inf/atlas), built from
[Enntity/atlas](https://github.com/Enntity/atlas) `spark` at the commit pinned in
[`install/atlas-source.json`](../install/atlas-source.json), for the kernel
target `glm-5.3-flash`. [`install/build.sh`](../install/build.sh)
refuses any other tree.

`spark` is Atlas-Inf `main` (merged through `cb4dcf9a7`) plus Enntity's open
Atlas-Inf pull requests and DGX Spark optimizations. The pinned snapshot for
**0.4.0** is `bb9e2b823` (tree `0f1025d0`): the 0.3.7 engine plus opt-in
**DSpine2** (`γ=16`) drafter support and GB10 TP-2 optimizations.

- **Opt-in DSpine2 (`--drafter dspine2` / `SPARKGLM_DRAFTER=dspine2`):** full
  `raw_read`/bridge/serial-table support across single-sequence, rank-split TP
  (`mlp,head,topk`), and batched propose paths, with 16-row GLM long-context
  verify (`MAX_DFLASH_VERIFY_ROWS=16`, up to 4×16=64 owner-batched rows) and
  calibrated `dspine2` confidence prior and C1 step-cost table (`beta=1.25`,
  `tau=0.38`, TP-2 `dead_row_ms=2.2`). The default Apache-2.0
  `incoai/GLM-5.3-Flash-DFlash2` (`γ=8`) path is unchanged.
- **GB10 drafter & verify kernels:** single-call `w4a16_gemv_tc8_wide_parts`
  for `M=33..64`, NVFP4 bridge weight twins (`ATLAS_DSPINE_BRIDGE_NVFP4`,
  zeroed in Strict mode), vectorized bridge kernels with 64-bit direct packed
  indexing (avoiding a CUDA 13.0.1 `sm_121a` `ptxas` `ULEA` codegen bug), and
  canonical `slot_idx` sorting in `owner_batch` verify to eliminate
  slot-permutation CUDA graph duplication in multi-owner verify.

0.4.0 is the current release to install on two Sparks (TP-2). It qualified on
2026-12-03 with the full 7-lane SparkModelBench v2 suite (`385992b`,
[release scorecard](../results/sparkmodelbench-v0.4.0/CARD.md)) using opt-in
DSpine2 (decode `71.89 / 40.06 / 110.41 tok/s`, concurrency C1–C8
`52.54 / 66.49 / 81.15 / 82.45 tok/s`, staggered C4 `42.96 s`, cold prefill
`3,012–3,266 tok/s`, 11/12 RigMark Quality in `383.5 s`, 24/24 2-hop needles in
`222.7 s`, and identical distribution fidelity `1.53137` / `0.69964` NLL), plus
exact `T=0` parity vs `disable_mtp=true` and 4/4 C4 batch invariance on both
DSpine2 and default DFlash2.

**0.3.7** pinned `4d9cccfbb` (tree `b9b77d92`): the 0.3.6 engine plus the Phases 1–4
audit optimizations.

- **Prefill (2K–1M):** 2-pass bit-exact radix indexer top-k (2.96× faster at
  172K), TP-2 compact + beside index split (3–9× faster exchange), shared W8A8
  activation quantization, zero-copy MLA KV write, and full BF16-Q `tc_pipe`
  sparse prefill across 2K–1M (`12.7 ms` vs `24.0 ms` at `<=32K`). Cold prefill
  rises 5–12% across 8K–256K (`3,040–3,278 tok/s` against 0.3.6's `2,839–3,076`).
- **Decode and concurrency:** split-head greedy fast-path, batched DFlash2,
  zero-sync RDMA commands, UMA verify readback, empty-slab MMA skip, TP-2
  `VerifyPieces` under `--kv-shard` plus multi-owner `LongVerifyPieces`,
  FP32-partial shared-expert TP split in Spark mode (Strict stays unsplit), and
  64-row decode invariance (8/8 exact through C8 on `8x128k` at `98.23 tok/s`).
- **Memory and cold start:** GLM-5 memory diet and loader cleanup cut cold
  start from 54 s to 40 s (-26%) and grow the KV pool from 133,393 to 169,130
  blocks (+26.8% at `util=0.91` with `--kv-shard` and display carveout; 248,222
  blocks in Strict).

0.3.7 is the current release to install on two Sparks (TP-2). It qualified on a
DGX Spark pair in Spark and Strict modes on 2026-12-01 (109/109 `qualify.py`,
36/36 `guardlog.py`, 40/40 four-digit arithmetic including `-381530`,
`ATLAS_IMAGE_CHECKS=1`, [release scorecard](../results/sparkmodelbench-v0.3.7/CARD.md),
and [five-lane TP-2 head-to-head](../results/2026-12-01-tp2-competitors/RESULT.md)
passing 4/4 RigMark Quality tasks). TP-4 profiles and paths are updated and
unit-tested; live TP-4 hardware qualification awaits a four-Spark rig, so 0.3.6
remains the last hardware-qualified four-Spark release until then.

0.3.6 pinned `6bb95b52` (tree `7635878b`): the 0.3.5 engine plus two fixes.

- **The closure-attestation check passes in a one-model build**
  ([Enntity/atlas#38](https://github.com/Enntity/atlas/pull/38), Atlas-Inf
  issue 250). The test that compares the kernel hashes baked at build time
  with the tree expected every target in the tree to be attested, which only
  an all-models build does, so this image's full-suite release check failed.
  It now expects the targets the build resolved. Serving code is unchanged.
- **A forced tool call opens with the native token**
  ([Enntity/atlas#33](https://github.com/Enntity/atlas/pull/33)). With
  `tool_choice` set to `required` or to a named tool, the grammar masks the
  first token of the answer. It accepted the opening tag either as the
  native `<tool_call>` token or spelled out as text. A model that ranked the
  literal `<` first then reasoned from it, and the call came back as text:
  no tool call, and nothing for the tool-call guard to check. Only the
  native token is legal there now. GLM-5.3-Flash FP4-Local already chose it,
  so its output is unchanged, token for token
  ([results](../results/2026-11-18-0.3.6/RESULT.md)). Sage S2.1 Flash, a
  checkpoint of the same architecture, did not: 12 of the live suite's 109
  cases failed on 0.3.5 and none do on 0.3.6.

0.3.6 was the release to install on two Sparks until 0.3.7 and remains the
latest hardware-qualified TP-4 release. It qualified on a
DGX Spark pair (TP-2, Spark mode) on 2026-11-18 against 0.3.5
([results](../results/2026-11-18-0.3.6/RESULT.md)). The same day it was
installed through LLooM's recipe; its Strict output and its image and video
output were identical to 0.3.5's; and on a four-Spark chain its output was
identical to 0.3.5's with speed level
([results](../results/2026-11-18-0.3.6-promotion/RESULT.md)). The four-Spark
run used GPU utilization 0.69 where the recipe sets 0.88, and Strict mode and
images were not run on four Sparks.

0.3.5 pinned `59ead299` (tree `dfd866dc`): the 0.3.4
engine plus three changes for concurrent streams, all set by Spark mode on a
pair and all leaving every token as it was.

- **Structured output joins the shared pass**
  (`ATLAS_GLM_STRICT_OWNER_BATCH`,
  [Enntity/atlas#30](https://github.com/Enntity/atlas/pull/30)). A request
  with `response_format` used to take a verify pass of its own every step,
  so JSON streams gained nothing from running together. They now share the
  one pass every stream's drafts are verified in, each row picked under its
  grammar mask. Tool-call grammars and sampled structured output still take
  their own pass.
- **Each stream verifies its own width** (`ATLAS_GLM_PAIR_LIVE_WIDTHS`,
  [#31](https://github.com/Enntity/atlas/pull/31)). Streams in a shared pass
  had one width between them, so a prose stream paid for rows a code stream
  wanted. Each now verifies as many drafts as its own drafter was sure of;
  its other rows skip their routed experts. The rule is priced by the
  pair's step costs measured on 2026-11-14.
- **Prompts prefill in arrival order**
  (`ATLAS_PREFILL_QUEUE_FIRST_CHUNK`, already in the engine and not set
  before). Every new prompt ran its first 8K-token chunk when it was
  admitted, ahead of the chunks an earlier prompt still had to run. Four
  16K-token prompts arriving a second apart gave the first of them its first
  token after 11.2 s, where alone it takes 5.7 s. A prompt longer than one
  chunk that arrives while another is prefilling now waits its turn: 5.9 s,
  with the wave as long as before and every stream's text unchanged. The
  profile's shortest-first rule (`ATLAS_PREFILL_SRPT`) still orders the
  queue, so a prompt one token shorter goes ahead of earlier ones.
- **A prefill pass can yield to decoders between layers**
  (`ATLAS_GLM_PREFILL_YIELD_MS`,
  [#32](https://github.com/Enntity/atlas/pull/32)), and Spark mode does not
  set it. The scheduler runs one decode step per prefill chunk, so a stream
  that is decoding freezes for the 3.0 s an 8K-token chunk takes. With the
  switch a pass runs as slices of whole layers with the ordinary decode step
  between slices: the same layers over the same rows in the same order. At a
  300 ms target the longest freeze went from 3.0 s to 0.5 s, and waves of
  staggered prompts took 2 to 5% longer, because tokens decoded during a
  prefill lose the steps they would have shared. A profile's environment
  can set it. A pass with fewer than 1,024 rows to compute, an image
  prompt's first chunk and four Sparks do not yield.

0.3.5 was the release to install on two Sparks and on four until 0.3.6. It
qualified on a
DGX Spark pair (TP-2, Spark mode) on 2026-11-15 against 0.3.4
([results](../results/2026-11-15-0.3.5/RESULT.md)). On 2026-11-16 it was
installed through LLooM's recipe; its Strict output and its image and video
output were identical to 0.3.3's; and on a four-Spark chain its output was
identical to 0.3.0's with speed level
([results](../results/2026-11-16-0.3.5-promotion/RESULT.md)). The four-Spark
run used GPU utilization 0.82 where the recipe sets 0.88, and Strict mode and
images were not run on four Sparks.

0.3.4 pinned `640d7595` (tree `46ccca5c`): the 0.3.3
engine plus `--thinking-off-budget`
([Enntity/atlas#29](https://github.com/Enntity/atlas/pull/29)), which Spark
mode sets so that a request that turns thinking off reasons at Low effort
under a cap ([serving behavior](#serving-behavior)). Nothing else changed,
and a request that reasons renders and decodes as on 0.3.3.

0.3.3 pinned `a703c117` (tree `490d70db`): the 0.3.2
engine below plus three changes that leave output bit-identical, and
SparkQwen's snapshot aux spill ([Enntity/atlas#23](https://github.com/Enntity/atlas/pull/23);
GLM has no such state and spills the same blob as before).

- **A pair under expert TP may verify one draft**
  ([Enntity/atlas#25](https://github.com/Enntity/atlas/pull/25),
  [Atlas-Inf#346](https://github.com/Atlas-Inf/atlas/pull/346)). The width
  rule priced a lone 2-row verify 10.3 ms above a 3-row one, a September
  measurement of a path expert TP retired; it measures 42.0 ms against 47.4.
  Nearly half of prose steps accept no draft, so prose decode gains about 6%.
- **Quantized MoE and MLA gathers on the pair**
  ([#26](https://github.com/Enntity/atlas/pull/26),
  [Atlas-Inf#347](https://github.com/Atlas-Inf/atlas/pull/347)), on in Spark
  mode (`ATLAS_GLM_SP_QUANT_GATHER_PAIR=1`, set by `install/serve.py`). During
  sequence-parallel prefill each Spark sends the packed form the other would
  compute anyway: a fifth fewer bytes on the link, cold prefill about 3–4%
  faster. Strict keeps the BF16 gathers.
- **Three per-pass buffers sized for GLM-5**
  ([#27](https://github.com/Enntity/atlas/pull/27),
  [Atlas-Inf#348](https://github.com/Atlas-Inf/atlas/pull/348)). The prefill
  arena is allocated before the KV pool, so the 0.6 GiB it gives back goes to
  the prompt cache: 151,242–166,564 blocks (2.42–2.67M tokens, two starts)
  against 0.3.2's 136,362–142,448.

0.3.3 also makes the reference DFlash2 drafter's Apache-2.0 revision
(`6cc6c481`, which carries its 2026-08-31 weights) the pinned drafter. It
qualified on a DGX Spark pair (TP-2, Spark mode) on 2026-11-11 against 0.3.2
([results](../results/2026-11-11-0.3.3/RESULT.md)). Strict output is identical
too. It has not been run at TP-4.

0.3.2 pinned `f7cea507` (tree `9e5df1d2`): `5f79b46b`,
which is Atlas-Inf `main` `2f9c37083` carrying the SparkGLM series
([Atlas-Inf#309](https://github.com/Atlas-Inf/atlas/pull/309)),
[#321](https://github.com/Atlas-Inf/atlas/pull/321) (four Sparks, TP=4 ring or
chain, native MTP), [#322](https://github.com/Atlas-Inf/atlas/pull/322) (native
calls to undeclared tools reach the client) and
[#323](https://github.com/Atlas-Inf/atlas/pull/323) (write paths with spaces),
plus two commits (the change and a test follow-up): the GLM vision tower borrows its encode scratch from the
prefill arena instead of holding it
([Atlas-Inf#338](https://github.com/Atlas-Inf/atlas/pull/338)); `spark` carries
it from merge `c865149d`. On two
Sparks that frees 1.25 GiB on the encoding rank, and since the KV pool is the
smallest rank's, it grows the pool by about 15% (136,362–142,332 blocks, about
2.2M tokens at 0.91 with the display carveout, against 0.3.1's
116,958–123,298). Image and video support is unchanged: the tower
still takes one whole video temporal group (120,000 patches). 0.3.2 is
otherwise the 0.3.1 engine; it does not take `main`'s later changes. 0.3.2
qualified on a DGX Spark pair (TP-2) on 2026-11-10 against 0.3.1: greedy output
(8 prompts), prompt logprobs (about 20K tokens) and vision output (images and a
19K-token video, alone and beside text decodes, every token logprob) identical,
109/109 live checks with an identical guard log, and decode and image/video
time to first token level. It was not run at TP-4. On four Sparks, 0.3.0 (`162b4226`,
qualified at TP-4 on 2026-11-03) stayed the qualified release until 0.3.5.

SparkGLM 0.2.0 used the common `spark-shared` engine of the public fork
[`Enntity/atlas`](https://github.com/Enntity/atlas) and pinned
`c87f27906016c874d5a356429e7816987f5b1cc6` (tree `65f088b595ecedc9b79cde411ad7e04573269b2d`).
That is the engine SparkQwen 0.3.3 ships, `d0cead146eedbf8848c7f5da49f83e183228830c`,
plus [Enntity/atlas#16](https://github.com/Enntity/atlas/pull/16), which
changes GLM tool calls only. A forced `tool_choice` now enforces `enum` and
`const` argument values, and streamed content keeps text-spelled call markup
as blocking content does. SparkQwen's engine adds the default-on
[tool-call guard](TOOL-GUARD.md) to the earlier common integration
`adb7a5b381ce0f8cafc29e37d11622c63e6ebdb9` (tree `a2965af0d0e9de275523855b7bcf247c0bc0b944`).
Model-specific execution remains selected by kernel target and checkpoint type.
The shared media decoder retains GLM's reference frame sampler, canvas sizing,
normalization and final-frame padding alongside Qwen's timestamped video path.
Qualification applies to the exact product image, not the branch name alone
([TP2, 2026-10-27](../results/2026-10-27-engine-c87f2790/RESULT.md)).
GLM and Qwen preserve literal XML examples inside streamed reasoning. GLM's
native tool opener still ends reasoning and enters the validated tool parser;
legacy model leak guards remain in place.

The unified TP2/TP4 release provides Strict and Spark precision policies, corrected
FP4 weight rounding, native MTP with prefix caching, native-FP8 MLA fusion,
and sparse attention for TP2's 32 or TP4's 16 local heads. The same image runs
an explicit four-rank chain or ring. The install manifest selects the exact
source. [Release evidence](../results/2026-10-21-unified-release/RESULT.md)
records the completed checks and the scope of reused TP2 results.

The earlier release was `sparkglm/atlas-20261017-fp4local` at `b3b016ab`
(tree `14316380`), built on the shared-engine release
([2026-10-15 results](../results/2026-10-15-shared-engine/RESULT.md)).
Its [2026-10-17 results](../results/2026-10-17-fp4local/RESULT.md) remain
historical measurements. The README describes the [engine layers](../README.md#the-engine).

The release also fixes speculative returned scores under logit bias and
history penalties. Requested scores use the serial processed distribution;
unsupported speculative scoring paths use a supported verification or serial
path. First-prefill-token logit-bias support remains an inherited limitation.

Accepted prediction usage counts only draft tokens retained in the response,
including token-limit, stop and rollback cases. Internal verification and
draft-depth statistics retain their existing meaning.

## Serving behavior

The launcher resolves the mode over a capacity profile; the profile's raw
`environment` alone is not the effective serving policy. Every rank must
resolve the same mode and topology.

- **Strict** preserves native weights and checkpoint input scales and uses
  A16 routed decode. It runs the canonical serial target by default. Native
  checkpoint MTP is opt-in with `SPARKGLM_STRICT_MTP=1`, at C1..C4 with prefix
  caching and the profile's context limit. The full predictor runs only on
  rank 0; every rank runs target verification and prefix/admission agreement.
- **Spark** uses calibrated A4 routed decode, DFlash2 and corrected
  round-to-nearest-even FP4 KDA decode/shared-expert weights. KDA prefill,
  MLA, dense projections and the vocabulary head remain native. Shared-expert
  TP splitting is off: it introduced additional partial-output rounding in
  the arithmetic regression. Drafter weight conversions also use corrected
  rounding; activation quantizers are not changed by that rounding fix.

The TP4 profile disables shared-expert TP splitting in Strict as well. In a
same-image C4 control, changing only `ATLAS_GLM_SHARED_TP_SPLIT` from `1` to
`0` corrected all four serial and four native-MTP arithmetic answers from
`-382130` to `-381530`; native token IDs matched serial. TP2 Strict's setting
is unchanged. This control establishes the TP4 policy for that regression,
not a performance gain or general numerical equivalence.

Both modes reject missing required formats/calibration instead of silently
falling back to another weight conversion. Neither removes FP8 KV, dynamic
prefill activation quantization, floating-point rounding, or chunk-scheduling
effects. Strict describes the precision policy, not a cross-engine bitwise
identity guarantee.

TP4 uses the native-FP8 MLA fusion and the sparse-prefill library's 16-head
path. The library has ABI2 with an explicit 16/32-head geometry, and is rebuilt
with the engine; old ABI1 libraries are rejected before serving. Existing
sequence-parallel prefill, sparse decode and staged projections already handle
TP4. Some historical K5 switches remain present in profiles but are inactive
under canonical verification, including `ATLAS_GLM_K5_FUSED_TP_HC`; copying a
switch value is not evidence that its path executes.

TP4 chain and ring use the same arithmetic and rank placement. Ring requires
explicit left/right links on every rank, including rank 3–rank 0. Its performance
must be measured on the resulting image and fabric; no speedup is assumed.

TP4 sharded KV now supports the NVMe prefix tier using the same
`--prefix-cache-dir` launcher option. Cache namespaces still separate TP2
from TP4, Strict from Spark, and the TP4 chain from ring.

The release profiles enable `ATLAS_GLM_PC_WRITE_FLOOR=1`. A control without
eviction reproduced a cache mismatch after another request matched a
16-token prefix without a usable recurrent-state snapshot, then recomputed
and rewrote those shared KV rows. Changing only this switch on the same
binary preserved the matched blocks and restored exact cold/warm
native-versus-serial outputs. Two subsequent NVMe eviction/restore cycles
passed on all four ranks. The correction changes profile configuration;
the engine executable and native libraries are unchanged.

Strict smoke passed on both TP4 ring and chain: C1/C4 native-versus-serial
token checks, resident-prefix forks, cancellation/reuse, constrained JSON,
tools and sampled full-vocabulary verification with finite logprobs. The
ring also passed the separate 1,046,988-token shared-prefix capacity check,
including four distinct resident branches at decode width four. The disk
test used a 2,048-block diagnostic GPU pool, the normal 48 GiB combined disk
tier, 16 GPU SSM slots and two host-tier slots. These checks and the focused
native/serial speed comparison have separate
[receipts and scope](../results/2026-10-21-unified-rc/RESULT.md).

The checkpoint chat template opens a reasoning block, including when a
client sends `enable_thinking: false`. Its default is `Reasoning Effort: Max`;
the template recognizes low and high effort. In Spark mode the engine runs
with `--thinking-off-budget=256`: a request whose thinking resolved off is
rendered at Low effort and its reasoning is closed after 256 tokens, or
after half the request's `max_tokens` if that is less. Strict mode renders
the prompt as the reference server does. Requests that reason have no
automatic reasoning cap. An explicit client thinking-token budget
can cap reasoning; otherwise it ends when the model closes the block or
the request reaches `max_tokens`. That limit includes reasoning, so a short
request can end before producing an answer. Sampling defaults come from
`generation_config.json` (temperature 1.0, top_p 0.95 for the pinned
checkpoint), with top_k, min_p and top_n_sigma off unless requested.

With the supplied profiles and default sampling policy, TP2 and TP4
speculative verify positions use the request's sampling filters, penalties
and grammar masks. A sampled target token accepts its draft only while the
tokens match; the first mismatch ends that accepted prefix. The split
vocabulary head first exchanges candidates when they suffice. Grammar,
non-neutral penalties, undecided candidate sets and requested logprobs use
full vocabulary rows. Every profile enables `ATLAS_DFLASH_MASKED_VERIFY=1`.
On the split head, unstructured greedy verification currently gathers full
vocabulary rows and applies the same per-row thinking-boundary masks as the
serial pipeline. Greedy selection uses the processed row's argmax. This may
cost throughput; performance claims require matched measurements.

Split and scored verify spans preserve their per-row boundary decisions when
committing an accepted prefix. They do not replay the raw forced-end helper
against the span's earlier fence state. The generic legacy fallback path is
unchanged; the source fix does not establish equivalence for every model or
configuration.

A split-head request needing sampling or logprobs is rejected before verify
dispatch if the required exchange protocol is unavailable. An exchange
failure after dispatch terminates the affected EP rank because its peers may
be waiting for a verdict; enabled peer lifelines shut down the other ranks.
This can interrupt other requests. The implementation does not substitute
greedy picks after such a failure. Distribution and quality qualification
must still use the exact built image at each topology.

For diagnostics, `/v1/completions` accepts `disable_mtp: true` to run a
request without speculative decoding; draft weights remain resident.
Blocking completions can also request `return_token_ids: true`, which adds
exact generated IDs to `choices[].token_ids` before text stripping and
excludes an echoed prompt. Combining that option with streaming is rejected.
Both options default to false.

## FP4-Local series

The 2026-10-17 series comprised 112 commits on `16315004`. Commits marked `shared:` in their subject are
model-independent and are candidates for the shared layer; until it moves they
sit in the `sparkglm` layer.

- **Loading in the 2026-10-17 release.** NVIDIA's `csf_32x2_v1` compressed block scales were decoded
  losslessly at upload, and under expert TP per rank slice. FP4-Local's MXFP8
  and FP8_PB_WO projections were fed to the arm production ran on the NVFP4
  checkpoint, from an exact (MXFP8) or nearest (FP8 block) BF16 copy, and then
  served in that release's formats: KDA `q/k/v/o`, shared experts and dense MLP
  in NVFP4, MLA in MXFP8. The quantized sources are released once a layer is
  built. The MTP experts and the vision MLP load from their W4A16 NVFP4
  weights. The NVFP4 checkpoint comparison used the shared-engine paths
  and gave the same prompt logprobs. These are historical results.
- **Tools with `response_format`.** Under `tool_choice: auto`, a request that
  sends tools and a `response_format` schema gets one tool-call-or-JSON union
  grammar. The model may open GLM's native tool call or answer in the schema,
  and the union picks its branch by probability mass (ToolEvalBench 88.0 to
  91.0).

## Switches the profiles turn on

The shipped profiles ([`install/profiles/`](../install/profiles/)) list every
option they set; `install/test_install.py` checks those settings. The following
prefill options were introduced in the 2026-10-17 release. Each gave the same
48,875-token prompt-logprob hash, `25bc828eea3f`, in that release's comparison:

| Switch | What it does |
|---|---|
| `ATLAS_GLM_KDA_SIDE_PROJ_LT=1` | KDA `beta \| f_a \| g_a` prefill projections as one packed CUTLASS GEMM |
| `ATLAS_GLM_KDA_CONV_PLANES=1` | KDA prefill convolves the q/k/v planes without the packed copy |
| `ATLAS_GLM_HC_PREFILL_FUSE2=1` | The mHC prefill pre-site finalizer also writes the block's input norm |
| `ATLAS_GLM_SP_GATHER_OVERLAP=1` | Sequence-parallel prefill seams overlap their exchanges with their compute |

Historical cold prefill, 2026-10-17, with kindlingai's `prefill.py` (random words, 8K chunks, `4x512k`
at 0.91; [raw/prefill](../results/2026-10-17-fp4local/raw/prefill/)): 2,581 /
2,674 tok/s at 32K / 128K without them, 2,645 / 2,733 with the first three,
and 2,690 at 32K with all four (2,622 with three on that start).

The 2026-10-17 native-format opt-in comparison used W8A16 prefill
(`ATLAS_GLM_FP4L_FP8_PREFILL=w8a16`), the `4x512k` profile and six runs per
workload. It measured decode 10–16% slower: code / prose / structured 72.6 / 39.7 / 94.6 against
82.8 / 47.2 / 104.7 tok/s. ToolEvalBench was 91 for both arms, with about
2.6 GB less memory per rank before the KV pool (+26% blocks). Those receipts
are in the [dated result bundle](../results/2026-10-17-fp4local/RESULT.md).
Current formats are selected by mode; those old timings do not measure
either mode of the unified release.

## Opt-in switches (default off)

None of these is set by a shipped profile. To try one, copy a profile, add the
switch to its `environment`, and pass the file to `start-node.sh --profile` on
every rank (the launcher ignores ambient `ATLAS_*` variables). These historical
experiments are not TP4 qualification.

| Switch | What it does | Measured (receipts in [results/2026-10-17-fp4local](../results/2026-10-17-fp4local/RESULT.md)) | Why it is off |
|---|---|---|---|
| `ATLAS_DFLASH_WARM_CTX=exact\|seed\|restore` | The drafter's 2,048-row prompt window: `exact` anchors every pass at the prompt end, `seed` also starts a prefix-cache restore's window at the first computed row instead of zero rows, `restore` brings the rows under the cached prefix back from a store. `legacy` (the default) is the old placement, byte for byte | Warm decode 77.5 against 76.1 tok/s (`legacy`), one start each; same greedy text | Within run-to-run spread |
| `ATLAS_GLM_PACKED_PREFILL=1` | Packs a scheduler tick's new short prompts into one prefill pass | Mixed 4 / 8 streams 86.4 / 105.7 tok/s against 85.2 / 100.9; median time to first token 1.24 / 1.79 s against 2.44 / 4.67 s (with the two below) | Experimental, not yet exact against unpacked prefill |
| `ATLAS_TAIL_SPLIT_MIN_TOKENS=N` | A prompt under N tokens prefills in one pass instead of two (the tail-checkpoint split); its next turn loses only the tail checkpoint | With `ATLAS_PREFILL_BURST=1`, N = 512: mixed 84.7 / 104.4 tok/s, 1.95 / 3.66 s | Untuned; the gain is in time to first token under load |
| `ATLAS_PREFILL_BURST=1` | A tick that admitted requests and finds more short prompts waiting skips its decode and drains them, so a burst prefills back to back (bounded by `ATLAS_PREFILL_BURST_MAX_MS` and `_MAX_TOKENS`; shared layer) | See above | Untuned |
| `ATLAS_TTFT_TRACE=1` | Logs a per-request time-to-first-token breakdown, from arrival to the first decode step | Diagnostic | Log volume |

Prefill chunk size is a server argument, not a switch. In the 2026-10-17
comparison,
`--max-prefill-tokens=16384` raised cold prefill to 2,886 / 3,002 tok/s at
32K / 128K with the four switches, but took about 4.1 GB more before the KV
pool (77,348 blocks instead of about 166,000) and gives other prompt logprobs
(`46cdaad4c42f`), since prefill is not yet chunk-invariant. The profiles keep
8K.
