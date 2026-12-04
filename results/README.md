# Results

- [SparkModelBench v0.4.0 scorecard (opt-in DSpine2), 2026-12-03](sparkmodelbench-v0.4.0/CARD.md): full 7-lane TP2 SparkModelBench v2 (`385992b`) scorecard for `v0.4.0` (`Enntity/atlas` `spark` @ `bb9e2b823`) with `--drafter dspine2`: decode `71.89 / 40.06 / 110.41 tok/s` (+17.8% structured, +2.6–5.4% code over v0.3.7), concurrency C1–C8 `52.54 / 66.49 / 81.15 / 82.45 tok/s`, staggered C4 `42.96 s`, 11/12 RigMark Quality (`383.5 s` vs `431.1 s`), 24/24 2-hop needles (`222.7 s`), and identical distribution fidelity (`1.53137` short / `0.69964` 32K NLL).
- [SparkModelBench v2 quality, recall & fidelity backfill, 2026-12-02](2026-12-02-sparkmodelbench-v2/RESULT.md): 12-task RigMark Quality (`11/12` SparkGLM & Mia `1104` vs `9/12` `gr8`), 24-query 2-hop needles (`24/24` all three), short + 32K prompt-logprob fidelity, and SparkIndex v2 (`75.7` / `65.0` / `56.6`).
- [TP2 head-to-head: SparkGLM v0.3.7 vs KindlingAI gr8 v1.2.0 and MiaAI-Lab 1104 (TensorFold 1.3.0), 2026-12-01](2026-12-01-tp2-competitors/RESULT.md): matched five-lane SparkModelBench (`144d125`) comparison on the same idle pair of DGX Sparks.
- [SparkModelBench v0.3.7 scorecard, 2026-12-01](sparkmodelbench-v0.3.7/CARD.md): release qualification scorecard for `v0.3.7` (`Enntity/atlas` `spark` @ `4d9cccfbb`) on two DGX Sparks.
- [SparkModelBench v0.3.6 scorecard, 2026-11-26](sparkmodelbench-v0.3.6/CARD.md) covers RigMark generation, prefill, quality and staggered C4 on two DGX Sparks.

- [SparkGLM 0.3.6 promotion checks, 2026-11-18](2026-11-18-0.3.6-promotion/RESULT.md): installed through LLooM's recipe from the published image. Strict, image and video output identical to 0.3.5 on a pair; on four Sparks output identical to 0.3.5, 107/109, speed level.
- [SparkGLM 0.3.6, 2026-11-18](2026-11-18-0.3.6/RESULT.md): one engine fix against 0.3.5: a forced tool call opens with the native token. GLM-5.3-Flash output identical, 109/109; Sage S2.1 Flash 109/109 where it passed 97.
- [SparkGLM 0.3.5 promotion checks, 2026-11-16](2026-11-16-0.3.5-promotion/RESULT.md): installed through LLooM's recipe. Strict, image and video output identical to 0.3.3 on a pair; on four Sparks output identical to 0.3.0, 107/109, speed level.
- [SparkGLM 0.3.5, 2026-11-15](2026-11-15-0.3.5/RESULT.md): prompts prefill in arrival order. The first of four cold 16K-token prompts gets its first token in 5.9 s against 11.2 s; the prefill yield is measured and left off.
- [SparkGLM 0.3.5, 2026-11-14](2026-11-14-0.3.5/RESULT.md): concurrent streams on a pair against 0.3.4. Four JSON-schema streams 68.5 tok/s combined against 43.1, with the same tokens.
- [SparkGLM 0.3.4, 2026-11-14](2026-11-14-0.3.4/RESULT.md): in Spark mode a request that turns thinking off reasons at Low effort under a cap: 19–27 s becomes about 3 s. Other output identical to 0.3.3.
- [SparkGLM 0.3.3, 2026-11-11](2026-11-11-0.3.3/RESULT.md): three exact engine gains and the Apache-2.0 reference drafter revision against 0.3.2 on one pair. Output identical in Spark and Strict, 109/109; prose +9.7%, cold 16K prefill +4.1%, KV pool 2.42–2.67M tokens.
- [SparkGLM 0.2.0 on engine c87f2790, 2026-10-27](2026-10-27-engine-c87f2790/RESULT.md): exact-image TP2 qualification of the current pin, which adds Enntity/atlas#16's forced tool_choice and streamed-markup fixes. 109/109 in Strict, Strict native MTP and Spark.
- [SparkGLM 0.2.0 on the common engine, 2026-10-27](2026-10-27-common-engine-020/RESULT.md): exact-image TP2 qualification of Strict, Strict native MTP and Spark with the tool-call guard, on the earlier pin `d0cead14`.
- [Unified TP2/TP4 release, 2026-10-21](2026-10-21-unified-release/RESULT.md): published identity, deployment, current quick decode and provenance.
- [Unified qualification](2026-10-21-unified-rc/RESULT.md): TP2/TP4 Strict/Spark, chain/ring, cache restore and native MTP.
- [Retained TP2 campaign](2026-10-20-tp2-qualification/RESULT.md): full measured suite and its original failed gates, resolved by the later focused checks.


Release scorecards are under `sparkmodelbench-v<VERSION>/`. Each contains the reviewed `CARD.md` and checksums for its public files. Keep the run directory, logs and appliance metadata in private research storage.

Each historical result directory is one measured configuration: `RESULT.md` says what was run
and what it showed, `raw/` holds the unedited receipts, and `SHA256SUMS`
covers every raw file.

```sh
cd results/2026-09-29-atlas-merged && sha256sum -c SHA256SUMS
```

To add a result, record the image tag (`./start.sh status`), the profile, and
every repetition you ran, including slow ones. Measure the baseline on the
same pair, and put its receipts in `raw/` too.

Results from the vLLM era are preserved at the tag `vllm-final`.
