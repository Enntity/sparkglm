# SPDX-License-Identifier: AGPL-3.0-only
"""The public mode selects a complete precision policy before engine launch."""
import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mode_serve", HERE / "serve.py")
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


class ServingModes(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads((HERE / "profiles/4x1m.json").read_text())
        self.env = {
            "NODE_RANK": "0", "MASTER_ADDR": "192.0.2.1",
            "FABRIC_INTERFACE": "fabric0", "FABRIC_HCA": "roce0",
            "MODEL_PATH": "/models/checkpoint", "DRAFTER_PATH": "/models/drafter",
            "SPARKGLM_PREFIX_CACHE_GB": "48",
        }

    def launch(self, mode=None):
        env = dict(self.env)
        if mode is not None:
            env["SPARKGLM_MODE"] = mode
        return serve.launch(env, self.profile)

    def test_spark_is_the_default(self):
        self.assertEqual(self.launch()[1]["ATLAS_GLM_SERVING_MODE"], "spark")

    def test_strict_preserves_native_decode_and_reference_activation_policy(self):
        _, env = self.launch("strict")
        self.assertEqual(env["ATLAS_GLM_SERVING_MODE"], "strict")
        self.assertEqual(env["ATLAS_GLM_FP4L_NATIVE"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_KDA_MXFP8_DECODE"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_DECODE_A16"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_INPUT_SCALES"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_SHARED_FP8"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_DENSE_MXFP8"], "1")
        self.assertEqual(env["ATLAS_NO_DFLASH_DRAFTER_NVFP4"], "1")
        for flag in ("ATLAS_DFLASH_NVFP4_TC", "ATLAS_DFLASH_NVFP4_HEAD",
                     "ATLAS_DFLASH_MXFP8", "ATLAS_DFLASH_MXFP8_HEAD",
                     "ATLAS_DFLASH_DROP_BF16", "ATLAS_DFLASH_CTX_NVFP4"):
            self.assertEqual(env[flag], "0", flag)

    def test_spark_uses_qualified_target_conversions(self):
        _, env = self.launch("spark")
        self.assertEqual(env["ATLAS_GLM_SERVING_MODE"], "spark")
        self.assertEqual(env["ATLAS_GLM_FP4L_KDA_MXFP8_DECODE"], "0")
        for group in ("MLA_FP8", "KDA_W8A8_PREFILL"):
            self.assertEqual(env["ATLAS_GLM_FP4L_" + group], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_SHARED_FP8"], "0")
        self.assertEqual(env["ATLAS_GLM_FP4L_DENSE_MXFP8"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_DECODE_A16"], "0")
        self.assertEqual(env["ATLAS_DFLASH_NVFP4_TC"], "1")
        self.assertEqual(env["ATLAS_GLM_DECODE_FUSE"], "1")
        self.assertNotIn("ATLAS_NO_DFLASH_DRAFTER_NVFP4", env)

    def test_spark_enables_fp32_shared_split_while_strict_stays_unsplit(self):
        for profile in ("4x1m", "4x512k", "8x128k"):
            self.profile = json.loads((HERE / f"profiles/{profile}.json").read_text())
            _, env = self.launch("spark")
            self.assertEqual(env.get("ATLAS_GLM_SHARED_TP_SPLIT"), "1")
            self.assertEqual(env["ATLAS_GLM_FP4L_KDA_MXFP8_DECODE"], "0")
            self.assertEqual(env["ATLAS_GLM_FP4L_SHARED_FP8"], "0")
            _, strict_env = self.launch("strict")
            self.assertEqual(strict_env.get("ATLAS_GLM_SHARED_TP_SPLIT"), "0")

    def test_pair_quantized_gathers_are_spark_only(self):
        _, env = self.launch("spark")
        self.assertEqual(env["ATLAS_GLM_SP_QUANT_GATHER_PAIR"], "1")
        _, env = self.launch("strict")
        self.assertNotIn("ATLAS_GLM_SP_QUANT_GATHER_PAIR", env)

    def test_structured_output_shares_the_verify_pass_in_spark_mode(self):
        _, env = self.launch("spark")
        self.assertEqual(env["ATLAS_GLM_STRICT_OWNER_BATCH"], "1")
        _, env = self.launch("strict")
        self.assertNotIn("ATLAS_GLM_STRICT_OWNER_BATCH", env)
        _, flags = serve.serving_mode({"SPARKGLM_MODE": "spark"}, self.profile, 4)
        self.assertEqual(flags["ATLAS_GLM_STRICT_OWNER_BATCH"], "1")

    def test_streams_verify_their_own_widths_on_a_spark_pair_only(self):
        _, env = self.launch("spark")
        self.assertEqual(env["ATLAS_GLM_PAIR_LIVE_WIDTHS"], "1")
        _, env = self.launch("strict")
        self.assertNotIn("ATLAS_GLM_PAIR_LIVE_WIDTHS", env)

    def test_prompts_prefill_in_arrival_order_in_spark_mode(self):
        _, env = self.launch("spark")
        self.assertEqual(env["ATLAS_PREFILL_QUEUE_FIRST_CHUNK"], "1")
        _, env = self.launch("strict")
        self.assertNotIn("ATLAS_PREFILL_QUEUE_FIRST_CHUNK", env)
        _, flags = serve.serving_mode({"SPARKGLM_MODE": "spark"}, self.profile, 4)
        self.assertEqual(flags["ATLAS_PREFILL_QUEUE_FIRST_CHUNK"], "1")
        self.assertEqual(flags["ATLAS_GLM_SERVING_MODE"], "spark")

    def test_prefill_yield_is_off_unless_the_profile_sets_it(self):
        _, env = self.launch("spark")
        self.assertNotIn("ATLAS_GLM_PREFILL_YIELD_MS", env)
        self.profile["environment"]["ATLAS_GLM_PREFILL_YIELD_MS"] = "300"
        _, env = self.launch("spark")
        self.assertEqual(env["ATLAS_GLM_PREFILL_YIELD_MS"], "300")

    def test_shared_and_dense_overrides_are_spark_only(self):
        for flag in ('ATLAS_GLM_FP4L_SHARED_FP8',):
            for value in ('0', '1'):
                self.profile['environment'][flag] = value
                _, env = self.launch('spark')
                self.assertEqual(env[flag], value)
                if value == '0':
                    with self.assertRaises(ValueError):
                        self.launch('strict')
            self.profile['environment'][flag] = 'invalid'
            with self.assertRaises(ValueError):
                self.launch('spark')
            del self.profile['environment'][flag]

    def test_unqualified_group_stays_native_in_spark(self):
        for flag in ('ATLAS_GLM_FP4L_DENSE_MXFP8',):
            self.profile['environment'][flag] = '0'
            with self.assertRaises(ValueError):
                self.launch('spark')
            del self.profile['environment'][flag]

    def test_modes_are_explicit_and_do_not_mutate_the_capacity_profile(self):
        before = json.dumps(self.profile, sort_keys=True)
        for bad in ("", "fast", "STRICT", "../spark"):
            with self.subTest(mode=bad), self.assertRaises(ValueError):
                self.launch(bad)
        self.launch("strict")
        self.launch("spark")
        self.assertEqual(json.dumps(self.profile, sort_keys=True), before)

    def test_disk_cache_cannot_cross_modes(self):
        _, strict = self.launch("strict")
        _, spark = self.launch("spark")
        for flag in ("ATLAS_KV_NVME_DIR", "ATLAS_SSM_TIER_SWAP_DIR"):
            self.assertNotEqual(strict[flag], spark[flag], flag)
            self.assertIn("/strict/", strict[flag])
            self.assertIn("/spark/", spark[flag])

    def test_unreviewed_target_precision_overrides_are_rejected(self):
        self.profile["environment"]["ATLAS_GLM_FP4L_MLA_FP8"] = "0"
        for mode in ("strict", "spark"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "MLA_FP8"):
                self.launch(mode)

    def test_strict_rejects_alternative_speculative_decoders(self):
        for flag in ('--ngram-speculative', '--self-speculative=true'):
            with self.subTest(flag=flag):
                self.profile['server_argv'].append(flag)
                with self.assertRaisesRegex(ValueError, 'serial'):
                    self.launch('strict')
                self.profile['server_argv'].pop()

    def test_native_mtp_keeps_normal_capacity_cache_and_target_precision(self):
        self.env["SPARKGLM_STRICT_MTP"] = "1"
        args, env = self.launch("strict")
        self.assertIn("--speculative", args)
        self.assertNotIn("--dflash", args)
        self.assertFalse(any(a.startswith("--draft-model") for a in args))
        self.assertIn("--max-batch-size=4", args)
        self.assertIn("--max-num-seqs=4", args)
        self.assertIn("--max-seq-len=1048576", args)
        self.assertIn("--enable-prefix-caching", args)
        self.assertIn("--max-prefill-tokens=8192", args)
        self.assertEqual(env["ATLAS_GLM_MTP_LONG_CONTEXT"], "1")
        self.assertEqual(env["ATLAS_GLM_STRICT_NATIVE_MTP"], "1")
        self.assertEqual(env["ATLAS_GLM_LONG_BATCH_VERIFY"], "0")
        self.assertEqual(env["ATLAS_GLM_SPARSE_NATIVE"], self.profile["environment"]["ATLAS_GLM_SPARSE_NATIVE"])
        self.assertEqual(env["ATLAS_GLM_K3_MLA_QUERY_BATCHM"], self.profile["environment"]["ATLAS_GLM_K3_MLA_QUERY_BATCHM"])
        self.assertEqual(env["ATLAS_GLM_K3_MLA_O_BATCHM"], self.profile["environment"]["ATLAS_GLM_K3_MLA_O_BATCHM"])
        self.assertEqual(env["ATLAS_GLM_SPARSE_DECODE_TC"], self.profile["environment"]["ATLAS_GLM_SPARSE_DECODE_TC"])
        self.assertEqual(env["ATLAS_GLM_SPARSE_DECODE_SPLIT"], self.profile["environment"]["ATLAS_GLM_SPARSE_DECODE_SPLIT"])
        self.assertEqual(env["ATLAS_GLM_FP4L_KDA_MXFP8_DECODE"], "1")
        self.assertEqual(env["ATLAS_GLM_FP4L_DECODE_A16"], "1")
        with self.assertRaises(ValueError):
            self.launch("spark")
        self.env["SPARKGLM_STRICT_MTP"] = "yes"
        with self.assertRaises(ValueError):
            self.launch("strict")

    def test_native_mtp_one_million_profile_preserves_host_headroom(self):
        self.env["SPARKGLM_STRICT_MTP"] = "1"
        args, env = self.launch("strict")
        self.assertEqual(env.get("ATLAS_KV_MAX_BLOCKS"), "66000")
        self.assertEqual(env.get("ATLAS_LARGE_ENCODE_CONCURRENCY"), "2")
        self.assertEqual(env.get("ATLAS_TOKENIZER_IDS_ONLY"), "1")
        self.assertIn("--max-seq-len=1048576", args)
        self.assertIn("--oom-guard-mb=4096", args)
        for profile in ("4x512k",):
            self.profile = json.loads((HERE / f"profiles/{profile}.json").read_text())
            _, env = self.launch("strict")
            self.assertNotIn("ATLAS_KV_MAX_BLOCKS", env)
            self.assertEqual(env.get("ATLAS_LARGE_ENCODE_CONCURRENCY"), "2")
            self.assertEqual(env.get("ATLAS_TOKENIZER_IDS_ONLY"), "1")
        self.profile = json.loads((HERE / "profiles/4x1m.json").read_text())
        self.env["SPARKGLM_STRICT_MTP"] = "0"
        for mode in ("strict", "spark"):
            _, env = self.launch(mode)
            self.assertNotIn("ATLAS_KV_MAX_BLOCKS", env)
            self.assertEqual(env.get("ATLAS_LARGE_ENCODE_CONCURRENCY"), "2")
            self.assertEqual(env.get("ATLAS_TOKENIZER_IDS_ONLY"), "1")

    def test_native_mtp_rejects_capacity_above_four(self):
        self.env["SPARKGLM_STRICT_MTP"] = "1"
        self.profile = json.loads((HERE / "profiles/8x128k.json").read_text())
        with self.assertRaisesRegex(ValueError, "native MTP.*1.*4"):
            self.launch("strict")
        # Check each limit independently so mismatched custom profiles cannot
        # bypass the native predictor's qualified concurrency boundary.
        base = json.loads((HERE / "profiles/4x1m.json").read_text())
        for flag in ("--max-batch-size", "--max-num-seqs"):
            for count in (0, 5, 8):
                with self.subTest(flag=flag, count=count):
                    self.profile = dict(base, server_argv=[
                        f"{flag}={count}" if arg.startswith(flag + "=") else arg
                        for arg in base["server_argv"]])
                    with self.assertRaisesRegex(ValueError, "native MTP.*1.*4"):
                        self.launch("strict")

    def test_explicit_modes_preserve_tp4_topology(self):
        self.profile = json.loads((HERE / "profiles/4x1m-tp4.json").read_text())
        self.env.update(FABRIC_HCA="", FABRIC_RIGHT_HCA="roce1")
        for mode in ('strict', 'spark'):
            args, env = self.launch(mode)
            self.assertIn('--world-size=4', args)
            self.assertEqual(env['ATLAS_GLM_SERVING_MODE'], mode)
            self.assertEqual(env['ATLAS_RDMA_TOPOLOGY'], 'chain')

    def test_dspine2_drafter_is_opt_in_and_configures_spark_mode_only(self):
        # Default stays Apache-2.0 DFlash2 at gamma=8 with no DSpine2 overrides.
        args, env = self.launch("spark")
        self.assertEqual(env["SPARKGLM_DRAFTER"], "dflash2")
        self.assertIn("--dflash-gamma=8", args)
        for flag in ("ATLAS_DSPINE_BETA", "ATLAS_DFLASH_CONF_PRIOR",
                     "ATLAS_DFLASH_CONF_TAU", "ATLAS_DSPINE_BRIDGE_NVFP4",
                     "ATLAS_GLM_PAIR_DEAD_ROW_MS", "ATLAS_GLM_VERIFY_GRAPH_MAX_GRAPHS"):
            self.assertNotIn(flag, env)

        # Opt-in dspine2 raises gamma to 16 and applies its calibrated TP2 Spark flags.
        self.env["SPARKGLM_DRAFTER"] = "dspine2"
        args, env = self.launch("spark")
        self.assertEqual(env["SPARKGLM_DRAFTER"], "dspine2")
        self.assertIn("--dflash-gamma=16", args)
        self.assertNotIn("--dflash-gamma=8", args)
        self.assertEqual(env["ATLAS_DSPINE_BETA"], "1.25")
        self.assertEqual(env["ATLAS_DFLASH_CONF_PRIOR"], "dspine2")
        self.assertEqual(env["ATLAS_DFLASH_CONF_TAU"], "0.38")
        self.assertEqual(env["ATLAS_DSPINE_BRIDGE_NVFP4"], "1")
        self.assertEqual(env["ATLAS_GLM_VERIFY_GRAPH_MAX_GRAPHS"], "1600")
        self.assertEqual(env["ATLAS_GLM_PAIR_DEAD_ROW_MS"], "2.2")

        # Strict mode zeroes NVFP4 bridge conversion and leaves gamma untouched.
        args, env = self.launch("strict")
        self.assertIn("--dflash-gamma=8", args)
        self.assertEqual(env["ATLAS_DSPINE_BRIDGE_NVFP4"], "0")
        self.assertNotIn("ATLAS_DSPINE_BETA", env)

        # TP4 does not apply TP2's pair dead-row pricing.
        self.profile = json.loads((HERE / "profiles/4x1m-tp4.json").read_text())
        self.env.update(FABRIC_HCA="", FABRIC_RIGHT_HCA="roce1")
        args, env = self.launch("spark")
        self.assertIn("--dflash-gamma=16", args)
        self.assertNotIn("ATLAS_GLM_PAIR_DEAD_ROW_MS", env)

        # Invalid drafter values are refused.
        for bad in ("", "dflash", "DSpine2", "../dspine2"):
            self.env["SPARKGLM_DRAFTER"] = bad
            with self.subTest(drafter=bad), self.assertRaises(ValueError):
                self.launch("spark")

    def test_dspine2_config_detection(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"]}))
            self.assertFalse(serve.is_dspine2_config(root))
            (root / "config.json").write_text(json.dumps({"architectures": ["DSpine2DraftModel"]}))
            self.assertTrue(serve.is_dspine2_config(root))
            (root / "config.json").write_text(json.dumps({"dspine_config": {"transfer_rank": 1024}}))
            self.assertTrue(serve.is_dspine2_config(root))


if __name__ == "__main__":
    unittest.main()
