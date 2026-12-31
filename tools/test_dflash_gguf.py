#!/usr/bin/env python3
"""Tests of what tools/dflash-gguf.py reads from a drafter's config.json and what it refuses.

    python3 tools/test_dflash_gguf.py
"""
import importlib.util
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("dflash_gguf", os.path.join(HERE, "dflash-gguf.py"))
dflash_gguf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dflash_gguf)


def config(top=None, inner=None):
    """A made-up drafter's config.json, with more keys at the top level or in `dflash_config`."""
    return {
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention"] * 2,
        "sliding_window": 64,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "vocab_size": 96,
        "dflash_config": {
            "block_size": 4,
            "conv_kernel_size": 3,
            "conv_group_size": 8,
            "selector_rank": 8,
            "selector_top_k": 16,
            "mask_token_id": 5,
            "target_layer_ids": [0, 2],
            **(inner or {}),
        },
        **(top or {}),
    }


# A key whose effect Ares does not compute, a value that has one, and what the refusal says.
SCALES = [
    ("output_multiplier", 0.196, "a scale of the logits"),
    ("final_logit_softcapping", 20.0, "a soft cap of the logits"),
    ("input_embedding_scale", 8.0, "a scale of the embedding"),
]


class DrafterShape(unittest.TestCase):
    def test_a_plain_drafter_is_read(self):
        shape = dflash_gguf.drafter_shape(config())
        self.assertEqual((shape["block"], shape["taps"]), (4, [1, 3]))

    def test_a_scale_or_cap_is_refused_wherever_the_config_names_it(self):
        for key, value, what in SCALES:
            for place in ("top", "inner"):
                with self.subTest(key=key, place=place):
                    with self.assertRaisesRegex(dflash_gguf.Refused, what):
                        dflash_gguf.drafter_shape(config(**{place: {key: value}}))

    def test_a_value_without_an_effect_is_not_refused(self):
        for key, value in [("output_multiplier", 1.0), ("final_logit_softcapping", None),
                           ("final_logit_softcapping", 0.0), ("input_embedding_scale", 1.0)]:
            for place in ("top", "inner"):
                with self.subTest(key=key, value=value, place=place):
                    dflash_gguf.drafter_shape(config(**{place: {key: value}}))

    def test_the_drafters_own_section_goes_before_the_top_level(self):
        for key, value, what in SCALES:
            none = 0.0 if key == "final_logit_softcapping" else 1.0
            with self.subTest(key=key):
                dflash_gguf.drafter_shape(config(top={key: value}, inner={key: none}))
                with self.assertRaisesRegex(dflash_gguf.Refused, what):
                    dflash_gguf.drafter_shape(config(top={key: none}, inner={key: value}))

    def test_the_feature_tap_is_read_and_defaults_for_the_35b(self):
        self.assertIsNone(dflash_gguf.drafter_shape(config())["tap"])
        for mode, tap in [("hc_mean", "layer_input"), ("attn_mix", "attn_input")]:
            self.assertEqual(
                dflash_gguf.drafter_shape(config(inner={"feature_tap_mode": mode}))["tap"], tap
            )
        with self.assertRaisesRegex(dflash_gguf.Refused, "feature_tap_mode"):
            dflash_gguf.drafter_shape(config(inner={"feature_tap_mode": "residual"}))
        self.assertIsNone(dflash_gguf.feature_tap({}, False))
        self.assertEqual(dflash_gguf.feature_tap({}, True), "attn_input")
        self.assertEqual(
            dflash_gguf.feature_tap({"feature_tap_mode": "hc_mean"}, True), "layer_input"
        )
        self.assertTrue(dflash_gguf.target_is_35b("qwen4exp", 1_048_576, 256))
        self.assertFalse(dflash_gguf.target_is_35b("qwen4exp", 262_144, 512))
        self.assertFalse(dflash_gguf.target_is_35b("qwen4exp", 1_048_576, 0))
        self.assertFalse(dflash_gguf.target_is_35b("qwen4exp", 1_048_576, None))
        self.assertFalse(dflash_gguf.target_is_35b("qwen35", 1_048_576, 8))

    def test_causal_in_dflash_config_and_use_swa(self):
        self.assertTrue(dflash_gguf.drafter_shape(config())["causal"])
        self.assertFalse(
            dflash_gguf.drafter_shape(config(inner={"causal": False}))["causal"]
        )
        self.assertTrue(
            dflash_gguf.drafter_shape(
                config(top={"is_causal": True}, inner={"causal": False})
            )["causal"]
        )
        full = ["full_attention"] * 2
        self.assertEqual(
            dflash_gguf.drafter_shape(config(top={"layer_types": full}, inner={"use_swa": True}))[
                "window"
            ],
            64,
        )
        self.assertEqual(
            dflash_gguf.drafter_shape(
                config(top={"layer_types": full}, inner={"use_swa": True, "swa_window_size": 128})
            )["window"],
            128,
        )
        with self.assertRaisesRegex(dflash_gguf.Refused, "sliding window"):
            dflash_gguf.drafter_shape(config(top={"layer_types": full}))

    def test_llama_converter_variants_that_would_be_wrong_are_refused(self):
        for inner, what in [
            ({"selector_softcap_mode": "after_correction"},
             "selector soft cap after correction"),
            ({"selector_softcap_mode": "elsewhere"}, "unknown selector_softcap_mode"),
            ({"attention_bias": True}, "biases in attention"),
            ({"has_embed_tokens": True}, "an embedding table of its own"),
        ]:
            with self.subTest(inner=inner):
                with self.assertRaisesRegex(dflash_gguf.Refused, what):
                    dflash_gguf.drafter_shape(config(inner=inner))
        dflash_gguf.drafter_shape(config(inner={"selector_softcap_mode": "before_correction"}))
        with tempfile.TemporaryDirectory() as directory:
            dflash_gguf.check_source(dflash_gguf.Path(directory))
            open(os.path.join(directory, "mask_embedding.pt"), "wb").close()
            with self.assertRaisesRegex(dflash_gguf.Refused, "mask_embedding.pt"):
                dflash_gguf.check_source(dflash_gguf.Path(directory))


if __name__ == "__main__":
    unittest.main()
