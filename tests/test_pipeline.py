import unittest

import torch
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration
from transformers.integrations.metal_quantization import MetalLinear, replace_with_metal_linear
from transformers import MetalConfig

from paligemma.evaluation import distribution_metrics
from paligemma.benchmark import rouge_l, token_f1
from paligemma.runtime import QUALITY_MODULES, model_storage_bytes, select_device


def tiny_model():
    config = PaliGemmaConfig(
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_channels": 3,
            "image_size": 8,
            "patch_size": 4,
            "projection_dim": 32,
        },
        text_config={
            "model_type": "gemma",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
        },
        image_token_id=63,
        projection_dim=32,
        hidden_size=32,
    )
    return PaliGemmaForConditionalGeneration(config)


class PipelineTests(unittest.TestCase):
    def test_explicit_device_is_preserved(self):
        self.assertEqual(select_device("cpu"), "cpu")

    def test_storage_deduplicates_tied_weights(self):
        model = torch.nn.Module()
        model.embedding = torch.nn.Embedding(4, 4)
        model.head = torch.nn.Linear(4, 4, bias=False)
        model.head.weight = model.embedding.weight
        self.assertEqual(model_storage_bytes(model), 4 * 4 * 4)

    def test_distribution_metrics_identical(self):
        logits = torch.tensor([1.0, 2.0, -1.0])
        metrics = distribution_metrics(logits, logits.clone())
        self.assertTrue(metrics["top1_agreement"])
        self.assertAlmostEqual(metrics["cosine_similarity"], 1.0, places=6)
        self.assertAlmostEqual(metrics["kl_divergence"], 0.0)

    def test_caption_metrics_handle_no_overlap(self):
        self.assertEqual(token_f1("cat", "airplane"), 0.0)
        self.assertEqual(rouge_l("cat", "airplane"), 0.0)

    def test_mixed_policy_keeps_sensitive_modules_float(self):
        model = tiny_model()
        replace_with_metal_linear(
            model,
            modules_to_not_convert=QUALITY_MODULES,
            quantization_config=MetalConfig(bits=4, group_size=32),
        )
        self.assertIsInstance(model.model.vision_tower.encoder.layers[0].self_attn.q_proj, torch.nn.Linear)
        self.assertNotIsInstance(model.model.vision_tower.encoder.layers[0].self_attn.q_proj, MetalLinear)
        self.assertIsInstance(model.model.multi_modal_projector.linear, torch.nn.Linear)
        self.assertNotIsInstance(model.model.multi_modal_projector.linear, MetalLinear)
        self.assertNotIsInstance(model.lm_head, MetalLinear)
        self.assertIsInstance(model.model.language_model.layers[0].self_attn.q_proj, MetalLinear)


if __name__ == "__main__":
    unittest.main()
