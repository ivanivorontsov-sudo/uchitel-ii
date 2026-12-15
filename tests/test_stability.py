import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from envcheck import choose_llama_asset, install_plan
from models_catalog import wanted_files, by_id
from stability import (
    cap_lr, collate_causal, cycle_take, mix_counts, min_warmup, nonfinite_action,
    plan_finetune, plan_pretrain, qlora_compute_dtype,
)


class StabilityTests(unittest.TestCase):
    def test_nan_step_is_skipped_then_aborts(self):
        self.assertFalse(nonfinite_action(1, 2e-4)["abort"])
        self.assertEqual(nonfinite_action(1, 2e-4)["lr"], 2e-4)
        self.assertAlmostEqual(nonfinite_action(3, 2e-4)["lr"], 1e-4)
        self.assertTrue(nonfinite_action(8, 1e-4)["fp32"])
        self.assertTrue(nonfinite_action(12, 1e-4)["abort"])

    def test_qlora_never_uses_fp16_compute(self):
        self.assertEqual(qlora_compute_dtype(True), "bf16")
        self.assertEqual(qlora_compute_dtype(False), "fp32")
        self.assertNotEqual(qlora_compute_dtype(False), "fp16")

    def test_full_finetune_lr_is_capped(self):
        self.assertEqual(cap_lr("full", 2e-4), 2e-5)
        self.assertEqual(cap_lr("lora", 2e-4), 2e-4)
        self.assertGreaterEqual(min_warmup(100, 0.03), 1)

    def test_collate_does_not_mask_real_eos(self):
        # pad id равен eos (2). Хвост дополнения маскируется, настоящий eos остаётся меткой.
        out = collate_causal([{"input_ids": [1, 2, 2]}, {"input_ids": [3, 2]}], 2)
        self.assertEqual(out["labels"][0], [1, 2, 2])
        self.assertEqual(out["labels"][1], [3, 2, -100])
        self.assertEqual(out["attention_mask"][1], [1, 1, 0])

    def test_user_share_of_a_small_file(self):
        self.assertEqual(mix_counts(1, 100, 2000), (1, 0))
        self.assertEqual(mix_counts(10, 25, 10000), (10, 30))
        kept, base = mix_counts(5000, 50, 40)
        self.assertEqual(kept + base, 40)
        self.assertEqual(kept, 20)
        self.assertEqual(len(cycle_take(["a"], 4)), 4)
        with self.assertRaises(ValueError):
            mix_counts(0, 40, 100)

    def test_small_model_fits_on_a_weak_cpu(self):
        plan = plan_finetune(135_000_000, 3 * 1024 ** 3, 0, False, False, "full", 512, 4, 2e-4)
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["method"], "cpu")
        self.assertEqual(plan["batch"], 1)
        self.assertLessEqual(plan["max_len"], 256)
        self.assertTrue(plan["grad_ckpt"])
        self.assertEqual(plan["lr"], 2e-4)
        hot = plan_finetune(135_000_000, 3 * 1024 ** 3, 0, False, False, "cpu", 128, 1, 1e-3)
        self.assertEqual(hot["lr"], 1e-4)
        huge = plan_finetune(7_000_000_000, 4 * 1024 ** 3, 0, False, False, "full", 512, 1, 2e-5)
        self.assertFalse(huge["fits"])

    def test_pretrain_falls_back_to_sgd(self):
        # 135M * 20 байт Adam не влезает в 2 ГБ, SGD (10 байт) влезает.
        plan = plan_pretrain(135_000_000, 2 * 1024 ** 3, False, False, 512, 8, 6e-4)
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["optim"], "sgd")
        self.assertEqual(plan["batch"], 2)
        self.assertFalse(plan["fused_adam"])
        tiny = plan_pretrain(10_000_000, 2 * 1024 ** 3, False, False, 512, 0, 6e-4)
        self.assertEqual(tiny["optim"], "adamw")
        self.assertEqual(tiny["batch"], 1)

    def test_cpu_torch_pin_matches_the_cpu_index(self):
        cmd = " ".join(install_plan("torch", False)[0]["cmd"])
        self.assertIn("torch==2.9.1", cmd)
        self.assertIn("/whl/cpu", cmd)
        self.assertIn("pypi.org/simple", cmd)
        self.assertNotIn("2.14.1", cmd)
        cuda = " ".join(install_plan("torch", True, "12.8")[0]["cmd"])
        self.assertIn("torch==2.14.1", cuda)
        self.assertIn("/whl/cu126", cuda)
        cu13 = " ".join(install_plan("torch", True, "13.0")[0]["cmd"])
        self.assertIn("/whl/cu130", cu13)
        self.assertTrue(install_plan("torch", False)[0]["fallbacks"])

    def test_cpu_install_does_not_require_bitsandbytes(self):
        ids = [step["id"] for step in install_plan("all", False)]
        self.assertNotIn("bitsandbytes", ids)
        gpu_ids = {step["id"]: step for step in install_plan("all", True, "12.6")}
        if "bitsandbytes" in gpu_ids:
            self.assertTrue(gpu_ids["bitsandbytes"]["optional"])

    def test_llama_asset_name(self):
        names = [
            "llama-b13299-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "llama-b13299-bin-ubuntu-x64.tar.gz",
            "llama-b13299-bin-win-cpu-x64.zip",
            "llama-b13299-bin-win-vulkan-x64.zip",
        ]
        self.assertEqual(choose_llama_asset(names, True), "llama-b13299-bin-win-cpu-x64.zip")
        self.assertEqual(choose_llama_asset(names, False), "llama-b13299-bin-ubuntu-x64.tar.gz")

    def test_model_files_keep_license_and_skip_bins(self):
        files = wanted_files([
            "config.json", "model.safetensors", "pytorch_model.bin", "README.md", "LICENSE",
            "../secret", "tokenizer.json",
        ])
        self.assertIn("model.safetensors", files)
        self.assertIn("LICENSE", files)
        self.assertNotIn("pytorch_model.bin", files)
        self.assertNotIn("../secret", files)
        self.assertEqual(by_id("Qwen/Qwen2.5-0.5B-Instruct")["license"], "Apache-2.0")
        self.assertIsNone(by_id("Qwen/Qwen2.5-3B-Instruct"))


if __name__ == "__main__":
    unittest.main()
