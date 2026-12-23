"""WasteCNN architecture and training-path regression tests."""

import unittest

import torch
from torch import nn

from src.manifest_dataset import CLASS_NAMES, FrozenData
from src.model_inspection import inspect_model
from src.phase3 import verify_device
from src.waste_cnn import WasteCNN


class WasteCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.data = FrozenData()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_architecture_and_inspection(self):
        model = WasteCNN()
        progression = [(3, 32), (32, 64), (64, 128), (128, 256)]
        for block, channels in zip(model.features, progression, strict=True):
            self.assertEqual(tuple(type(layer) for layer in block),
                             (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d))
            conv = block.conv
            self.assertEqual((conv.in_channels, conv.out_channels), channels)
            self.assertEqual((conv.kernel_size, conv.stride, conv.padding), ((3, 3), (1, 1), (1, 1)))
            self.assertIsNone(conv.bias)
            self.assertEqual((block.pool.kernel_size, block.pool.stride), (2, 2))
        self.assertEqual(tuple(type(layer) for layer in model.head),
                         (nn.AdaptiveAvgPool2d, nn.Flatten, nn.Dropout, nn.Linear))
        self.assertEqual(model.head.gap.output_size, 1)
        self.assertEqual(model.head.dropout.p, 0.3)
        self.assertEqual(model.class_names, CLASS_NAMES)
        model.features.block2.bn.eval()
        result = inspect_model(model, torch.zeros(1, 3, 224, 224))
        self.assertTrue(model.training)
        self.assertFalse(model.features.block2.bn.training)
        self.assertEqual(result["trainable_parameters"], 390181)
        self.assertEqual(result["total_parameters"], 390181)
        self.assertEqual(result["parameter_bytes"], 1560724)
        self.assertEqual((result["macs"], result["flops"]), (736986368, 1473972736))
        self.assertEqual(len(result["layers"]), 20)
        self.assertEqual([row["output"][-2:] for row in result["layers"] if row["type"] == "MaxPool2d"],
                         [[112, 112], [56, 56], [28, 28], [14, 14]])

    def test_supported_batch_sizes_and_resolutions(self):
        model = WasteCNN().eval()
        with torch.inference_mode():
            for batch in (1, 32):
                for size in (128, 160, 224):
                    with self.subTest(batch=batch, size=size):
                        output = model(torch.zeros(batch, 3, size, size))
                        self.assertEqual(output.shape, (batch, 5))
                        self.assertTrue(torch.isfinite(output).all())

    def permitted_batch(self):
        dataset = self.data.dataset("trashnet", "train", lineage=("P0",))
        first = dataset[0]
        return {"image": first["image"].unsqueeze(0), "label": torch.tensor([first["label"]])}

    def test_cpu_gradient_update_and_checkpoint(self):
        result = verify_device("cpu", self.permitted_batch())
        self.assertTrue(result["finite_gradients"] and result["checkpoint_round_trip"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device is unavailable")
    def test_cuda_gradient_update_and_checkpoint(self):
        result = verify_device("cuda", self.permitted_batch())
        self.assertTrue(result["finite_gradients"] and result["checkpoint_round_trip"])

    def test_frozen_metadata_and_test_gate(self):
        fresh = FrozenData()
        self.assertEqual(self.data.checksums, fresh.checksums)
        self.assertEqual(len(fresh.dataset("trashnet", "train")), 1668)
        with self.assertRaises(PermissionError):
            fresh.dataset("trashnet", "test")


if __name__ == "__main__":
    unittest.main()
