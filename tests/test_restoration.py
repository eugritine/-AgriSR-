"""Numerical checks for tiled reconstruction, region losses, and operators."""

import unittest

import numpy as np
import torch

from agrisr.losses import LesionDetailLoss, component_weights
from agrisr.net.latent_operator import LatentOperatorState, apply_latent_operator
from agrisr.net.spatial_prior import OverlapSpatialPrior
from agrisr.statistics import metrics_from_confusion
from agrisr.tiling import restore_tiled
from agrisr.train import update


class RestorationTests(unittest.TestCase):
    def test_training_uses_four_source_denominator_for_auxiliary_pair(self):
        class Scale(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, image):
                return image * self.scale

        model = Scale()
        image = torch.ones(3, 8, 8)
        target = torch.zeros_like(image)
        pairs = [(image, target, 0)] * 4
        regions = [(image, target, torch.zeros(1, 8, 8), {})]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        config = {
            "source_per_update": 4,
            "lambda_semantic": 0.0,
            "lambda_detail": 0.0,
            "optimizer": {"gradient_clip_norm": 100.0},
        }
        result = update(
            model,
            None,
            dict(model.named_parameters()),
            optimizer,
            pairs,
            regions,
            0,
            config,
            "l1",
            "cpu",
        )
        self.assertAlmostEqual(result["loss"], 1.25, places=6)
        self.assertAlmostEqual(float(model.scale.detach()), 0.875, places=6)

    def test_tiling_reconstructs_edges_and_small_images(self):
        for shape in [(3, 17, 29), (3, 129, 211), (3, 1, 9)]:
            image = torch.rand(shape)
            actual, metadata = restore_tiled(torch.nn.Identity(), image, 32, 8, "cpu")
            torch.testing.assert_close(actual, image, atol=2e-7, rtol=1e-6)
            self.assertEqual(actual.shape, image.shape)
            self.assertGreater(metadata["tiles"], 0)

    def test_region_loss_handles_empty_annotations(self):
        prediction = torch.rand(1, 3, 12, 12, requires_grad=True)
        loss = LesionDetailLoss()(
            prediction, torch.zeros_like(prediction), torch.zeros(1, 1, 12, 12)
        )
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(prediction.grad.abs().sum().item(), 0)

    def test_component_weights_follow_connected_regions(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[1:4, 1:4] = True
        mask[9:15, 9:15] = True
        weights, _, _ = component_weights(mask)
        self.assertAlmostEqual(float(weights[mask].mean()), 1, places=6)
        self.assertAlmostEqual(float(weights[1, 1] / weights[10, 10]), 2, places=6)

    def test_operator_adjoint(self):
        torch.manual_seed(42)
        dtype = torch.float64
        x, y = [torch.randn(1, 4, 8, 8, dtype=dtype) for _ in range(2)]
        state = LatentOperatorState(
            torch.randn(1, 2, 2, 2, dtype=dtype),
            torch.randn(1, 4, 4, dtype=dtype),
            torch.randn(4, 4, 1, 1, dtype=dtype),
            torch.randn(4, 1, 3, 3, dtype=dtype),
            torch.randn(4, 4, 1, 1, dtype=dtype),
            torch.tensor(0.1, dtype=dtype),
            torch.ones(1, dtype=dtype),
            torch.randn(1, 4, 8, 8, dtype=dtype),
        )
        left = (apply_latent_operator(x, state) * y).sum()
        right = (x * apply_latent_operator(y, state, adjoint=True)).sum()
        torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-9)

    def test_spatial_prior_preserves_initial_features(self):
        prior = OverlapSpatialPrior(8, window=4, halo=2, heads=2)
        image = torch.randn(1, 8, 9, 13)
        torch.testing.assert_close(prior(image), image)

    def test_macro_f1_uses_all_fixed_classes(self):
        metrics, per_class = metrics_from_confusion(np.array([[3, 1], [2, 4]]))
        self.assertAlmostEqual(float(metrics[0]), 0.7)
        self.assertAlmostEqual(float(metrics[3]), (6 / 9 + 8 / 11) / 2)
        self.assertEqual(per_class.shape, (2,))


if __name__ == "__main__":
    unittest.main()
