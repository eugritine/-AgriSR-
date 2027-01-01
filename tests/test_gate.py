"""Numerical contracts for the gate, aligned fusion and detector interface."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from agrisr import AgriSR, Gate, score
from agrisr.infer import make_restorer
from agrisr.tiling import restore_tiled


def noisy_image():
    return np.random.default_rng(13).integers(0, 256, (9, 11, 3), dtype=np.uint8)


class GateTests(unittest.TestCase):
    def test_frozen_cutoffs(self):
        with (
            Path(__file__).resolve().parents[1] / "results/calibration.csv"
        ).open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 62)
        gate = Gate()
        for cutoff, lower, upper in (
            (gate.low, "s0", "s10"),
            (gate.high, "s15", "s25"),
        ):
            a = max(float(r[lower]) for r in rows)
            b = min(float(r[upper]) for r in rows)
            self.assertLess(a, b)
            self.assertAlmostEqual((a + b) / 2, cutoff)
        self.assertEqual(gate.alpha(gate.low), 0)
        self.assertEqual(gate.alpha(gate.high), 1)
        self.assertAlmostEqual(gate.alpha((gate.low + gate.high) / 2), 0.75)

    def test_score_uses_signed_differences_and_complete_blocks(self):
        frame = np.zeros((3, 3, 3), np.uint8)
        frame[0, 0, 0] = frame[1, 1, 0] = 255
        frame[0, 1, 1] = frame[1, 0, 1] = 255
        frame[2, :, 2] = 77
        self.assertAlmostEqual(score(frame), 510 / (np.sqrt(8) * 0.6744897501960817))
        self.assertEqual(score(np.repeat(noisy_image()[:, :, :1], 3, axis=2)), 0)

    def test_bad_inputs(self):
        for x in (
            np.zeros((2, 2, 3)),
            np.zeros((3, 3), np.uint8),
            np.zeros((1, 2, 3), np.uint8),
        ):
            with self.assertRaises(ValueError):
                score(x)
        with self.assertRaises(ValueError):
            Gate(1, 1)
        with self.assertRaises(ValueError):
            Gate().alpha(float("nan"))
        with self.assertRaises(ValueError):
            AgriSR([lambda x: x])
        with self.assertRaises(ValueError):
            AgriSR([lambda x: x.astype(np.float32)] * 3)(noisy_image())

    def test_bypass_preserves_array_and_original_path(self):
        restorers = [Mock(side_effect=AssertionError) for _ in range(3)]
        model = AgriSR(restorers)
        x = np.full((15, 19, 3), [12, 80, 39], dtype=np.uint8)
        self.assertIs(model(x), x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "leaf.jpg"
            Image.fromarray(x).save(path)
            detector = Mock(return_value=[])
            self.assertEqual(model.predict(path, detector), [])
            detector.assert_called_once_with(path)
        for f in restorers:
            f.assert_not_called()

    def test_views_are_unflipped_before_averaging(self):
        x = noisy_image()
        fns = [Mock(side_effect=lambda a: a) for _ in range(3)]
        result = AgriSR(fns)(x)
        np.testing.assert_array_equal(result, x)
        for f in fns:
            self.assertEqual(f.call_count, 2)
            np.testing.assert_array_equal(f.call_args_list[1].args[0], x[:, ::-1])

    def test_partial_blend_rounds_only_once(self):
        frame = noisy_image()
        level = score(frame)
        gate = Gate(low=0, high=2 * level)
        fns = [lambda x, v=v: np.full_like(x, v) for v in (30, 47, 78)]
        actual = AgriSR(fns, gate=gate)(frame)
        expected = np.rint(frame.astype(float) * 0.25 + (30 + 47 + 78) / 4)
        np.testing.assert_array_equal(actual, expected)

    def test_one_detector_call_in_bgr(self):
        x = noisy_image()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "leaf.png"
            Image.fromarray(x).save(path)
            detect = Mock()
            AgriSR([lambda a: a] * 3).predict(path, detect)
            detect.assert_called_once()
            bgr = detect.call_args.args[0]
            np.testing.assert_array_equal(bgr, x[:, :, ::-1])
            self.assertTrue(bgr.flags.c_contiguous)

    @patch("agrisr.infer.load_model", return_value=torch.nn.Identity())
    def test_real_tile_path_loads_weights_lazily(self, load):
        front = AgriSR.from_weights(["a", "b", "c"], backbone="base")
        clean = np.zeros((11, 9, 3), np.uint8)
        self.assertIs(front(clean), clean)
        load.assert_not_called()
        x = noisy_image()
        for _ in range(2):
            np.testing.assert_array_equal(front(x), x)
        self.assertEqual(load.call_count, 3)
        with self.assertRaises(ValueError):
            AgriSR.from_weights(["a", "b", "a"], backbone="base")

    @patch("agrisr.infer.load_model")
    def test_single_fit_float_control_keeps_prequantization_values(self, load):
        class Constant(torch.nn.Module):
            def forward(self, patch):
                return torch.full_like(patch, 0.5)

        load.return_value = Constant()
        x = noisy_image()
        raw = make_restorer("cfg", "backbone", "weights", return_float=True)(x)
        native = make_restorer("cfg", "backbone", "weights")(x)
        self.assertEqual(raw.shape, (3, 9, 11))
        np.testing.assert_allclose(raw, 0.5)
        np.testing.assert_array_equal(native, np.full_like(x, 128))

    def test_tile_batching_and_invalid_predictions(self):
        x = torch.rand(3, 245, 263)
        one, _ = restore_tiled(torch.nn.Identity(), x, device="cpu")
        many, _ = restore_tiled(torch.nn.Identity(), x, device="cpu", batch_size=4)
        torch.testing.assert_close(one, many, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            restore_tiled(lambda x: x * float("nan"), x, device="cpu")
        with self.assertRaises(ValueError):
            make_restorer("config", "base", "weights", batch_size=0)
