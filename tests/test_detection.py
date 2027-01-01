import unittest

from agrisr.detection import changes, matched_ids


class PairTests(unittest.TestCase):
    def test_matching_is_one_to_one_and_image_specific(self):
        truth = [{"id": i, "image_id": i, "bbox": [0, 0, 12, 10]} for i in (1, 2)]
        boxes = [
            {"image_id": i, "score": p, "bbox": [0, 0, 6, 10]}
            for i, p in [(1, 0.25), (1, 0.7), (2, 0.249)]
        ]
        self.assertEqual(matched_ids(truth, boxes), {1})
        with self.assertRaises(ValueError):
            matched_ids(truth + truth, boxes)

    def test_unchanged_total_is_not_perfect_recovery(self):
        result = changes(set(range(23)), set(), set(range(20)) | {24, 25, 26})
        self.assertEqual(result["original"], result["processed"])
        self.assertEqual((result["recovered"], result["new"]), (20, 3))
        self.assertAlmostEqual(result["recovery_pct"], 2000 / 23)

    def test_clean_and_noisy_denominators(self):
        result = changes({1, 2}, {1, 2}, {2, 3})
        self.assertIsNone(result["recovery_pct"])
        self.assertEqual((result["lost"], result["retained"], result["new"]), (1, 1, 1))
        result = changes({1, 2, 3}, {1, 4}, {1, 2, 5})
        self.assertEqual(result["recovery_pct"], 50)
        self.assertEqual(
            result["processed"] - result["observed"],
            result["recovered"] + result["new"] - result["lost"],
        )
