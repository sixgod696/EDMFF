import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from edge_refine import color_gradient, read_dark_map, refine


class EdgeRefineTest(unittest.TestCase):
    def test_gray_constant_and_zero_strength(self):
        rgb = np.full((32, 32, 3), .1, dtype=np.float32)
        prior = np.full((32, 32), .4, dtype=np.float32)
        np.testing.assert_array_equal(refine(rgb, prior), prior)
        rgb[:, 16:] *= 1.5
        np.testing.assert_array_equal(refine(rgb, prior, 0), prior)

    def test_chromatic_boundary(self):
        rgb = np.zeros((32, 32, 3), dtype=np.float32)
        rgb[:, :16, 0] = .114
        rgb[:, 16:, 2] = .299  # Nearly isoluminant in Rec.601.
        prior = np.zeros((32, 32), dtype=np.float32)
        prior[:, 14] = .55
        result = refine(rgb, prior)
        self.assertGreater(color_gradient(rgb)[16, 15], .025)
        self.assertGreater(result[16, 15], 0)
        self.assertEqual(result[16, 6], 0)
        self.assertLessEqual(result.max(), 1)

    def test_archived_polarity_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"map.png"
            Image.fromarray(np.array([[0, 143]], dtype=np.uint8)).save(path)
            np.testing.assert_array_equal(read_dark_map(path, 143), [[1, 0]])
            with self.assertRaises(ValueError):
                read_dark_map(path, 142)
        with self.assertRaises(ValueError):
            refine(np.zeros((8, 8, 3)), np.zeros((7, 8)))


if __name__ == "__main__":
    unittest.main()
