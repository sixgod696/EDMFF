import unittest

import numpy as np

from experiments.full_image_eval import one_to_one, strict_report


class StrictAssignmentTest(unittest.TestCase):
    def test_duplicate_parallel_lines_not_credited_twice(self):
        gt = np.zeros((9,9),dtype=bool)
        gt[3:6,4] = True
        p = np.zeros_like(gt)
        p[3:6,3] = p[3:6,5] = True
        stats = strict_report(one_to_one(p,gt,gt))
        self.assertEqual(stats["precision"],.5)
        self.assertEqual(stats["recall"],1.)
        self.assertAlmostEqual(stats["f1"],2/3)

    def test_empty_prediction_and_empty_reference(self):
        g = np.eye(6,dtype=bool)
        empty = np.zeros_like(g)
        self.assertEqual(strict_report(one_to_one(empty,g,g))["recall"],0.)
        self.assertEqual(strict_report(one_to_one(g,empty,empty))["unmatched_predictions"],6)

    def test_cannot_wrap_neighbor_at_right_border(self):
        g = np.zeros((6,6),dtype=bool)
        p = np.zeros_like(g)
        g[3,0] = p[2,5] = True
        self.assertEqual(strict_report(one_to_one(p,g,g))["matched"],0)


if __name__ == "__main__":
    unittest.main()
