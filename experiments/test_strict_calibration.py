import unittest
import torch
from experiments.strict_calibration import strict_feasible, tolerant_feasible
from experiments.train_thin import ranking_loss


class StrictCalibrationTest(unittest.TestCase):
    def test_reject_duplicate_regression_even_at_equal_f1(self):
        ref = dict(precision=.3, recall=.4, f1=.34, unmatched_predictions=10)
        up = dict(ref, f1=.38, unmatched_predictions=11)
        self.assertFalse(strict_feasible(dict(clean=up, dark=ref),dict(clean=ref,dark=ref)))
        self.assertTrue(strict_feasible(dict(clean=ref, dark=ref),dict(clean=ref,dark=ref)))

    def test_require_faint_recall_as_well_as_f1(self):
        ref = dict(precision=.3, recall=.4, f1=.34, faint_recall=.5)
        up = dict(ref, f1=.38, faint_recall=.49)
        self.assertFalse(tolerant_feasible(dict(clean=ref, dark=up),dict(clean=ref,dark=ref)))

    def test_training_ranking_moves_edge_and_competitor_opposite_ways(self):
        y = torch.zeros(1,1,9,9)
        y[0,0,4,4] = 1
        x = torch.zeros_like(y,requires_grad=True)
        cost = ranking_loss(x,y)
        cost.backward()
        self.assertLess(x.grad[0,0,4,4].item(),0)
        self.assertGreater((x.grad>0).sum().item(),0)
        self.assertEqual(ranking_loss(x,torch.zeros_like(y)).item(),0)
