import unittest
import numpy as np
from .audit_target_region import mask_counts,summarize
from .full_image_eval import one_to_one

class TargetRegionTest(unittest.TestCase):
    def test_near_competition_and_offband(self):
        # three nearby predictions for one label, one remote prediction and
        # one remote reference. Same masks, different matching constraints.
        p=np.zeros((21,21),bool);g=p.copy()
        p[4,3:6]=True;p[18,18]=True;g[4,4]=g[18,1]=True
        q=mask_counts(p,g);m=one_to_one(p,g,g)[2]
        r=summarize(q,m)
        self.assertEqual((r["offband_predictions"],r["near_prediction_competition"]),(1,2))
        self.assertEqual((r["labels_without_near_prediction"],r["near_label_competition"]),(1,0))
        self.assertEqual(r["unmatched_predictions"],3)
    def test_one_prediction_three_labels(self):
        p=np.zeros((9,9),bool);g=p.copy()
        p[4,4]=True;g[4,3:6]=True
        r=summarize(mask_counts(p,g),one_to_one(p,g,g)[2])
        self.assertEqual(r["tolerant_precision"],1)
        self.assertEqual(r["tolerant_recall"],1)
        self.assertAlmostEqual(r["strict_recall"],1/3)
        self.assertEqual(r["near_label_competition"],2)
    def test_empty(self):
        p=np.zeros((9,9),bool)
        r=summarize(mask_counts(p,p),0)
        self.assertEqual(r["strict_f1"],0)
