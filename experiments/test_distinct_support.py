import unittest
import numpy as np
import torch
from .full_image_eval import one_to_one
from .train_distinct_support import matched_support,direct_retention

class DistinctSupportTest(unittest.TestCase):
    def test_cardinality(self):
        rng=np.random.default_rng(81)
        for _ in range(40):
            p=rng.random((17,21))<.2
            g=rng.random(p.shape)<.25
            s=matched_support(p,g)
            self.assertTrue(np.all(~s|p))
            self.assertEqual(int(s.sum()),int(one_to_one(p,g,g)[2]))
            self.assertEqual(int(one_to_one(s,g,g)[2]),int(s.sum()))

    def test_two_distinct_predictions_and_gradient(self):
        y=torch.zeros((1,1,9,9));y[0,0,4,4:6]=1
        ref=torch.full_like(y,-1.);ref[0,0,4,4]=2;ref[0,0,4,5]=1
        z=torch.zeros_like(y,requires_grad=True)
        loss,mask=direct_retention(z,y,ref,.62)
        self.assertEqual(int(mask.sum()),2)
        grad=torch.autograd.grad(loss,z)[0]
        self.assertTrue(bool((grad[mask]<0).all()))
        self.assertTrue(bool((grad[~mask]==0).all()))

    def test_empty(self):
        p=np.ones((7,9),bool);g=np.zeros_like(p)
        self.assertEqual(int(matched_support(p,g).sum()),0)
        self.assertEqual(int(matched_support(g,p).sum()),0)
