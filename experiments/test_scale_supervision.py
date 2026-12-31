import unittest
import torch
from .train_scale_supervision import ALLOC,weak_extra,weak_mask

class ScaleSupervisionTest(unittest.TestCase):
    def test_equal_mass_distinct_gradient(self):
        y=torch.ones((1,1,2,2)); scores=[torch.zeros_like(y,requires_grad=True) for _ in range(4)]
        for k in ("shallow","uniform","coarse"):
            z=weak_extra(scores,y,ALLOC[k])
            self.assertAlmostEqual(float(z),4.5*0.69314718,places=6)
            gs=torch.autograd.grad(z,scores,allow_unused=True)
            self.assertIsNone(gs[-1])
            for g,w in zip(gs,ALLOC[k]):
                self.assertAlmostEqual(float(g.sum()),-.5*w)
    def test_empty_and_weak_mask_subset(self):
        x=torch.zeros((2,3,4,4));y=torch.zeros((2,1,4,4));y[0,0,1,1]=1
        m=weak_mask(x,y)
        self.assertTrue(torch.all(m<=y))
        self.assertEqual(float(m.sum()),1)
        self.assertEqual(float(weak_extra([y]*4,torch.zeros_like(y),ALLOC["uniform"])),0.)
