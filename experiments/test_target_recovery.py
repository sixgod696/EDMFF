import unittest
import torch
from .train_target_recovery import objective,masked_mean

class TargetRecoveryTest(unittest.TestCase):
    def test_mask_separation_and_gradient(self):
        y=torch.zeros((1,1,15,15));y[0,0,4,4]=y[0,0,9,9]=1
        weak=y.clone();ref=torch.full_like(y,-1.)
        ref[0,0,9,9]=1;ref[0,0,0,14]=1
        z=torch.full_like(y,-.5,requires_grad=True)
        z.data[0,0,4,4]=-.2;z.data[0,0,9,9]=.1;z.data[0,0,0,14]=.7
        _,(r,p,n),(missed,protected,hard)=objective([z]*4,y,weak,ref,.6)
        self.assertEqual(int(missed.sum()),1);self.assertEqual(int(protected.sum()),1)
        self.assertTrue(bool(missed[0,0,4,4]));self.assertTrue(bool(protected[0,0,9,9]))
        self.assertFalse(bool(hard[0,0,9,9]));self.assertTrue(bool(hard[0,0,0,14]))
        g=torch.autograd.grad(r+p+n,z)[0]
        self.assertLess(float(g[0,0,4,4]),0)
        self.assertLess(float(g[0,0,9,9]),0)
        self.assertGreater(float(g[0,0,0,14]),0)
    def test_empty_mask_zero_gradient(self):
        x=torch.ones((2,1,3,3),requires_grad=True)
        v=masked_mean(x,torch.zeros_like(x,dtype=torch.bool))
        self.assertEqual(float(v),0);self.assertEqual(float(torch.autograd.grad(v,x)[0].abs().sum()),0)
