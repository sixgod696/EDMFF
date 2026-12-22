import unittest
import numpy as np
import torch
from experiments.train_transfer import distort, transfer_loss


class TransferTests(unittest.TestCase):
    def test_geometry_and_dtype_unchanged(self):
        a=np.broadcast_to(np.arange(8,dtype=np.uint8)[None,:,None],(7,8,3)).copy()
        b=distort(a,np.random.default_rng(889))
        self.assertEqual(a.shape,b.shape)
        self.assertEqual(a.dtype,b.dtype)
        self.assertTrue(np.array_equal(a[0,:,0],np.arange(8)))

    def test_teacher_only_guides_label_consistent_pixels(self):
        x=torch.zeros(1,1,9,9,requires_grad=True)
        t=torch.zeros_like(x,requires_grad=True)
        y=torch.zeros_like(x)
        y[0,0,4,4]=1
        with torch.no_grad():
            t[0,0,4,4]=1
            t[0,0,4,5]=1 # confidently wrong nearby background: exclude
            t[0,0,4,6]=-1
            t[0,0,0,0]=-1 # far background: exclude
        val=transfer_loss(x,t,y,0,0)
        val.backward()
        self.assertLess(x.grad[0,0,4,4].item(),0)
        self.assertGreater(x.grad[0,0,4,6].item(),0)
        self.assertEqual(x.grad[0,0,4,5].item(),0)
        self.assertEqual(x.grad[0,0,0,0].item(),0)
        self.assertIsNone(t.grad)

    def test_empty_selection_contributes_zero(self):
        x=torch.zeros(1,1,5,5)
        self.assertEqual(transfer_loss(x,x,x,0,0).item(),0)


class ContrastTests(unittest.TestCase):
    def test_thin_ridge_not_misclassified_and_noise_excluded(self):
        from experiments.ridge_contrast import toy
        r=toy()
        self.assertEqual(r["flat"],0)
        self.assertEqual(r["impulse"],0)
        self.assertGreater(r["strong_ridge"],r["faint_step"])
        self.assertAlmostEqual(r["faint_ridge"],r["faint_step"])
