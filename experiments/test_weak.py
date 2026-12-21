import unittest
import numpy as np
import torch

from edmff import EDMFF
from experiments.fusion_fast import remove_identity_shuffle
from experiments.check_uded import THRESHOLDS
from experiments.weak_eval import continuity, choose
from experiments.weak_train import weak_loss, weak_weights


class WeakTrainingTest(unittest.TestCase):
    def test_weak_loss_is_finite_and_differentiable(self):
        torch.set_num_threads(1)
        model=EDMFF()
        x=torch.randn(2,3,16,16)
        for positive in (False,True):
            y=torch.zeros(2,1,16,16)
            if positive:
                y[:,:,4:8,7]=1
            val=weak_loss(model(x),y,weak_weights(x,y))
            self.assertTrue(torch.isfinite(val).item())
            val.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all().item()
                                for p in model.parameters() if p.grad is not None))

    def test_weak_label_weights_ignore_background(self):
        y=torch.zeros(1,1,20,20); y[0,0,10,4]=y[0,0,10,12]=1.
        x=torch.zeros(1,3,20,20); x[:,:,:,12:]=120
        w=weak_weights(x,y)
        self.assertGreater(w[0,0,10,4].item(),w[0,0,10,12].item())
        self.assertEqual(int((w>0).sum()),2)

    def test_continuity_distinguishes_equal_pixel_hits(self):
        gt=np.zeros((8,16),dtype=bool); gt[4,2:14]=True
        a=np.zeros_like(gt);a[4,2:10]=True
        b=np.zeros_like(gt);b[4,[2,3,5,6,8,9,12,13]]=True
        self.assertEqual(a.sum(),b.sum())
        self.assertGreater(continuity(a,gt)["connected_nearby_coverage"],
                           continuity(b,gt)["connected_nearby_coverage"])

    def test_factor_one_shuffle_preserves_every_output(self):
        import copy
        torch.set_num_threads(1)
        torch.manual_seed(17)
        normal=EDMFF().eval()
        fast=remove_identity_shuffle(copy.deepcopy(normal))
        with torch.inference_mode():
            for size,fmt in (((32,36),torch.contiguous_format),((33,37),torch.channels_last)):
                a=torch.randn(1,3,*size).contiguous(memory_format=fmt)
                for x,y in zip(normal(a),fast(a)):
                    torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-6)
        with self.assertRaises(ValueError):
            remove_identity_shuffle(EDMFF())

    def test_threshold_uses_both_precision_gates(self):
        s=np.zeros((8,len(THRESHOLDS)),dtype=np.int64)
        s[0,:]=20; s[1,:]=11; s[2,:]=18; s[3,:]=20
        s[0,55]=12; s[2,55]=10
        i,ok=choose(dict(clean=s,dark=s),
                    dict(clean=dict(precision=.6),dark=dict(precision=.6)))
        self.assertTrue(ok)
        self.assertEqual(i,55)
