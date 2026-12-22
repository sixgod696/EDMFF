import unittest
import numpy as np
import torch
from edmff import Fusion
from experiments.audit_fusion_sign import paired_labels,toggles


class SignTest(unittest.TestCase):
    def test_coarse_negative_attenuation_lifts_vote(self):
        m=Fusion(3,3)
        # First channel zero; middle strong positive, coarse opposes it.
        x=torch.tensor([[[[0.]],[[3.]],[[ -1.]]]])
        with torch.inference_mode():
            before=m(x).item()
            x[:,2]*=.8
            self.assertGreater(m(x).item(),before)
    def test_toggle_buckets(self):
        b=np.zeros((9,9),bool);b[4,4]=1
        a=np.zeros_like(b);a[0,0]=1
        t=np.zeros_like(b);t[4,4]=1
        z=np.zeros((9,9));z[4,4]=1;z[0,0]=-1
        r=toggles(b,a,z,t)
        self.assertEqual(r["removed"]["positive"]["near"],1)
        self.assertEqual(r["added"]["negative"]["far"],1)
        self.assertEqual(r["labels"],{"gained":0,"lost":1})
    def test_equal_budget_overlap(self):
        g=np.zeros((12,12),bool);g[2,2]=1;g[9,9]=1
        f=np.zeros_like(g);f[2,2]=1
        z=np.zeros(g.shape);z[9,9]=1
        r=paired_labels([z,z,np.ones(g.shape)],f,g,g)
        self.assertEqual(r["shallow_and_middle_not_fused"],1)
        self.assertEqual(r["fused_not_shallow"],1)


if __name__=="__main__":unittest.main()
