import unittest
import numpy as np
import torch
from experiments.audit_gate_placement import replay,shuffle_pair,possible_forced


class PlacementTest(unittest.TestCase):
    def test_aligned_vs_swapped(self):
        v=torch.tensor([[[[.70,.60]],[[.10,.05]],[[-.10,.05]]]])
        d=torch.tensor([[[[.20,-.20]],[[0.,0.]]]])
        a=replay(v,d).sigmoid()
        b=replay(v,d.flip(-1)).sigmoid()
        self.assertTrue(a[0,0,0,0]>.59 and a[0,0,0,1]<.59)
        self.assertTrue(b[0,0,0,0]<.59 and b[0,0,0,1]>.59)
        self.assertEqual(int((a>=.59).sum()),int((b>=.59).sum()))
    def test_shuffle_preserves_joint_pairs(self):
        d=torch.arange(12).reshape(1,2,2,3)
        q=shuffle_pair(d,np.random.default_rng(11))
        self.assertTrue(torch.equal(q[0,1]-q[0,0],torch.full((2,3),6)))
        self.assertTrue(torch.equal(q[0,0].flatten().sort().values,d[0,0].flatten()))
    def test_forced_possible_contains_actual(self):
        torch.manual_seed(21)
        v=torch.randn(2,3,6,7)
        d=torch.rand(2,2,6,7)*.5-.25
        for t in (.54,.59,.62):
            p,f=possible_forced(v,t)
            ref=replay(v,d).sigmoid()>=t
            self.assertFalse((ref&~p).any());self.assertFalse((f&~ref).any())


if __name__=="__main__":unittest.main()
