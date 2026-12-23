import unittest
import torch
from edmff import EDMFF
from experiments.reliable_fusion import from_base,ReliableFusion
from experiments.train_reliable_fusion import threshold_anchors,objective,retained_objective


class ReliableGateTest(unittest.TestCase):
    def test_identity_even_odd(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        m=EDMFF().eval()
        for kind in (False,True):
            a=from_base(m,kind).eval()
            for h,w in ((32,32),(33,39)):
                x=torch.randn(1,3,h,w)
                with torch.inference_mode():
                    torch.testing.assert_close(a(x)[-1],m(x)[-1],rtol=0,atol=0)

    def test_positive_weights_and_input_dependency(self):
        m=ReliableFusion(True)
        with torch.no_grad():m.reliability.weight[0,0,0,0]=1.
        v=torch.zeros(2,3,3,4);v[0,0]=2;v[1,0]=-2
        w=m.weights(v)
        self.assertTrue((w>0).all())
        torch.testing.assert_close(w.sum(1),torch.full_like(w[:,0],3))
        self.assertGreater(w[0,0].mean(),w[1,0].mean())
        self.assertLess(w[0,2].mean(),w[1,2].mean())

    def test_margin_anchor_exclusion_and_gradients(self):
        x=torch.zeros(1,3,16,16)
        y=torch.zeros(1,1,16,16);y[:,:,8,8]=1
        ref=torch.zeros_like(y)
        p,n=threshold_anchors(x,y,ref,0.)
        self.assertTrue(p[0,0,8,8])
        self.assertFalse(n[0,0,10,10]);self.assertTrue(n[0,0,11,11])
        m=ReliableFusion(True)
        v=torch.randn(1,3,16,16)
        z=m.fuse_votes(v);objective(z,ref,y,(p,n),0.).backward()
        self.assertIsNotNone(m.reliability.weight.grad)
        m.zero_grad()
        z=m.fuse_votes(v); retained_objective(z,ref,y,(p,n),0.).backward()
        self.assertTrue(torch.isfinite(m.reliability.weight.grad).all())


if __name__=="__main__":unittest.main()
