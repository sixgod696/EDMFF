import unittest
import torch
from edmff import EDMFF
from experiments.scale_fusion_audit import fold,maps,SCALES


class FusionScaleTest(unittest.TestCase):
    def test_fold_matches_explicit_scale_even_and_odd(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        m=EDMFF().eval()
        for dims in ((32,32),(33,39)):
            x=torch.randn(1,3,*dims)
            with torch.inference_mode():
                expected=maps(m,x,SCALES)
                for k,s in SCALES.items():
                    c=EDMFF().eval();c.load_state_dict(m.state_dict())
                    fold(c,s)
                    torch.testing.assert_close(c(x)[-1],expected[k],atol=2e-5,rtol=1e-5)


if __name__=="__main__":unittest.main()
