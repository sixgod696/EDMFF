import unittest
import torch
from edmff import EDMFF
from experiments.train_light_head import configure
from experiments.train_biped import loss


class LightHeadTest(unittest.TestCase):
    def test_parameter_scope_and_gradients(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        m=EDMFF()
        old={k:v.clone() for k,v in m.state_dict().items()}
        keys=dict(configure(m))
        self.assertIn("block_cat.PTconv1.partial_conv3.weight",keys)
        self.assertIn("up_block_3.features.5.weight",keys)
        self.assertNotIn("block_0.conv1.weight",keys)
        o=torch.optim.AdamW(keys.values(),lr=.00015)
        x=torch.randn(2,3,32,32)
        y=torch.zeros(2,1,32,32);y[:,:,10,:]=1
        loss(m(x),y).backward()
        self.assertTrue(all(p.grad is not None for p in keys.values()))
        self.assertTrue(all(p.grad is None for n,p in m.named_parameters() if n not in keys))
        o.step()
        self.assertTrue(all(torch.equal(v,old[k]) for k,v in m.state_dict().items() if k not in keys))
        self.assertTrue(any(not torch.equal(v,old[k]) for k,v in m.state_dict().items() if k in keys))


if __name__=="__main__":unittest.main()
