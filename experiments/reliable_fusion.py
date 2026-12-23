"""Opt-in signed per-pixel reliable fusion with eight new learned parameters."""
import torch
from torch import nn
from edmff import Fusion,EDMFF
from utils.AF.Fsmish import smish
from .fusion_fast import remove_identity_shuffle


class ReliableFusion(Fusion):
    """Adaptively redistribute signed shallow/middle/coarse votes.

    Two bounded deltas transfer weight from/to the coarse vote; all weights
    are positive and sum to three. Zero initialization exactly restores
    the original fusion. Static arm learns only the two constant deltas.
    """
    def __init__(self,dynamic=True):
        super().__init__(3,3)
        self.dynamic=dynamic
        if dynamic:
            self.reliability=nn.Conv2d(3,2,1,bias=True)
            nn.init.zeros_(self.reliability.weight)
            nn.init.zeros_(self.reliability.bias)
        else:
            self.reliability=nn.Parameter(torch.zeros(1,2,1,1))

    def votes(self,x):
        a=self.PSconv1(self.PTconv1(self.AF(x)))
        b=self.PSconv1(self.PTconv2(self.AF(a)))
        return a+b

    def deltas(self,v):
        z=self.reliability(v) if self.dynamic else self.reliability
        return .25*z.tanh()

    def weights(self,v):
        d=self.deltas(v)
        return torch.cat((1+d[:,0:1],1+d[:,1:2],1-d[:,0:1]-d[:,1:2]),1)

    def fuse_votes(self,v):
        d=self.deltas(v)
        a,b,c=v[:,0:1],v[:,1:2],v[:,2:3]
        return smish(v.sum(1,keepdim=True)+d[:,0:1]*(a-c)+d[:,1:2]*(b-c))

    def forward(self,x):
        return self.fuse_votes(self.votes(x))


def from_base(base,dynamic=True):
    m=EDMFF()
    m.load_state_dict(base.state_dict())
    f=ReliableFusion(dynamic)
    missing,unexpected=f.load_state_dict(m.block_cat.state_dict(),strict=False)
    assert not unexpected and all(x.startswith("reliability") for x in missing) and missing
    m.block_cat=f
    return m


def model_at(path,kind,seed):
    m=EDMFF()
    m.block_cat=ReliableFusion(kind=="dynamic")
    m.load_state_dict(torch.load(path/f"{kind}-seed{seed}.pth",map_location="cpu",weights_only=True))
    return remove_identity_shuffle(m.eval().to(memory_format=torch.channels_last))
