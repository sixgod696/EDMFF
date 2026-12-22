import unittest
import numpy as np
import torch
from experiments.train_local_contrast import gray,local_compress,shared_noisy,sample


class LocalContrastTest(unittest.TestCase):
    def test_interpolation(self):
        from experiments.interpolate_local_contrast import blend
        a={"w":torch.tensor([1.,3.]),"count":torch.tensor(1)}
        b={"w":torch.tensor([5.,7.]),"count":torch.tensor(5)}
        t=blend(a,b,.25)
        torch.testing.assert_close(t["w"],torch.tensor([2.,4.]))
        self.assertEqual(t["count"].item(),1)
        with self.assertRaises(ValueError):blend(a,{"w":b["w"]},.25)

    def test_preserves_constant_and_gray_identity(self):
        x=np.full((20,30),91,np.uint8)
        self.assertTrue(np.array_equal(local_compress(x,.4),x))
        self.assertTrue(np.array_equal(gray(shared_noisy(x,0)),x))

    def test_weakens_texture_not_global_level(self):
        x=np.tile(np.array([80,120],np.uint8),(24,24))
        y=local_compress(x,.5)
        self.assertLess(y.std(),x.std())
        self.assertAlmostEqual(float(y.mean()),float(x.mean()),delta=1)
        self.assertTrue(np.array_equal(local_compress(x,1),x))

    def test_paired_geometry_and_determinism(self):
        im=np.tile(np.array([80,120],np.uint8),(24,24))
        rgb=shared_noisy(im,0)
        gt=im==80
        a,b,y=sample([(rgb,gt)],np.random.default_rng(19),24)
        d,e,z=sample([(rgb,gt)],np.random.default_rng(19),24)
        for x,q in zip((a,b,y),(d,e,z)):
            torch.testing.assert_close(x,q)
        self.assertTrue(torch.equal(a[2:],b[2:]))
        self.assertFalse(torch.equal(a[:2],b[:2]))


if __name__=="__main__":unittest.main()
