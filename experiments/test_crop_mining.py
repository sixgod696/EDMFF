import unittest
import numpy as np
from experiments.train_crop_mining import choose,local_contrast
from experiments.ridge_contrast import flanking_contrast


class CropMiningTest(unittest.TestCase):
    def test_faint_ridge_next_to_strong_step(self):
        rows=np.array([[32,32,32,32,40,32,32,32,32],
                       [32,32,32,32,40,32,240,240,240],
                       [32,32,32,32,32,32,240,240,240]],dtype=np.uint8)
        gt=np.zeros((9,9),dtype=bool);gt[4,4]=True
        images=[np.repeat(np.repeat(row[None,:,None],9,axis=0),3,axis=2) for row in rows]
        self.assertEqual([int(local_contrast(im,gt)[0]) for im in images],[8,8,0])
        np.testing.assert_allclose([float(flanking_contrast(im,gt)[0])*255 for im in images],
                                   [8,208,208],atol=1e-4)

    def test_matches_density_before_selecting_faint_edges(self):
        bank=np.array([[0,0,100,10],[0,1,90,48],[1,0,200,180],[1,1,25,20]])
        self.assertEqual(choose(bank,0),1)
        self.assertEqual(choose(bank,3),3)

    def test_empty(self):
        self.assertEqual(len(local_contrast(np.zeros((9,9,3),np.uint8),
                                          np.zeros((9,9),bool))),0)
