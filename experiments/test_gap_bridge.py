import unittest
import numpy as np
from experiments.gap_bridge import bridge, equal_count, thin_bridge


class GapTest(unittest.TestCase):
    def test_one_weak_pixel_only(self):
        x = np.array([[.8, .56, .8, .2, .8, .57]])
        np.testing.assert_array_equal(bridge(x, .6, .05, 1), [[1,1,1,0,1,0]])

    def test_two_pixel_oriented_fill_without_wraparound(self):
        x = np.array([[0,0,0,.8],[0,0,.57,0],[0,.58,0,0],[.8,0,0,0]])
        self.assertEqual(bridge(x, .6, .05, 1).sum(), 2)
        np.testing.assert_array_equal(bridge(x,.6,.05,2), np.fliplr(np.eye(4)))
        np.testing.assert_array_equal(bridge(x.T,.6,.05,2), np.fliplr(np.eye(4)))
        np.testing.assert_array_equal(bridge(np.array([[.8,0,0,.57,.8]]),.6,.05,2),
                                      [[1,0,0,0,1]])

    def test_no_recursive_expansion(self):
        x = np.array([[.8,.57,.8],[0,.56,0],[0,.8,0]])
        y = bridge(x,.6,.05,2)
        self.assertTrue(y[0,1])
        self.assertFalse(y[1,1])

    def test_thin_bridge_preserves_only_isolated_lines(self):
        x=np.zeros((9,9))
        x[4,2:7]=[.8,.8,.57,.8,.8]
        self.assertTrue(thin_bridge(x,.6,.1)[4,4])
        self.assertTrue(thin_bridge(x.T,.6,.1)[4,4])
        x[3,4]=.8
        self.assertFalse(thin_bridge(x,.6,.1)[4,4])
        x=np.eye(9)*.8
        x[4,4]=.57
        self.assertTrue(thin_bridge(x,.6,.1)[4,4])
        x[4,5]=.8
        self.assertFalse(thin_bridge(x,.6,.1)[4,4])

    def test_equal_count_and_ties(self):
        x = np.array([[.6,.55,.55,.50]])
        np.testing.assert_array_equal(equal_count(x,x>=.6,1),[[1,1,0,0]])
        self.assertEqual(equal_count(x,x>=.6,3).sum(),4)
        self.assertEqual(equal_count(x,x>=.6,0).sum(),1)


if __name__ == '__main__':
    unittest.main()
