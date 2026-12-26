import unittest
import numpy as np
from .audit_faint_assignment import faint_bounds

class FaintAssignmentTest(unittest.TestCase):
    def test_ambiguous_equal_distance(self):
        p=np.zeros((7,7),bool)
        g=p.copy(); f=p.copy()
        p[2,3]=g[2,2]=g[2,4]=f[2,2]=True
        q=faint_bounds(p,g,f)
        self.assertEqual(tuple(q[:3]),(1,2,1))
        self.assertEqual(tuple(q[5:]),(0,1))
    def test_isolated_faint(self):
        p=np.zeros((7,9),bool)
        g=p.copy(); f=p.copy()
        p[2,1]=g[2,1]=g[2,6]=f[2,1]=True
        q=faint_bounds(p,g,f)
        self.assertEqual(tuple(q[5:]),(1,1))
    def test_empty_reference_or_predictions(self):
        p=np.eye(7,dtype=bool); e=np.zeros_like(p)
        for pred,gt,faint in [(e,p,p),(p,e,e),(p,p,e),(e,e,e)]:
            self.assertEqual(tuple(faint_bounds(pred,gt,faint)[5:]),(0,0))
    def test_both_faint_and_other_forced(self):
        p=np.zeros((7,7),bool);g=p.copy();f=p.copy()
        p[2,3]=p[3,3]=g[2,2]=g[2,4]=f[2,2]=True
        self.assertEqual(tuple(faint_bounds(p,g,f)[5:]),(1,1))
