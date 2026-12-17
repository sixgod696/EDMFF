import unittest

import torch

from edmff import EDMFF
from experiments.contrast_model import DetailEDMFF


class ContrastModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_odd_shapes_and_initial_baseline_equivalence(self):
        base, candidate = EDMFF().eval(), DetailEDMFF().eval()
        candidate.load_state_dict(base.state_dict(), strict=False)
        for h, w in [(28, 32), (29, 31)]:
            x = torch.randn(2, 3, h, w)
            with torch.no_grad():
                b, c = base(x), candidate(x)
            self.assertEqual(len(b), 4)
            self.assertEqual(len(c), 4)
            for first, second in zip(b,c):
                self.assertEqual(first.shape, (2, 1, h, w))
                torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_detail_head_receives_gradient(self):
        candidate = DetailEDMFF()
        candidate(torch.randn(2, 3, 28, 32))[-1].mean().backward()
        grad = candidate.detail[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
