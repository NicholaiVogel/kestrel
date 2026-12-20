import unittest

import torch
from landing import confidence, decision, fit


class TestLanding(unittest.TestCase):
    def test_bounded(self):
        x = torch.tensor([1.0, 0.0, 0.0, 0.0])
        pending = torch.tensor([4, 3, 16, -1])
        prob = torch.tensor([0.1, 0.1, 0.1, 0.1])
        y, d = decision(x, pending, prob, 0.75, 16)
        self.assertEqual(y.tolist(), [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(d.tolist(), [0, 4, -1, -1])
        self.assertEqual(
            decision(x, d, prob + 1, 0.75, 16)[1].tolist(), [0, -1, -1, -1]
        )

    def test_learns(self):
        x = torch.randn(200, 97)
        y = (x[:, 1] > 0).float()
        params = fit(x, y)
        self.assertGreater(
            ((confidence(x, params) > 0.5) == y).float().mean().item(), 0.85
        )


if __name__ == "__main__":
    unittest.main()
