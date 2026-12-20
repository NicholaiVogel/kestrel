import unittest

import torch
from brake import candidate, fold
from command_net import Actor


class Brake(unittest.TestCase):
    def test_fold(self):
        torch.manual_seed(912)
        a = Actor()
        delta = torch.randn(128) * 0.08
        b = fold(a, delta)
        h = torch.randn(1, 16, 96)
        x = torch.randn(16, 100)
        x[:8, 97] = 1.0
        base, _ = a(x[None], h)
        mu, _ = b(x[None], h)
        ref, _ = candidate(a, x, h, delta[None])
        torch.testing.assert_close(mu[:, :8], base[:, :8], rtol=0, atol=1e-6)
        torch.testing.assert_close(mu, ref, rtol=0, atol=1e-6)
        self.assertFalse(torch.allclose(base[:, 8:], mu[:, 8:]))
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))


if __name__ == "__main__":
    unittest.main()
