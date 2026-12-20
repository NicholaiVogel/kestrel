import unittest

import torch
from compass import Compass, gates, inputs, restore
from omni import Actor, Arc, Course, Omni, Transition


class Test(unittest.TestCase):
    def test_directions(self):
        x = torch.tensor(inputs)
        torch.testing.assert_close(gates(x), torch.eye(len(inputs)))
        self.assertEqual(gates(torch.zeros(1, 3)).sum().item(), 0.0)
        a = gates(torch.tensor([[0.5, 0.3, 0.2]]))
        self.assertGreater((a > 0).sum().item(), 1)
        self.assertLessEqual(float(a.sum()), 1.001)

    def test_weights(self):
        c = Omni(Course(Arc(Transition(Actor()))))
        m = Compass(c)
        h = torch.zeros(1, 8, 96)
        x = torch.randn(1, 8, 101)
        x[:, :, 97:100] = torch.tensor(inputs)
        torch.testing.assert_close(c(x, h)[0], m(x, h)[0])
        m.adapter.data.normal_(std=0.03)
        y, _ = m(x, h)
        z = restore(m.state_dict())
        torch.testing.assert_close(z(x, h)[0], y)
        self.assertTrue(((y - c(x, h)[0]).abs().sum(-1) > 0).all())


if __name__ == "__main__":
    unittest.main()
