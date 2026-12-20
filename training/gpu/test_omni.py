import unittest

import torch
from course import Actor, Arc, Course, Transition
from omni import Enemy, Omni, restore, reward, scenarios


class TestOmni(unittest.TestCase):
    def test_direction(self):
        torch.manual_seed(270)
        a = Omni(Course(Arc(Transition(Actor()))))
        x = torch.zeros(1, 6, 101)
        x[0, :, 97:100] = torch.tensor(
            [
                [1, 0, 0],
                [-0.65, 0, 0],
                [0, 0.6, 0],
                [0, -0.6, 0],
                [0, 0, 0.4],
                [0, 0, -0.4],
            ]
        )
        h = torch.zeros(1, 6, 96)
        act, state = a(x, h)
        self.assertEqual(torch.unique(state[0], dim=0).shape[0], 6)
        self.assertEqual(torch.unique(act[0], dim=0).shape[0], 6)
        act.square().mean().backward()
        self.assertTrue(
            all(p.requires_grad and p.grad is not None for p in a.parameters())
        )
        torch.testing.assert_close(act, restore(a.state_dict())(x, h)[0])
        self.assertGreater(float(a.core.cell.weight_ih_l0.grad.abs().max()), 0)

    def test_enemy(self):
        e = Enemy()
        a = scenarios(512, 257, 9001, 1, e, "cpu")
        self.assertEqual(len(a["cmd"].sign().flatten(0, 1).unique(dim=0)), 27)
        self.assertTrue((a["force"].norm(dim=-1) > 0).any())
        self.assertTrue((a["mu"] < 0.05).any())
        self.assertTrue((a["mu"].diff(dim=0).abs() > 0.5).any())
        self.assertGreater((a["cmd"].diff(dim=0) != 0).any(-1).sum(0).max().item(), 40)
        old = e.prob()
        e.update(torch.arange(8).repeat(32), torch.arange(8).repeat(32).float() / 7)
        self.assertTrue(e.prob()[7] > old[7])
        self.assertTrue(e.prob().min() > 0)

    def test_still(self):
        c = torch.tensor(
            [[-0.065, 0, 0], [0, 0.06, 0], [0, 0, 0.4], [0.1, 0, 0], [0, -0.06, -0.4]]
        )
        z = c[:, 0] * 0
        f = lambda v: reward(v, c, z, z, z)
        self.assertTrue((f(c) > f(c * 0)).all() and (f(c * 0) > f(-c)).all())
        self.assertTrue((f(c) > reward(c, c, z, z + 0.11, z)).all())


if __name__ == "__main__":
    unittest.main()
