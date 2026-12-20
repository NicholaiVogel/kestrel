import unittest

import torch
from arc_net import Arc
from command_net import Actor
from course import Course, merit, program, unpack, wrap
from transitions import Transition


class TestCourse(unittest.TestCase):
    def test_crossing(self):
        self.assertAlmostEqual(wrap(torch.tensor(6.28)).item(), -0.003185, places=5)

    def test_feedback(self):
        parent = Arc(Transition(Actor()))
        model = Course(parent)
        torch.manual_seed(111)
        model.head.weight.data.normal_()
        x = torch.rand(1, 3, 101)
        x[:, :, 97:100] = 0
        h = torch.zeros(1, 3, 96)
        y, z = model(x, h)
        a, b = parent(x[:, :, :100], h)
        self.assertTrue(torch.equal(a, y) and torch.equal(z, b))
        x[:, :, 97] = 1
        x[:, :, 99] = torch.tensor([0.12, 0, -0.12])
        y, z = model(x, h)
        self.assertTrue(torch.equal(y, unpack(model.state_dict())(x, h)[0]))
        x[:, :, 100] += 0.05
        self.assertTrue((y != model(x, h)[0]).any())

    def test_scenarios(self):
        p = program(600, "cpu")
        self.assertTrue(
            (p[:, 0] == 0).all() and (p[:, 1] > 0).all() and (p[:, 2] < 0).all()
        )
        self.assertTrue(
            (p[:, -2:].min(0).values < 0).all() and (p[:, -2:].max(0).values > 0).all()
        )

    def test_reward(self):
        f = torch.tensor([0.1, 0, 0.1, 0.1])
        r = merit(
            torch.tensor([0.0, 0.0, 0.9, 0.0]),
            f,
            f * 0,
            torch.tensor([True, True, True, False]),
        )
        self.assertTrue((r[0] > r[1:]).all() and r[-1] == 0)


if __name__ == "__main__":
    unittest.main()
