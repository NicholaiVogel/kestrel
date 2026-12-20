import unittest

import torch
from arc_net import Arc, restore
from command_net import Actor
from steering import Pilot, score_arc
from transitions import Transition


class TestSteering(unittest.TestCase):
    def test_neutral(self):
        torch.manual_seed(408)
        model = Transition(Actor())
        pilot = Pilot(model)
        pilot.turn.weight.data.normal_()
        x = torch.randn(12, 4, 100)
        x[:, :, 99] = 0
        h = torch.randn(1, 4, 96)
        a, ha = pilot(x, h)
        b, hb = model(x, h)
        self.assertTrue(torch.equal(a, b) and torch.equal(ha, hb))
        x[:, 1, 99] = 0.22
        x[:, 2, 99] = -0.22
        c, _ = pilot(x, h)
        self.assertFalse(torch.equal(c[:, 1], a[:, 1]))
        self.assertFalse(torch.equal(c[:, 2], a[:, 2]))

    def test_rank(self):
        x = torch.tensor([0.4, 0.0, -0.4, 0.4, 0.4])
        v = torch.tensor([0.10, 0.10, 0.10, 0.0, 0.1])
        up = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
        s = score_arc(x, 0.4 * torch.ones_like(x), v, torch.zeros_like(v), up)
        self.assertTrue(s[0] > s[1] > s[2] and s[0] > s[3] and s[0] > s[4])

    def test_arc_roundtrip(self):
        torch.manual_seed(961)
        actor = Transition(Actor())
        arc = Arc(actor)
        arc.basis.normal_()
        arc.turn.weight.data.normal_()
        x = torch.randn(8, 4, 100)
        h = torch.randn(1, 4, 96)
        self.assertTrue(torch.equal(restore(arc.state_dict())(x, h)[0], arc(x, h)[0]))
        x[:, :, 99] = 0
        self.assertTrue(torch.equal(arc(x, h)[0], actor(x, h)[0]))


if __name__ == "__main__":
    unittest.main()
