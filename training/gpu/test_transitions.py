import unittest

import mujoco as mj
import numpy as np
import torch
from command_net import Actor
from transitions import Transition, decode, tilted, timeline


class Tests(unittest.TestCase):
    def test_transfer(self):
        torch.manual_seed(77)
        a = Actor()
        b = Transition(a)
        x = torch.randn(48, 8, 100)
        h = torch.randn(1, 8, 96)
        x[:20, :, 97] = 1.0
        left = a(x, h)[0]
        right = b(x, h)[0]
        torch.testing.assert_close(left, right)
        right[25:].square().sum().backward()
        with torch.no_grad():
            for p in b.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-0.003)
        after = decode(b.state_dict())(x, h)[0]
        torch.testing.assert_close(after[:20], left[:20])
        self.assertFalse(torch.equal(after[25:], left[25:]))

    def test_timeline(self):
        a = torch.tensor([10, 30])
        b = torch.tensor([50, 60])
        c = torch.tensor([80, 100])
        y = timeline(a, b, c, 110)
        self.assertEqual(y.shape, (111, 2))
        self.assertEqual(
            torch.nonzero(y[1:, 1] != y[:-1, 1]).flatten().tolist(), [29, 59, 99]
        )
        self.assertAlmostEqual(float(y[109, 0]), 0.1)

    def test_tilts(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        m = mj.MjModel.from_xml_path(str(root / "simulation/Inertial.xml"))
        q = np.load(root / "training/data/reset.npy")
        d = mj.MjData(m)
        for p in tilted(m, q, [4, 18, 45, 90]):
            d.qpos[:] = p
            mj.mj_forward(m, d)
            self.assertTrue(np.allclose(q[7:], p[7:]))
            self.assertAlmostEqual(np.linalg.norm(p[3:7]), 1.0)
            self.assertFalse(any(min(c.geom) == 0 for c in d.contact))


if __name__ == "__main__":
    unittest.main()
