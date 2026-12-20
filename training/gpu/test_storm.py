import unittest

import torch
from course import Actor, Arc, Course, Transition
from storm import Storm, pack, restore, schedule, score


class TestStorm(unittest.TestCase):
    def test_schedule(self):
        a = schedule(512, 256, 107, 1)
        b = schedule(512, 256, 107, 1)
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]))
        c = a["cmd"]
        self.assertEqual(len(torch.unique(c.sign().flatten(0, 1), dim=0)), 27)
        self.assertTrue((a["mu"].amin(0) == 0.04).any())
        self.assertTrue((a["mu"].amax(0) - a["mu"].amin(0) > 0.7).any())
        self.assertTrue((a["force"].norm(dim=-1) > 0).all(0).any())
        self.assertTrue(((c[1:] != c[:-1]).any(-1).sum(0) > 30).any())
        self.assertFalse(torch.equal(schedule(512, 256, 108, 1)["cmd"], c))

    def test_feedback(self):
        torch.manual_seed(71)
        a = Storm(Course(Arc(Transition(Actor()))))
        x = torch.zeros(1, 6, 101)
        x[0, :, 97:100] = torch.tensor(
            [
                [0, 0.5, 0],
                [0, -0.5, 0],
                [0, 0, 0.35],
                [0, 0, -0.35],
                [1, 0, 0],
                [-0.6, 0, 0],
            ]
        )
        h = torch.zeros(1, 6, 96)
        z, k = a(x, h)
        b = restore(a.state_dict())
        torch.testing.assert_close(z, b(x, h)[0])
        self.assertTrue(torch.isfinite(z).all())
        self.assertNotEqual(pack(x)[0, 0, 98], pack(x)[0, 1, 98])
        self.assertTrue(torch.equal(z[:, 4], a.parent(x, h)[0][:, 4]))

    def test_score(self):
        target = torch.tensor([[0.1, 0, 0], [0, 0.06, 0], [0, 0, -0.4], [0, 0, 0]])
        z = torch.zeros(4)
        go = score(target, target, z, z, z)
        bad = score(-target, target, z, z, z)
        self.assertTrue((go[:3] > bad[:3]).all())
        self.assertTrue((score(target, target, z, z + 0.1, z) < go).all())
        self.assertTrue((score(target, target, z + 0.8, z, z) < go).all())


if __name__ == "__main__":
    unittest.main()
