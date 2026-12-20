import unittest

import torch
from objectives import command_at, rising, tracking


class ObjectiveTest(unittest.TestCase):
    def test_schedule(self):
        speed = torch.full((5,), 0.1)
        group = torch.arange(5)
        on = torch.full((5,), 40)
        off = torch.full((5,), 160)
        self.assertEqual(
            (command_at(group, speed, on, off, 0) > 0).tolist(),
            [True, False, True, False, False],
        )
        self.assertEqual(
            (command_at(group, speed, on, off, 90) > 0).tolist(),
            [True, True, True, False, True],
        )
        self.assertEqual(
            (command_at(group, speed, on, off, 260) > 0).tolist(),
            [True, True, False, False, False],
        )

    def test_movement(self):
        v = torch.tensor(
            [[0.10, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]]
        )
        a = tracking(
            v, v[0].expand(4, 3), torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.zeros(4)
        )
        self.assertTrue(a[0] > a[1] > a[2] and a[0] > a[3])
        self.assertTrue(
            tracking(v, torch.zeros_like(v), torch.ones(4), torch.zeros(4))[1]
            > tracking(v, torch.zeros_like(v), torch.ones(4), torch.zeros(4))[0]
        )

    def test_recovery(self):
        a = rising(
            torch.tensor([0.04, 0.08, 0.18, 0.18]),
            torch.tensor([0.0, 0.6, 1.0, 0.0]),
            torch.tensor([0.0, 0.0, 6.0, 0.0]),
            torch.zeros(4),
        )
        self.assertTrue(a[2] > a[1] > a[0] and a[2] > a[3])


if __name__ == "__main__":
    unittest.main()
