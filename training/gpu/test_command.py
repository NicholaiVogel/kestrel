import unittest

import torch
from command_net import Actor, local_motion, observe, score, waypoint


class CommandTests(unittest.TestCase):
    def test_coordinate_frame(self):
        q = torch.tensor([[0.5**0.5, 0, 0, 0.5**0.5]])
        vel = torch.tensor([[0.0, 0.1, 0.0, 0.0, 0.0, -0.4]])
        torch.testing.assert_close(
            local_motion(q, vel), torch.tensor([[0.1, 0.0, -0.4]])
        )
        torch.testing.assert_close(
            waypoint(torch.tensor([[0.0, 1.0]]), q), torch.tensor([[0.12, 0.0, 0.0]])
        )
        self.assertTrue(waypoint(torch.zeros(1, 2), q).eq(0).all())
        self.assertGreater(waypoint(torch.tensor([[-1.0, 0.0]]), q)[0, 2], 0)

    def test_inputs(self):
        q = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        obs = observe(
            torch.zeros(2, 80),
            q,
            torch.zeros(2, 6),
            torch.zeros(2, 8),
            torch.zeros(2, 3),
        )
        self.assertEqual(obs.shape, (2, 100))
        torch.testing.assert_close(obs[0], obs[1])
        model = Actor()
        a, h = model(obs[None], torch.zeros(1, 2, 96))
        self.assertEqual(a.shape, (1, 2, 20))
        self.assertEqual(h.shape, (1, 2, 96))
        obs[0, -3] = 1.0
        b, _ = model(obs[None], torch.zeros_like(h))
        self.assertFalse(torch.equal(a, b))

    def test_command_and_recovery_reward(self):
        desired = torch.tensor([[0.1, 0.0, 0.0]]).expand(5, -1)
        motion = desired * torch.tensor([1.0, 0.0, -1.0, 0.0, 0.0])[:, None]
        z = torch.tensor([0.18, 0.18, 0.18, 0.10, 0.04])
        up = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.0])
        reward = score(
            motion,
            desired,
            z,
            up,
            torch.zeros(5, 6),
            torch.zeros(5, 20),
            torch.zeros(5, 20),
        )
        self.assertTrue(reward[0] > reward[1] > reward[2])
        self.assertTrue(reward[1] > reward[3] > reward[4])


if __name__ == "__main__":
    unittest.main()
