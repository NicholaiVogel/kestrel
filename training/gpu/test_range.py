import unittest

import torch
from course import Actor, Arc, Course, Transition, unpack
from range_train import adapt, scenario, seed_vector, step


class TestRange(unittest.TestCase):
    def test_export(self):
        torch.manual_seed(60)
        model = Course(Arc(Transition(Actor()))).eval()
        x = torch.randn(4, 100)
        x[:, 99] = 0
        x[:, 97] = torch.tensor([1.0, 0.0, 0.0, 1.0])
        h = torch.zeros(1, 4, 96)
        yaw = torch.randn(4, 1)
        rate = torch.randn(4, 1) * 0.12
        v = seed_vector(model) + torch.randn(200) * 0.02
        for stage in ("range", "brake"):
            weights = v if stage == "range" else torch.randn(260) * 0.001
            y, m = step(model, x, h, rate, yaw, weights.expand(4, -1), stage)
            folded = unpack(adapt(model, weights, stage))
            u = x.clone()
            u[:, 99:100] = rate
            target, z = folded(torch.cat((u, yaw), 1)[None], h)
            torch.testing.assert_close(y, target[0], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(m, z)
            if stage == "brake":
                original = model(torch.cat((u, yaw), 1)[None], h)[0]
                self.assertTrue(torch.equal(target[:, [0, 3]], original[:, [0, 3]]))

    def test_profiles(self):
        for stage in ("range", "brake"):
            on, rates, hot = scenario(540, stage, "cpu")
            self.assertEqual(tuple(on.shape), (540, 12))
            self.assertTrue((rates[~on] == 0).all())
            self.assertTrue((hot >= 0).all())
            if stage == "brake":
                self.assertTrue(
                    ((~on[300]) & on[-1]).any() or ((~on[220]) & on[-1]).any()
                )
                self.assertFalse(on[:, -1].any())


if __name__ == "__main__":
    unittest.main()
