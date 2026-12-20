import unittest

import torch
from compass import Compass, inputs
from omni import Actor, Arc, Course, Omni, Transition
from vector import credit, extend, restore, sensors


class TestVector(unittest.TestCase):
    def test_identity(self):
        src = Compass(Omni(Course(Arc(Transition(Actor())))))
        src.adapter.data.normal_()
        model = extend(src)
        x = torch.rand(2, 8, 101)
        x[:, :, 97:100] = torch.tensor(inputs)
        h = torch.zeros(1, 8, 96)
        a, k = src(x, h)
        b, m = model(x, h)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(k, m)
        model.sense.data.normal_()
        y = restore(model.state_dict())(x, h)[0]
        torch.testing.assert_close(y, model(x, h)[0])
        self.assertTrue(torch.equal(y[:, [0, 6, 7]], a[:, [0, 6, 7]]))
        self.assertTrue(((y[:, 1:6] - a[:, 1:6]).abs().sum(-1) > 0.001).all())

    def test_feedback(self):
        x = torch.zeros(1, 101)
        x[:, 89:93] = 1
        z = sensors(x)
        self.assertEqual(z.shape, (1, 8))
        x[:, 89:97] = 0
        x[:, 93:97] = 1
        self.assertTrue((sensors(x) != z).any())

    def test_liftoff(self):
        zero = torch.zeros(1)
        up = torch.ones(1)
        good = credit(up * 6, up * 3, up * 0.26, zero, zero, zero, zero, up * 6, zero)
        self.assertGreater(
            good.item(),
            credit(up, zero, up * 0.26, zero, zero, zero, zero, up * 6, zero).item(),
        )
        self.assertGreater(
            good.item(),
            credit(
                up * 6, up * 3, up * 0.26, up * 0.25, zero, zero, zero, up * 6, zero
            ).item(),
        )


if __name__ == "__main__":
    unittest.main()
