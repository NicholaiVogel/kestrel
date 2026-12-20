import unittest

import torch
from blackout import draw


class Test(unittest.TestCase):
    def test_schedule(self):
        a = draw(1280, 257, 144)
        self.assertTrue(torch.equal(a, draw(1280, 257, 144)))
        self.assertFalse(torch.equal(a, draw(1280, 257, 124)))
        self.assertTrue((a[:29] == 1).all())
        self.assertTrue(((a == 0).sum((0, 1)) > 0).all())
        self.assertEqual((a == 0).sum(-1).max().item(), 2)
        self.assertTrue(((a > 0) & (a < 1)).any())
        self.assertEqual((a == 1).all(0).all(1).sum().item(), 384)
        self.assertTrue((a[-1] == 0).any())
        self.assertTrue(((a[:-1] == 0) & (a[1:] == 1)).any())


if __name__ == "__main__":
    unittest.main()
