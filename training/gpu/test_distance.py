import unittest

import numpy as np
from distance import grade, profiles


class TestDistance(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((1500, 98))
        self.z[:, 1] = np.arange(1, 1501) * 0.002
        for i in range(15, 1470, 30):
            leg = i // 30 % 2
            self.z[i : i + 12, 9 + leg] = 0.005
        for leg in range(2):
            self.z[:, 11 + 2 * leg] = self.z[:, 9 + leg] == 0
        self.yaw = np.zeros(1500)
        self.c = profiles(30)[1][:, 0]

    def check(self):
        return grade(self.z, self.yaw, self.c)["pass"]

    def test_still(self):
        self.assertTrue(self.check())
        self.z[1200:, 1] = 2.4
        self.assertFalse(self.check())

    def test_sliding(self):
        self.z[:, 9:11] = 0
        self.assertFalse(self.check())

    def test_drift(self):
        self.yaw[500:] = 1
        self.assertFalse(self.check())

    def test_fall(self):
        self.z[800, 22] = 1
        self.assertFalse(self.check())


if __name__ == "__main__":
    unittest.main()
