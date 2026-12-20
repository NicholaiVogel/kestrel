import unittest

import numpy as np
from endurance import judge


class Grading(unittest.TestCase):
    def test_standing_is_not_walking(self):
        z = np.zeros((600, 98))
        z[:, 11:15] = 1
        self.assertFalse(judge(z, "forward")["pass"])
        self.assertTrue(judge(z, "idle")["pass"])
        z[:, 1] = np.linspace(0, 1.2, len(z))
        self.assertFalse(judge(z, "forward")["pass"])

    def test_stop_means_move_then_stop(self):
        z = np.zeros((600, 98))
        z[:, 11:15] = 1
        z[:200, 1] = np.arange(200) * 0.002
        z[200:, 1] = 0.4
        self.assertFalse(judge(z, "stop")["pass"])
        for i in range(6):
            a = i * 30 + 12
            foot = i % 2
            z[a : a + 10, 11 + foot * 2 : 13 + foot * 2] = 0
            z[a : a + 10, 9 + foot] = 0.01
            z[a + 10 :, 7 + foot] += 0.10
        self.assertTrue(judge(z, "stop")["pass"])
        z[350:, 1] = 0.55
        self.assertFalse(judge(z, "stop")["pass"])

    def test_must_sustain_recovery(self):
        z = np.zeros((600, 98))
        z[:400, 22] = 1
        self.assertFalse(judge(z, "rise")["pass"])
        z[400:, 11:15] = 1
        self.assertTrue(judge(z, "rise")["pass"])
        z[-30, 22] = 1
        self.assertFalse(judge(z, "rise")["pass"])


if __name__ == "__main__":
    unittest.main()
