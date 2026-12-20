import unittest

import numpy as np
from storm_bench import grade, suite


class Test(unittest.TestCase):
    def test_no_skating(self):
        names, cmd, weather = suite(2, 67)
        self.assertEqual(weather.shape, (400, len(names) * 2, 3))
        self.assertTrue((weather[:, names.index("patch"), 0] == 0.04).any())
        z = np.zeros((400, 98))
        a = np.arange(400)
        z[:, 2] = a * 0.001
        z[:, 11] = 1
        z[:, 13] = 1
        y = np.zeros(400)

        def passed():
            return grade("strafeL", z, y, cmd[:, names.index("strafeL")])["pass"]

        self.assertFalse(passed())
        for j in range(10, 370, 30):
            k = j // 30 % 2
            z[j : j + 11, 11 + 2 * k] = 0
            z[j : j + 11, 9 + k] = 0.006
        self.assertTrue(passed())
        z[:, 15] = 0.1
        self.assertFalse(passed())
        z[:, 15] = 0
        z[:, 1] = a * 0.001
        self.assertFalse(passed())

    def test_release(self):
        names, cmd, _ = suite(1, 9)
        x = cmd[:, names.index("brakeL")]
        z = np.zeros((400, 98))
        y = np.cumsum(x[:, 2]) * 0.02
        z[:, 1] = np.cumsum(x[:, 0]) * 0.02
        self.assertTrue(grade("brakeL", z, y, x)["pass"])
        y[-80:] += 1
        self.assertFalse(grade("brakeL", z, y, x)["pass"])


if __name__ == "__main__":
    unittest.main()
