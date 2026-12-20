import unittest

import numpy as np
from course_bench import courses, reversed_turn


class TestProfiles(unittest.TestCase):
    def test_continuous_yaw_is_not_tilt(self):
        import ctypes as ct
        import os

        from endurance import ROOT, build

        plant = build()
        plant.init(os.fsencode(ROOT / "simulation/Inertial.xml"), 2, 1)
        plant.tick_continuous.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
        plant.tick_continuous.restype = None
        with np.load(ROOT / "simulation/request.npz") as data:
            q = np.tile(data["pose"], (2, 1))
            cfg = np.tile(data["config"], (2, 1))
            u = np.tile(data["neutral"], (2, 1))
        q[:, 2] = 0.22
        q[:, 3:7] = 0
        q[:, 3] = q[0, 6] = q[1, 4] = 0.5**0.5
        lanes = np.arange(2, dtype="i")
        v, s, z, x = (np.zeros((2, k)) for k in [46, 117, 98, 369])
        plant.selected(
            lanes.ctypes.data,
            cfg.ctypes.data,
            q.ctypes.data,
            v.ctypes.data,
            s.ctypes.data,
            2,
        )
        plant.tick_continuous(
            u.ctypes.data, z.ctypes.data, s.ctypes.data, x.ctypes.data, 2
        )
        self.assertEqual(z[:, 22].tolist(), [0, 1])

    def test_reversal(self):
        names, x = courses()
        for sign, label in [(1, "left_right"), (-1, "right_left")]:
            req = x[:, names.index(label), 2]
            trace = np.cumsum(req) / 50
            self.assertTrue(reversed_turn(trace, sign))
            self.assertFalse(reversed_turn(-trace, sign))
            self.assertFalse(reversed_turn(np.zeros_like(trace), sign))
            self.assertFalse(reversed_turn(np.cumsum(np.abs(req)) * sign / 50, sign))


if __name__ == "__main__":
    unittest.main()
