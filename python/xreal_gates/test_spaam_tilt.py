"""0.5.015: the display image's yaw and pitch (spaam.tilt, twin of EyeModel.Tilt on the device)."""
import unittest

import numpy as np

from xreal_gates import spaam


class TiltTest(unittest.TestCase):
    def test_centre_stays_and_sides_change_size(self):
        uv = np.array([[0.0, 0.0], [0.3, 0.1], [-0.3, 0.1], [0.0, 0.2], [0.0, -0.2]])
        a = np.radians(2.0)
        t = spaam.tilt(uv, a, 0.0)
        np.testing.assert_allclose(t[0], [0, 0], atol=1e-12)
        self.assertGreater(abs(t[1, 1]), abs(t[2, 1]))          # + yaw: the right side larger
        t = spaam.tilt(uv, 0.0, a)
        np.testing.assert_allclose(t[0], [0, 0], atol=1e-12)
        self.assertGreater(abs(t[3, 1]), abs(t[4, 1]))          # + pitch: the top larger

    def test_small_near_the_centre(self):
        a = np.radians(2.0)
        for deg, most_mm in ((4.0, 0.15), (20.0, 2.5)):
            u = np.tan(np.radians(deg))
            uv = np.array([[u, 0.0]])
            d = np.abs(spaam.tilt(uv, a, 0.0) - uv).max() * 400.0   # mm at 40 cm
            self.assertLess(d, most_mm)

    def test_predict_takes_the_tilt(self):
        P = np.array([[0.05, 0.02, 0.4]])
        base = np.array([0, 0, 0, 0.25, 1, 0, 0, 0], float)
        np.testing.assert_allclose(spaam.predict(np.r_[base, 0.0, 0.0], P), spaam.predict(base, P))
        self.assertFalse(np.allclose(spaam.predict(np.r_[base, 0.05, 0.0], P), spaam.predict(base, P)))


if __name__ == "__main__":
    unittest.main()
