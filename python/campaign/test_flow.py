"""The session flow chart's times (T7.0 14.17)."""
import unittest

from campaign import flow as F


class FlowTest(unittest.TestCase):
    def test_worst_case_stays_under_the_promise(self):
        typ, worst, worst_m4, cut = F.totals()
        self.assertEqual((typ, worst, worst_m4, cut), (39.25, 58, 63, 48))
        self.assertLessEqual(worst, F.PROMISE)                       # without M4
        self.assertLessEqual(worst + F.STEPS["reset"][1], F.SLOT)    # slot with the reset
        # M4 starts only when it still ends inside the promise
        left = F.STEPS["M4"][1] + F.STEPS["liveM"][1] + F.STEPS["ssq"][1] + F.STEPS["bye"][1]
        self.assertLessEqual(cut + left, F.PROMISE)


if __name__ == "__main__":
    unittest.main()
