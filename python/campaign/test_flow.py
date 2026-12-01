"""The session flow chart's times (T7.0 14.17)."""
import unittest

from campaign import flow as F


class FlowTest(unittest.TestCase):
    def test_worst_case_stays_under_the_promise(self):
        typ, worst, styp, sworst = F.totals()
        self.assertEqual((typ, worst, styp, sworst), (31, 48, 34, 52))
        self.assertLessEqual(worst, 50)     # promised to the participant
        self.assertLessEqual(sworst, 55)    # slot length


if __name__ == "__main__":
    unittest.main()
