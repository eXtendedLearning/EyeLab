"""C40, the calibration crosshair sheet (0.5.013)."""
import unittest

from campaign import sheets as S


class C40Test(unittest.TestCase):
    def test_page_is_clean(self):
        self.assertEqual(S.c40_check(S.sheet_c40()), [])

    def test_points_are_the_centre_and_the_ring_crossings(self):
        d = S.c40_json(S.sheet_c40())
        self.assertEqual(d["name"], "C40")
        pts = {p["id"]: p["model_m"] for p in d["points"]}
        self.assertEqual(len(pts), 9)
        self.assertEqual(pts[1], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(pts[2][0], 0.025)    # inner ring, right
        self.assertAlmostEqual(pts[7][1], 0.05)     # outer ring, top (model Y up)
        self.assertEqual(d["crosshair"]["ring_radii_mm"], [25.0, 50.0])

    def test_campaign_sheets_untouched(self):
        a40, sheets = S.build_all()
        self.assertNotIn("C40", [sh.name for sh in [a40] + sheets])


if __name__ == "__main__":
    unittest.main()
