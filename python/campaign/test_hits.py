"""Synthetic photos of campaign sheets: known dot offsets must come back to well under 0.1 mm."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from campaign import hits as Hm
from campaign import sheets as S


def _photo(sh, offsets, ppm=300 / 25.4, dot_mm=1.0, seed=0, persp=0.06, blur=0.8, noise=3.0, dot_grey=40):
    """Render, draw dots at target + offset (model frame mm: x right, y up), warp like a hand-held photo."""
    page = S.render(sh, ppm).astype(np.float32)
    for t, (dx, dy) in zip(sh.targets, offsets):
        c = ((t.x + dx) * ppm, (t.y - dy) * ppm)
        cv2.circle(page, (int(round(c[0] * 16)), int(round(c[1] * 16))), int(round(dot_mm / 2 * ppm * 16)), dot_grey,
                   -1, cv2.LINE_AA, 4)
    h, w = page.shape
    rng = np.random.default_rng(seed)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-persp, persp, (4, 2)).astype(np.float32) * np.float32([w, h])
    dst -= dst.min(axis=0) - 40
    Hw = cv2.getPerspectiveTransform(src, dst)
    size = (int(dst[:, 0].max() + 40), int(dst[:, 1].max() + 40))
    img = cv2.warpPerspective(page, Hw, size, borderValue=200)
    img = cv2.GaussianBlur(img, (0, 0), blur) + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class TestHits(unittest.TestCase):
    def _run(self, sh, **kw):
        rng = np.random.default_rng(5)
        offs = [tuple(v) for v in rng.uniform(-6, 6, (len(sh.targets), 2))]
        img = _photo(sh, offs, **kw)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "photo.png"
            cv2.imwrite(str(p), img)
            res, _ = Hm.analyse(p)
        self.assertEqual(res.sheet, sh.name)
        self.assertFalse(res.extra_dots, res.extra_dots)
        errs = []
        for h, o in zip(res.hits, offs):
            self.assertIsNotNone(h.hit, h.n)
            errs.append(np.hypot(h.err[0] - o[0], h.err[1] - o[1]))
        return max(errs), res

    def test_m_sheet_photo(self):
        worst, res = self._run(S.sheet("M", 41))
        self.assertLess(worst, 0.12, res.fit_rms_mm)

    def test_p_sheet_photo_with_printed_crosses(self):
        sh = S.sheet("P", 11)
        img_offs = [(0.3, -0.2)] * len(sh.targets)   # small offsets: dots inside the open centres
        img = _photo(sh, img_offs)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "photo.png"
            cv2.imwrite(str(p), img)
            res, _ = Hm.analyse(p)
        for h in res.hits:
            self.assertIsNotNone(h.hit, h.n)
            self.assertLess(np.hypot(h.err[0] - 0.3, h.err[1] + 0.2), 0.1)

    def test_p_sheet_printed_in_another_font_gives_no_false_hits(self):
        # 0.5.000's PDFs were rendered by OpenCV 5, whose text is wider than 4.x's Hershey: the printed numbers must
        # not come back as dots (they did: 8 false hits on a clean P011 under 4.13).
        sh = S.sheet("P", 11)
        orig = S._text_scale
        S._text_scale = lambda h, ppm: (orig(h, ppm)[0] * 1.3, orig(h, ppm)[1] + 2)
        try:
            img = _photo(sh, [])
        finally:
            S._text_scale = orig
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "clean.png"
            cv2.imwrite(str(p), img)
            res, _ = Hm.analyse(p)
        self.assertEqual([h.n for h in res.hits if h.hit is not None], [])
        self.assertEqual(res.extra_dots, [])


    def test_rotated_and_shifted_scan_measures_against_the_markers(self):
        """A sheet laid crooked or off-centre on the scanner: errors are in the sheet frame, so they do not move."""
        sh = S.sheet("M", 43)
        rng = np.random.default_rng(11)
        offs = [tuple(v) for v in rng.uniform(-6, 6, (len(sh.targets), 2))]
        flat = _photo(sh, offs, persp=0.0, noise=1.0)             # a scan: no perspective
        h, w = flat.shape
        pad = 400
        big = cv2.copyMakeBorder(flat, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=235)
        for ang, dx, dy in ((0, 0, 0), (3, 250, -150), (-12, -300, 200), (90, 0, 0), (180, 120, 80)):
            M = cv2.getRotationMatrix2D((big.shape[1] / 2, big.shape[0] / 2), ang, 1.0)
            M[:, 2] += (dx, dy)
            img = cv2.warpAffine(big, M, (big.shape[1], big.shape[0]), flags=cv2.INTER_CUBIC, borderValue=235)
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "scan.png"
                cv2.imwrite(str(f), img)
                res, _ = Hm.analyse(f)
            self.assertEqual(res.sheet, sh.name)
            self.assertLess(res.fit_rms_mm, 0.25, (ang, dx, dy))   # synthetic renderer floor, as in test_store
            for hit, o in zip(res.hits, offs):
                self.assertIsNotNone(hit.hit, (ang, hit.n))
                self.assertLess(np.hypot(hit.err[0] - o[0], hit.err[1] - o[1]), 0.1, (ang, dx, dy, hit.n))

    def test_id_marker_wins_over_the_name(self):
        sh = S.sheet("M", 41)
        img = _photo(sh, [(0.0, 0.0)] * len(sh.targets), persp=0.0)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "P01_M42.png"
            cv2.imwrite(str(f), img)
            res, _ = Hm.analyse(f, "M042")
        self.assertEqual(res.sheet, "M041")
        self.assertIn("ID MARKER SAYS M041", res.notes[0])
        self.assertEqual(len([h for h in res.hits if h.hit is not None]), len(sh.targets))

    def test_faint_marks_found_by_the_second_pass_and_flagged(self):
        """Participant 5's light marks (ink 0.09-0.20 mm²): missed by the normal pass, found by the fine one."""
        sh = S.sheet("M", 57)
        rng = np.random.default_rng(3)
        offs = [tuple(v) for v in rng.uniform(-5, 5, (len(sh.targets), 2))]
        img = _photo(sh, offs, persp=0.0, dot_mm=0.6, dot_grey=150, noise=1.5)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "P05_041226_M57.png"
            cv2.imwrite(str(f), img)
            first, _ = Hm.analyse(f, fine_ink_mm2=None)
            res, _ = Hm.analyse(f)
        self.assertEqual(first.detection, "normal")
        self.assertLess(sum(h.hit is not None for h in first.hits), len(sh.targets) // 2)
        self.assertEqual(res.detection, "fine")
        self.assertTrue(any(n.startswith("faint marks") for n in res.notes), res.notes)
        self.assertFalse(res.extra_dots)
        for h, o in zip(res.hits, offs):
            self.assertIsNotNone(h.hit, h.n)
            self.assertLess(np.hypot(h.err[0] - o[0], h.err[1] - o[1]), 0.15, h.n)

    def test_full_first_pass_skips_the_fine_one(self):
        sh = S.sheet("M", 41)
        img = _photo(sh, [(1.0, -1.0)] * len(sh.targets), persp=0.0)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "scan.png"
            cv2.imwrite(str(f), img)
            res, _ = Hm.analyse(f)
        self.assertEqual(res.detection, "normal")
        self.assertFalse(any(n.startswith("faint marks") for n in res.notes))

    def test_eye_like_low_resolution(self):
        # Eye at about 30 cm: ~0.5 mm/px; a 1 mm dot is 2 px. Expect a first estimate, not the final number.
        worst, res = self._run(S.sheet("M", 42), ppm=2.0, blur=0.6, noise=2.0, persp=0.03)
        self.assertLess(worst, 0.6, res.fit_rms_mm)

    def test_digest_guard(self):
        self.assertEqual(Hm.load_sheet("M041").name, "M041")


if __name__ == "__main__":
    unittest.main()
