"""Scoring of the campaign forms and the guide's Markdown subset (T7.0 §14.20-14.21)."""
import csv
import tempfile
import unittest
from pathlib import Path

from campaign import guide as G
from campaign import report as R


class Scoring(unittest.TestCase):
    def test_sus_bounds_and_example(self):
        self.assertEqual(R.sus([5, 1] * 5), 100.0)
        self.assertEqual(R.sus([1, 5] * 5), 0.0)
        self.assertEqual(R.sus([3] * 10), 50.0)
        self.assertEqual(R.sus([3, 2, 4, 3, 4, 3, 4, 2, 5, 4]), 65.0)   # P13, 1 Dec 2026

    def test_trust_reverses_the_first_five(self):
        self.assertEqual(R.trust([1] * 5 + [7] * 7), 7.0)
        self.assertEqual(R.trust([7] * 5 + [1] * 7), 1.0)
        self.assertAlmostEqual(R.trust([2, 1, 1, 1, 1, 5, 2, 4, 4, 4, 5, 7]), 65 / 12)

    def test_ssq_weights(self):
        none = {k: "None" for k in R.SSQ_ITEMS}
        self.assertEqual(R.ssq(none)["Total"], 0.0)
        one = dict(none, Eyestrain="Slight", **{"Blurred vision": "Slight"})   # O 2, D 1
        s = R.ssq(one)
        self.assertAlmostEqual(s["O"], 2 * 7.58)
        self.assertAlmostEqual(s["D"], 13.92)
        self.assertAlmostEqual(s["Total"], 3 * 3.74)

    def test_ati_reverses_items_3_6_8(self):
        agree = ["Completely agree"] * 9
        self.assertAlmostEqual(R.ati(agree), (6 * 6 + 3 * 1) / 9)

    def test_num_reads_labelled_answers(self):
        self.assertEqual(R.num("5 Strongly agree"), 5)
        self.assertEqual(R.num("60,5"), 60.5)
        self.assertIsNone(R.num("None"))

    def test_forms_by_question_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "form_b.csv"
            head = ["Informazioni cronologiche", "Participant ID"] + \
                   [f"{s} (printed)" for s in R.TLX_SCALES] + [f"{s} (AR)" for s in R.TLX_SCALES]
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(head)
                w.writerow(["01/12/2026 14.48.58", "P99"] + ["20"] * 6 + ["40"] * 6)
                w.writerow(["01/12/2026 15.00.00", "P13"] + ["10"] * 6 + ["30"] * 6)
            fb = R.read_form(p, "p13")
            sc = R.Forms(None, fb, None).scores()
            self.assertEqual(sc["tlx_printed_raw"], 10.0)
            self.assertEqual(sc["tlx_AR_raw"], 30.0)
            self.assertEqual(R.form_time(fb).minute, 0)


class GuideMarkdown(unittest.TestCase):
    def test_blocks(self):
        md = ("# Title\n<!-- a\ncomment -->\nText {{x}}.\n\n- [ ] box\n\n1. one\n2. two\n\n"
              "> IMAGE 01_a.png | 40 | what it shows\n> QR form_a, ipd\n> SAY hello\n> there\n"
              "| a | b |\n|---|---|\n| 1 | 2 |\n---pagebreak---\n")
        kinds = [b[0] for b in G.parse(md)]
        self.assertEqual(kinds, ["h1", "p", "checks", "numbers", "image", "qr", "say", "table", "pagebreak"])
        b = G.parse(md)
        self.assertEqual(b[4][1], ("01_a.png", 40.0, "what it shows"))
        self.assertEqual(b[5][1], ["form_a", "ipd"])
        self.assertEqual(b[6][1], "hello there")
        self.assertEqual(b[7][1], [["a", "b"], ["1", "2"]])

    def test_links_substituted_or_flagged(self):
        self.assertIn("https://x", G.inline("see {{a}}", {"a": {"url": "https://x"}}))
        self.assertIn("link not set", G.inline("see {{b}}", {}))

    def test_guide_source_slots_are_numbered_in_order(self):
        slots = G.image_slots(G.SOURCE.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(slots), 10)
        self.assertEqual([int(s[0][:2]) for s in slots], list(range(1, len(slots) + 1)))


if __name__ == "__main__":
    unittest.main()
