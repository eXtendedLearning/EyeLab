"""python -m campaign <command> (T7.0). Commands: sheets, c40, flow, set, hits, summary, gui, watch."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from campaign.data_root import default_root

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = default_root()


def cmd_sheets(a) -> int:
    from . import sheets as S
    from validation.plates import build_target, plate_a40
    from validation.printable import export_derived
    a40, sheets = S.build_all()
    errs = S.check(a40) + [e for sh in sheets for e in S.check(sh)]
    if errs:
        print("\n".join(errs))
        import cv2
        if int(cv2.__version__.split(".")[0]) < 5:
            print(f"\nOpenCV {cv2.__version__}: its Hershey text is wider than OpenCV 5's, which rendered the printed "
                  "PDFs (0.5.000), so the scale-bar caption would run into marker 33. The committed PDFs and sheet "
                  "JSONs are the campaign's; do not regenerate them here.")
        return 1
    out_pdf = Path(a.pdf_dir)
    out_json = Path(a.json_dir)
    out_pdf.mkdir(parents=True, exist_ok=True)
    out_json.mkdir(parents=True, exist_ok=True)
    # sheet JSONs: all numbers, printed or not (the app and the analysis read them)
    index = []
    for sh in [a40] + sheets:
        d = S.sheet_json(sh)
        (out_json / f"{sh.name}.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
        index.append({"name": sh.name, "kind": sh.kind, "number": sh.number, "digest": d["digest"],
                      "targets": len(sh.targets)})
    (out_json / "index.json").write_text(json.dumps({"schema": "eyelab.campaign.sheets/1", "sheets": index},
                                                    indent=1), encoding="utf-8")
    # validation target, marker config and geometry of A40 (the frame's tracking target for every sheet)
    paths = export_derived(build_target(plate_a40()), "plate_A40")
    print("A40 derived:", ", ".join(str(p) for p in paths.values()))
    if a.no_pdf:
        return 0
    ppm = a.dpi / 25.4
    want = {k: set(range(*map(int, v.split("-"))) if "-" in v else [int(v)]) for k, v in
            (x.split(":") for x in a.print)}
    S.write_pdf([S.render(a40, ppm)], out_pdf / "campaign_A40.pdf", a.dpi)
    print("campaign_A40.pdf")
    for kind in ("T", "P", "M"):
        sel = [sh for sh in sheets if sh.kind == kind and sh.number in want.get(kind, set())]
        if sel:
            S.write_pdf([S.render(sh, ppm) for sh in sel], out_pdf / f"campaign_{kind}.pdf", a.dpi)
            print(f"campaign_{kind}.pdf: {sel[0].name}-{sel[-1].name} ({len(sel)} pages)")
    return 0


def cmd_c40(a) -> int:
    """C40, the calibration crosshair sheet (0.5.013): its JSON for the analysis and the Beam Pro, and its PDF."""
    from . import sheets as S
    sh = S.sheet_c40()
    errs = S.c40_check(sh)
    if errs:
        print("\n".join(errs))
        return 1
    d = S.c40_json(sh)
    for out in (Path(a.json_dir), Path(a.unity_dir)):
        out.mkdir(parents=True, exist_ok=True)
        (out / "C40.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
        print(out / "C40.json")
    if not a.no_pdf:
        out_pdf = Path(a.pdf_dir)
        out_pdf.mkdir(parents=True, exist_ok=True)
        S.write_pdf([S.render_c40(sh, a.dpi / 25.4)], out_pdf / "campaign_C40.pdf", a.dpi)
        print(out_pdf / "campaign_C40.pdf")
    return 0


def cmd_flow(a) -> int:
    """The campaign session as a vertical flow chart with times (T7.0 §14.17)."""
    from . import flow as F
    out = F.draw(Path(a.out), a.dpi)
    typ, worst, worst_m4, cut = F.totals()
    print(f"{out} (+ .pdf): participant typical {typ:g} min with M4, worst {worst:g} min without M4 ({worst_m4:g} with); "
          f"M4 only if the clock is under {cut:g} min after the fifth sheet; promise {F.PROMISE}, slot {F.SLOT} min")
    return 0


def cmd_set(a) -> int:
    """Put plate_A40 (the sheets' F40 frame) into the Beam Pro frame set, keeping the Eye calibration."""
    from xreal_gates import b3a
    calib = Path(a.calib)
    s = b3a.update_set(b3a.DEFAULT_SET, calib)
    names = [t["name"] for t in s.get("targets", [])]
    print(f"frame set {b3a.DEFAULT_SET}: calibration {s['calibration']}, targets {', '.join(names)}")
    pkg = "/sdcard/Android/data/it.univpm.eyelab/files"
    print("push to the Beam Pro (from python/):")
    print(f"  adb push beampro_runs/b3a_set/. {pkg}/b3a/")
    print(f"  adb push config/campaign/sheets/. {pkg}/campaign/sheets/      (optional: the APK carries them)")
    print(f"  adb push <protocol.json> {pkg}/campaign/protocol.json        (optional: overrides the APK's)")
    return 0


def cmd_hits(a) -> int:
    import cv2
    from . import hits as Hm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for img in a.images:
        try:
            res, rect = Hm.analyse(img, a.sheet, a.ppmm, a.max_mm, a.calib)
        except Exception as e:  # keep going over a batch
            print(f"{img}: FAILED {e}")
            rc = 1
            continue
        stem = f"{res.sheet}_{Path(img).stem}"
        Hm.write_csv(res, out / f"{stem}.csv")
        cv2.imwrite(str(out / f"{stem}_check.jpg"), Hm.annotate(rect, res, a.ppmm), [cv2.IMWRITE_JPEG_QUALITY, 85])
        st = Hm.stats([h.err for h in res.hits if h.err is not None])
        miss = [h.n for h in res.hits if h.hit is None]
        print(f"{res.sheet} <- {Path(img).name}: {st.get('n', 0)}/{len(res.hits)} hits, "
              f"frame fit {res.fit_points} pts rms {res.fit_rms_mm:.3f} mm, {res.mm_per_px:.3f} mm/px")
        if st.get("n"):
            print(f"   bias ({st['bias_x_mm']:+.2f}, {st['bias_y_mm']:+.2f}) mm, median {st['median_mm']:.2f}, "
                  f"R95 {st['r95_mm']:.2f}, max {st['max_mm']:.2f} mm")
        if miss:
            print(f"   no dot for targets {miss}")
        if res.extra_dots:
            print(f"   {len(res.extra_dots)} unassigned dots: check {stem}_check.jpg")
        for n in res.notes:
            print("   note:", n)
    return rc


def cmd_summary(a) -> int:
    import csv
    from collections import defaultdict
    from . import hits as Hm
    meta = {}
    if a.map and Path(a.map).exists():
        with open(a.map, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta[r["sheet"]] = r
    groups = defaultdict(list)
    for p in sorted(Path(a.hits_dir).glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r["dx_mm"]:
                    continue
                m = meta.get(r["sheet"], {})
                key = (m.get("participant", "?"), m.get("condition", r["sheet"][0]), m.get("display", ""),
                       Path(r["source"]).suffix.lower())
                groups[key].append((float(r["dx_mm"]), float(r["dy_mm"])))
    print(f"{'participant':12}{'cond':6}{'display':9}{'src':6}{'n':>4}{'bias x':>8}{'bias y':>8}{'sd x':>7}"
          f"{'sd y':>7}{'median':>8}{'R95':>7}")
    for k in sorted(groups):
        st = Hm.stats(groups[k])
        print(f"{k[0]:12}{k[1]:6}{k[2]:9}{k[3]:6}{st['n']:4d}{st['bias_x_mm']:8.2f}{st['bias_y_mm']:8.2f}"
              f"{st['sd_x_mm']:7.2f}{st['sd_y_mm']:7.2f}{st['median_mm']:8.2f}{st['r95_mm']:7.2f}")
    return 0


def cmd_gui(a) -> int:
    from .gui import main as gui_main
    return gui_main(a.root)


def cmd_watch(a) -> int:
    """Headless: analyse what is pending in the data folder once, print one line per source."""
    from . import store as St
    root = St.ensure_layout(Path(a.root) if a.root else St.DEFAULT_ROOT)
    todo = St.pending(root, settle_s=0)
    for src in todo:
        r = St.analyse(root, src)
        st = r.get("stats", {})
        print(f"{src.key}: " + (r.get("error") or f"{r['sheet']} {r['found']}/{r['targets']} hits, fit rms "
              f"{r['fit_rms_mm']:.3f} mm, median {St.fmt(st.get('median_mm'))} R95 {St.fmt(st.get('r95_mm'))} mm"))
    print(f"{len(todo)} analysed in {root}")
    return 0


def cmd_report(a) -> int:
    """Two-page session report of one participant (T7.0 §14.20)."""
    from . import report as R
    from . import store as St
    root = Path(a.root) if a.root else St.DEFAULT_ROOT
    split = lambda s: [x.strip() for x in (s or "").split(",") if x.strip()]   # noqa: E731
    out = R.make(root, a.participant, split(a.sheets) or None, split(a.as_ar), Path(a.out) if a.out else None)
    print(out)
    return 0


def cmd_guide(a) -> int:
    """The experimenter's guide PDF (T7.0 §14.21)."""
    from . import guide as G
    print(G.build(Path(a.out), Path(a.links), Path(a.images)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m campaign")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheets", help="check, export sheet JSONs and A40 target, write the print PDFs")
    s.add_argument("--pdf-dir", default=str(REPO / "experiment" / "sheets"))
    s.add_argument("--json-dir", default=str(HERE.parent / "config" / "campaign" / "sheets"))
    s.add_argument("--dpi", type=int, default=600)
    s.add_argument("--print", nargs="*", default=["T:1-9", "P:11-27", "M:41-81"],
                   help="kind:first-end(exclusive) to put in the PDFs")
    s.add_argument("--no-pdf", action="store_true")
    c = sub.add_parser("c40", help="the C40 calibration crosshair sheet: JSON (analysis and Beam Pro) and PDF")
    c.add_argument("--pdf-dir", default=str(REPO / "experiment" / "sheets"))
    c.add_argument("--json-dir", default=str(HERE.parent / "config" / "campaign" / "sheets"))
    c.add_argument("--unity-dir", default=str(REPO / "eyelab_xreal" / "Assets" / "EyeLab" / "Probes" / "Resources" / "campaign" / "sheets"))
    c.add_argument("--dpi", type=int, default=600)
    c.add_argument("--no-pdf", action="store_true")
    fl = sub.add_parser("flow", help="the session flow chart with times (T7.0 14.17)")
    fl.add_argument("--out", default=str(REPO / "experiment" / "protocol" / "session_workflow.png"))
    fl.add_argument("--dpi", type=int, default=200)
    st = sub.add_parser("set", help="add plate_A40 to the Beam Pro frame set (then adb push it)")
    st.add_argument("--calib", default=str(HERE.parent / "config" / "cameras" / "beampro_eye.json"))
    h = sub.add_parser("hits", help="hit positions from scans, photos or Eye frames of used sheets")
    h.add_argument("images", nargs="+")
    h.add_argument("--sheet", help="sheet name (default: read the sheet-ID marker)")
    h.add_argument("--out", default=str(DATA / "hits"))
    h.add_argument("--ppmm", type=float, default=10.0, help="rectified pixels per mm")
    h.add_argument("--max-mm", type=float, default=40.0, help="largest hit error assigned to a target")
    h.add_argument("--calib", help="camera YAML (camera_matrix, dist_coeffs) to undistort a photo first")
    m = sub.add_parser("summary", help="hit errors pooled per participant, condition, display and source")
    m.add_argument("--hits-dir", default=str(DATA / "hits"))
    m.add_argument("--map", default=str(DATA / "sheets_used.csv"),
                   help="CSV sheet,participant,condition,display (written from the app's trial logs)")
    g = sub.add_parser("gui", help="the campaign data folder: auto-analysis and overview (campaign.bat)")
    g.add_argument("--root", help="data folder (default: the last one used, else $EYELAB_CAMPAIGN_DATA or python/campaign_runs)")
    w = sub.add_parser("watch", help="analyse what is new in the data folder once, without the GUI")
    w.add_argument("--root", help="data folder (default $EYELAB_CAMPAIGN_DATA, else python/campaign_runs)")
    rp = sub.add_parser("report", help="two-page session report of one participant: time, hits, forms (T7.0 14.20)")
    rp.add_argument("participant", help="e.g. P13")
    rp.add_argument("--sheets", help="comma list (default: Form B's 'Sheet IDs used')")
    rp.add_argument("--as-ar", help="comma list of sheets to count as AR whatever the app logged")
    rp.add_argument("--root", help="data folder (default $EYELAB_CAMPAIGN_DATA, else python/campaign_runs)")
    rp.add_argument("--out", help="PDF path (default <root>/reports/<participant>_<day>_report.pdf)")
    gd = sub.add_parser("guide", help="the experimenter's guide PDF with QR codes and image slots (T7.0 14.21)")
    gd.add_argument("--links", default=str(DATA / "questionnaires" / "links.json"),
                    help="JSON with the form and IPD links (gitignored: the repository is public)")
    gd.add_argument("--images", default=str(REPO / "experiment" / "protocol" / "guide" / "images"))
    gd.add_argument("--out", default=str(DATA / "EyeLab_experimenter_guide.pdf"))
    a = ap.parse_args(argv)
    return {"sheets": cmd_sheets, "c40": cmd_c40, "flow": cmd_flow, "set": cmd_set, "hits": cmd_hits, "summary": cmd_summary, "gui": cmd_gui,
            "watch": cmd_watch, "report": cmd_report, "guide": cmd_guide}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
