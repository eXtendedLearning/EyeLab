"""Two-page session report for one participant (T7.0 §14.20): time taken, hits, questionnaires.

    python -m campaign report P13 [--sheets P013,T006,...] [--as-ar T006,T008] [--out report.pdf]

Inputs, all in the campaign data folder (``python/campaign_runs``, gitignored):
- ``results/``: the scan analyses of the sheets (the GUI's, with the manual review applied);
- ``sheets_used.csv`` and ``runs/BeamProRuns/``: condition per sheet and the trial runs (times per target);
- ``questionnaires/form_a.csv`` (``forms/`` in data folders made before 0.5.023), ``form_b.csv``, ``form_c.csv``: each form's response sheet downloaded as CSV (exported as CSV), header row as online questionnaires writes it. Columns are found by their question text.

The scoring functions have no reportlab or matplotlib dependency (tested in ``test_report.py``).
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ------------------------------------------------------------------ scoring
SSQ_LEVEL = {"none": 0, "slight": 1, "moderate": 2, "severe": 3}
# Kennedy et al. 1993: item -> clusters (N nausea, O oculomotor, D disorientation)
SSQ_ITEMS = {
    "General discomfort": "NO", "Fatigue": "O", "Headache": "O", "Eyestrain": "O", "Difficulty focusing": "OD",
    "Increased salivation": "N", "Sweating": "N", "Nausea": "ND", "Difficulty concentrating": "NO",
    "Fullness of head": "D", "Blurred vision": "OD", "Dizzy (eyes open)": "D", "Dizzy (eyes closed)": "D",
    "Vertigo": "D", "Stomach awareness": "N", "Burping": "N",
}
SSQ_WEIGHT = {"N": 9.54, "O": 7.58, "D": 13.92}
ATI_LEVEL = {"completely disagree": 1, "largely disagree": 2, "slightly disagree": 3, "slightly agree": 4,
             "largely agree": 5, "completely agree": 6}
ATI_REVERSED = (3, 6, 8)        # 1-based items of the ATI scale (Franke et al. 2019)
TLX_SCALES = ("Mental demand", "Physical demand", "Temporal demand", "Performance", "Effort", "Frustration")


def num(v) -> Optional[float]:
    """The leading number of a form answer ("5 Strongly agree" -> 5), else None."""
    m = re.match(r"\s*(-?\d+(?:[.,]\d+)?)", str(v or ""))
    return float(m.group(1).replace(",", ".")) if m else None


def ssq(answers: Dict[str, str]) -> Dict[str, float]:
    """SSQ scores from {item: None/Slight/Moderate/Severe}: N, O, D and Total (Kennedy 1993 weights)."""
    raw = {"N": 0, "O": 0, "D": 0}
    for item, clusters in SSQ_ITEMS.items():
        v = SSQ_LEVEL.get(str(answers.get(item, "")).strip().lower(), 0)
        for c in clusters:
            raw[c] += v
    out = {c: raw[c] * SSQ_WEIGHT[c] for c in raw}
    out["Total"] = (raw["N"] + raw["O"] + raw["D"]) * 3.74
    return out


def sus(items: Sequence[float]) -> float:
    """System Usability Scale 0-100 from the ten 1-5 answers in questionnaire order."""
    if len(items) != 10:
        raise ValueError("SUS needs 10 answers")
    return 2.5 * sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(items))


def trust(items: Sequence[float]) -> float:
    """Jian et al. 2000 trust scale, mean 1-7 over the 12 items with the first five (distrust) reversed."""
    if len(items) != 12:
        raise ValueError("the trust scale needs 12 answers")
    return float(np.mean([8 - v if i < 5 else v for i, v in enumerate(items)]))


def ati(labels: Sequence[str]) -> float:
    """Affinity for Technology Interaction, mean 1-6 over 9 items, items 3, 6, 8 reversed."""
    vals = [ATI_LEVEL[str(x).strip().lower()] for x in labels]
    return float(np.mean([7 - v if (i + 1) in ATI_REVERSED else v for i, v in enumerate(vals)]))


def tlx_raw(values: Sequence[float]) -> float:
    """Raw TLX: the unweighted mean of the six 0-100 scales (Performance as asked: 0 = perfect, 100 = failure)."""
    return float(np.mean(values))


# ------------------------------------------------------------------ forms
def read_form(path: Path, participant: str) -> Optional[Dict[str, str]]:
    """The participant's latest response of one form, as {header: answer}, or None."""
    if not Path(path).exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("Participant ID") or "").strip().upper() == participant.upper()]
    return rows[-1] if rows else None


def bracketed(form: Dict[str, str], prefix: str) -> Dict[str, str]:
    """{item: answer} for the grid columns 'prefix [item]' of a form, in column order."""
    out = {}
    for k, v in form.items():
        if k.startswith(prefix) and "[" in k:
            out[k[k.index("[") + 1:k.rindex("]")]] = v
    return out


def col(form: Optional[Dict[str, str]], start: str, default: str = "") -> str:
    if not form:
        return default
    for k, v in form.items():
        if k.startswith(start):
            return v
    return default


def form_time(form: Optional[Dict[str, str]]) -> Optional[datetime]:
    if not form:
        return None
    ts = next(iter(form.values()), "")    # first column: the submission time
    for fmt_ in ("%d/%m/%Y %H.%M.%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt_)
        except ValueError:
            pass
    return None


@dataclass
class Forms:
    a: Optional[Dict[str, str]]
    b: Optional[Dict[str, str]]
    c: Optional[Dict[str, str]]

    def scores(self) -> Dict[str, object]:
        s: Dict[str, object] = {}
        if self.a:
            s["ssq_before"] = ssq(bracketed(self.a, "Symptoms (SSQ)"))
            try:
                s["ati"] = ati(list(bracketed(self.a, "Please indicate how much you agree").values()))
            except KeyError:
                pass
        if self.b:
            s["ssq_after"] = ssq(bracketed(self.b, "Symptoms (SSQ)"))
            for cond, tag in (("printed", "(printed)"), ("AR", "(AR)")):
                vals = [num(col(self.b, f"{sc} {tag}")) for sc in TLX_SCALES]
                if all(v is not None for v in vals):
                    s[f"tlx_{cond}"] = dict(zip(TLX_SCALES, vals))
                    s[f"tlx_{cond}_raw"] = tlx_raw(vals)
            s["overlay"] = {k: num(v) for k, v in bracketed(self.b, "Overlay").items()}
        if self.c:
            su = [num(v) for v in bracketed(self.c, "The following statements refer").values()]
            if len(su) == 10 and all(v is not None for v in su):
                s["sus"] = sus(su)
            tr = [num(v) for v in bracketed(self.c, "Please rate each statement").values()]
            if len(tr) == 12 and all(v is not None for v in tr):
                s["trust"] = trust(tr)
                s["familiar"] = tr[-1]
            us = [num(v) for v in bracketed(self.c, "Please indicate how much you agree").values()]
            if us and all(v is not None for v in us):
                s["usefulness"] = float(np.mean(us))
                s["usefulness_items"] = us
        return s


# ------------------------------------------------------------------ hits and times
@dataclass
class SheetResult:
    sheet: str
    condition: str              # printed | AR | practice
    display: str
    run: str
    errs: List[Tuple[float, float]] = field(default_factory=list)
    found: int = 0
    targets: int = 0
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    target_s: List[float] = field(default_factory=list)


def _cond(c: str) -> str:
    return {"P": "printed", "A": "AR", "S": "AR-SDK", "T": "practice"}.get(c, c)


def _iso(s: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(s[:26]).replace(tzinfo=None) if s else None
    except ValueError:
        return None


def run_times(run_dir: Path) -> Tuple[Optional[datetime], Optional[datetime], List[float]]:
    """Start, end and the seconds per target (from each target's cue to its NEXT press) of a trial run."""
    meta = {}
    try:
        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    per: List[float] = []
    ev = run_dir / "events.csv"
    if ev.exists():
        shown = {}
        with open(ev, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["event"] == "mark_target":
                    shown[int(r["detail"].split(":")[0])] = float(r["unity_s"])
                elif r["event"] == "mark_next" and r["detail"].startswith("tgt_"):
                    i = int(r["detail"][4:6])
                    if i in shown:
                        per.append(float(r["unity_s"]) - shown[i])
    return _iso(meta.get("start_local", "")), _iso(meta.get("end_local", "")), per


def collect_sheets(root: Path, sheets: Sequence[str], as_ar: Sequence[str] = (),
                   participant: Optional[str] = None) -> List[SheetResult]:
    from . import store as St
    trial = St.trials(root)
    latest: Dict[str, dict] = {}
    for r in sorted(St.load_results(root), key=lambda r: r.get("analysed", "")):
        # a scan named for another participant is not this one's, even on the same sheet number (P011-P014 were
        # used by P13 in the pre-campaign and by P01/P02 in the campaign)
        if participant and r.get("file_participant") not in (None, participant):
            continue
        if r.get("kind") == "scan" and r.get("sheet") in sheets and "error" not in r:
            latest[r["sheet"]] = r
    out = []
    for sh in sheets:
        t = St.trial_for(trial, sh, participant)
        cond = "AR" if sh in as_ar else _cond(t.get("condition", "P" if sh.startswith("P") else "A"))
        res = SheetResult(sh, cond, t.get("display", ""), t.get("run", ""))
        r = latest.get(sh)
        if r:
            res.found, res.targets = r.get("found", 0), r.get("targets", 0)
            with open(Path(r["_json"]).with_suffix(".csv"), newline="", encoding="utf-8") as f:
                res.errs = [(float(h["dx_mm"]), float(h["dy_mm"])) for h in csv.DictReader(f) if h["dx_mm"]]
        if res.run:
            for d in (root / "runs").rglob(res.run):
                if d.is_dir() and not St.set_aside(d.relative_to(root) / "x"):
                    res.start, res.end, res.target_s = run_times(d)
                    break
        out.append(res)
    return out


def session_runs(root: Path, day: str, kinds=("pvis", "ptrim", "pcal", "pcheck")) -> List[Tuple[str, datetime, datetime]]:
    """(kind, start, end) of the calibration-page runs of one day (yyyymmdd)."""
    out = []
    from . import store as St
    for d in sorted((root / "runs").rglob(f"{day}_*")):
        k = d.name.split("_")[-1]
        if d.is_dir() and k in kinds and not St.set_aside(d.relative_to(root) / "x"):
            s, e, _ = run_times(d)
            if s and e:
                out.append((k, s, e))
    return out


def stats(errs: List[Tuple[float, float]]) -> Dict[str, float]:
    from . import hits as Hm
    return Hm.stats(errs) if errs else {}


# ------------------------------------------------------------------ PDF
def _fig_png(fig, dpi=200) -> io.BytesIO:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def build_pdf(out: Path, participant: str, sheets: List[SheetResult], cal_runs, forms: Forms, extra: Dict[str, str],
              compare: Optional[str] = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    sc = forms.scores()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=8.4, leading=10.4, spaceAfter=2)
    small = ParagraphStyle("s", parent=body, fontSize=7.4, leading=9)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=14, leading=17, spaceAfter=2, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.5, leading=13, spaceBefore=5, spaceAfter=2,
                        textColor=colors.HexColor("#1f4e79"))
    grid = TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.6), ("LEADING", (0, 0), (-1, -1), 9),
                       ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b0b0")),
                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                       ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)])
    W = A4[0] - 30 * mm
    story = []
    P = lambda t, s=body: story.append(Paragraph(t, s))   # noqa: E731

    ar = [e for s in sheets if s.condition == "AR" for e in s.errs]
    pr = [e for s in sheets if s.condition == "printed" for e in s.errs]
    st_ar, st_pr = stats(ar), stats(pr)
    t_ar = [t for s in sheets if s.condition == "AR" for t in s.target_s]
    t_pr = [t for s in sheets if s.condition == "printed" for t in s.target_s]

    # ---------------- page 1: summary, time
    P(f"EyeLab campaign 0.5 - session report, {participant}", h1)
    P(extra.get("subtitle", ""), small)
    key = [["", "AR overlay", "Printed sheet"],
           ["hits (sheets)", f"{len(ar)} ({sum(s.condition == 'AR' for s in sheets)})",
            f"{len(pr)} ({sum(s.condition == 'printed' for s in sheets)})"],
           ["median error (mm)", f"{st_ar.get('median_mm', float('nan')):.2f}", f"{st_pr.get('median_mm', float('nan')):.2f}"],
           ["R95 (mm)", f"{st_ar.get('r95_mm', float('nan')):.2f}", f"{st_pr.get('r95_mm', float('nan')):.2f}"],
           ["bias x / y (mm)", f"{st_ar.get('bias_x_mm', 0):+.2f} / {st_ar.get('bias_y_mm', 0):+.2f}",
            f"{st_pr.get('bias_x_mm', 0):+.2f} / {st_pr.get('bias_y_mm', 0):+.2f}"],
           ["time per target, median (s)", f"{np.median(t_ar):.1f}" if t_ar else "", f"{np.median(t_pr):.1f}" if t_pr else ""],
           ["raw TLX workload (0-100)", f"{sc.get('tlx_AR_raw', float('nan')):.1f}", f"{sc.get('tlx_printed_raw', float('nan')):.1f}"]]
    t = Table(key, colWidths=[W * 0.40, W * 0.30, W * 0.30])
    t.setStyle(grid)
    story += [Spacer(1, 2), t, Spacer(1, 3)]
    if extra.get("verdict"):
        P("<b>Verdict.</b> " + extra["verdict"])

    P("1. Time taken", h2)
    events = []
    fa, fb, fc = form_time(forms.a), form_time(forms.b), form_time(forms.c)
    if fa:
        events.append(("Form A submitted", fa, None))
    for k, s, e in cal_runs:
        events.append(({"pvis": "Visual test (A40)", "ptrim": "Hand trim (A40)", "pcal": "Calibration (taps)",
                        "pcheck": "Calibration check"}[k], s, e))
    for s in sheets:
        if s.start:
            events.append((f"{s.sheet} ({s.condition})", s.start, s.end))
    if fb:
        events.append(("Form B submitted", fb, None))
    if fc:
        events.append(("Form C submitted", fc, None))
    events.sort(key=lambda x: x[1])
    t0 = events[0][1] if events else None
    rows = [["step", "start", "duration", "since Form A", "s per target (median, max)"]]
    for name, s, e in events:
        sh = next((x for x in sheets if name.startswith(x.sheet)), None)
        per = f"{np.median(sh.target_s):.1f}, {max(sh.target_s):.1f}" if sh and sh.target_s else ""
        rows.append([name, s.strftime("%H:%M:%S"), f"{(e - s).total_seconds() / 60:.1f} min" if e else "",
                     f"{(s - t0).total_seconds() / 60:.1f} min" if t0 else "", per])
    tt = Table(rows, colWidths=[W * 0.30, W * 0.14, W * 0.14, W * 0.16, W * 0.26])
    tt.setStyle(grid)
    story += [tt, Spacer(1, 3)]

    if events:
        fig, ax = plt.subplots(figsize=(7.2, 1.9))
        colr = {"AR": "#2e75b6", "printed": "#7f7f7f", "practice": "#9dc3e6"}
        for i, (name, s, e) in enumerate(events):
            x0 = (s - t0).total_seconds() / 60
            if e:
                c = next((colr.get(x.condition) for x in sheets if name.startswith(x.sheet)), "#70ad47")
                ax.barh(0, (e - s).total_seconds() / 60, left=x0, color=c, edgecolor="white", height=0.6)
                lab = name.split(" (")[0].replace("Visual test", "Vis.").replace("Hand trim", "Trim")
                wide = (e - s).total_seconds() / 60 >= 1.0
                ax.text(x0 + (e - s).total_seconds() / 120, 0 if wide else -0.42, lab, ha="center", va="center",
                        fontsize=6.5, color="white" if wide else "k")
            else:
                ax.axvline(x0, color="#c00000", lw=1)
                ax.text(x0 + 0.15, 0.5, name.replace(" submitted", ""), ha="left", fontsize=6.5, color="#c00000")
        ax.set_yticks([])
        ax.set_xlabel("minutes since Form A was submitted", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.set_ylim(-0.6, 0.7)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        story.append(Image(_fig_png(fig), width=W, height=W * 1.9 / 7.2 * 0.95))
    if extra.get("time_note"):
        P(extra["time_note"])

    # ---------------- hits table and scatter
    P("2. Hits (flatbed scans, 600 dpi, reviewed)", h2)
    rows = [["sheet", "condition", "display", "found", "median (mm)", "R95 (mm)", "bias x / y (mm)", "max (mm)"]]
    for s in sheets:
        st = stats(s.errs)
        rows.append([s.sheet, s.condition, s.display, f"{s.found}/{s.targets}",
                     f"{st.get('median_mm', 0):.2f}", f"{st.get('r95_mm', 0):.2f}",
                     f"{st.get('bias_x_mm', 0):+.2f} / {st.get('bias_y_mm', 0):+.2f}", f"{st.get('max_mm', 0):.2f}"])
    ht = Table(rows, colWidths=[W * x for x in (0.10, 0.12, 0.12, 0.09, 0.13, 0.11, 0.21, 0.12)])
    ht.setStyle(grid)
    story += [ht, Spacer(1, 3)]
    if compare:
        P(compare)
    story.append(PageBreak())

    # ---------------- page 2: scatter + questionnaires
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    for lab, e, c, m in (("printed", pr, "#7f7f7f", "s"), ("AR", ar, "#2e75b6", "o")):
        if e:
            a_ = np.array(e)
            ax.scatter(a_[:, 0], a_[:, 1], s=14, c=c, marker=m, label=f"{lab} (n={len(e)})", alpha=0.85)
            r95 = stats(e).get("r95_mm", 0)
            ax.add_patch(matplotlib.patches.Circle((0, 0), r95, fill=False, ls="--", color=c, lw=0.8))
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    lim = max(6.0, max((abs(v) for e in ar + pr for v in e), default=6) + 0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("dx on the sheet (mm)", fontsize=7)
    ax.set_ylabel("dy (mm)", fontsize=7)
    ax.set_title("hit - target (dashed: R95)", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6.3, loc="upper left")
    ax = axs[1]
    labels = [s.sheet for s in sheets]
    data = [[np.hypot(*e) for e in s.errs] for s in sheets]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55)
    for patch, s in zip(bp["boxes"], sheets):
        patch.set_facecolor({"AR": "#9dc3e6", "printed": "#d9d9d9"}.get(s.condition, "#e2f0d9"))
    for i, d in enumerate(data):
        ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, s=6, c="k")
    ax.set_ylabel("radial error (mm)", fontsize=7)
    ax.set_title("per sheet, in the order hit (blue: AR, grey: printed)", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    story.append(Image(_fig_png(fig), width=W, height=W * 2.9 / 7.2))

    P("3. Questionnaires", h2)
    q = []
    if "tlx_AR" in sc and "tlx_printed" in sc:
        q.append(["NASA-TLX (0-100)", "printed", "AR"])
        for k in TLX_SCALES:
            q.append([k + (" (0 = perfect)" if k == "Performance" else ""), f"{sc['tlx_printed'][k]:.0f}", f"{sc['tlx_AR'][k]:.0f}"])
        q.append(["raw TLX", f"{sc['tlx_printed_raw']:.1f}", f"{sc['tlx_AR_raw']:.1f}"])
        for lab, start in (("ease (1-7)", "Overall, how difficult"), ("own error", "On average, how far"),
                           ("confidence (1-5)", "How confident")):
            q.append([lab, _pick(forms.b, start, "(printed)"), _pick(forms.b, start, "(AR)")])
    q2 = [["scale", "score", "range / note"]]
    if "sus" in sc:
        q2.append(["SUS (usability)", f"{sc['sus']:.1f}", "0-100; 68 = average"])
    if "trust" in sc:
        q2.append(["Trust in automation (Jian)", f"{sc['trust']:.2f}", "1-7, distrust items reversed"])
    if "usefulness" in sc:
        q2.append(["Usefulness (5 items)", f"{sc['usefulness']:.1f}", ", ".join(f"{v:.0f}" for v in sc["usefulness_items"])])
    if "ati" in sc:
        q2.append(["ATI (affinity for technology)", f"{sc['ati']:.2f}", "1-6"])
    if "ssq_before" in sc and "ssq_after" in sc:
        q2.append(["SSQ total before / after", f"{sc['ssq_before']['Total']:.1f} / {sc['ssq_after']['Total']:.1f}",
                   f"oculomotor {sc['ssq_before']['O']:.1f} / {sc['ssq_after']['O']:.1f}"])
    t1 = Table(q, colWidths=[W * 0.25, W * 0.11, W * 0.11]) if q else Spacer(1, 1)
    t2 = Table(q2, colWidths=[W * 0.21, W * 0.09, W * 0.21])
    for x in (t1, t2):
        if isinstance(x, Table):
            x.setStyle(grid)
    two = Table([[t1, t2]], colWidths=[W * 0.48, W * 0.52])
    two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [two, Spacer(1, 3)]
    ov = sc.get("overlay") or {}
    if ov:
        P("<b>Overlay statements</b> (1 strongly disagree - 7 strongly agree): " +
          "; ".join(f"{k.rstrip('.')} <b>{v:.0f}</b>" for k, v in ov.items() if v is not None) + ".", small)
    opens = []
    for lab, f_, start in (("Double image", forms.b, "Did you ever see two"), ("Aiming eye", forms.b, "Which eye"),
                           ("Strategy", forms.b, "Did you use any strategy"), ("Overlay problem", forms.b, "Anything about the overlay"),
                           ("Prefers", forms.c, "Which method would you prefer"), ("More accurate", forms.c, "With which method do you think you were more accurate"),
                           ("Faster", forms.c, "With which method do you think you were faster"), ("Standing/sitting", forms.c, "Would you rather"),
                           ("Biggest problem", forms.c, "What was the biggest problem"), ("Change first", forms.c, "What would you change first"),
                           ("Where to use", forms.c, "Where would you use"), ("Posture", forms.b, "Posture"),
                           ("Hitting angle", forms.b, "Hitting angle"), ("Free hand", forms.b, "Non-hitting hand")):
        v = col(f_, start)
        if v:
            opens.append(f"<b>{lab}:</b> {v}")
    if opens:
        P(" &nbsp;|&nbsp; ".join(opens), small)
    if extra.get("notes"):
        P("4. Notes and caveats", h2)
        for n in extra["notes"]:
            P("- " + n, small)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=12 * mm,
                            bottomMargin=12 * mm, title=f"EyeLab session report {participant}", author="EyeLab")
    doc.build(story)
    return out


def make(root: Path, participant: str, sheets: Optional[Sequence[str]] = None, as_ar: Sequence[str] = (),
         out: Optional[Path] = None, extra: Optional[Dict[str, object]] = None, compare: Optional[str] = None) -> Path:
    """Collect and build: the sheets default to Form B's "Sheet IDs used"; the day is the first sheet's run day."""
    root = Path(root)
    qdir = root / "questionnaires" if (root / "questionnaires").is_dir() else root / "forms"
    forms = Forms(*(read_form(qdir / f"form_{x}.csv", participant) for x in "abc"))
    if not sheets:
        sheets = [s.strip() for s in re.split(r"[,; ]+", col(forms.b, "Sheet IDs used")) if s.strip()]
    if not sheets:
        raise SystemExit("no sheets: pass --sheets or fill Form B's 'Sheet IDs used'")
    res = collect_sheets(root, sheets, as_ar, participant)
    day = next((s.run[:8] for s in res if s.run), datetime.now().strftime("%Y%m%d"))
    cal = session_runs(root, day)
    first = min((s.start for s in res if s.start), default=None)
    cal = [c for c in cal if not first or c[1] <= first]
    # only the calibration runs of this session: those after the last sheet of an earlier participant are kept
    if forms.a and form_time(forms.a):
        cal = [c for c in cal if c[1] >= form_time(forms.a)]
    extra = dict(extra or {})
    extra.setdefault("subtitle", f"{day[6:]}/{day[4:6]}/{day[:4]}; sheets {', '.join(sheets)}; "
                                 f"AR display: {col(forms.b, 'AR display used')}; posture: {col(forms.b, 'Posture')}")
    out = Path(out) if out else root / "reports" / f"{participant}_{day}_report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    return build_pdf(out, participant, res, cal, forms, extra, compare)


def _pick(form, start: str, tag: str) -> str:
    if not form:
        return ""
    for k, v in form.items():
        if k.startswith(start) and k.endswith(tag):
            return v
    return ""
