"""The campaign session as a vertical flow chart with times (T7.0 §14.17): python -m campaign flow."""
from __future__ import annotations

from pathlib import Path

# (typical, worst) minutes per step; T7.0 §14.17 holds the basis of each number
STEPS = {
    "welcome": (2, 3), "formA": (8, 10), "id": (1.5, 2), "visual": (1, 1.5), "fix": (0, 6.5),
    "T": (1.5, 2), "sheet1": (2.5, 4), "swap1": (1.5, 2), "sheet2": (2.5, 4), "swap2": (1.5, 2),
    "formBC": (9, 11), "reset": (3, 4),
}
PARTICIPANT = [k for k in STEPS if k != "reset"]

COL = {"surface": "#3b6fb6", "xreal": "#c8702a", "table": "#3f8f5a", "exp": "#6b6b6b"}
FILL = {"surface": "#e3ecf8", "xreal": "#fbeadb", "table": "#e1f1e6", "exp": "#ececec"}


def totals():
    typ = sum(STEPS[k][0] for k in PARTICIPANT)
    worst = sum(STEPS[k][1] for k in PARTICIPANT)
    return typ, worst, typ + STEPS["reset"][0], worst + STEPS["reset"][1]


def fmt(m: float) -> str:
    return f"{m:g}"


def draw(out: Path, dpi: int = 200) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

    W, H = 10.0, 21.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 210)
    ax.axis("off")
    cx, bw = 46, 50          # box column centre and width

    def box(y, h, kind, title, sub="", key=None, x=cx, w=bw):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    fc=FILL[kind], ec=COL[kind], lw=1.8))
        ax.text(x, y + (1.6 if sub else 0), title, ha="center", va="center", fontsize=12.5, weight="bold", color="#222")
        if sub:
            ax.text(x, y - 2.2, sub, ha="center", va="center", fontsize=9.5, color="#333", linespacing=1.25)
        if key:
            t, wst = STEPS[key]
            ax.text(x + w / 2 + 2.5, y, f"{fmt(t)} / {fmt(wst)} min", ha="left", va="center", fontsize=11,
                    color=COL[kind], weight="bold")

    def diamond(y, kind, title, w=26, h=9):
        ax.add_patch(Polygon([(cx, y + h / 2), (cx + w / 2, y), (cx, y - h / 2), (cx - w / 2, y)], closed=True,
                             fc="white", ec=COL[kind], lw=1.8))
        ax.text(cx, y, title, ha="center", va="center", fontsize=11.5, weight="bold", color="#222")

    def arrow(p, q, text="", conn="arc3", color="#444", tx=None):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.5, color=color,
                                     connectionstyle=conn, shrinkA=2, shrinkB=2))
        if text:
            x, y = tx if tx else ((p[0] + q[0]) / 2 + 1, (p[1] + q[1]) / 2)
            ax.text(x, y, text, fontsize=10, color=color, weight="bold", va="center")

    # title
    typ, worst, styp, sworst = totals()
    ax.text(50, 206, "EyeLab campaign: one participant", ha="center", fontsize=19, weight="bold", color="#222")
    ax.text(50, 202, f"typical {fmt(typ)} min, worst case {fmt(worst)} min: promise 50 min, book 55-min slots",
            ha="center", fontsize=11.5, color="#444")

    # phase bands
    def band(y0, y1, label):
        ax.add_patch(FancyBboxPatch((3, y0), 94, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc="#fafafa", ec="#d4d4d4", lw=1))
        ax.text(5, y1 - 2.3, label, fontsize=10.5, color="#777", weight="bold", va="top")

    band(165, 198, "1  INITIALIZATION")
    band(118, 163, "2  VISUAL TEST AND CALIBRATION")
    band(48, 116, "3  SHEETS")
    band(5.5, 46, "4  WRAP-UP AND RESET")

    y = {"welcome": 190, "formA": 180, "id": 170, "visual": 154, "dec": 141, "fix": 127,
         "T": 106, "sel": 93, "sheet": 82, "swap": 70, "quit": 58, "formBC": 36, "reset": 21}
    box(y["welcome"], 6, "surface", "Welcome, information, consent", key="welcome")
    box(y["formA"], 7, "surface", "Form A  (Surface)", "about you, vision, XR and EMA experience,\nMiles test, IPD, SSQ before", key="formA")
    box(y["id"], 7, "xreal", "Glasses on, ID on the Beam Pro", "standing or sitting: chosen now, kept all session", key="id")
    box(y["visual"], 7, "xreal", "Visual test on A40  (upright)", "pooled model (SDK if no pool): crosshairs on the corners?", key="visual")
    diamond(y["dec"], "xreal", "within 5 mm?")
    # fixes side by side
    box(y["fix"], 8, "xreal", "Calibrate on C40", "centre tap, 16 taps,\nthen check on 9 points", x=33, w=27)
    box(y["fix"], 8, "xreal", "Manual: trim", "per-eye shift, size,\nturn on the pool", x=63, w=25)
    ax.text(78, y["fix"], f"0 / {fmt(STEPS['fix'][1])} min", ha="left", va="center", fontsize=11,
            color=COL["xreal"], weight="bold")
    box(y["T"], 7, "table", "T: practice sheet  (AR, 6 targets)", "sheets flat on the table, mock hammer", key="T")
    box(y["sel"], 6, "table", "Select sheet:  P or M", "odd ID: P first   even ID: M first")
    box(y["sheet"], 7, "table", "Hit the 12 targets", "P printed crosshairs  /  M AR crosshairs", key="sheet1")
    box(y["swap"], 7, "exp", "Sheet swap", "dent check, 6 workload scales said aloud", key="swap1")
    diamond(y["quit"], "table", "both done?", w=24)
    box(y["formBC"], 10, "surface", "Form B + C  (Surface, glasses off)",
        "P and M side by side, overlay (M), SSQ after,\nusability, trust, usefulness, comments\n"
        "experimenter: posture, hitting angle, free hand, calibration", key="formBC")
    box(y["reset"], 7, "exp", "Reset  (experimenter)", "ink the dents, file the sheets, new T / P / M", key="reset")

    # arrows down the spine
    seq = [("welcome", 3, "formA", 3.5), ("formA", 3.5, "id", 3.5), ("id", 3.5, "visual", 3.5),
           ("visual", 3.5, "dec", 4.5), ("T", 3.5, "sel", 3), ("sel", 3, "sheet", 3.5), ("sheet", 3.5, "swap", 3.5),
           ("swap", 3.5, "quit", 4.5), ("quit", 4.5, "formBC", 5), ("formBC", 5, "reset", 3.5)]
    for a, ha_, b, hb in seq:
        arrow((cx, y[a] - ha_ - 0.4), (cx, y[b] + hb + 0.4),
              "yes" if a == "quit" else "")
    # decision branches
    arrow((cx - 13, y["dec"]), (14, y["dec"]), conn="arc3")
    ax.plot([14, 14], [y["dec"], y["T"]], color="#3f8f5a", lw=1.5)
    arrow((14, y["T"]), (cx - bw / 2 - 0.5, y["T"]), color="#3f8f5a")
    ax.text(15, y["dec"] + 1.6, "OK", fontsize=10.5, color="#3f8f5a", weight="bold")
    arrow((cx, y["dec"] - 4.5), (33, y["fix"] + 4.4), "calibrate", color="#c8702a", tx=(22, 135))
    arrow((cx, y["dec"] - 4.5), (63, y["fix"] + 4.4), "manual", color="#c8702a", tx=(58, 135))
    arrow((33, y["fix"] - 4.4), (cx - 4, y["T"] + 3.9), color="#c8702a")
    arrow((63, y["fix"] - 4.4), (cx + 4, y["T"] + 3.9), color="#c8702a")
    # loop: not both done -> select sheet
    ax.plot([cx + 12, 84], [y["quit"], y["quit"]], color="#3f8f5a", lw=1.5)
    ax.plot([84, 84], [y["quit"], y["sel"]], color="#3f8f5a", lw=1.5)
    arrow((84, y["sel"]), (cx + bw / 2 + 0.5, y["sel"]), color="#3f8f5a")
    ax.text(85.5, (y["quit"] + y["sel"]) / 2, "no:\nthe other\nsheet", fontsize=10, color="#3f8f5a",
            weight="bold", va="center")
    ax.text(cx + bw / 2 + 2.5, y["sheet"] - 4.2, "x 2 sheets", fontsize=9.5, color="#3f8f5a", style="italic")
    # next participant
    ax.plot([cx - bw / 2 - 0.5, 1.5], [y["reset"], y["reset"]], color="#888", lw=1.5, ls="--")
    ax.plot([1.5, 1.5], [y["reset"], y["id"]], color="#888", lw=1.5, ls="--")
    arrow((1.5, y["id"]), (cx - bw / 2 - 0.5, y["id"]), color="#888")
    ax.text(7, 60, "next participant:\nForm A, then ask ID", fontsize=9.5, color="#888", rotation=90, va="center")

    # time totals strip
    ax.text(50, 12, f"participant {fmt(typ)} / {fmt(worst)} min      slot with reset {fmt(styp)} / {fmt(sworst)} min",
            ha="center", fontsize=11.5, weight="bold", color="#222")
    ax.text(50, 8.5, "times: typical / worst case.  Measured in the pre-campaign: calibration with trim 286 s, "
            "P sheet (mock hammer) 161 s, T sheet 65-108 s", ha="center", fontsize=9, color="#555")
    for i, (k, lab) in enumerate([("surface", "Surface"), ("xreal", "XREAL glasses"), ("table", "table, hammer"),
                                   ("exp", "experimenter")]):
        x0 = 18 + i * 18
        ax.add_patch(FancyBboxPatch((x0, 1.0), 3, 2, boxstyle="round,pad=0.2", fc=FILL[k], ec=COL[k], lw=1.5))
        ax.text(x0 + 4.2, 2.0, lab, fontsize=9.5, va="center", color="#333")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out
