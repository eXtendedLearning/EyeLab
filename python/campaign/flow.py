"""The campaign session as a vertical flow chart with times (T7.0 §14.17): python -m campaign flow."""
from __future__ import annotations

from pathlib import Path

# (typical, worst) minutes per step; T7.0 §14.17 holds the basis of each number
SHEET = (2.5, 4.0)      # one 12-target sheet: P011 with the mock hammer 161 s, +1 min worst for lock losses on M
SWAP = (0.75, 1.0)      # sheet off, next sheet on, dent check
STEPS = {
    "welcome": (2, 3), "formA": (8, 10), "id": (1.5, 2), "visual": (1, 1.5), "fix": (0, 6.5), "T": (1.5, 2),
    "sheets5": (5 * SHEET[0], 5 * SHEET[1]), "swaps": (4 * SWAP[0], 4 * SWAP[1]),
    "liveP": (1.5, 2), "liveM": (3, 4), "ssq": (1.5, 2), "bye": (0.5, 1),
    "M4": (SHEET[0] + SWAP[0], SHEET[1] + SWAP[1]),
    "reset": (3, 4),
}
CORE = ["welcome", "formA", "id", "visual", "fix", "T", "sheets5", "swaps", "liveP", "liveM", "ssq", "bye"]
PROMISE = 60            # minutes told to the participant
SLOT = 65               # minutes booked


def totals():
    """(typical with M4, worst without M4, worst with M4, the latest clock at which M4 may still start)."""
    typ = sum(STEPS[k][0] for k in CORE) + STEPS["M4"][0]
    worst = sum(STEPS[k][1] for k in CORE)
    worst_m4 = worst + STEPS["M4"][1]
    # M4 is decided after the fifth sheet; what is left then, with M4: M4 and its swap, the live M questions, SSQ, goodbye
    left_with_m4 = STEPS["M4"][1] + STEPS["liveM"][1] + STEPS["ssq"][1] + STEPS["bye"][1]
    return typ, worst, worst_m4, PROMISE - left_with_m4


def fmt(m: float) -> str:
    return f"{m:g}"


def draw(out: Path, dpi: int = 200) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

    COL = {"surface": "#3b6fb6", "xreal": "#c8702a", "table": "#3f8f5a", "exp": "#6b6b6b", "mail": "#7a4fa3"}
    FILL = {"surface": "#e3ecf8", "xreal": "#fbeadb", "table": "#e1f1e6", "exp": "#ececec", "mail": "#efe6f7"}
    fig = plt.figure(figsize=(10.0, 23.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 230)
    ax.axis("off")
    cx, bw = 46, 50

    def times(key):
        t, w = STEPS[key]
        return f"{fmt(t)} / {fmt(w)} min"

    def box(y, h, kind, title, sub="", key=None, x=cx, w=bw, tlabel=None):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    fc=FILL[kind], ec=COL[kind], lw=1.8))
        ax.text(x, y + (1.6 if sub else 0), title, ha="center", va="center", fontsize=12.5, weight="bold", color="#222")
        if sub:
            ax.text(x, y - 2.2, sub, ha="center", va="center", fontsize=9.5, color="#333", linespacing=1.25)
        lab = tlabel or (times(key) if key else None)
        if lab:
            ax.text(x + w / 2 + 2.5, y, lab, ha="left", va="center", fontsize=11, color=COL[kind], weight="bold")

    def diamond(y, kind, title, w=26, h=9):
        ax.add_patch(Polygon([(cx, y + h / 2), (cx + w / 2, y), (cx, y - h / 2), (cx - w / 2, y)], closed=True,
                             fc="white", ec=COL[kind], lw=1.8))
        ax.text(cx, y, title, ha="center", va="center", fontsize=11, weight="bold", color="#222", linespacing=1.15)

    def arrow(p, q, text="", color="#444", tx=None):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.5, color=color,
                                     shrinkA=2, shrinkB=2))
        if text:
            x, y = tx if tx else ((p[0] + q[0]) / 2 + 1, (p[1] + q[1]) / 2)
            ax.text(x, y, text, fontsize=10, color=color, weight="bold", va="center")

    def band(y0, y1, label):
        ax.add_patch(FancyBboxPatch((3, y0), 94, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc="#fafafa", ec="#d4d4d4", lw=1))
        ax.text(5, y1 - 2.3, label, fontsize=10.5, color="#777", weight="bold", va="top")

    typ, worst, worst_m4, cut = totals()
    ax.text(50, 226, "EyeLab campaign: one participant", ha="center", fontsize=19, weight="bold", color="#222")
    ax.text(50, 222, f"typical about {round(typ)} min, worst case {fmt(worst)} min:  promise {PROMISE} min, book {SLOT}-min slots",
            ha="center", fontsize=11.5, color="#444")

    band(186, 218, "1  INITIALIZATION")
    band(139, 184, "2  VISUAL TEST AND CALIBRATION")
    band(52, 137, "3  SHEETS  (glasses on)")
    band(5.5, 50, "4  WRAP-UP AND RESET")

    y = {"welcome": 210, "formA": 200, "id": 190, "visual": 175, "dec": 162, "fix": 148,
         "T": 127, "sel": 115, "sheet": 104, "swap": 93, "m4": 79, "liveM": 63,
         "ssq": 41.5, "mail": 30.5, "reset": 19.5}
    box(y["welcome"], 6, "surface", "Welcome, information, consent", key="welcome")
    box(y["formA"], 7, "surface", "Form A  (Surface)", "about you, vision, XR and EMA experience,\nMiles test, IPD, SSQ before", key="formA")
    box(y["id"], 7, "xreal", "Glasses on, ID on the Beam Pro", "standing or sitting: chosen now, kept all session", key="id")
    box(y["visual"], 7, "xreal", "VISUAL TEST on A40  (upright)", "the participant's AR display: crosshairs on the corners?", key="visual")
    diamond(y["dec"], "xreal", "within 5 mm?")
    box(y["fix"], 8, "xreal", "NEW CALIBRATION on C40", "centre tap, 16 taps, trim,\nthen check on 9 points", x=31, w=29)
    box(y["fix"], 8, "xreal", "TRIM on A40", "per eye: shift, size, turn,\nyaw, pitch", x=63, w=25)
    ax.text(78, y["fix"], f"0 / {fmt(STEPS['fix'][1])} min", ha="left", va="center", fontsize=11, color=COL["xreal"], weight="bold")
    box(y["T"], 7, "table", "T: practice sheet  (AR, 6 targets)", "sheets flat on the table, mock hammer", key="T")
    box(y["sel"], 7.5, "table", "Next sheet", "odd ID:  P1 M1 M2 P2 M3 (M4)\neven ID: M1 P1 M2 P2 M3 (M4)")
    box(y["sheet"], 7, "table", "Hit the 12 targets",
        f"P printed / M AR crosshairs:  {fmt(SHEET[0])} / {fmt(SHEET[1])} min each")
    box(y["swap"], 8, "exp", f"Sheet swap  ({fmt(SWAP[0])} / {fmt(SWAP[1])} min)",
        f"dent check; after P2: Form B for P, asked aloud ({fmt(STEPS['liveP'][0])} / {fmt(STEPS['liveP'][1])} min)\n"
        "workload, ease, own accuracy, confidence")
    diamond(y["m4"], "table", f"5 done: clock\nunder {fmt(cut)} min?", w=30, h=11)
    box(y["liveM"], 8, "exp", "Form B for M, asked aloud", "workload, ease, own accuracy, confidence,\noverlay statements, strategy",
        key="liveM")
    box(y["ssq"], 7, "surface", "Glasses off: SSQ after  (Surface)",
        "experimenter: posture, hitting angle, free hand,\ncalibration used, dents", key="ssq")
    box(y["mail"], 7, "mail", "Goodbye: Form C link by e-mail", "usability, trust, usefulness, comments:\nwithin 30 min - 1 h, at their desk", key="bye")
    box(y["reset"], 7, "exp", "Reset  (experimenter)", "ink the dents, file the sheets, new T / P / M", key="reset")

    seq = [("welcome", 3, "formA", 3.5), ("formA", 3.5, "id", 3.5), ("id", 3.5, "visual", 3.5),
           ("visual", 3.5, "dec", 4.5), ("T", 3.5, "sel", 3), ("sel", 3, "sheet", 3.5), ("sheet", 3.5, "swap", 4),
           ("liveM", 4, "ssq", 3.5), ("ssq", 3.5, "mail", 3.5), ("mail", 3.5, "reset", 3.5)]
    for a, ha_, b, hb in seq:
        arrow((cx, y[a] - ha_ - 0.4), (cx, y[b] + hb + 0.4))
    # visual test branches
    arrow((cx - 13, y["dec"]), (13, y["dec"]))
    ax.plot([13, 13], [y["dec"], y["T"]], color=COL["table"], lw=1.5)
    arrow((13, y["T"]), (cx - bw / 2 - 0.5, y["T"]), color=COL["table"])
    ax.text(14, y["dec"] + 1.6, "OK", fontsize=10.5, color=COL["table"], weight="bold")
    arrow((cx, y["dec"] - 4.5), (31, y["fix"] + 4.4), "calibrate", color=COL["xreal"], tx=(20, 156))
    arrow((cx, y["dec"] - 4.5), (63, y["fix"] + 4.4), "trim", color=COL["xreal"], tx=(58, 156))
    arrow((31, y["fix"] - 4.4), (cx - 4, y["T"] + 3.9), color=COL["xreal"])
    arrow((63, y["fix"] - 4.4), (cx + 4, y["T"] + 3.9), color=COL["xreal"])
    # sheet loop: after the swap, fewer than 5 sheets -> next sheet
    ax.plot([cx + bw / 2 + 0.5, 84], [y["swap"] - 2.5, y["swap"] - 2.5], color=COL["table"], lw=1.5)
    ax.plot([84, 84], [y["swap"] - 2.5, y["sel"]], color=COL["table"], lw=1.5)
    arrow((84, y["sel"]), (cx + bw / 2 + 0.5, y["sel"]), color=COL["table"])
    ax.text(85.5, (y["swap"] + y["sel"]) / 2, "fewer\nthan 5\nsheets", fontsize=9.5, color=COL["table"], weight="bold", va="center")
    arrow((cx, y["swap"] - 4.4), (cx, y["m4"] + 5.9), "5 sheets", tx=(cx + 1.5, 86.5))
    # M4 or not
    ax.plot([cx + 15, 77], [y["m4"], y["m4"]], color=COL["table"], lw=1.5)
    ax.plot([77, 77], [y["m4"], y["sel"] - 2], color=COL["table"], lw=1.5)
    arrow((77, y["sel"] - 2), (cx + bw / 2 + 0.5, y["sel"] - 2), color=COL["table"])
    ax.text(61, y["m4"] - 2.6, f"yes: M4 ({fmt(STEPS['M4'][0])} / {fmt(STEPS['M4'][1])} min)", fontsize=10, color=COL["table"], weight="bold")
    arrow((cx, y["m4"] - 5.5), (cx, y["liveM"] + 4.4), "no, or M4 done", tx=(cx + 1.5, 70.5))
    # next participant
    ax.plot([cx - bw / 2 - 0.5, 1.5], [y["reset"], y["reset"]], color="#888", lw=1.5, ls="--")
    ax.plot([1.5, 1.5], [y["reset"], y["welcome"]], color="#888", lw=1.5, ls="--")
    arrow((1.5, y["welcome"]), (cx - bw / 2 - 0.5, y["welcome"]), color="#888")
    ax.text(7, 70, "next participant", fontsize=9.5, color="#888", rotation=90, va="center")

    ax.text(50, 12.0, f"participant: typical about {round(typ)} min (with M4), worst {fmt(worst)} min (M4 only if the clock allows)",
            ha="center", fontsize=11, weight="bold", color="#222")
    ax.text(50, 8.5, "times: typical / worst case.  Measured in the pre-campaign: calibration with trim 286 s, "
            "P sheet (mock hammer) 161 s, T sheet 65-108 s", ha="center", fontsize=9, color="#555")
    for i, (k, lab) in enumerate([("surface", "Surface"), ("xreal", "XREAL glasses"), ("table", "table, hammer"),
                                   ("exp", "experimenter"), ("mail", "e-mail")]):
        x0 = 8 + i * 18
        ax.add_patch(FancyBboxPatch((x0, 1.0), 3, 2, boxstyle="round,pad=0.2", fc=FILL[k], ec=COL[k], lw=1.5))
        ax.text(x0 + 4.2, 2.0, lab, fontsize=9.5, va="center", color="#333")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out
