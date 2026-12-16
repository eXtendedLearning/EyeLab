"""The campaign data folder (T7.0 §4.2): one place for scans, photos and Beam Pro runs, analysed as they arrive.

Layout under the root (``$EYELAB_CAMPAIGN_DATA``, else ``python/campaign_runs/``, gitignored; ``data_root``)::

    scans/            flatbed scans of used sheets: PNG or TIFF, 600 dpi, greyscale (final numbers)
    photos/           phone or Beam Pro camera photos of used sheets (live estimate); optional photos/camera.yaml
                      (camera_matrix, dist_coeffs) undistorts them first
    runs/             Beam Pro run folders as pulled (…/BeamProRuns/<run>/); a campaign trial's review-look Eye frames
                      give the Eye estimate of its sheet
    sheets_used.csv   pulled from files/campaign/ on the Beam Pro (optional: run.json carries the same row)
    results/          written here: per source a .json summary, a .csv of hits and a _check.jpg
    _old/             set aside (the pre-campaign): any folder whose name starts with "_", at any level, is ignored

The sheet of an image is read from its sheet-ID marker; a sheet in the file name (``P01_021226_M41``) is only a
cross-check. The participant and the date come from the file name or its folders (``parse_name``).
Nothing here depends on tkinter (``campaign.gui`` is a thin view on it).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data_root import default_root as _default_root

DEFAULT_ROOT = _default_root()
SUBDIRS = ("scans", "photos", "runs", "results")
IMAGE_EXT = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".pgm"}
REFUSED_EXT = {".pdf": "PDF: save the scan as PNG or TIFF (lossless) instead",
               ".heic": "HEIC: set the phone to save JPEG, or convert to PNG"}
SHEET_RE = re.compile(r"(?<![A-Za-z0-9])([MPT]\d{3})(?![0-9])")
EYE_FRAMES_MAX = 10   # review-look frames analysed per trial (evenly spread, most markers first)
EYE_CAMERA = Path(__file__).resolve().parent.parent / "config" / "cameras" / "beampro_eye.json"
# Above this the Eye cannot see a 1 mm pen dot: the first real review looks (2026-11-26, sheet at about 48 cm) were at
# 0.67-0.77 mm/px and found 0-1 of 12 dots. The synthetic Eye test holds to 0.6 mm at 0.45 mm/px; a review look at
# about 20 cm (sheet filling the frame) gives about 0.3 mm/px.
EYE_MAX_MM_PER_PX = 0.45
SCHEMA = "eyelab.campaign.result/1"
FILE_SETTLE_S = 2.0    # a file that arrived more recently may still be being written
RUN_SETTLE_S = 10.0    # a run folder is pulled file by file (live.csv can arrive before its frames)
RETRY_S = 300.0        # a failed analysis is tried again after this (the source may have been incomplete)


def _stamp(p: Path) -> float:
    """When the file or folder arrived here: adb pull and copy keep the device's mtime, ctime is local."""
    s = p.stat()
    return max(s.st_mtime, s.st_ctime)


@dataclass
class Source:
    key: str            # path relative to the root, forward slashes (unique id)
    kind: str           # scan | photo | eye
    path: Path          # image, or the run folder for kind eye
    mtime: float        # local arrival: newest of mtime and ctime (adb pull and copies keep the old mtime)
    sheet_hint: Optional[str] = None
    refused: Optional[str] = None
    version: str = ""   # changes whenever the source does (for a run: arrival and the number of saved frames)
    participant: Optional[str] = None   # from the file name or a folder (scans, photos), see parse_name
    date: Optional[str] = None          # ISO date from the file name or a folder

    @property
    def settle_s(self) -> float:
        return RUN_SETTLE_S if self.kind == "eye" else FILE_SETTLE_S


def ensure_layout(root: Path) -> Path:
    root = Path(root)
    for d in SUBDIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    readme = root / "README.txt"
    if not readme.exists():
        readme.write_text("EyeLab campaign 0.5 data folder, watched by campaign.bat. Layout under the root "
                          + __doc__.split("Layout under the root", 1)[1].split("Nothing here", 1)[0].strip() + "\n",
                          encoding="utf-8")
    return root


_PART_RE = re.compile(r"^P(\d{2})$")
_SHEET_TOKEN_RE = re.compile(r"^([MPT])(\d{2,3})$")
_DATE_RE = re.compile(r"^(\d{2})(\d{2})(\d{2})$")


def parse_name(path: Path, root: Path) -> Dict[str, Optional[str]]:
    """Participant, date and sheet written in a scan's name or its folders, each None if absent.

    The campaign names a scan P<participant>_<sheet> (P01_M41) or P<participant>_<DDMMYY>[_n] (P01_111226_3); a
    folder named P01 or 111226 counts too. Only the participant and the date come from the name: the sheet is read
    from the printed ID marker, and a sheet in the name is a cross-check (hits.analyse reports a disagreement)."""
    rel = Path(path).relative_to(root)
    stem_tokens = [t for t in re.split(r"[_\-\s.()]+", rel.stem) if t]
    out: Dict[str, Optional[str]] = {"participant": None, "date": None, "sheet": None}
    rest = stem_tokens
    if len(stem_tokens) >= 2 and _PART_RE.match(stem_tokens[0]):
        out["participant"], rest = stem_tokens[0], stem_tokens[1:]
    for t in rest:
        m = _SHEET_TOKEN_RE.match(t)
        if m and out["sheet"] is None:
            out["sheet"] = f"{m.group(1)}{int(m.group(2)):03d}"
        elif _DATE_RE.match(t) and out["date"] is None:
            out["date"] = _iso_date(t)
    for folder in reversed(rel.parts[:-1]):   # nearest folder first
        if out["participant"] is None and _PART_RE.match(folder):
            out["participant"] = folder
        elif out["date"] is None and _DATE_RE.match(folder):
            out["date"] = _iso_date(folder)
    if out["sheet"] is None:
        found = SHEET_RE.findall(rel.as_posix())
        out["sheet"] = found[-1] if found else None
    return out


def _iso_date(ddmmyy: str) -> str:
    """DDMMYY as written on the campaign folders (111226 = 11 Dec 2026) to 2026-12-11; kept as is if not a date."""
    d, m, y = int(ddmmyy[:2]), int(ddmmyy[2:4]), int(ddmmyy[4:])
    return f"20{y:02d}-{m:02d}-{d:02d}" if 1 <= d <= 31 and 1 <= m <= 12 else ddmmyy


def _result_stem(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", key)


def read_run_meta(run_dir: Path) -> Dict[str, str]:
    p = run_dir / "run.json"
    if not p.exists():
        return {}
    try:
        return {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in
                json.loads(p.read_text(encoding="utf-8")).items()}
    except (ValueError, OSError):
        return {}


def _run_sheet(meta: Dict[str, str]) -> Optional[str]:
    m = SHEET_RE.search(meta.get("campaign_sheet", ""))
    return m.group(1) if m else None


def set_aside(rel: Path) -> bool:
    """A path under a folder whose name starts with "_" (``_old``): out of the campaign's scope."""
    return any(part.startswith("_") for part in Path(rel).parts[:-1])


def _find(base: Path, name: str) -> List[Path]:
    """Files called ``name`` under ``base``, not descending into frames/ (thousands of Eye frames per run) nor into
    set-aside folders ("_old")."""
    import os
    out = []
    for d, dirs, files in os.walk(base):
        dirs[:] = [x for x in dirs if x != "frames" and not x.startswith("_")]
        if name in files:
            out.append(Path(d) / name)
    return out


def discover(root: Path) -> List[Source]:
    """Every source under scans/, photos/ and runs/ (campaign trials only)."""
    root = Path(root)
    out: List[Source] = []
    for sub, kind in (("scans", "scan"), ("photos", "photo")):
        base = root / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or set_aside(p.relative_to(root)):
                continue
            ext = p.suffix.lower()
            if ext in IMAGE_EXT or ext in REFUSED_EXT:
                st = _stamp(p)
                nm = parse_name(p, root)
                out.append(Source(p.relative_to(root).as_posix(), kind, p, st, nm["sheet"],
                                  REFUSED_EXT.get(ext), f"{st:.3f}/{p.stat().st_size}", nm["participant"],
                                  nm["date"]))
    runs = root / "runs"
    if runs.exists():
        for live in sorted(_find(runs, "live.csv")):
            d = live.parent
            meta = read_run_meta(d)
            if meta.get("variant") != "mark" and "campaign_sheet" not in meta:
                continue   # not a campaign trial, or not finished (run.json is written at the end)
            fr = d / "frames"
            parts = [live, d / "run.json", d] + ([fr] if fr.exists() else [])
            st = max(_stamp(x) for x in parts)
            nfr = sum(1 for _ in os.scandir(fr)) if fr.exists() else 0
            out.append(Source(d.relative_to(root).as_posix(), "eye", d, st, _run_sheet(meta),
                              version=f"{st:.3f}/{nfr}"))
    return out


def result_path(root: Path, src: Source) -> Path:
    return Path(root) / "results" / (_result_stem(src.key) + ".json")


def is_current(root: Path, src: Source) -> bool:
    p = result_path(root, src)
    if not p.exists():
        return False
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if r.get("schema") != SCHEMA or r.get("source_version") != src.version:
        return False
    if "error" in r and not src.refused and time.time() - r.get("analysed_epoch", 0) > RETRY_S:
        return False   # failed: try again (an adb pull may have been incomplete)
    return True


def pending(root: Path, settle_s: Optional[float] = None) -> List[Source]:
    """Sources without a current result, once they have stopped arriving (``settle_s``, default per kind)."""
    now = time.time()
    return [s for s in discover(root) if not is_current(root, s)
            and now - s.mtime >= (s.settle_s if settle_s is None else settle_s)]


# ------------------------------------------------------------------ analysis
def _review_frames(run_dir: Path, limit: int = EYE_FRAMES_MAX) -> List[Path]:
    rows = []
    with open(run_dir / "live.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r.get("step") or "").startswith("review") and r.get("saved"):
                p = run_dir / r["saved"]
                if p.exists():
                    try:
                        rows.append((int(r.get("markers") or 0), int(r["seq"]), p))
                    except ValueError:
                        continue
    if not rows:
        return []
    best = max(r[0] for r in rows)
    good = sorted((r for r in rows if r[0] >= best - 1), key=lambda r: r[1])
    if len(good) <= limit:
        return [r[2] for r in good]
    idx = np.linspace(0, len(good) - 1, limit).round().astype(int)
    return [good[i][2] for i in idx]


def _summary(hits, extra, fit_points, fit_rms, mm_per_px, notes, frames=None) -> dict:
    from . import hits as Hm
    errs = [h.err for h in hits if h.err is not None]
    return {"targets": len(hits), "found": len(errs), "missing": [h.n for h in hits if h.hit is None],
            "extra_dots": len(extra), "fit_points": fit_points, "fit_rms_mm": fit_rms, "mm_per_px": mm_per_px,
            "stats": Hm.stats(errs), "notes": notes, **({"frames": frames} if frames is not None else {})}


def analyse(root: Path, src: Source) -> dict:
    """Analyse one source, write its results (json, csv, check image) and return the json."""
    import cv2
    from . import hits as Hm
    root = Path(root)
    out = result_path(root, src)
    base = {"schema": SCHEMA, "key": src.key, "kind": src.kind, "source_mtime": src.mtime,
            "source_version": src.version, "analysed": time.strftime("%Y-%m-%d %H:%M:%S"),
            "analysed_epoch": time.time(),
            **{k: v for k, v in (("file_participant", src.participant), ("file_date", src.date)) if v}}
    try:
        if src.refused:
            raise RuntimeError(src.refused)
        if src.kind == "eye":
            r = _analyse_eye(root, src, out)
        else:
            calib = root / "photos" / "camera.yaml"
            res, rect = Hm.analyse(src.path, src.sheet_hint, calib=str(calib) if src.kind == "photo" and
                                   calib.exists() else None)
            from . import review as Rv
            manual = Rv.apply(out, src.version, res)   # the person's review of this file version, if any
            Hm.write_csv(res, out.with_suffix(".csv"))
            cv2.imwrite(str(out.with_name(out.stem + "_check.jpg")), Hm.annotate(rect, res, 10.0),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            r = {"sheet": res.sheet, "detection": res.detection,
                 **_summary(res.hits, res.extra_dots, res.fit_points, res.fit_rms_mm, res.mm_per_px, res.notes)}
            if manual:
                r["manual"] = manual
            why = review_reasons(r)
            if why:
                r["needs_review"] = why
        base.update(r)
    except Exception as e:   # recorded, not retried until the file changes
        base.update({"sheet": src.sheet_hint, "error": f"{type(e).__name__}: {e}"})
    out.write_text(json.dumps(base, indent=1), encoding="utf-8")
    return base


def review_reasons(r: dict) -> List[str]:
    """Why a scan or photo result should be checked in Manual analysis; empty once a review of this file version
    is applied (the person has looked at every target)."""
    man = r.get("manual")
    if man and not man.get("stale"):
        return []
    why = []
    if r.get("detection") == "fine":
        why.append("faint marks")
    if r.get("missing"):
        why.append(f"no dot at {', '.join(map(str, r['missing']))}")
    if r.get("extra_dots"):
        why.append(f"{r['extra_dots']} unassigned dot{'s' if r['extra_dots'] > 1 else ''}")
    if any("ID MARKER SAYS" in n or "marker not read" in n for n in r.get("notes", [])):
        why.append("sheet name vs ID marker")
    if man and man.get("stale"):
        why.append("review is for an older file version")
    return why


def _analyse_eye(root: Path, src: Source, out: Path) -> dict:
    """Eye estimate: each review-look frame analysed, each target's dot the median over the frames that found it."""
    import cv2
    from . import hits as Hm
    if not src.sheet_hint:
        raise RuntimeError("run.json has no campaign_sheet")
    frames = _review_frames(src.path)
    if not frames:
        row = read_run_meta(src.path).get("campaign_result", "").split(",")
        if len(row) > 10 and row[10] == "1":
            raise RuntimeError(f"trial aborted after {row[7]} targets: no review look")
        raise RuntimeError("no review-look frames saved in this run")
    per: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    fits, last, last_rect, notes = [], None, None, []
    calib = str(EYE_CAMERA) if EYE_CAMERA.exists() else None
    for fp in frames:
        try:
            res, rect = Hm.analyse(fp, src.sheet_hint, calib=calib, fine_ink_mm2=None)   # no faint pass: Eye noise
        except Exception as e:
            notes.append(f"{fp.name}: {e}")
            continue
        fits.append((res.fit_points, res.fit_rms_mm, res.mm_per_px))
        for h in res.hits:
            if h.hit is not None:
                per[h.n].append(h.hit)
        last, last_rect = res, rect
    if last is None:
        raise RuntimeError("no review frame could be fitted: " + "; ".join(notes[:3]))
    used = len(fits)
    for h in last.hits:
        pts = per.get(h.n, [])
        h.hit = tuple(np.median(np.array(pts), axis=0)) if len(pts) * 2 >= used else None
    last.source = f"{src.key} ({used} review frames)"
    Hm.write_csv(last, out.with_suffix(".csv"))
    cv2.imwrite(str(out.with_name(out.stem + "_check.jpg")), Hm.annotate(last_rect, last, 10.0),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    F = np.array(fits)
    mmpx = float(np.median(F[:, 2]))
    if calib is None:
        notes.insert(0, f"not undistorted: {EYE_CAMERA.name} missing")
    out = {"sheet": last.sheet, **_summary(last.hits, [], int(np.median(F[:, 0])), float(np.median(F[:, 1])),
                                           mmpx, notes[:5], frames=used)}
    if mmpx > EYE_MAX_MM_PER_PX:
        out["too_far"] = True
        out["notes"].insert(0, f"too far for dots: {mmpx:.2f} mm/px at the review look (needs <= "
                               f"{EYE_MAX_MM_PER_PX}); look at the sheet from about 20 cm, sheet filling the frame")
    return out


# ------------------------------------------------------------------ overview
def load_results(root: Path) -> List[dict]:
    out = []
    keys = {s.key for s in discover(root)}
    for p in sorted((Path(root) / "results").glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if r.get("schema") == SCHEMA and r.get("key") in keys:   # results of deleted sources are ignored
            r["_json"] = str(p)
            out.append(r)
    return out


USED_FIELDS = ("sheet", "participant", "condition", "display", "protocol", "run", "bad_marks", "aborted",
               "local_time")


TrialKey = Tuple[str, str]   # (sheet, participant)
TrialMap = Dict[TrialKey, dict]


def trials(root: Path) -> TrialMap:
    """(sheet, participant) -> trial row (condition, display, run, ...): sheets_used*.csv first, then the runs'
    run.json. Keyed per participant because printed sheet IDs were used again across participants (campaign 0.5:
    P11-P17 reused the sets of P01-P06, P09/P10 reused P017-P020; P13's pre-campaign reused P011-P014)."""
    root = Path(root)
    out: TrialMap = {}
    for p in sorted(root.glob("sheets_used*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("sheet"):
                    out[(r["sheet"], r.get("participant", ""))] = {k: r.get(k, "") for k in USED_FIELDS}
    runs = root / "runs"
    if runs.exists():
        for rj in sorted(_find(runs, "run.json")):
            row = read_run_meta(rj.parent).get("campaign_result")
            if not row:
                continue
            vals = next(csv.reader([row]))
            head = "sheet,participant,condition,display,protocol,run,sheet_digest,targets_shown,next_presses," \
                   "bad_marks,aborted,local_time".split(",")
            d = dict(zip(head, vals))
            out.setdefault((d["sheet"], d.get("participant", "")), {k: d.get(k, "") for k in USED_FIELDS})
    return out


def trial_for(trial_map: TrialMap, sheet: str, participant: Optional[str] = None, key: str = "") -> dict:
    """The trial row of one sheet. With a participant: that participant's row only. Without one: the row whose run
    folder is named in ``key`` (an Eye result's run), else the sheet's only row; {} when it stays ambiguous."""
    if participant:
        return dict(trial_map.get((sheet, participant), {}))
    cands = [t for (sh, _), t in trial_map.items() if sh == sheet]
    if key:
        by_run = [t for t in cands if t.get("run") and t["run"] in key]
        if by_run:
            cands = by_run
    return dict(cands[0]) if len(cands) == 1 else {}


def trial_of(r: dict, trial_map: TrialMap) -> dict:
    """The trial row of a result: looked up by (sheet, participant written in the file name), so a trial row of
    another participant on the same sheet ID is never taken for this scan's. Without a trial row (runs not pulled
    here) the file name's participant stands in, marked participant_from = "file name"."""
    fp = r.get("file_participant")
    t = trial_for(trial_map, r.get("sheet") or "", fp, r.get("key", ""))
    if not t.get("participant") and fp:
        t["participant"] = fp
        t["participant_from"] = "file name"
    return t


def by_sheet(results: List[dict], trial_map: Dict[str, dict]) -> List[dict]:
    """One row per sheet and participant: its trial and, per source kind, the latest result's median and R95."""
    rows: Dict[Tuple[str, str], dict] = {}
    for r in sorted(results, key=lambda r: r.get("analysed", "")):
        sh = r.get("sheet")
        if not sh or "error" in r:
            continue
        who = trial_of(r, trial_map).get("participant") or ""
        row = rows.setdefault((sh, who), {"sheet": sh})
        row.update({k: v for k, v in trial_of(r, trial_map).items() if k != "sheet" and v and not row.get(k)})
        if r.get("too_far"):
            row[r["kind"]] = {"too_far": True, "mm_per_px": r.get("mm_per_px")}
            continue
        st = r.get("stats", {})
        row[r["kind"]] = {"found": r.get("found"), "targets": r.get("targets"), "median": st.get("median_mm"),
                          "r95": st.get("r95_mm"), "bias": (st.get("bias_x_mm"), st.get("bias_y_mm")),
                          "needs_review": r.get("needs_review", [])}
    return [rows[k] for k in sorted(rows)]


def pooled(root: Path, results: List[dict], trial_map: Dict[str, dict]) -> List[dict]:
    """Per participant, condition, display and source kind: every hit pooled (the latest result per sheet+kind)."""
    from . import hits as Hm
    latest: Dict[Tuple[str, str, str], dict] = {}
    for r in sorted(results, key=lambda r: r.get("analysed", "")):
        if r.get("sheet") and "error" not in r and not r.get("too_far"):
            latest[(trial_of(r, trial_map).get("participant") or "", r["sheet"], r["kind"])] = r
    groups: Dict[tuple, List[Tuple[float, float]]] = defaultdict(list)
    sheets: Dict[tuple, set] = defaultdict(set)
    for (_, sh, kind), r in latest.items():
        t = trial_of(r, trial_map)
        key = (t.get("participant", "?") or "?", t.get("condition", sh[0]) or sh[0], t.get("display", ""), kind)
        csv_path = Path(r["_json"]).with_suffix(".csv")
        if not csv_path.exists():
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            for h in csv.DictReader(f):
                if h["dx_mm"]:
                    groups[key].append((float(h["dx_mm"]), float(h["dy_mm"])))
        sheets[key].add(sh)
    out = []
    for k in sorted(groups):
        st = Hm.stats(groups[k])
        out.append({"participant": k[0], "condition": k[1], "display": k[2], "kind": k[3],
                    "sheets": len(sheets[k]), **st})
    return out


def fmt(v, nd=2) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"
