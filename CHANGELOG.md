# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions are `MAJOR.MINOR.BUILD` (e.g. `0.2.014`): BUILD is a development counter,
+1 per commit, reset to `000` when MINOR changes. This is *not* strict Semantic
Versioning (zero-padded BUILD). The source is `python/eyelab_version.py`;
policy in [`docs/VERSIONING.md`](docs/VERSIONING.md).

**Current build: <!-- eyelab-version -->0.5.025<!-- /eyelab-version -->** (stamped by
`tools/bump_version.py`; do not edit by hand). Builds before 0.2.001 carried no number.
New entries under `[Unreleased]` may be tagged with the build that introduced
them, e.g. `(0.2.014)`, so a feature can be found with `git log --grep "^0.2.014 "`.

## [Unreleased]

### Added

- (0.5.025) Release metadata for the paper: `CITATION.cff` (authors with ORCIDs), `.zenodo.json` for the
  release DOI, `LICENSE-DATA.md` (CC BY 4.0 for experimental materials and released data); `LICENSE` copyright
  now Giacomo Di Noto, UnivPM - UniMORE; README states the licences and how to cite.

### Changed

- (0.5.024) Fewer documents: the 14 Beam Pro session files `docs/tasks/T6.0-…` to `T6.13-…` are merged unchanged
  into `docs/tasks/T6-beampro-gates.md` (with the gate table of the Beam Pro hand-over); retired, still in git:
  `docs/BEAMPRO-HANDOVER-2026-11-10.md`, `docs/XREAL-PC-GATES-G1-G3.md`, `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md`,
  `docs/tasks/T2.6-implementation-checklist.md` (where their content lives: `docs/README.md` "Removed documents").
  `CONTEXT.md` no longer repeats the per-build history, which is here.

- (0.5.023) Repository layout for the paper: everything needed to run campaign 0.5 again is in `experiment/`
  (`protocol/` flow chart and experimenter's guide, `sheets/` printables, `questionnaires/` item lists,
  `calibration/` ChArUco/ArUco boards and validation plates A/L); `docs/campaign_printables`, `docs/campaign_guide`,
  `docs/validation_printables` and `output/pdf` are gone, the code defaults follow. The campaign data folder can live
  off the repository: `EYELAB_CAMPAIGN_DATA` (else `python/campaign_runs`) for `python -m campaign`, `campaign.bat`
  and `tools/pull_campaign.ps1`; the GUI falls back to it when its remembered folder was moved. Questionnaire files
  in the data folder go under `questionnaires/` (`forms/` still read). `xreal_shutdown.bat` moved to `tools/`.

### Fixed

- (0.5.005) Beam Pro app froze at the end of a calibration check: the XREAL SDK's `StopRGBCameraDataCapture()`
  hung ("SyncClose Wait Timeout"). The Eye camera is now started once (`EyeCamera`) and never stopped (T7.0 §14.8).

### Changed

- (0.5.022) Campaign trials are keyed on (sheet, participant), not on the sheet ID alone: printed sheet IDs were
  used again by several participants (P11-P17 reused the sets of P01-P06, P09/P10 reused P017-P020). `store.trials`
  returns `{(sheet, participant): row}`; `trial_for` resolves a result by its file-name participant, or for an Eye
  result by its run folder, and gives no row rather than another participant's when it stays ambiguous.

- (0.5.021) Campaign data folder: any folder whose name starts with `_` (`campaign_runs/_old/`, where the
  pre-campaign went on 11 Dec) is out of the GUI's and the report's scope, at any level (T7.0 §14.24).

- (0.5.020) Campaign hits: a fine second pass (ink ≥ 0.06 mm²) when the normal pass finds fewer than half the
  targets, for light marks like P05's (0-1/12 found before, 8-12/12 now). Every scan or photo that needs a look is
  flagged (`needs_review`: faint marks, a target without a dot, unassigned dots, name against ID marker) and shown
  yellow with "CHECK BY HAND" in the GUI until a manual review is saved. Sheet numbers used twice (P011-P014 by P13
  in the pre-campaign and P01/P02 in the campaign) no longer mix: the overview, the pooled table and the session
  report go by participant and sheet (T7.0 §14.24).

- (0.5.019) Campaign scans: the participant and the date are read from the file name (`P01_021226_M41.png`, also
  `P01_M41`, `P01_021226_3`, folders `P01` and `021226`) and used when no trial row names the participant. The sheet
  is always read from the printed ID marker; a sheet in the name is a cross-check, and a disagreement is analysed as
  the marker says and noted first (it caught P05's M59/M60 named the wrong way round). The hit errors are in the
  sheet frame (homography on the markers and saddles): a real scan turned 0.5-180° and shifted moves its hits by at
  most 0.025 mm, now a regression test. P05's light marks (0.09-0.20 mm² of ink) fall under the 0.22 threshold
  (T7.0 §14.23).

- (0.5.018) No text in the glasses during the campaign. Jack decided this after participant 4, because one participant
  said the numbers got in the way. On the campaign and calibration pages and in their runs, the glasses hide the cue
  (point numbers, step counter, time bar) and the status line. They show only the crosshair and a small eye mark top
  right: green while the sheet is tracked, dim grey otherwise. A new protocol field `glasses_text` (default false)
  brings the text back without an APK. The protocol id is now `0.5-quiet`. This is a protocol change during the
  campaign: P01-P04 ran 0.5.015 with text (T7.0 §14.22).
- (0.5.017) First full campaign test (P13, app 0.5.015): AR median 3.33 mm, R95 6.5 mm over 18 hits against 2.98 / 6.4 mm printed over 24 (same mock hammer), 8.7 s per AR target, 26 min from Form A to Form C; found: the app accepts Practice on an M sheet, TLX performance answered reversed, IPD missing (T7.0 §14.20). New `python -m campaign report Pnn` (two-page session report: time, hits, TLX/SUS/trust/SSQ) and `python -m campaign guide` (experimenter's guide from `docs/campaign_guide/GUIDE.md`, QR codes from a gitignored links file, 18 image slots to draw); new dependencies reportlab and segno (T7.0 §14.21).
- (0.5.016) Campaign data pull: `tools/pull_campaign.ps1` (`beampro.bat` option N) copies only the new finished campaign runs from the Beam Pro into `python/campaign_runs/runs/`, checked by file count, plus `sheets_used.csv` and the participant calibrations, and reports free space. Measured: about 3 GB per participant, 188 GB free on the Beam Pro, so 20 participants fit (T7.0 §14.19). APK unchanged (0.5.015).
- (0.5.015) Session with six sheets (P1 P2 M1-M4, M4 only if the clock is under 48 min after the fifth sheet):
  typical 39 min, worst 58, promise 60 min, 65-min slots; Form B asked aloud by the experimenter (P after P2, M after
  the last M), SSQ after on the Surface, Form C by e-mail. Beam Pro: VISUAL TEST and TRIM on A40 on the calibration
  page (the trim starts from the participant's AR display, no taps); the per-eye trim gains yaw and pitch (a keystone
  about the display centre; `EyeModel.Tilt`, `spaam.tilt`); saving a calibration sets the participant to personal.
  Questionnaires A, B, C are defined in T7.0 (T7.0 §14.17-14.18).

- (0.5.014) Campaign session timed and shortened (T7.0 §14.17): Form A, glasses and ID, visual test on A40 (OK,
  calibrate on C40, or per-eye trim), T practice, P and M (order by ID parity), workload asked aloud at each sheet
  swap, Form B + C merged at the end with an experimenter section (posture, hitting angle, free hand); typical 31 min,
  worst case 48 min: promise 50 min, 55-min slots (C6 had 65/70). Vertical chart `session_workflow.png`
  (`python -m campaign flow`).

- (0.5.013) Calibration sheet C40 (F40 frame, central crosshair 100 mm, rings 50 and 100 mm across; `python -m
  campaign c40`, `campaign_C40.pdf`): the participant calibration taps its centre, the check draws the centre and the
  eight ring crossings; the ring around the point to tap is removed. P011, T04 and T05 were hit with the mock hammer
  (T7.0 §14.16).

- (0.5.012) Pre-campaign conclusions (P13, T01-T05, P011, P012): AR median 3.48 mm, R95 5.57 mm over 30 hits;
  old personal, device pool and new personal calibration within noise of each other; no constant offset in the sheet
  or viewer frame; printed P011 2.57 mm median, so a printed sheet with the same tool is needed per participant
  (T7.0 §14.15).

- (0.5.011) Beam Pro participant calibration back to one point: A40's second row middle pair, the crosshair at the
  four ±8°/±4° display positions, left eye then right eye, at 35 and 60 cm, sheet upright. The several-saddle
  calibrations of 0.5.008-0.5.010 gave a grid out of focus. Calibration ring 50 % larger (22.5 mm). The hand trim can
  turn each eye's drawing, a roll parameter saved with the calibration (T7.0 §14.14).
- (0.5.010) Beam Pro participant calibration with the A40 upright in front of the eyes (square to the line of sight,
  centre at eye height), the sheet's tilt shown on the Beam Pro screen and logged per tap, and a hand adjustment per
  eye after the fit (shift and size of the display model, fine or coarse steps, saved with the calibration; T7.0 §14.13).
- (0.5.009) Beam Pro participant calibration: six A40 points (the centre one dropped), all left-eye taps before
  the right-eye ones, and a green ring on the tracked sheet around the point to tap. Jack rated the 30 Nov 7-point
  calibration out of focus and out of position: its up/down error was not a shift and a scale (T7.0 §14.12).
- (0.5.008) Beam Pro participant calibration on seven A40 points (corners, middles, one near the centre),
  left then right eye, crosshair at ±5° by ±3° and the centre, one distance (40 cm): in T01-T03 every target was hit
  within 4° of the display centre, where the old taps (±8°, ±4°, one point) never put the crosshair (T7.0 §14.11).

- (0.5.007) Rotation test T03 (P13, personal calibration): median 4.02 mm, R95 5.72 mm; with the sheet turned the
  errors stay together in neither the sheet nor the viewer frame, so there is no constant offset to remove; about 3 mm
  per look remains, the calibration's own fresh-tap error (T7.0 §14.10).

- (0.5.006) Beam Pro app: the campaign page has the AR calibration toggle (personal or device pool), in the AR
  condition only. First AR dry run (P13, T01 + T02, personal calibration): 12/12 hits, median 2.73 mm, R95 5.32 mm,
  against 0.66 / 1.17 mm printed; rotation test planned (T7.0 §14.9).

- (0.5.005) Beam Pro app:
  - **Per-participant AR display.** The Calibration page chooses between the personal calibration and the device
    pool. Jack's first personal calibration rated worse than the pool, and both are within one round's tap noise.
  - **No detection bench in campaign runs.** The bench (about 15 s) no longer runs before trials and calibrations.
    In the T6 runs it is shown only on the Beam Pro screen.

### Added

- (0.5.004) Campaign hits GUI, from Jack's list (T7.0 §14.7):
  - sources grouped in a tree that mirrors the data folder, with per-folder counts; closed folders are remembered;
  - the image zooms with the mouse wheel and pans by dragging, with **Fit**, **Centre** and **1:1**;
  - **Manual analysis** per scan or photo: confirm, pin (a click takes a nearby candidate or the centre of the
    dark spot) or mark not present each target; candidates too faint to count are shown. The review is saved
    beside the result, re-applied on every re-analysis of the same file version, and not carried over to a rescan
    (`campaign/review.py`, `manual_gui.py`, `zoomview.py`).

### Changed

- (0.5.003) Beam Pro app, from Jack's list after the first home sessions (T7.0 §14.6):
  - The main page has three buttons: **CALIBRATION**, **CAMPAIGN 0.5** and **Other runs**.
  - **CALIBRATION** works per participant on A40:
    - **New** (`pcal`): crosshair taps on the top-left square pair, 4 per eye at 35 and 60 cm; the fit runs on the
      device from this round only; then a check on all 20 A40 grid saddles.
    - After the check, the participant can **save** (with confirmation before overwriting), **redo** or **discard**.
      A saved calibration goes to `files/calibration/participants/Pnn.json` (+ `_taps.csv`).
    - **Load + check** (`pcheck`) runs the same check with the saved calibration.
  - **AR** draws with the participant's own calibration (`display_ar: "person"`).
    - **AR-SDK** is offered only to `sdk_participants` (default `[13]`).
    - An AR trial for a participant with no calibration warns that the SDK display will be used and the results will
      be bad, and offers to calibrate first.
  - The T6 runs moved to **Other runs > T6 runs**.
  - The blue reference square no longer appears on its own; **Square: ON/OFF** sits next to "Place square ahead".
  - The review look is now cued at 20 cm (0.5.002 found 48 cm too coarse for the Eye estimate).

### Fixed

- (0.5.002) Campaign hits on the first real data (T7.0 §14.5): paper flecks no longer count as pen dots (a dot needs
  0.22 mm² of black-equivalent ink and a round shape; an unmarked P012 scan went from 12 false hits and 26 extras to
  none, the marked one from 39 extras to none); adb-pulled runs are analysed only after they have arrived (local
  arrival time and frame count, not the device's mtime) and failures are retried; Eye review frames undistorted with
  `beampro_eye.json` and marked "too far" above 0.45 mm/px (the review look at 48 cm gave 0.7-0.8 mm/px, too coarse
  for 1 mm dots: it needs about 20 cm); aborted trials say so.

### Added

- (0.5.001) Campaign hits GUI (`campaign.bat`, `python -m campaign gui`; T7.0 §14.5): watches the campaign data folder
  (`python/campaign_runs/`: `scans/`, `photos/`, `runs/`, `results/`), analyses every new scan, photo or Beam Pro
  trial (review-look Eye frames, median over up to 10) once per file version, and shows per source, per sheet (scan,
  photo and Eye side by side) and pooled per participant, condition, display and source; "hide numbers" for when a
  participant is present; PDFs refused (save scans as PNG). Logic in `campaign/store.py` with tests;
  `python -m campaign watch` runs it headless.

## [0.5.000] — 2026-11-25

Milestone: the campaign build. The Beam Pro tracks a sheet with the Eye, draws the overlay per eye with the display
correction that T6.12 run 3 showed to be a device constant, and runs the hammering trials of the campaign (T7.0) from
data pushed or shipped with the APK, so one APK serves the whole campaign. Everything below up to `[0.4.000]` ships in
this cut.

### Added

- (0.5.000) Campaign 0.5 (`docs/tasks/T7.0-campaign-0.5.md`):
  - **Plan:** research questions, the measurement set from the literature (ISO 5725-1, ISO/IEC 18520, OST
    user-in-the-loop registration, stability, latency, NASA-TLX/SUS/SSQ), an EMA placement tolerance from the
    mode-shape slope, gates C0-C8, a 13 h two-day schedule, the error budget.
  - **Sheets** (`python -m campaign sheets`, `python/campaign/sheets.py`): one marker frame F40 (ids 30-33, 40 mm,
    DICT_4X4_50) on every page; A40 (5x4 saddles, validation layout `A40`), M (12 hidden targets), P (12 printed
    crosses), T (6 hidden); 8 border saddles and a DICT_6X6_250 sheet-ID marker; seeded targets 30 mm apart and 15 mm
    from any ink; keep-out check on every page; print PDFs in `docs/campaign_printables/`, sheet JSONs in
    `python/config/campaign/sheets/`. The PDFs were rendered under OpenCV 5; do not regenerate them under 4.x (the
    Hershey caption is wider and fails the keep-out check, which now says so).
  - **Hit analysis** (`python -m campaign hits | summary`, `python/campaign/hits.py`): frame homography from the
    markers and the refined saddles, rectified page, dots not on printed ink, Hungarian assignment to the targets,
    error per hit (bias, SD, median, R95), checked image; synthetic tests: photo < 0.12 mm, Eye-like 0.5 mm/px < 0.6 mm.
    Printed target numbers are masked by a font-independent box: with the exact render, a clean P011 printed under
    OpenCV 5 gave 8 false hits under 4.13.
  - **App** (`Campaign.cs`, `DetectProbe` variant `mark`, `ProbeRunner` campaign pages): participant / condition
    (AR, AR-SDK, Printed, Practice) / sheet on the Beam Pro screen; the trial speaks each point, draws an open
    crosshair at the hidden target on the sheet per eye (pooled display model, or the SDK's for AR-SDK); NEXT and
    "bad" from the screen or a Bluetooth presenter; a review look that saves every Eye frame; `sheets_used.csv`.
    Protocol and sheets read from `files/campaign/` when pushed, else from `Resources/campaign/`.
  - **Frame set:** `plate_A40` added to the set's targets (`python -m campaign set`, then push `files/b3a`).
  - **Docs:** T7.0 §13 (lab facts, materials and their status, lab checks, topics for the senior colleagues, what
    was dropped and why) and §14 (hand-off to Claude Code: state, checks made, rules, next tasks); `docs/README.md`
    points to T7.0 first.
- (0.4.018) T6.12 run 3 analysed (`20261125_120406_eyecal`, the first under the Beam Pro camera and the true board size),
  last 0.4 build.
  - **"This round" on the markers everywhere:** at 35, 60 and 100 cm and on plate L. The SDK was clearly off at every
    step. No step was rated as swimming. The board's room-stability scale fit is 0.96-1.07, against 1.24-1.39 before
    T6.13.
  - **"All rounds" was a few mm off: my seed was wrong, not the model.** The 72 taps re-posed in 0.4.017 kept the
    Surface calibration's principal point (cx 646.4, cy 357.2) and were relabelled as the Beam Pro's (641.3, 360.8).
    The 5 px and 3.6 px difference is 0.47° and 0.33°, which is the shift the new wearing showed in both eyes. A tape
    check tests the scale, not the principal point.
  - **Re-solved from their logged corners under the Beam Pro camera, the four wearings agree within 0.06° horizontally
    and 0.11° vertically**, scale 0.965-0.976. Pooled, the fit is left (−0.03°, +1.14°), scale 0.973, and right
    (−0.36°, +0.97°), scale 0.969. A fresh tap is predicted to 3.0 / 2.5 mm, against 15 / 13 mm for the SDK. The display
    correction is a device constant.
  - The device's store now holds the 96 re-solved taps, so the next run's "All rounds" uses them.
  - "Check only" was not run. A restart loses "This round", since only the pooled model is refitted at start; the
    round's taps are kept in the store.
- (0.4.018) `spaam.tap_points(repose=...)` re-solves each board pose from the run's logged corners, using a frame set's
  camera and its printed board. It starts from the logged pose, so the same planar solution is kept. `spaam-pool` and
  `spaam-export` take `--repose [SET]`; `spaam-export --repose` keys the taps with that set's camera. Test:
  `test_repose_resolves_with_another_camera`.
- (0.4.017) T6.13 run 1 analysed (`docs/tasks/T6.13-beampro-eye-calibration.md`): **the camera was right; the board was
  the wrong size.**
  - **Calibration on the Beam Pro:** fx 627.1, fy 625.7, RMS 0.435 px, 77 % coverage. That is the Surface's fx 624, not
    the 790 px that 0.4.016 inferred.
  - **The ChArUco print has 34.17 mm squares, not 25 mm.** The caliper's 25.97 mm (2026-11-23) was a black marker, and a
    marker is 19/25 of a square. A ruler agrees: 5 squares 170 mm, 7 squares about 240 mm.
  - **Tape check at the true size:** the board at 491 / 1003 mm with the lens at 500 / 1000 mm, scale 0.977 (0.982 with
    the old fx 624). Accepted, written to `config/cameras/beampro_eye.*`; the frame set now carries it.
  - Every board25 pose up to 0.4.016 was 1.37x too near the camera (1.32x in 0.4.016). That caused T6.9's offset,
    T6.10's opposite-eye error, T6.11's 42 mm eye spacing and the swim.
- (0.4.017) T6.12 runs 2 (`20261124_173002_eyecal`, `20261124_173521_eyecheck`) analysed, with taps re-posed at the true
  board size.
  - **The SDK's eye positions are right** (fitted spacing 59 mm). What is left is a fixed angle per eye: left
    (−0.49°, +0.81°), right (−0.79°, +0.65°), and a 2.5 % display scale. It is the same in three wearings on two days.
    *(These centres are under the Surface calibration's principal point. Under the Beam Pro's they are left
    (−0.03°, +1.14°) and right (−0.36°, +0.97°); see 0.4.018.)*
  - **A display model** (scale and centre per eye, eye kept) predicts a fresh tap to 2.6-2.7 mm, and another wearing's
    taps to 3 mm. The SDK gives 13 mm and the eye-centre model 4-5 mm.
  - Jack's plate L ("left eye clearly off, right less") is the eye-centre model fitted at the wrong scale. It pushed the
    left eye about 5 mm the wrong way sideways.
- (0.4.017) The device fits and draws the display model.
  - `EyeModel.cs`: parameters `[C, s, p]` with s and p free; the shader takes `_EyeDisplay*`.
  - `spaam.tap_points` re-poses board25 at the printed size from the logged board centre (`board_scale`).
  - `spaam-export --camera` keys re-posed taps to the current calibration. The 72 taps of the three wearings seed the
    device's store. *(Wrong: relabelling does not re-pose them under the new camera, which left "All rounds" about
    0.5° off. Replaced in 0.4.018 by `--repose`.)*
- (0.4.016) T6.12 run 1 analysed (`docs/tasks/T6.12-eye-calibration.md`).
  - **Within a wearing:** "This round" was *on the markers* at 35 and 60 cm, but it swam at 1 m and on plate L.
  - **Three defects:**
    - The tap store was never written: the adb-pushed seed belonged to the shell user.
    - T6.11's seed taps were computed without the camera's `rgb_from_head`. With it, the two wearings agree to 3-4 mm, so
      the calibration carries over.
    - **The Eye camera model is 25-28 % short in focal length on the Beam Pro.** A tape check with the glasses on the
      table put the board at 399 and 786 mm with the lens at 500 and 1000 mm, so fx is about 790 px, not 624. This
      explains T6.9's offset, T6.10's opposite-eye error, T6.11's 42 mm "eye spacing" and the swim.
      *(Wrong, corrected in 0.4.017: the camera was right, and the board's squares are 34.17 mm.)*
  - The ChArUco print measures 25.97 mm per square (3.9 % over nominal). *(Wrong: 25.97 mm is a marker; see 0.4.017.)*
- (0.4.016) T6.13 built (`docs/tasks/T6.13-beampro-eye-calibration.md`): the Eye camera calibrated on the Beam Pro.
  - **Run:** a `camcal` run with the glasses on the table. The board is moved through the view, then held at 50 and
    100 cm, set with a tape and ended by NEXT.
  - **Python:** `bp-calib` calibrates from the saved frames and accepts a result only if the tape distances come out
    right. It writes `config/cameras/beampro_eye.*` and updates the frame set (`b3a.update_set`).
  - **board25:** posed at the printed size (`gui_common.CHARUCO_SQUARE_PRINTED_M`, one definition).
  - **Logged by every variant:** `rgb_from_head`, the vendor intrinsics and the tap point's board centre.
  - **Eye-tap store:** `eye_taps.csv`, keyed by the camera calibration, so taps measured under the old model are not
    pooled. A store pushed over adb is replaced by an app-owned copy.
  - Eye-model buttons without a model say "(none)".
  - The main page shows T6.13, then T6.12.
- (0.4.015) T6.11 run 1 analysed (`docs/tasks/T6.11-spaam-taps.md`). 24 taps, all usable once the board rule applies to
  SPAAM runs.
  - **SDK model error:** the board's centre is drawn 8-10 mm right and 6-8 mm low in the left eye, and 11 mm left and
    7-11 mm low in the right eye. That is nearly constant in mm from 35 to 73 cm: an eye-position error, not an angle.
  - **Eye-position fit** (display at 4 m): it predicts a fresh tap to 1.9 / 2.9 mm (leave-one-out median, left/right),
    against 11.9 / 14.3 mm for the SDK's model.
  - The effective eye spacing is 42 mm, not anatomical. The display distance is not identifiable from arm's-length taps.
- (0.4.015) T6.12 built (`docs/tasks/T6.12-eye-calibration.md`): eye calibration on the device.
  - **Fit on the device:** after the taps, the Beam Pro fits each eye's centre (`EyeModel.cs`) and shows the fresh-tap
    error against the SDK's.
  - **Pooling:** taps are pooled across wearings in `calibration/spaam_taps.csv`, fitted on this round and on all
    rounds, and saved to `eye_model.json`.
  - **Per-eye drawing:** the overlay is drawn per eye with the model, as a vertex warp in `EyeLabVertexColor.shader`
    with matrices from `EyeWarp.cs`. It switches live between SDK, this round and all rounds, with ratings at 60, 35
    and 100 cm and on plate L.
  - **"Check only" run:** checks the saved calibration after re-wearing.
  - **Board rule:** it now applies to SPAAM runs on the device.
  - **Python:** `spaam-pool` (per-run and pooled fits) and `spaam-export` (taps in the device's format, used to seed
    the store with T6.11 run 1).
  - The main page shows only T6.12.
- (0.4.014) T6.10 run 1 analysed (`docs/tasks/T6.10-align-by-eye.md`).
  - The drawing stays room-fixed (1.5 mm still), but a rigid head-frame view offset cannot align it at arm's length:
    38 cm *clearly off*, 96 cm *a few mm off*.
  - Each eye's drawing is off the opposite way (left eye right of the marker, right eye left of it), so it floats in
    front of the target.
  - Reading: the eye's centre of projection is not the SDK's, plus focal rivalry (the display focuses far away) and
    the board's periodic grid.
  - The solid style was preferred.
- (0.4.014) T6.11 built (`docs/tasks/T6.11-spaam-taps.md`), not run yet: per-eye SPAAM calibration taps.
  - **Crosshair:** fixed in one eye's display (`SpaamCrosshair.cs`, eye mask in `EyeLabVertexColor.shader`), lined up
    with the centre of the board's middle square at 60, 35 and 100 cm, 4 display positions per eye. One tap per step
    on a big button, with "last tap was bad".
  - **SDK eye model logged:** display poses and projections per eye, XR eye positions.
  - **Fit** (`python/xreal_gates/spaam.py`): the off-axis pinhole eye-display model per eye (eye centre, display
    distance, scale, centre), the SDK model's signed error by depth, a DLT centre of projection, and the eye spacing.
  - The main page shows only T6.11.

- (0.4.013) T6.9 run 1 analysed (`docs/tasks/T6.9-overlay-b3b.md`). The drawing is room-fixed to a few millimetres:
  - plate L still 1.4-6.0 mm std (1.0 mm high-pass), mostly 6DoF drift along the line of sight; 3.6 mm while moving;
  - the device chain equals Python's (0.000 mm);
  - exposure to drawing 138 ms median;
  - render floor with detection off 6.5-7.5 % late frames, detection on 2.8-6.3 %.

  It was rated *clearly off* the markers by a constant offset. The vendor Eye intrinsics on the Beam Pro equal the
  Surface's, and `rgb_from_head` matches, so the offset is the display's. The report skips each step's first second in
  the room lines.
- (0.4.013) T6.10 built (`docs/tasks/T6.10-align-by-eye.md`), not run yet.
  - **View offset set by eye** (`ViewOffset.cs`): a head-frame correction between the head and the camera. TURN
    rotates about the head origin, MOVE shifts; coarse and fine steps; Zero, Save, Done on the Beam Pro screen.
    Saved to `calibration/view_offset.json` in the app's storage and loaded by the next align run.
  - **Probe variant align:**
    - a one-eye check (both eyes, left only, right only) before the alignment;
    - the alignment (up to 150 s, ends with Done);
    - checks still, moving, at 35 cm and at 1 m;
    - plate L flat against solid, answered on the screen.

    The main page shows only T6.10.
  - **Solid style** (`PoseOverlay.cs`): marker outlines as 2.5 mm bars, a 25 mm post with a cap along each marker's
    outward normal, shaded by a fixed light, depth-tested (`Resources/EyeLabVertexColor.shader`).
  - **Cue player:** a step can end early (`cue_skip`).
  - **Report:** applies each row's offset to the chain; distance and style per step; the offset at the start, its
    adjustments, what was saved, and its angle as a shift at 35, 50 and 100 cm.

- (0.4.012) T6.9 gate B3b built (`docs/tasks/T6.9-overlay-b3b.md`), not run yet.
  - **The pose drawn in the glasses, room-fixed** (`PoseOverlay.cs`): each trusted pose is carried into the room as
    head(`cam_ts`) · `rgb_from_head` · F·cam·F and drawn as the target's marker outlines. No filter and no view offset
    yet.
  - **Probe variant overlay:** plate L tilted, then the board; region at every Eye frame; steps with detection off
    (the drawing holds by head tracking alone, and the render floor is measured); ratings on the Beam Pro screen.
    The main page shows only T6.9.
  - **Trust rule:** t_z > 0 for every pose (T6.8 run 1 had 5 trusted plate L poses behind the camera, 1.2 m off in
    the room); a planar pose on 12 or more markers is trusted (the board).
  - **Report:** room std, high-pass and orientation per step, the head's range, a scale fit against head tracking,
    the device chain against Python, the detection-off frame rate, the ratings.
- (0.4.012) The native head pose (`GetHeadPoseAtTime`) is Unity's tracking pose with z flipped: position (x, y, −z),
  rotation S·R·S. Fitted on the T6.3 loop run, 0.0 mm and 0.01° median. The 0.4.011 report's room normal used the
  wrong flip; corrected (T6.8 numbers barely change).

- (0.4.011) T6.8 run 1 analysed (`docs/tasks/T6.8-lean-detection.md`).
  - **Margin:** 4.7 % late Unity frames at 27.6 poses/s with the region on the board; with the worker idle it is 3-7 %,
    so the rest is not detection. The 15 Hz cap gives 11 Hz (one frame too few between starts).
  - **Cost:** the bench region is 28 % cheaper on real frames (21.2 ms); the live board is unchanged (24.9 ms).
  - **Pose:** plate L tilted 45° gives non-planar poses on 89 % of still frames, 0 of 112 trusted poses wrong, 4.6 mm
    high-pass. The board is right (0-1 % wrong) but the ratio rule trusts only 2 % of it.
  - **Parity:** the differences left are sub-pixel refinement flips (one side keeps the unrefined corner), on full frames
    as well as regions; CLAHE tiles refuted as the cause. Next: B3b.
- (0.4.011) B3a report: still metrics skip each step's first second and take the target normal in the room (head pose at
  `cam_ts`), so settling and head turns no longer count as wrong poses; parity counts refinement flips.
- (0.4.011) `tools/watch_beampro_run.ps1`: waits for the next probe run on the Beam Pro and pulls it file by file, for an
  agent to run in the background while a protocol is under way.

- (0.4.010) T6.7 run 1 analysed (`docs/tasks/T6.7-detection-budget.md`).
  - **Cost:** the region at 1 thread costs 25-35 ms live and gives 27-29 poses/s with 5-7 % late Unity frames. Full frames at
    2 threads give 12-18 % late. A 15 Hz cap on the full frame does not help (69 ms per frame keeps the worker busy).
  - **Age:** 124-148 ms with the region, 176-183 ms with full frames.
  - **Pose:** plate A at 75 cm is too small (25-28 % of still poses on the wrong solution, and a room-fixed reference does
    not fix them). The board gives 1 % wrong and 2.8 mm high-pass. Plate L standing on the table shows one face, and its
    non-planar solves could diverge (RMS up to 2198 px) while trusted.
  - **Parity:** full frames exact; the region exact on 20/23 bench frames, the rest had sizes that were not multiples of 8.
- (0.4.010) T6.8 lean region detection built (`docs/tasks/T6.8-lean-detection.md`), not run yet.
  - **Plugin ABI 4:** regions grown to multiples of 8; ArUco's perimeter rates scaled by frame / region (30 % cheaper
    offline, same markers). The Python mirror follows the run's ABI.
  - **Trust rule:** also needs PoseLock's RMS ceiling (15 px), for non-planar poses too.
  - **Probe variant lean:** region only, every Eye frame or capped at 15 Hz, on the board and plate L tilted 45°.
  - **Main page:** only T6.8. T6.7, the glasses check and "Place square ahead" moved to Other runs.

- (0.4.009) T6.7 detection budget gate built (`docs/tasks/T6.7-detection-budget.md`), not run yet.
  - **Plugin ABI 3:** `ela_process_roi` detects in a region (corners back in frame pixels, the projected box of the whole
    target, the IPPE solution kept, an optional prior) and `ela_set_nice` lowers the worker's priority.
  - **Probe variant budget:** plate A, plate L and the 25 mm ChArUco board. Each step runs one mode: full frame, a 15 Hz cap,
    or a region at 1 thread and nice 10. Poses are marked trusted by `PoseLockConfig`'s ambiguity rule. The head pose at
    each frame's `cam_ts` is logged to `head.csv`.
  - **Replay of run 2:** most wrong poses use two markers and IPPE's other solution is rarely right; a prior chain made
    things worse (56 to 147 wrong poses), so no prior is used.
  - **Report:** mode, region and trust lines; still lines with wrong-solution counts among all and trusted poses; the head
    spread; parity split into full frame and region (the same crop: CLAHE on a crop moves corners by up to about 1 px).
  - **Main page:** shows only the current gate; older gates are on **Other runs** (was "Archive").

- (0.4.008) T6.6 run 2 analysed (`docs/tasks/T6.6-b3a-detection.md`). With the rows reversed, plate A is found on 97-100 % of the
  still frames.
  - **Cost** (median per real Eye frame): 82 ms at 1 thread, 44 at 2, 37 at 4, 43 at 8.
  - **Live:** processing 32-52 ms, pose age 146-179 ms (arrival 103-110). 4 threads gains nothing live.
  - **Render margin not met:** late Unity frames 11-19 % against 2.8 %. The worker is busy on 99 % of the Unity frames; on idle
    frames, late is 2.8 %.
  - **Parity:** exact on the bench (0.0009 px, 0.001 mm). On live frames, 10 of 123 differ by 0.3-0.8 px in the sub-pixel refinement.
  - **Ambiguity:** 35-67 % of plate A's poses are ambiguous, and about 10 % of still poses take the wrong solution.
  - **Report:** adds the render margin split by worker busy or idle, the ambiguous share (recomputed from the corners, with
    `PoseLockConfig`'s thresholds) and the high-pass still jitter.
  - **Next:** T6.7, detection within budget (ROI, rate cap, `PoseLock`), then B3b.
- (0.4.007) T6.6 run 1 analysed (`docs/tasks/T6.6-b3a-detection.md`). Live detection found nothing because
  the Eye rows reach the app bottom-up on the Beam Pro too (T6.1's "upright" was wrong, corrected there).
  `DetectProbe` now reverses them on copy and logs the main thread's Eye time per frame (`frames.csv` `eye_ms`).
  The bench tries 1, 2, 4 and 8 OpenCV threads, because OpenCV's Android default is 2. Live runs at 2, then 4 threads.
  The frame set's synthetic noise went from sigma 3 to 0.7: at 3 it gave about 65,000 contours and 160-180 ms even on
  the desktop. Real upright plate frames are now in the set (`b3a-set --eye-plate --bottom-up`).
  The report adds the age split (arrival, wait, processing), the per-corner divergence against the truth, the count
  of exact parity frames, and a warning for bottom-up frames.
  Run 1 measurements:
  - pose age 155-199 ms, of which 96 ms is arrival;
  - processing 49 ms (2 threads) or 78 ms (1 thread) per real frame;
  - parity exact on 12 of 16 synthetic frames; the other 4 diverge by under 1 px, and neither side is closer to the truth;
  - late Unity frames 5.8-9.3 %, against 2.8 % without detection.
- (0.4.006) T6.6, gate B3a (`docs/tasks/T6.6-b3a-detection.md`): native ArUco plugin `native/eyelab_aruco`
  (C ABI, CLAHE + `ArucoDetector` + board pose mirroring `pose_estimator`, OpenCV 4.13.0 Android SDK linked
  statically, one 6.4 MB arm64 `.so`, 16 KB pages) built by `tools/build_aruco_plugin.sh` with Unity's NDK r27c;
  `EyeLab.Aruco.ArucoNative`; probe **5 Detection** (`DetectProbe.cs`): bench on a pushed frame set with 1 and
  default threads, then live detection on every Eye frame on a worker thread while the glasses draw, with
  per-frame Unity frame times; `python -m xreal_gates b3a-set` (synthetic plate A frames at known poses, empty
  frames, Eye snapshots) and the B3a report with the parity test against Python (`xreal_gates/b3a.py`).
- (0.4.006) T6.5 results: the flicker is frame pacing, not aliasing (45 fps with the URP template's HDR,
  post-processing and shadows; 59.9 fps and rated steady without them); default now "lean" at render scale 0.8,
  applied at start-up; MSAA blanked the glasses again and they stayed blank after a restart, so it is refused;
  SMAA and MSAA removed from the render run.

- (0.4.005) ADR-0004 accepted (Jack, 2026-11-19): on the Beam Pro the pose runs on the device (option A2,
  OpenCV Android SDK in a native plugin). Priorities recorded with it: operable first (stable image, lowest
  latency), then portable (Beam Pro, ideally current and future phones). File renamed from `.draft.md`.
- (0.4.005) T6.5 render gate (`docs/tasks/T6.5-render-gate.md`): `RenderProbe.cs` switches eight rendering
  settings live (0.4.004 settings, head-locked, lean without HDR/post/shadows at 0.6/0.8/1.0, SMAA, MSAA 2x,
  lean again), blind by number, rated on the Beam Pro screen; every frame's XR display counters (present,
  dropped, motion-to-photon, XREAL extended/early/teared) in `render.csv`. A hard-edged 40 cm grid beside the
  soft square in the glasses. `CuePlayer.Play` takes a step hook. Analyser `xreal_gates/render.py`.
- (0.4.005) T6.4 results: glasses draw again (Jack: text and square), but Unity draws 41-49 fps against the 60 Hz
  display and the square flickers; loop closure 84 mm after 0.85 m with a 104 mm height step taken while looking
  up and down; Eye exposure − `cam_ts` −0.5 ms; Eye frame age 133-138 ms while the glasses draw; the rear
  pair's offset changed to 14.5 ms (80 ms in T6.3).

- (0.4.004) T6.4 (`docs/tasks/T6.4-glasses-and-loop.md`): glasses check at start (voice prompt, three answer
  buttons, answer in the app log and every run); XR display counters every 5 s in the app log (frames presented,
  dropped, GPU times); Beam Pro screen redone: opaque cover over the XREAL controller, one column, older runs
  under Archive; loop cues say the free space needed first and walk two steps to any free side.
- (0.4.004) T6.3 results (`docs/tasks/T6.3-guided-runs.md`): Eye `cam_ts` is the exposure time within 3 ms;
  the rear pair is not synchronised (sensor 2 about 80 ms after sensor 0, images stamped with sensor 0's time);
  loop closure 259 mm after 2 m. Analyser: frame pairs by the median step (the pair ran at 20 Hz), each rear
  sensor also fitted on its own result timestamp, walk distance in the loop report.

- (0.4.003) T6.3 guided runs (`docs/tasks/T6.3-guided-runs.md`, Jack's request after T6.2): `CuePlayer.cs` and
  `CueSpeech.java` speak each step (Android TextToSpeech, tones only if no engine), play tones and three ticks
  before a move, show the instruction large in the glasses with a time bar, and log every step in `events.csv`.
  Three guided buttons: head loop + Eye (loop closure on a floor mark), motion sync (Eye frames at 320x180 and
  the native head pose every 5 ms, `pose_grid.csv`), stereo pan (both rear sensors at 160x90 and the Beam Pro
  gyroscope). "Place square ahead" button. `AppLog.cs` writes every Unity log line to
  `BeamProRuns/app_log_<stamp>.txt` (the logcat buffer had rolled over before the T6.2 pull).
- (0.4.003) `python -m xreal_gates bp` for `loop`, `sync` and `pan` runs (`xreal_gates/guided.py`): cue phases,
  still jitter per phase, turn angles, loop closure, jumps with their phase; exposure − timestamp from image
  motion against the head pose (Eye) or the gyroscope (rear pair), and the offset between the two rear sensors.
- (0.4.003) T6.2 results in `docs/tasks/T6.2-head-pose-and-timecode.md`; `CAPABILITIES.md` row 25.

- (0.4.002) T6.2 probes (`docs/tasks/T6.2-head-pose-and-timecode.md`): `HeadPoseProbe.cs` (gate B2: XR head pose
  and tracking state every frame, mode switch timing, tracking events; with the Eye, the native head pose at
  each frame's `cam_ts` and at arrival through `GetHeadPoseAtTime`); `StereoProbe.java` (gate BS-2: opens the
  hidden logical rear camera 3 with both physical streams and logs both sensor timestamps); `GlassesView.cs`
  (black see-through clear, camera driven by the XR head pose, status 2 m ahead, a 40 cm square fixed in the
  room). New buttons; Eye chain default 2 min (runs ≤ 3 min).
- (0.4.002) `python -m xreal_gates bp` reports head, eye-pose and stereo runs, and the first Eye frame of each
  timecode id.

### Changed

- Parallel agent sessions allowed (Jack, 2026-11-19): `AGENTS.md` "Parallel sessions" replaces "never run two
  agent sessions at once"; the rule is now never two sessions on the same work, shared files edited by own
  entry only, commits one at a time with only one's own paths staged.
- Docs clean-up: `CONTEXT.md` cut from 207 to about 120 lines (stale Windows access-route survey, superseded
  "generic APK" decisions, resolved open issues 1-2 and the update history removed; the deferred 2026-10-08
  audit findings F04, F07, F09, F10, F12 moved onto its open-issues board as issue 7; the portable bundle
  marked as planned, never built); `docs/README.md` rewritten for the current layout; `docs/HARDWARE.md`
  provenance trimmed.

### Removed

- Finished or superseded documents, still readable with `git show 5e9a386:<path>` and listed with their
  successors in `docs/README.md` "Removed documents": `docs/AUDIT-2026-09-18.md`, `docs/audit_verify.py`,
  `docs/AUDIT-2026-10-08.md`, `docs/S3-HANDOVER-2026-09-25.md`, `docs/XREAL-PC-BETA-2026-10-09.md`,
  `docs/ar-freeze-diagnostics.md`, `docs/tasks/T5.1-eye-latency.md`.

### Fixed

- (0.4.017) `gui_common`: the caliper value 25.97 mm is a marker (`CHARUCO_MARKER_PRINTED_M`), and the square is derived
  from it (34.17 mm). The 0.4.016 entries above that say "fx about 790 px" and "25.97 mm per square" are wrong; the
  T6.13 run corrected them.
- (0.4.008) Native ArUco plugin: the IPPE ambiguity ratio read OpenCV's float errors as double, so `amb_ratio` held garbage. The
  errors are now converted first, as in `pose_estimator`. Plugin ABI 2 (`kAbi`, `ArucoNative.Abi`).
- (0.4.004) Nothing in the glasses with 0.4.003: MSAA 4x and render scale 1.0 reverted to the 0.4.002 values
  (off, 0.8). Suspected cause; the new display counters will confirm it.
- (0.4.003) Shimmering square in the glasses (Jack, 0.4.002): the Android pipeline asset rendered at scale 0.8
  without MSAA; now scale 1.0 with MSAA 4x, and the square is one soft-edged mipmapped texture instead of thin
  quads. The text-to-speech query is added to the generated manifest (Android 11+ hides engines otherwise).
- (0.4.002) Timecode: each id held 100 ms and drawn grey on black (0.4.001 changed it every 20 ms, faster than
  the Eye's exposure, and saturated it). Analyser: logical cameras flagged by capability 11 (was 18); draw →
  `cam_ts` computed on the clock `cam_ts` is on (was BOOTTIME only).
- (0.4.002) Glasses showed Unity's sky, head-locked, and no status (Jack, 0.4.001): the Probes scene had no
  tracked camera and cleared to the skybox.

### Added (0.4.001)

- (0.4.001) Probes: the status line is repeated head-locked in the glasses (world-space canvas 1.5 m in front
  of the XR camera) and the Beam Pro screen is kept on while EyeLab runs (it paused the app when it slept).
- (0.4.001) The inventory probe asks Camera2 for ids 2-5 by name (`unlisted_ids`), read-only: the HAL has two
  rear cameras and a logical pair that the id list hides.
- (0.4.001) Docs: glasses SW `15.1.03.603_1.9.1.20260914175625_097` (frozen 2026-11-17); adb dump compared
  with the app inventory (sensors and displays match; cameras: 4 in the HAL, 2 for apps, the logical rear
  pair only APPROXIMATE-synchronised); B1 protocol uses the screen buttons.
- (0.4.001) Gate B1 run on the Beam Pro (2026-11-17): Eye 1280x720 at 29.2 fps kept, rows upright, `cam_ts` ns
  on the HMD clock (= CLOCK_MONOTONIC), age at arrival 152 ms median and flat over 5 min (no decoder queue),
  2 % of frames overwritten before the app read them. Timecode decoded 0 frames (overexposed, and the probe
  changed the marker faster than the exposure). Hidden rear cameras 2 and 3 answer by id. Results in
  `docs/tasks/T6.1-eye-chain-latency.md` and `docs/CAPABILITIES.md` rows 8, 22, 24; next gates proposed in
  `docs/tasks/T6.2-head-pose-and-timecode.md` (B2 head pose, timecode redo, stereo open; runs ≤ 3 min).

## [0.4.000] — 2026-11-17

Milestone: the target host moves to Android. EyeLab builds as an APK on the desktop and runs on the XREAL
Beam Pro with the One Pro glasses as display (gate B0), and an inventory of what an app sees on the Beam Pro
(cameras, IMU, displays, clocks) is recorded (gate BS). The Surface PC-beta path is paused at its 0.3.010
reference. Everything below up to `[0.3.000]` ships in this cut; builds 0.3.001-0.3.011 were committed as
such, the Beam Pro work as 0.4.000.

### Added

- (0.4.000) Beam Pro probes for gates B0, BS and B1 (`docs/tasks/T6.0-beampro-bringup.md`,
  `docs/tasks/T6.1-eye-chain-latency.md`); B0 and BS run on the device 2026-11-17, B1 not yet:
  - `eyelab_xreal/Assets/EyeLab/Probes/`: a probe scene builder, a runner configured by intent extras,
    `probe.json` or on-screen buttons, an inventory probe (Camera2, sensors, displays, packages, timed IMU
    recording through `Assets/Plugins/Android/BeamProInventory.java`), an Eye chain probe (`cam_ts` next to
    MONOTONIC, BOOTTIME, REALTIME and the HMD clock at arrival, drained-frame counts, saved Y planes) and an
    optical timecode drawn on the Beam Pro's own screen (`TimecodeBits.cs`, DICT_6X6_1000).
  - `ProbeSceneBuilder.BuildApkBatch`: creates the Probes scene and builds `eyelab_xreal/build/eyelab_probes.apk`
    in one batch-mode call (debug key), so the agent can build without the Editor UI.
  - `CAMERA` added to the XREAL additional permissions (the SDK adds the `android.permission.` prefix; the full
    name gave a doubled, invalid permission in the first build, checked with `aapt2`).
  - First probe APK built on the desktop with Unity 6000.4.5f1 (0 errors) and installed on the Beam Pro over
    wireless adb; the XREAL session comes up with the glasses. A **Quit EyeLab** button on the Beam Pro screen
    (the app cannot be closed from the glasses).
  - `MainThreadWatchdog.cs` (diagnostic for the bring-up): logs the loaded scene and the main-thread frame rate.
  - Gates B0 and BS run on the Beam Pro (2026-11-17): the app runs with the glasses and the screen buttons work;
    the inventory run shows one rear camera to apps (no stereo), a 401 Hz IMU on BOOTTIME with 2 ms delivery,
    the glasses as a 3840x1080@60 (or 1920x1080@90) display, and the HMD clock on CLOCK_MONOTONIC. Recorded in
    `docs/HARDWARE.md`, `docs/CAPABILITIES.md` rows 21-24 and `docs/tasks/T6.0-beampro-bringup.md`.
  - `python -m xreal_gates bp` names a folder without `run.json` instead of printing an empty report.
  - `beampro.bat`: adb check, read-only adb inventory, install, choose probe, pull, analyse.
  - `python -m xreal_gates bp RUN` (`python/xreal_gates/beampro.py`, tests in `test_beampro.py`): finds the
    clock domain and unit of `cam_ts`, age drift, IMU rates and delivery lag, timecode decoding.
  - `docs/adr/0004-on-device-pose-beampro.md` (proposed): live pose on the device for the Beam Pro.

### Fixed

- (0.4.000) `tools/patch_xreal_sdk.ps1` repacked `nr_common.aar` with backslashed entry names
  (`libs\framework.jar`, Windows PowerShell 5.1 `ZipFile.CreateFromDirectory`); the Android build dropped
  `libs/framework.jar` and the first APK aborted at XR start on the Beam Pro with
  `jni::NameResolutionException: com/xreal/framework/net/binder/Connection`. The script now rebuilds the AAR
  entry by entry from `nr_common.aar.original`, changes only the manifest package, checks its own output, and
  repairs an AAR patched by the old version when run again.
- (0.4.000) The probes APK ran SampleScene: a `data.unity3d` from a May 2026 export in Unity's Gradle project was
  packed next to the fresh scene files and loaded instead. `BuildApkBatch` deletes it before the build and fails
  when an APK holds both. Start-up permission dialogs (Unity storage via `ForceSDCardPermission`, now off; CAMERA,
  now asked only when a camera probe starts) opened unseen on the Beam Pro screen.
- (0.4.000) The probe buttons on the Beam Pro screen did not react to taps: no EventSystem in the scene or in the
  SDK's virtual controller prefab. `ProbeRunner` creates one (`InputSystemUIInputModule`) when none exists.
- (0.3.011) CI calibration fixture: supersample the synthetic ChArUco images
  and downsample with pixel-centre alignment to reduce raster aliasing. Direct
  rendering produced a 1.174% focal-length error with OpenCV 4.14 on both CI
  platforms; the original 1% acceptance limit is retained. Calibration tests
  pass with OpenCV 4.13 and 4.14; production calibration is unchanged.

### Added

- (0.3.010) Last Surface session analysed (11 Nov, build 0.3.009; `XREAL-PC-GATES-G1-G3.md` §26).
  It is the PC reference for the Beam Pro gates.
  - **The exact frame age holds:** residual −10 / 0 ms and a turning jump of 1.8 mm (3DoF) and
    1.3 mm (6DoF), with frames up to 1.0 s old.
  - **Restarts at 1.0 s of lag cut the still blind time** to 6 % (3DoF) and 24 % (6DoF), from
    22 % and 50 %. The still error does not grow with frame age.
  - **The price is latency:** exposure → overlay shown is 680-700 ms median (was about 330 ms).
  - **One Euro still blocks:** 0.9 mm/s and 0.6 mm (3DoF); 1.8 mm/s and 1.7 mm (6DoF, gate
    ≤ 1.3 mm not met). Rated best in both modes; it stays the default.
  - **T5.1 closed as paused** (`docs/tasks/T5.1-eye-latency.md`): the gates met on the Surface and
    those left for the Beam Pro are listed there.
  - **The 6DoF still error is tracker drift.** In still blocks, 80-90 % of the head movement the
    tracker reports is not seen by the camera, and no One Euro setting meets both still gates
    against it (guide §26).
  - **Portable or PC-only, verified in the code** (`docs/BEAMPRO-HANDOVER-2026-11-10.md`): the
    pose bridge and the Python service are localhost-only and need rework for Wi-Fi; XR start-up,
    input, speech and the performance probe are PC-only; the lock filters, pose chain, view
    offset, protocol, overlay and log formats carry over.
  - **`python -m xreal_gates blind`** also reports runs without protocol blocks (the demo): time
    in lock gaps over 1 s from the first lock.

- (0.3.009) XREAL gates, T5.1 Phase 1 result and Phase 2's first step (`XREAL-PC-GATES-G1-G3.md` §25).
  - **The Eye's `cam_ts` is the PC's performance counter.** The HMD clock is QPC in ns, and the
    timecode puts `cam_ts` at the exposure. Each frame's age is now **exact**, HMD-now − `cam_ts`,
    instead of base + queue estimate (kept as the fallback). Keys `,` `.` trim it (default 0).
  - **Stage table (9 Nov):** exposure → overlay shown takes about 330 ms median: about 80 ms
    camera path, about 105 ms decode queue, 55 ms plate detection, about 45 ms Unity cadence.
  - **Stream restarts at 1.0 s of lag (was 0.3) and every 30 s at most (was 8),** to cut blind
    time (50 % of 6DoF still time on 9 Nov). New `-streamLag`, `-streamWindow`.
  - **The filter comparison names its methods** (ONE EURO, HYSTERESIS, LATEST) and runs each once,
    instead of blind letters twice.
  - **Demo starts with everything off** (grid, overlays, Eye view). **F** switches the lock method,
    and the banner names it.
  - **Direction change:** the PC-only work stops after this session. The Beam Pro hand-over is
    `docs/BEAMPRO-HANDOVER-2026-11-10.md`. It includes a paste-ready prompt, and its first task is
    analysing this session.
  - **AGENTS.md "Unity" rewritten.** The Beam Pro is the reference host, which replaces the
    "generic APK" rule. Agents may build APKs with the Unity CLI and deploy them to the Beam Pro
    over adb, within listed limits. `*.keystore` and `*.jks` are gitignored.
  - **`python -m xreal_gates blind RUN`:** time without locks per block kind (still, move, rate),
    camera fps and CPU clock by fifth of the run, and the stream windows. It reproduces the
    baselines: 28 % / 42 % (6 Nov) and 22 % / 50 % (9 Nov).
  - `stages` shifts 0.3.008's process-relative Unity times, and prints exact ages and the
    timecode's draw → `cam_ts`. `latency` scans the exact age and negative residuals.

- (0.3.008) XREAL gates, T5.1 Phase 1 and tester feedback (`XREAL-PC-GATES-G1-G3.md` §24).
  - **Phase 0 result.** The turning jump as run was 2.0-2.9 mm in all five 7 Nov runs (gate
    ≤ 3 mm; baseline 5.7-6.9). The 6DoF still check is repeated, because the wearer moved three
    times more. The base is now **105 ms** (residual +10..+20 ms at 90).
  - **Every stage of the correction path on one clock (QPC).** One `frame_timing.csv` row per sent
    frame covers the poll interval, texture, hold, copy, send, service receipt, detection, reply,
    apply and shown. `camera.csv` gains `qpc`, `hmd_ns`, `q_frame`, `q_frame_prev`; the pose
    service logs and returns `q_recv`, `q_det0`, `q_det1`.
  - **Native clock probes, read-only.** `GetHMDTimeNanos` and `GetHeadPoseAtTime` from
    `XREALXRPlugin.dll` are logged per frame and per second (`clock.csv`).
  - **`python -m xreal_gates stages RUN`** prints the stage table, checks whether `cam_ts` is on
    the HMD clock, and finds the native pose convention.
  - **Optical timecode (launcher T).** `python -m xreal_gates timecode` shows a draw-counter
    marker on the Surface screen; G5 runs on the `timecode` target, and `stages` pairs ids with
    draws for the camera-to-app latency. `import` files `timecode_*.csv` under `GateRuns/timecode`.
  - **Compact display** in G5 and the demo: a short banner, problem-only status lines, and the
    rest behind **H**.
  - **Alignment.** **Tab** switches MOVE (left/right/up/down, farther/closer) and ROTATE (about the
    drawing's own centre, on the head's three axes). Keys repeat while held.
  - **Named movement cues** replace "move head slowly": turn, look up/down, tilt, plus slide,
    rise/lower and lean in 6DoF. Each is spoken and logged as a `cue` event.
  - **Thinner drawing.** Target lines are 1.2 mm and points 5 mm; **V** cycles the style. The demo
    grid is 40 × 30 cm.
  - **`latency`** counts a block as still only if the head speed is ≤ 0.03 m/s.

- (0.3.007) XREAL gates, T5.1 Phase 0 (`XREAL-PC-GATES-G1-G3.md` §24).
  - **Each Eye frame is paired with its own age.** `age = base + queue age + hold`, where the
    queue age is `arrival − cam_ts` above its causal 20 s minimum (`CameraProbe`) and the hold
    is the time since arrival. It replaces the fixed 160 ms `cam_latency`.
  - **Base 90 ms** by default (`-camLatency`, keys `,` `.`), the best base of the Unity
    estimator replayed on the 2-6 Nov runs: turning jump 1.5-2.4 mm offline, against
    5.7-12 mm as run.
  - **Head history 2.0 s;** a pose older than it is counted as `head_clamped`.
  - **Every lock logs** `t_send`, `age_ms`, `base_ms`, `queue_ms`, `hold_ms`.
  - **`latency` scans three pairings:** as logged (now per lock), the service queue age,
    and the Unity estimator rebuilt from `camera.csv`. `chain` shows the base.
- (0.3.006) XREAL gate analysis of the 0.3.005 session (`XREAL-PC-GATES-G1-G3.md` §23).
  - **The Eye frame age is a sawtooth, not a constant.** It is a base of 70-80 ms plus a
    decode-queue age that ramps from 0 to about 0.45 s inside every stream window.
  - **`latency` reports per-frame pairing.** Each frame is paired at `base + queue age`
    (`t_host - cam_ts` above its rolling minimum). That cuts the lock-to-lock jump while
    turning from 4.8-5.4 to 2.6-3.0 mm, offline, on three runs.
  - **6DoF still jitter is about three times lower than in 0.3.004.** One Euro: 1.2 mm/s,
    1.3 mm error, best rated. It stays the default.
  - **The view offset is a boresight angle of about 1.3 deg.** It was set twice, as a shift
    and as an angle, and the two agree.
  - **Stream restarts leave 28-42 % of still time without a lock.** The decoder delivers
    16-21 of 29.8 fps.
  - **The zone temperature missed a throttle** in a 12.6 min demo.
  - **`docs/tasks/T5.1-eye-latency.md` is revised for 0.4.000.** Per-frame age comes first,
    then blind time, then latency and the decoder, with a baseline table to beat.
- (0.3.005) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §22).
  - **Frame age compensation.** The Eye frame is about 160 ms old when sent, estimated from
    lock consistency in five runs (`python -m xreal_gates latency`). The lock now uses the
    head pose of its capture (`-camLatency`, keys `,` `.`), cutting the lock-to-lock jump while
    turning from 10-11 to 5-7 mm.
  - **Motion gate relaxed** to 45 deg/s and 0.4 m/s.
  - **Overheating fallback only when the Surface is hot** (temperature, or low clock under
    load), and back to streaming when it cools; 0.3.004 fell back on a cold, idle Surface.
  - **Blind comparison order seeded from a GUID** and logged.
  - **Alignment keys angle first** (arrows yaw/pitch, Ctrl shift, Alt depth).
  - `chain` reports the latency.
  - **New plan `docs/tasks/T5.1-eye-latency.md`** for the 0.4.000 latency work.
  - Rebuilt: `LATEST_BUILD.txt` 2026-11-03T09:26:40Z.
- (0.3.004) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §21).
  - **Align and G5 use one chain.** Lens, RGB-from-head, tracking, render rate, camera mode and
    target are identical in the logs (`python -m xreal_gates chain`). The offset that did not
    carry over is attributed, as a hypothesis, to eye-to-display geometry between runs.
  - **Alignment is now a step inside every G5 run** (untimed, Enter continues, hands-off check,
    keys stay active); the separate Align gate is removed.
  - **Launcher cleaned up**: main menu for current work, older gates under X.
  - `filters` report: mean over the `_still` blocks per method.
  - Rebuilt: `LATEST_BUILD.txt` 2026-11-01T14:25:10Z.
- (0.3.003) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §20).
  - **Stream-mode runs of 22 Oct.** The camera stayed alive and corrections came at 7.4 Hz,
    but every measurement's few-mm noise was shown, as jitter.
  - **Three lock filters run side by side** on every pose: latest (baseline), One Euro
    (Casiez et al. 2012) and an anchor with hysteresis. Each is logged; one is shown with
    a per-frame glide. Key F switches the shown filter, `[`/`]` tune it.
  - **Defaults tuned offline** on the 22 Oct runs: 3DoF still jitter 13 mm/s down to
    4 mm/s.
  - **Blind comparison subgate** (G5 menu A/C) with 1-5 ratings.
  - **`python -m xreal_gates filters`**: offline comparison and parameter replay.
  - **Image position and extent logged per lock**, for the static-error study.
  - The run archive now imports Align and Demo runs.
  - Rebuilt: `LATEST_BUILD.txt` 2026-10-24T07:36:59Z.
- (0.3.002) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §19).
  - **22 Oct runs.** In G5 6DoF the RGB camera died 11 s in: it was restarted 0.18 s
    after a stop and every later start failed. G5 3DoF held, with standing corrections
    of a median 2.6 mm, but updated only every 1.4 s and was not aligned for the eyes.
  - **Stream camera mode** for the locking gates: continuous capture, newest frame to the
    service up to 8/s, restart when frames lag 0.3 s or every 8 s, fall back to bursts
    when the Surface throttles.
  - **Camera rest and recovery**: at least 0.6 s between stop and start, back-off and
    retry after a failure.
  - **Head-frame view offset**: set by eye with the keyboard, saved as
    `calibration/view_offset.json`, used by G5, the demo and align.
  - **Align gate** (G5 menu 7/8). The demo now runs in 3DoF; G5 menu 9 is the 6DoF demo.
  - Rebuilt: `LATEST_BUILD.txt` 2026-10-22T11:25:28Z.
- (0.3.001) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §18).
  - **First G5 runs (17-21 Oct, metroXRAINE).** The Eye calibration is good (98 % coverage,
    0.47 px; the vendor fx is 2.7 % short). The overlay floated because the headset's
    6DoF *position* drifted (10 cm in 30 s standing, metres while walking) while the camera
    poses were steady, and the 8-pose anchor with a 3 cm gate held a stale position.
  - **G5 rev. 2.** The anchor follows the latest lock (half-blend under 15 mm, replace up to
    10 cm, confirm larger jumps). A burst every 1.2 s. Relaxed motion gate. 3DoF variants.
    Shorter frozen steps.
  - **Several targets per pose service** (`--target plateA,board25`).
  - **Demo gate** (launcher `D`): world grid, plate A and 25 mm board locked by the camera,
    and the Eye view, until Esc; operator keys G/P/E/T.
  - **Launcher submenus** for G3, G4 and G5.
  - Rebuilt: `LATEST_BUILD.txt` 2026-10-22T09:52:28Z.
- Bilingual (EN/IT) project wiki `docs/wiki/` (`index.html`, sources in `src/`,
  `build_wiki.py`): architecture, vision pipeline with equations, validation method and
  campaign 1 results (merging the B1/B1b report of 16 Oct), XREAL requirements and gate
  results, decisions, audit status, roadmap, glossary and references.

## [0.3.000] — 2026-10-17

Milestone: the validation scripts are usable end to end (a partial campaign was
captured, reviewed and analysed with them), and the XREAL PC-beta path reaches a
sustainable light overlay on the Surface with camera-locked registration (G5)
ready for its first glasses run. Everything below up to `[0.2.0]` ships in this cut.

### Fixed

- (0.2.002) CI: extract scalar translation components explicitly in the rejected-pose
  regression test for NumPy 2.4 compatibility. The version tool now reads and
  updates both LF and CRLF source files without changing their line endings;
  regression tests cover both formats. These address the shared test error in
  run 38044386232 and the additional Windows version errors in run 38058570706.

### Added

- (0.3.000) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §17).
  - **16 Oct G4 runs with a fan.** The light runtime held full CPU clock for the
    whole 5 minutes in 6DoF and 3DoF, and the burst frames are current.
  - **Markers in the burst frames, offline.** The 25 mm board was detected in 59 % of
    the frames. Its world position holds about 7 mm within a still phase, but moves
    10-110 mm between phases without a lens calibration.
  - **Eye calibration capture** (launcher `C`, `-gate calib`), followed by
    `python -m xreal_gates calibrate`. It refuses a capture with low image coverage or
    an implausible focal length.
  - **G5 locked overlay** on plate A, plate L or the 25 mm board (launcher `A`/`L`/`B`).
    ADR-001 `IArucoPoseBridge` with a stdlib WebSocket pose service on the Surface
    (`python -m xreal_gates serve`) and a world anchor filter with frozen/live phases.
    Plates need two markers in view.
  - **Offline lock test**: `python -m xreal_gates anchor`.
  - Capability rows 19-20.
  - Rebuilt: `LATEST_BUILD.txt` 2026-10-16T16:19:31Z.
- (0.3.000) Validation: ground-truth review (campaign menu 10, `python -m validation gt-review`).
  A zoomed GUI to audit or correct the saddles the analysis uses as ground truth:
  fixed-seed random audits, a per-session review that carries a decision to the
  following frames (static scene) and re-snaps it, a list of every point with no
  automatic truth, and a re-analysis with the corrected points. Campaigns from
  another machine are read as zips from `python/validation_runs/imports/`; decisions
  and reports go next to the source (`docs/validation-campaign.md`, section 9). The
  analysis takes the corrections through `analyze --gt-review` (menu 8 does this
  when the local campaign has a review); `ground_truth_points_reviewed` in
  `summary.json` counts them. Motivated by the B1b sessions of 15 Oct, where the
  saddles seeded from a single 20 mm marker were often wrong (seed offsets up to
  the 5 px search radius, plane residuals 1–5 px).

- (0.2.007) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §16). The radiator runs of
  14 Oct show the Eye stream arriving at 30 fps over USB but decoded on the
  Surface CPU. The decoder falls behind next to 6DoF even at full clock, so §15's
  "throttling alone" is corrected; restarting the camera empties the queue.
  Direction: lighter pipeline for the Beam Pro, desktop DP-in card not bought
  (`HARDWARE.md`, `AGENTS.md`).
  - New gate **G4, light overlay**: world-locked 60 x 40 cm grid, no video on
    the glasses, short camera bursts with one saved frame each, XR at 30 fps,
    6DoF, 3DoF or no-camera variants, 5-minute sustain protocol.
  - Cool-down check fixed: a 20 s load judged on its last 5 s. The 3.5 s probe
    was fooled by the turbo burst.
  - Movement prompts while tracking scans.
  - Display rotation logging and screenshots for the upside-down G2 report.
  - Thermal-zone temperatures in `perf.csv`.
  - The run summary adds full-clock seconds, USB receive rate, hottest zone
    and bursts.
  - Rebuilt: `LATEST_BUILD.txt` 2026-10-14T20:21:48Z.
- (0.2.006) XREAL gate harness: cool-down check between XR runs (launcher `K`;
  reads the Surface CPU clock under a short load and says "Cool enough" at
  150 % of nominal), tracking wait shortened to 30 s, run archive accepts
  cool-down runs. Rebuilt (`LATEST_BUILD.txt` 2026-10-14T10:03:14Z).
- (0.2.005) XREAL gates (`XREAL-PC-GATES-G1-G3.md` §15): voice-guided runs of
  14 Oct analysed. Surface CPU throttles to 45-60 % of nominal about 50 s into
  XR, which explains the 101 s camera lag; Eye image buffer is bottom-up
  (ArUco-verified), so earlier snapshots are upside down. Harness: tracking
  reason from the native log callback (`GetTrackingReason` is not exported on
  Windows), `native.log` per run, upright snapshots, colour preview at the
  right orientation and larger, throttling warning, 30 fps render option.
  Build/run workflow: `LATEST_BUILD.txt` pointer and outdated-build warning in
  the launcher, build archive (newest + 2), export of new runs only, and
  `python -m xreal_gates import|summary` to de-duplicate and summarise runs.
- (0.2.004) XREAL gate runs of 2026-10-14 (old 9 Oct build) analysed in
  `XREAL-PC-GATES-G1-G3.md` §14 and `CAPABILITIES.md` rows 16-18: complete G1
  (30 fps, restart 0.9 s), 3-min G2 with tracking held, G3 tracking held but
  camera lag growing to 102 s; camera-before-XR breaking 6DoF reproduced.
  Harness: spoken step cues (Windows speech), 3-2-1 ticks, large flashing
  banner in the middle of each eye, small grey Eye preview instead of the
  full-screen sample image (which showed solid green without frames),
  G3c-flush option, CPU utility/performance (throttling) logging, build time
  in launcher and HUD, immediate log flush at the gate result.
- (0.2.003) Gate harness, guided build (`XREAL-PC-GATES-G1-G3.md` §13): timed
  on-screen protocols with beeps replace manual marks; native tracking reason
  shown (READY/SCANNING...) and logged; new G3 variants (camera after tracking
  ready, latest-frame reader, 3DoF, 13 Oct ordering); per-second CPU/frame-rate
  log (`perf.csv`); live camera-lag readout; HUD in both eyes; `NO_SESSION`
  stop, de-duplicated native errors, sample Play/Stop buttons hidden. Rebuilt
  both Windows players. BuildGates keeps run zips found in `Builds/Win64`.
- (0.2.003) XREAL PC-beta gate results from the Surface (`XREAL-PC-GATES-G1-G3.md`
  §12; `CAPABILITIES.md` rows 4, 11, 16-18; `HARDWARE.md`). Windows Smart App
  Control blocked the unsigned XREAL runtime on 2026-10-10; with it off
  (2026-10-13) Eye frames (30 Hz, 1280x720) and 6DoF are each observed, but
  camera + 6DoF together degrade on the Surface (growing camera latency,
  tracking never initialises or fails depending on start order). Vendor
  intrinsics/extrinsics recorded as claims for G4. Firmware string is not
  readable through the SDK (licence-refused).
- Build numbering `MAJOR.MINOR.BUILD`, baseline 0.2.001: `python/eyelab_version.py`
  is the single source (now also runnable: `--string` / `--package`);
  `tools/bump_version.py` bumps and stamps README, this file and the Unity
  `bundleVersion`; `tools/githooks/commit-msg` + `tools/check_commit_msg.py`
  require `0.2.014 message` commit subjects; `python/test_version_scheme.py`
  fails on drift. `run_eyelab.bat` and `validation.bat` read the version at launch
  instead of hardcoding it. Policy: `docs/VERSIONING.md`.

- XREAL PC-beta gate project `unity_projects/xreal_pc_gates/` (phase D0–D8 of
  `docs/XREAL-PC-GATES-G1-G3.md`): Unity 6000.6.5f1 Built-in RP project with
  the 3.1.2 preview packages and UniTask; batch-mode `ProjectSetup`,
  `GateSceneBuilder` and `BuildGates` editor scripts; G1/G2/G3/manual harness
  (`GateController`, `CameraProbe`, `PoseProbe`, `DeviceInfoProbe`,
  `GateRunLog`, `GateArgs`) and the Surface launcher `Tools/run_gates.bat`.
  Both Windows players (harness and unmodified vendor RGBCamera control) built
  with the full native DLL set. Guide §11 records the deviations (Editor
  version, scripted `XREALSettings`, harness `m_UseSecondWindow=false` to avoid
  the vendor argument-less `Restart()`) and the log schema. No glasses run yet.
- `docs/XREAL-PC-GATES-G1-G3.md`: executable gate guide for the XREAL PC beta
  (G1 Eye frames, G2 6DoF, G3 concurrent), built with the Unity CLI on the
  desktop and run on the Surface; harness, logging, acceptance criteria and
  outcome matrix. AGENTS.md gains a scoped Unity-CLI exception for the gate
  project only. No runtime result yet.
- XREAL PC beta investigation and isolated Unity test procedure in
  `docs/XREAL-PC-BETA-2026-10-09.md`: XREAL-hosted 3.1.2 archives, Standalone RGB
  camera sample and Windows bindings inspected; desktop USB/NCM and TCP
  preflight observed. Hardware/capability records updated; emulator USB/ARM
  categorical exclusions corrected. No main SDK upgrade or runtime claim.
  Follow-up comparison: four core DLLs match the previously probed runtime;
  the Unity wrapper differs. Vendor session/sample testing remains necessary.
- Project audit `docs/AUDIT-2026-10-08.md`: reproduced parser, pose-gating and
  stale-frame defects; validation and XREAL contract review. Revised in place
  on 9 October after reading all ADRs: recovered previous PC/Android blockers,
  distinguished a Unity camera scene from an EyeLab Windows application, and
  defined staged Surface camera/bridge/optical-overlay validation. Historical
  test results are explicitly separated from the documentation-only revision.
- `python/frame_packet.py`: immutable `FramePacket` (image made read-only, source
  and session id, strictly increasing sequence, host receipt time) and the
  `FrameSource` contract with a `ReplayFrameSource`. `ThreadedCapture` now
  produces packets (`read_packet()`); `read()` stays as a writable-copy shim.
- `docs/CAPABILITIES.md`: dated capability matrix (host, firmware, transport,
  camera mode, tracking, display, evidence label).
- Tests: `test_unv_coordinate_systems.py` (pyuff write/read fixtures for
  rectangular, cylindrical, spherical, missing and multiple coordinate systems),
  `test_frame_packet.py`, quality-gate tests at every marker count in
  `test_pose_lock.py`, planar/scale cases in `test_registration_kabsch.py`.
- CI runs the suite on Windows as well as Linux.

### Fixed (audit 2026-10-08)

- **F01 - Dataset 2420 was silently discarded.** The parser looked for `cs_id` /
  `cs_type` / `origin` while pyuff emits `CS_sys_labels` / `CS_types` /
  `CS_matrices`, so the coordinate-system checks never ran and an angular
  coordinate could be read as Cartesian. 2420 is now read through the real keys
  (all blocks merged, origins converted to metres), and nonzero definition AND
  displacement CS references are validated even when 2420 is absent (skippable
  as before with `validate_cs=False`; non-rectangular systems are always
  refused).
- **F02 - marker count bypassed the pose-quality gates.** Every candidate pose,
  at any marker count and in any state, must now be finite with positive depth,
  under an absolute reprojection ceiling (`max_acquire_reproj_rms_px`, 15 px),
  unambiguous when acquiring, and, once locked, inside the adaptive RMS gate and
  the time-aware translation/rotation limits. A genuinely moved specimen is
  reacquired through COASTING -> SEARCHING. Behaviour change: a 3+ marker pose
  with a very large RMS or a large jump is no longer accepted unconditionally.
- **F03 - cached images masqueraded as fresh measurements.** `ArucoPipeline`
  processes each (session, sequence) once, drops stale frames by a consumer-side
  age deadline (`max_frame_age_s`, 0.5 s) that does not depend on reader
  progress, lets an idle lock expire, resets history on a session change, and
  passes the packet's receipt time to the pose lock. `FrameResult` carries
  `sequence`, `session_id`, `source_id`, `received_at`, `frame_age_ms`; validation
  records store a `source` block and use the packet time. A recorded sample is a
  unique source frame.
- **F06 - Kabsch rejected valid planar layouts.** The degeneracy test is now a
  scale-relative rank-two test on the singular values of both point sets;
  `RegistrationResult.condition_number` is the in-plane conditioning.
- **F11 - two tests failed on Windows.** Temporary-directory cleanup is
  registered before the watchdog's (LIFO), and the calibration test keeps the
  mock capture reference.
- Documentation (F05, F08, F13, F14): T2.6 checklist (20-byte header and a
  single schema, transform naming and capture-time composition, clock mapping,
  Phase 8 split into extrinsic and per-eye display calibration), ADR-003 draft
  amendments (video vs optical see-through), CONTEXT status/range/wire-format
  corrections, firmware-version reading, Nebula audit scope note,
  `audit_verify.py` made behavioural.

### Changed

- **One configuration tree for the GUI, `calibrate.py` and the validation**
  (`python/eyelab_paths.py`): `python/config/cameras/<profile>.yaml` (one
  calibration per camera profile, replaced ones kept in `cameras/history/`),
  `config/markers/`, `config/geometry/`, `config/targets/`, and a local
  `config/active.json` remembering the active profile, marker config and
  geometry. The GUI has a camera-profile selector, restores the last geometry,
  and loading a marker config makes it the active one instead of copying it
  over `marker_config.json`. Old layouts migrate on first start
  (`config/camera_params.yaml` -> `cameras/<host>_cam0.yaml`,
  `validation_runs/calibration_backups/` -> `cameras/history/`, campaign paths).
  `test_assets/` geometries and the plate target/marker/UNV files moved into
  the tree; `docs/validation_printables/` keeps only the plate PDFs.
- Validation uses EyeLab's ChArUco board; the duplicate
  `charuco_calibration_A4.pdf` is removed. The "check the 100 mm ruler" gate
  is dropped: a uniform print scale does not change the intrinsics.
- **Instrument-aware ground-truth uncertainty** (`validation/uncertainty.py`):
  ±a taken as rectangular (a/√3); uniform print scale no longer counted (it
  cancels in on-face metrics), X/Y anisotropy, print placement, flatness and
  plate L's fold angle are; U (k = 2) and TUR against the 1 mm goal are
  printed by the menu and stored in `summary.json`. B3 warns when the
  instrument cannot resolve the steps.

### Added

- **Setup assistant in the capture preview** (`validation/setup_assist.py`):
  distance, angle / elevation and centring read from the plate pose, against
  the planned condition, green when in band. The achieved geometry is logged
  per frame (`extra.setup`) and reported (`achieved_*` in `sessions.csv`).
- **Device IMU** (`python/surface_imu.py`, optional `winrt` packages on
  Windows): gravity-referenced tilt, roll and stillness of a camera built into
  a Surface, shown in the setup panel and logged (`capture --imu rear|front`,
  menu 2). `python surface_imu.py` checks the sensor signs.
- **Plate L fold angle from images** (`validation/fold.py`, `python -m
  validation fold-angle`, menu 4 → E): pose and interior angle fitted jointly
  to the detected saddles of both faces; ~0.1° instead of a protractor.

- `docs/HARDWARE.md`: the machines and glasses in hand and what each can do
  (desktop: USB data, no display path; Surface Pro 7: display path), linked
  from AGENTS.md as required reading before XREAL work.
- Pose lock: `PoseLockConfig.trusted_min_markers` (default 3),
  `acquire_confirm_frames`, ambiguity gate (`min_ambiguity_ratio`,
  `ambiguity_min_separation_deg`) and `POSE_LOCK_PRESETS`
  (`standard`, `single`, `legacy3`). `PoseResult` carries
  `ambiguity_ratio` / `ambiguity_separation_deg` for planar solves.

- **Validation campaign runner**: `validation.bat` (repo root) opens a menu
  (`python -m validation campaign`) that walks the whole campaign - self-test,
  camera focus lock, calibration, plate measurements, the 63-session plan
  (B1, B1b, B2-L, B3; repetitions as the outer loop), analysis and the B3
  step table - and keeps its state in `python/validation_runs/campaign.json`.
  Redone sessions are moved aside, never deleted. Guide:
  `docs/validation-campaign.md`. Sessions now record the git commit, the
  calibration file digest and the camera's focus read-back.
- `camera_utils.lock_focus`, `calibrate.py --focus` and `validation capture
  --focus`: autofocus off at one fixed focus, so calibration and measurement
  share the same intrinsics.

- **S3b verdict is honest about empty recordings.** `HeadPoseReport.ok` required
  only `samples > 0`, so runs 2 and 3 printed `OK` over 1930 identity poses. It
  now requires `delivered_data` (at least one non-identity pose), counts
  `identity_samples`, and sets an explicit error when every pose is the identity.

- `docs/S3-HANDOVER-2026-09-25.md` - the state of S3/S3b at the end of the
  2026-09-23..25 sessions: what is confirmed and will not need redoing, the five
  runs and what each showed, the candidate causes with the timestamp one struck
  out, the two uncontrolled variables (Nebula updated the glasses' firmware; the
  sweep's `NRPerceptionStart` failure looks transient), the command order for the
  next session, and a file-by-file code map.

- **Validation package** (`python/validation/`, protocol `docs/validation.md`,
  printables `docs/validation_printables/`). Replaces the untracked first draft
  in `docs/validation_tmp/`, which worked in millimetres against the units
  invariant, took ground truth from caliper measurements relative to separately
  glued markers, logged only the Kalman-filtered pose, and seeded reference-point
  detection with EyeLab's own projection - beyond a 20 px search radius it
  latched onto checker-square corners and reported a 15 mm error as 0.1 mm with
  100 % detection. Now: one plate layout generates the PDF, ground truth, marker
  config and UNV; printer scale comes from caliper-measured scale bars
  (`apply-measurements`); the analysis finds the printed points independently
  (own ArUco detection, face homography grown over X-junction-verified saddles,
  PnP seeding for a face without visible markers) and reports px and on-face mm
  error, raw vs filtered pose, coasted frames, per-node bias and between-session
  statistics. `capture` records EyeLab's own `ArucoPipeline` headlessly.
  Synthetic tests recover injected errors 0-30 mm; an end-to-end test runs the
  real pipeline on rendered frames (three markers: 0.04 mm median on-face
  error; single-marker sustain: ~1 mm).
- `FrameResult.measured_pose`: the frame's raw solve before the pose lock /
  Kalman filter, for validation.

- **S3b run 3: device clock, perception sweep, decoded tracking reasons.** Run 2
  returned 1925 identity poses stamped 0 with tracking reason 1, so the probe
  now reads `NRPerceptionGetHMDTimeNanos` before each acquire instead of passing
  0 (`--clock hmd`, the new default; `--clock zero` reproduces run 2;
  `--offset-ms` predicts ahead), and `--sweep` takes one pose through every
  perception in the group in a single session and prints them side by side with
  clock, feature mask, acquire code, reason and whether the pose is the
  identity. `xreal_result_codes.NOT_TRACKING_REASONS` decodes
  `NRHeadPoseGetTrackingReason` (0 None .. 8 Scanning) from Nebula's
  `NotTrackingReason` enum, so reasons print by name.
  `xreal_perception.hmd_time_ns()` / `supported_features()` read the live
  perception rather than a group entry. Evidence:
  `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` §13.

- **S3b perception layer** (`python/xreal_perception.py`), after run 1 showed the
  head-pose calls want a *perception* handle rather than the `NRAPICreate`
  handle - `NRHeadTrackingCreate` returned 2 `InvalidArgument` and the SDK log
  said `NRHeadTracking Session Invalid Argument!`. The module implements the
  bring-up the vendor host performs between `NRAPIStart` and head tracking:
  `NRPerceptionGroupCreate` -> `GetCount` -> per index `GetPerceptionId` +
  `GetSupportedFeatures` -> `NRPerceptionCreate(id)` -> `NRPerceptionStart`,
  with teardown in reverse, as context managers that always clean up. The whole
  `NRPerception*` / `NRConfig*` family (35 exports) is ungated.
  `NRPerceptionGroupGetDescription` is resolved and reported but never called:
  its buffer-length argument is not pinned down. `xreal_headpose` grew a
  `--perception` level that enumerates the group and stops - the SDK's own list
  of the tracking modes these glasses offer, with feature bits. Signatures and
  the corrected vendor slot map (the resolver stores the *previous*
  `GetProcAddress` result, which shifts every slot by one):
  `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` §12.

- **S3b, head pose without the IMU** (`python/xreal_headpose.py`,
  `python/headpose_analysis.py`, `python/xreal_headpose_probe.py`,
  `python/xreal_result_codes.py`). S3's first run failed at `NRImuCreate` with
  result 22: every `NRImu*` export sits behind a licensed-feature gate in
  `libnr_api.dll` and `"imu"` is not in the licence's feature list. The
  head-pose family is not gated, so S3b takes the fused pose instead:
  `NRHeadTrackingCreate` -> `AcquireHeadPose` -> `GetPose` / `GetHMDTimeNanos`
  / `GetTrackingReason` -> `NRHeadPoseDestroy`, with the pose handle acquired,
  read and destroyed inside one iteration as the vendor host does. Signatures
  recovered from `XREALXRPlugin.dll`'s own `NativePerception` call sites, not
  guessed. `--gate` runs a three-family discriminator (`imu`,
  `grayscale_camera`, and `NRHMDCreate` as an ungated control) whose three
  codes say whether the licensed-feature list is empty or merely lacks `imu`.
  Samples go to `python/.logs/headpose_<ts>.csv`, summaries to
  `python/.logs/xreal_headpose_probe.jsonl`; `--analyse CSV` re-runs offline.
  `headpose_analysis` does not assume a pose convention - it tests row-major
  4x4, column-major 4x4 and quaternion against the recording and reports which
  one the numbers support. Evidence:
  `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` §11.
- **NRSDK result codes have names** (`python/xreal_result_codes.py`). Nebula is
  an IL2CPP build, so `XREALErrorCode` survives in its `global-metadata.dat`
  with its constants; codes 0-24 are reproduced verbatim and the rest are
  reported as `N (unnamed)` rather than invented. 22 is
  `LicenseFeatureUnsupported`.
- `python/test_xreal_headpose.py` (23 tests): the gate verdict as a pure
  function of all three codes, one pose destroy per sample, cleanup on every
  failure path, the loop not writing a call record per iteration, and the
  layout maths on matrices whose convention is known.

- **S3, IMU stream** (`python/xreal_imu.py`, `python/imu_analysis.py`,
  `python/xreal_imu_probe.py`). Records the glasses' IMU through
  `NRImuCreate` -> `NRImuSetCaptureCallback` -> `NRImuStart`, on top of the S2
  start sequence (now a shared `xreal_native.started_api` context manager).
  The callback reads time, on-device time, gyro, accel and mag and destroys
  the data handle inside the callback, as the vendor host does; faults inside
  it are contained and counted. Two protocols: `rest` (rate, interval jitter,
  gaps, delivery jitter, gyro bias/noise, accelerometer unit from |a|,
  gravity axis) and `--turn yaw|pitch|roll` (gyro unit and axis from the
  integral of one 90 deg turn). Beeps mark the recording window. Samples go
  to `python/.logs/imu_<ts>_<mode>.csv` (pruned like session logs; pin in
  `keep.txt`), summaries to `python/.logs/xreal_imu_probe.jsonl`;
  `--analyse CSV` re-analyses offline. Signatures and evidence:
  `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` §10.
- `python/test_xreal_imu.py` (22 tests): call order, one destroy per data
  handle, cleanup on each failure path, contained callback faults, and the
  analysis on synthetic signals with known answers.

- **S2 negative control and `glasses_link`.** With the glasses unplugged every
  NR call still returns 0; only the SDK log differs (`DeviceMode=0`,
  `connect type 0`). `xreal_native.glasses_link_from_log()` reads it, and
  `xreal_native_probe.py --level start` now fails when the log shows no
  glasses instead of reporting OK. Full vendor log kept on success
  (`native_isolation.NATIVE_OUTPUT_CHARS`), where the head carries the device
  information.
- **Log retention** (`eyelab_logger.prune_logs`, run at every GUI session
  start): keeps the newest 5 files per family (`eyelab_*`, `ar_debug_*`,
  `ar_stacks_*`) in `python/.logs/`; files named in `python/.logs/keep.txt`
  are never pruned - pin a log there when a document cites it. Append-only
  probe logs (`xreal_probe.jsonl`, `xreal_native_probe.jsonl`) are untouched.
  `python/test_eyelab_logger.py` (4 tests).
- `xreal_shutdown.bat` (repo root, double-click) + `tools/xreal_shutdown.ps1`:
  stops EyeLab probe/GUI Python processes and any process with an XREAL DLL
  loaded (`tasklist /m`), re-checks, then waits for the glasses (USB VID 3318)
  to be unplugged and reports PASS/FAIL. Sends nothing to the glasses and
  disables no device.
- ADR-003: S2 result (passed on the desktop, NR 3.1.1, standalone without a
  graphics context) and the electrochromic observation (powered-off is
  clearer than level 1).
- **XREAL native API bring-up, Stage S2 of ADR-003**
  (`python/xreal_native.py`, `python/xreal_native_probe.py`). Loads the Tier B
  NRSDK from `vendor/xreal/win-x64/` the way the vendor's own Unity plugin
  does (`SetDllDirectory` + `libnr_loader.dll`) and runs one of three
  cumulative levels in an isolated child process: `load` (preflight + resolve,
  no NR call), `version` (`NRAPICreate` -> `NRGetVersion` -> `NRAPIDestroy`),
  `start` (the host's `InitSetNetworkType(0)` -> `NRAPIStart` -> version ->
  `Stop` -> `Destroy`). Only six functions are ever called; every signature
  was recovered statically and the evidence is in
  `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` §9. Preflight names missing staged
  files and the two system DLLs `libnr_api` needs (`vulkan-1.dll`,
  `D3DCOMPILER_47.dll`) instead of failing with error 126. Runs append to
  `python/.logs/xreal_native_probe.jsonl`, including the vendor library's own
  console output.
- `python/native_isolation.py`: the child-process runner shared by the S0 and
  S2 probes. Payloads are framed with a sentinel line so vendor logging on
  stdout cannot corrupt them; Windows crash codes (`0xC0000005`, `0xC0000135`,
  ...) are named in the failure message.
- `python/test_xreal_native.py` (30 tests): call order per level, cleanup on
  every failure path, and that no resolve-only export is ever called.
- **XREAL Stage 0 and S1** (committed 2026-09-22 without a changelog entry):
  `python/xreal_glasses.py` + `python/xreal_probe.py`, the read-only Tier A
  HID probe; `python/display_check.py`, the S1 display smoke test;
  `docs/adr/0003-eye-pov-rigid-coupling.draft.md`;
  `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md`; `vendor/README.md`.

- **AR freeze diagnostics** (`python/ar_watchdog.py`,
  [`docs/ar-freeze-diagnostics.md`](docs/ar-freeze-diagnostics.md)). `Start AR`
  can render a couple of frames and then leave the GUI black and unresponsive
  with nothing in the console or the session log, because no exception is ever
  raised - the tk main thread simply stops. A watchdog thread now samples a
  liveness stamp that the main thread refreshes and writes
  `.logs/ar_debug_<ts>.jsonl`: `stall` records naming the AR stage the main
  thread was in, with every thread's Python stack, plus per-stage timings and
  capture-thread health. A `faulthandler` timer, re-armed only while the main
  thread is healthy, dumps all stacks to `.logs/ar_stacks_<ts>.log` during a
  hard freeze, when no Python code can run at all. `ThreadedCapture` gained
  `stats()` (plain counters written by the reader thread, no lock) and
  `ArucoPipeline` gained `capture_stats()`. Purely passive: one daemon thread
  and two files, no runtime behaviour change.
- `python/test_ar_watchdog.py` (8 tests) and `ThreadedCaptureStatsTests` in
  `python/test_pose_estimator.py`.
- **Per-stage pipeline timings.** `FrameResult.timings_ms` reports
  `preprocess` / `detect` / `recover` / `pose` / `total` for each frame, and the
  GUI forwards them to the watchdog as `stage_ms`. `frame.process` was a single
  opaque number in `.logs/ar_debug_*.jsonl` that ranged from 3 ms to 56 ms
  depending on what was in view; the split says which stage moved.
- `TestRefineDutyCycle` and `TestClaheCache` in
  `python/test_pose_estimator.py`.

### Changed

- **Pose lock acquires from 2 markers** (was 3). Below the trusted count (3)
  a lock starts only after the pose repeats over 5 consecutive frames and the
  planar two-fold ambiguity is resolvable; 3+ markers still lock at once. A
  1-marker start is opt-in (`POSE_LOCK_PRESETS["single"]`). The RMS/jump
  gates and ROI re-detection now key on `trusted_min_markers` instead of the
  acquire count, so lowering the acquire count no longer disables them.

- `xreal_native`: `bind()` takes a signature table, `open_library()` and
  `Recorder` are public, `NativeReport.required` is per stage - so S3 binds
  and reports through the same code as S2.
- `xreal_probe.py` delegates to `native_isolation` (same behaviour, now framed
  output); `xreal_glasses.vendor_dir()` is the single definition of the staging
  directory for Tier A and Tier B.
- ADR-003: the S2 bring-up no longer lists `NRAPIInitSetStandalone`; the
  vendor host never calls it (audit §9).
- **AR loop latency, tier 1** (measured against
  `.logs/ar_debug_20260919_115730.jsonl` and `..._120509.jsonl`: `ui_fps`
  20-24 with no markers in view, 10.5-15 with two or three).
  - **`Loop ms` now means the frame period, not an idle gap.** `_ar_loop`
    scheduled the next frame a fixed `after(33)` *after* the work finished, so
    the period was `33 ms + work` and the loop could not exceed ~30 fps even
    with an instantaneous pipeline; at 30 ms of work it halved to ~15 fps. The
    delay is now `target - elapsed`, floored at `AR_LOOP_MIN_IDLE_MS = 5` so a
    pipeline slower than the target degrades into a low frame rate instead of
    an unresponsive window.
  - **The windowed AR canvas is only painted when its tab is on screen.**
    `_update_ar_display` ran a resize plus a PIL -> `ImageTk.PhotoImage`
    conversion for the notebook canvas and then did it again at screen size for
    the fullscreen overlay. With the overlay on the glasses and the notebook on
    another tab, half of that work (~5 ms/frame in the logs, more on the
    Surface where the second conversion upscales to 1920x1080) produced nothing
    visible.
  - **`refineDetectedMarkers` is duty-cycled.** It ran on every frame that had
    a board and any rejected candidate, re-examining each candidate against the
    board geometry. It now runs every frame while it is recovering markers,
    drops to one frame in `REFINE_DUTY_CYCLE` after `REFINE_IDLE_LIMIT`
    consecutive frames that recover nothing, returns to every frame as soon as
    it recovers one again, and is skipped outright above
    `REFINE_MAX_REJECTED` candidates.
  - **The CLAHE object is cached per clip limit** rather than constructed per
    frame. Hygiene, not a win: measured at 0.04 ms/frame of the ~1 ms CLAHE
    cost at 1280x720. The `.apply()` call itself is what costs, and reducing it
    belongs to the tier 2 work.

### Fixed

- `display_check.py`: the `EnumDisplayMonitors` callback declared its `LPARAM`
  as a `double` (read from an XMM register on x64) and handles as fixed
  64-bit integers; now `c_ssize_t` / `c_void_p`. Two bindings
  (`"bracketleft"`, `"bracketright"`) lacked angle brackets and bound an
  11-keystroke sequence instead of a key; removed, the literal `[` / `]`
  bindings remain. The docstring described `f` as "toggle fullscreen"; it
  re-asserts placement.
- **Opening a camera froze the GUI, and a silent camera was read in a tight
  loop.** Diagnosed from `.logs/ar_debug_20260919_113447.jsonl`; details and
  the raw numbers in
  [`docs/ar-freeze-diagnostics.md`](docs/ar-freeze-diagnostics.md).
  - `cv2.VideoCapture(0, CAP_DSHOW)` blocked its caller for up to 32 s, and
    every call site was on the tkinter main thread: startup camera scan
    (14.7 s), `CalibrationWindow` (41.2 s), `Start AR` (32.2 s). The window
    could not repaint, which is the "black screen / not responding" report.
    Camera opens and index scans now run on a worker thread
    (`camera_utils.CameraOpener`, `camera_utils.CameraScanner`); the GUI shows
    the elapsed seconds, stays usable, and can cancel. A capture that arrives
    after a cancel is released instead of leaked.
  - A backend that reports `isOpened()` and then delivers nothing is no longer
    accepted: `camera_utils.open_camera_result()` requires a real frame within
    `WARMUP_S` and otherwise falls through to the next backend (DSHOW -> MSMF),
    reporting each attempt so the GUI can say *why* a camera failed.
    `EYELAB_CAPTURE_BACKEND=dshow|msmf|any` forces one backend.
  - `ThreadedCapture._reader` had no pause and no give-up on failed reads:
    70 905 456 failed reads in ~30 s were recorded, starving the tk main
    thread and leaving the webcam needing a replug. It now paces retries
    (`CAPTURE_RETRY_SLEEP_S`) and stops after `CAPTURE_GIVE_UP_S` with an
    error the AR loop surfaces before stopping cleanly.
  - `CalibrationWindow` opens asynchronously and gives up on a camera that
    delivers no frame for 5 s, with the reason on screen, instead of sitting
    on "Waiting for camera frame..." indefinitely. It also releases the device
    on every exit path.
  - `python/test_camera_utils.py` (9 tests) plus reader give-up and
    pre-opened-capture tests in `python/test_pose_estimator.py`.

- **Three silent scale errors** (2026-09-18 audit, findings S1a-S1c). Each made
  every pose wrong by a constant factor while leaving the reprojection residual
  at zero, so no quality gate in the pipeline could detect them.
  - **Marker size.** Default raised from 12 mm to 20 mm to match the printed
    sheet in `output/pdf/` (`generate_markers.MARKER_SIZE_MM`, grid spacing
    16 -> 26 mm). The 12 mm default against 20 mm markers reported depth 40 %
    short. Marker size is now also stored **per structure** in that structure's
    marker config (`defaultMarkerSizeMm`), loaded into the GUI on config load,
    and still overridable per marker via `markerSizeMm`.
  - **Calibration resolution.** `save_calibration()` wrote `image_width` /
    `image_height`; nothing read them back, so a calibration taken at one
    resolution and used at another silently scaled every distance (measured:
    +50 % depth error, 5.5 deg rotation error, 0.71 px reprojection RMS). Added
    `calibrate.read_calibration()` / `CalibrationData` and
    `describe_resolution_mismatch()`; `ArucoPipeline.start()` and
    `webcam_pipeline` now refuse to run on a mismatch. `load_calibration()`
    keeps its old two-tuple signature.
  - **UNV units.** `unv_to_json._parse_units` read `unit_code` and `factors`;
    pyuff emits `units_code`, `length`, `force`, `temp`. Every file therefore
    reported SI with a length factor of 1.0 whatever it declared, and the factor
    was never applied anyway - a Testlab geometry in millimetres was consumed as
    metres, 1000x oversized. `UNVParser.parse()` now reads the real keys and
    scales node coordinates to **metres unconditionally**. Unit code 9
    (USER_DEFINED) registered.
- `unv_to_json._parse_nodes` read `coord_sys` / `disp_coord_sys` for Dataset
  2411; pyuff emits `def_cs` / `disp_cs`, so every node's coordinate system
  silently defaulted to 0 and the CS checks never ran. Both spellings accepted.
- Geometry whose nodes span multiple coordinate systems, or use a cylindrical /
  spherical system, is now refused with an explanatory error instead of being
  read as if it were Cartesian in one frame.
- `python/test_scale_contracts.py` - 16 regression tests pinning all of the above,
  including the "wrong but reprojects perfectly" property that hid them.
- `calibrate.generate_board_image()` stretched the ChArUco board to fill the whole
  printable area, so `--generate` produced squares of ~38.0 x 39.6 mm - neither
  square nor the 25 mm the software reports. It now renders at **true physical
  scale**, centred, and refuses a board that does not fit the page. This does not
  affect calibration accuracy (camera intrinsics are invariant to the target's
  scale - verified: identical fx/fy/cx/cy for declared sizes from 0.4x to 2.0x),
  but it is the only way an operator can confirm their printed board against the
  GUI's ruler check.

### Removed

- `Claude outputs/`: tracked byte-identical duplicates of
  `output/pdf/charuco_5x7_{25,35}mm_A4.pdf`.

### Added

- `calibrate.py --generate` can now write a **PDF** as well as a PNG (chosen by
  file extension; PDF via Pillow, no new dependency) and honours `--square`,
  `--cols` and `--rows`, which it previously ignored. Every sheet carries a
  100 mm ruler line so a rescaled print is caught before it is used.
- `output/pdf/charuco_5x7_25mm_A4.pdf` - 5x7, 25 mm square / 19 mm marker,
  matching the `CHARUCO_SQUARE_M` / `CHARUCO_MARKER_M` defaults.
- `output/pdf/charuco_5x7_35mm_A4.pdf` - same grid at 35 mm square / 26 mm
  marker, nearly filling A4. Preferred for new prints: a larger board fills more
  of the frame, which improves the corner coverage that `.docs/THEORY.md` 3.3
  identifies as a calibration-quality requirement. Calibrate with
  `--square 0.035 --marker 0.026`.
- CI break from OpenCV 5.0 (`opencv-contrib-python` 5.0.0.93, PyPI
  2026-07-02): OpenCV 5 removed the legacy `cv2.aruco.calibrateCameraCharuco`
  used by `gui_calibration.py` and `calibrate.py` (and mocked in
  `test_gui_calibration.py`). Pinned `opencv-contrib-python>=4.8.0,<5.0`;
  lift after migrating to `board.matchImagePoints` + `cv2.calibrateCamera`.
- CI workflow: bumped `actions/checkout@v5` and `actions/setup-python@v6`
  (Node 20 runner deprecation warning).

### Added
- Single-marker pose sustain: `PoseLockConfig.sustain_min_markers` default
  lowered to 1. Planar point sets (one marker, or several coplanar markers)
  are now solved with `SOLVEPNP_IPPE` via `solvePnPGeneric`; both mirror
  solutions of the planar pose ambiguity are computed and the one closest to
  the Kalman prediction is kept (`LStructureDetector._solve_board_pose`,
  `estimate_pose(prior=...)`). Acquisition still requires 3 markers — with no
  prior there is no reliable way to disambiguate a single planar marker.
- Per-marker orientation axes in the AR overlay
  (`draw_overlay(draw_marker_axes=True)`, "Marker axes" checkbox): X red /
  Y green / Z blue drawn on each detected marker to catch upside-down or
  rolled prints.
- `python/gui_geometry_editor.py` - interactive synthetic-geometry editor
  ("Geometry Editor" tab, also runs standalone): click on a working plane
  (XY/XZ/YZ + offset) to insert nodes, drag to rotate, two-click node
  connection into trace lines, per-axis sliders + numeric entries for precise
  positioning, undo, JSON import/export, .unv export, hand-off to the main
  viewer.
- `python/unv_writer.py` - UNV writer (datasets 164 + 2411 + 82 via pyuff),
  inverse of `unv_to_json.py`; greedy segment-to-polyline chaining with
  pen-up separators.
- `python/test_unv_writer.py` - writer round-trip tests through `UNVParser`
  plus editor math tests (click ray, plane intersection, node picking).
- `docs/aruco_marker_best_practices.pdf` - sourced field guide on printing,
  flatness/mounting, marker orientation, size/distance/angle budgets, the
  planar pose ambiguity, multi-marker layout, calibration and lighting.

### Previously added
- `python/pose_lock.py` - pose-lock resilience layer for the board pipeline:
  `PoseLock` state machine (acquire with 3 markers, sustain with 2, coast on
  Kalman prediction up to 0.3 s through full dropouts; full-count poses are
  accepted unconditionally while 2-marker sustain poses pass an adaptive
  reprojection-RMS gate — max(3 px, 2.5x the learned baseline) — plus
  translation/rotation jump gates; `last_reject_reason` surfaces why a pose
  was refused), `MarkerCarryover` (LK optical
  flow carries recently seen marker corners through detection flicker), and
  `RoiRedetector` (projects missing board markers through the predicted pose
  and re-detects in a 2x-upscaled crop for small/distant markers).
- `python/pose_estimator.py` - board-guided recovery of rejected candidates
  via `cv2.aruco.refineDetectedMarkers`; board reprojection RMS reported in
  `PoseResult.rms_reproj_px`; `estimate_pose(min_markers=...)` override;
  `PoseKalmanFilter.coast()` / `predict_measurement()`; `FrameResult` gains
  `lock_state`, `carryover_count`, `refine_recovered_count`,
  `roi_recovered_count`.
- `python/test_pose_lock.py` - unit tests for the lock state machine, rvec
  continuity, Kalman coasting, marker carryover, and ROI re-detection.

### Changed
- `python/eyelab_gui.py` - detection diagnostics show lock state and
  recovered-marker counters; AR status marks coasting poses; hints explain
  acquire-3 / sustain-1 behaviour; new Geometry Editor tab and "Marker axes"
  toggle.

---

## [0.2.0] — 2026-07-11

Commit `f7dba8e` ("v 0.2.0"): Geometry Editor tab, `unv_writer.py`, single-marker
pose sustain (IPPE), per-marker axis overlay, aruco marker best-practice note.
Recorded retroactively: these entries were written under `[Unreleased]` at the
time and were never moved, so they sit in the blocks above. The version file was
not bumped (it stayed `0.1.0`). `git show f7dba8e -- CHANGELOG.md` shows the
original wording. This is the `0.2.000` baseline of the build counter.

## [0.1.1] — 2026-07-09

Commit `3898425` ("v 0.1.1"): `pose_lock.py` resilience layer (PoseLock,
MarkerCarryover, RoiRedetector), board-guided marker recovery in
`pose_estimator.py`. Recorded retroactively, same caveat as 0.2.0.

---

## [0.1.0] — 2026-07-08

First versioned release of the Phase 1 Webcam MVP: the full pipeline (UNV
ingest, ArUco detection, camera calibration, marker-to-mesh registration,
live AR overlay) runs on a standard webcam in Python + OpenCV, plus the
tracked Unity project baseline for the XREAL bring-up.

### Added
- `python/eyelab_version.py` - single source of truth for the version string,
  shown in the GUI title, CLI banners, and launcher.
- `python/gui_common.py`, `python/gui_calibration.py`, `python/gui_markers.py`
  - GUI split into modules: shared paths/constants, calibration & help
  sub-windows, and marker/correspondence dialogs. `eyelab_gui.py` now hosts
  only the application shell.
- `python/overlay.py` - overlay drawing extracted from the pipeline into its
  own module (`project_nodes`, `wireframe_segments`), with unit tests.
- `python/pose_estimator.py` - marker-orientation support (per-marker normal +
  roll in `marker_config.json`) enabling oriented board pose from multiple
  markers; `ArucoDetectorTuning` dataclass with `strict` / `balanced` /
  `forgiving` presets and live GUI tuning controls; per-frame detection
  diagnostics (raw/accepted/rejected counters, mean marker area).
- `python/eyelab_gui.py` - View menu (workspace tab shortcuts, control-panel
  visibility and per-section toggles), filtered-detector-image tab (FLT),
  scrollable left control panel, configurable AR loop period, detection
  diagnostics panel with health hints and board-spec ruler check; AR/FLT
  rendering is skipped for non-visible tabs.
- `python/eyelab_gui.py` - in-app Help menu with an information center, and a
  step-by-step ArUco/ChArUco calibration wizard with direct actions for board
  generation and live calibration.
- `python/eyelab_gui.py` - bottom-right 3-axis orientation globe in the UNV
  geometry preview; clicking X/Y/Z snaps the model to that axis view.
- `python/calibrate.py` - `--wizard` CLI mode that prints a lightweight
  calibration tutorial even when OpenCV is not available in the active Python
  environment.
- `eyelab_xreal/` - tracked Unity project baseline for the XREAL One Pro + Eye
  port, with Unity-safe Git ignore policy and local XREAL SDK install convention.
- `eyelab_xreal/Assets/EyeLab/` - Phase 0 folder skeleton for Bridge, Frames,
  Pose, Geometry, Calibration, and Scenes.
- `.github/workflows/ci.yml` - CI running ruff (error-level checks) and the
  unit test suite on Python 3.11.
- `.gitattributes` - line-ending normalization (LF in repo) to stop CRLF/LF
  churn between Windows checkouts and Linux agents.

### Fixed
- `python/config/marker_config.json` - marker 0 axis order; markers 4 and 6
  measured positions.
- `python/unv_to_json.py` - use `timezone.utc` instead of `datetime.UTC` so
  the parser runs on Python 3.9/3.10 as documented; previously also replaced
  deprecated `datetime.utcnow()` with a timezone-aware UTC timestamp.
- `python/eyelab_gui.py` - restored the `main()` entry point lost during
  concurrent agent edits; screenshot now logs a note when the AR view is not
  active (stored frame may be stale).
- `python/eyelab_gui.py` - stopped the UNV preview's visual axis reference from
  flipping between sides of Matplotlib's 3D box during model rotation by using a
  stable custom box/grid/axis overlay.
- `README.md`, `CONTEXT.md`, and `docs/tasks/T2.6-implementation-checklist.md`
  - updated the XREAL project layout from the old external `xreal_test` path to
  the in-repo `eyelab_xreal/` project and documented what Unity files belong in
  Git.
- Removed unused imports and placeholder-less f-strings flagged by ruff.

### Phase 1 Webcam MVP (initial implementation)

#### Environment & tooling (T1.2)
- `python/requirements.txt` — pinned dependency floors (`numpy`, `scipy`,
  `opencv-python`, `opencv-contrib-python`, `pyuff`, `pandas`, `matplotlib`,
  `pyyaml`, `Pillow`).
- `python/test_env.py` — smoke test that verifies every required library
  imports cleanly and that a webcam can be opened.
- `python/calibrate.py` — ChArUco board factory plus `load_calibration` /
  `save_calibration` helpers backed by OpenCV `FileStorage` YAML.
- `python/webcam_pipeline.py` — standalone CLI pipeline with Kalman smoothing,
  axes / wireframe toggles, and frame capture.
- `run_eyelab.bat` — Windows launcher that checks the Python version, creates
  and activates a local `venv/`, installs dependencies, and starts the GUI.

#### UNV parsing (T1.3)
- `python/unv_to_json.py` — `UNVParser` for datasets 2411 / 82 / 2420 / 164,
  with strict displacement coordinate-system cross-reference validation and a
  CLI front end.
- `python/generate_test_unv.py` — synthetic UNV generator (`--minimal`,
  `--multi-cs`, `--missing-cs`, `--large N`) for unit testing.

#### ArUco detection & pose estimation (T2.2)
- `python/pose_estimator.py`:
  - `ThreadedCapture` — daemon-thread frame grabber.
  - `LStructureDetector` — `cv2.aruco.ArucoDetector` wrapper with optional ID
    filtering, board-level `solvePnP` (`SOLVEPNP_ITERATIVE` + `solvePnPRefineLM`)
    and per-marker `IPPE_SQUARE` fallback.
  - `PoseKalmanFilter` — 12-state constant-velocity smoother.
  - `OpticalFlowTracker` — Lucas-Kanade inter-frame corner tracking between
    full detections.
  - `UDPPoseSender` — 28-byte quaternion + translation packet broadcast.
  - `ArucoPipeline` orchestrator with `process_frame()` and `draw_overlay()`.
- `python/board_config.yaml` — multi-face L-structure board layout placeholder.
- `python/generate_markers.py` — DICT_4X4_50, 12 mm marker sheet generator.
  Output files use the generic `aruco01.png`, `aruco02.png`, … naming scheme so
  printed markers can be reused across sessions.

#### Marker-to-mesh registration (T2.3)
- `python/registration.py`:
  - `MarkerCorrespondence` / `RegistrationResult` dataclasses.
  - `SpatialRegistration` — Kabsch / Procrustes solver with reflection
    correction, RMS error, per-marker residuals, condition-number quality
    metric, drift monitoring, and `transform_point` / `transform_points`
    helpers.
  - `load_marker_config` / `save_marker_config` JSON I/O.

#### GUI & AR overlay (T2.4)
- `python/eyelab_gui.py` — Tkinter application that integrates every previous
  module:
  - File menu loads a `.unv`, parses it via `UNVParser`, and renders an
    interactive 3D preview using an embedded matplotlib canvas.
  - Marker management window generates / lists / re-prints `arucoNN` sheets.
  - Camera selection drop-down with live re-probe.
  - ChArUco calibration window with live capture, persistent
    `python/config/camera_params.yaml`, and a status indicator.
  - Correspondence editor + node-picker dialog for assigning marker IDs to UNV
    nodes (visually from the 3D preview or from a node treeview).
  - AR view tab with start/stop toggle, screenshot capture, and a wireframe
    overlay rendered by transforming UNV nodes through the registered Kabsch
    transform and projecting them with `cv2.projectPoints`.
  - Session log panel with timestamped messages.
- `python/wireframe.json` — placeholder geometry for the standalone pipeline.

#### Repository hygiene
- `.gitignore` — excludes `venv/`, `__pycache__/`, `*.pyc`, generated marker
  PNGs, the calibration YAML, screenshots, and recorded video.

---

## [0.0.1] — 2026-03-17

### Added
- Initial commit (project scaffold and README stub).
