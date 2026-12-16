# EyeLab v<!-- eyelab-version -->0.5.025<!-- /eyelab-version -->

**EyeLab** is an XR-based spatial localization system designed to assist engineers performing
Experimental Modal Analysis (EMA) impact hammer testing. It overlays the measurement geometry
(parsed from Simcenter Testlab `.unv` files) on a live camera feed using ArUco marker
registration, so the operator can see exactly where each excitation point sits on the physical
structure.

This repository contains the **Phase 1 Webcam MVP** — the full pipeline runs on a standard
webcam in Python + OpenCV — plus the tracked Unity project for the XREAL bring-up.
Current XREAL planning lives in `CONTEXT.md`, `docs/adr/`, and `docs/tasks/`.

---

## Features

- **UNV parsing** — load Siemens Universal File Format geometry (datasets 2411 / 82 / 2420 / 164)
  via `pyuff`, with displacement coordinate-system validation.
- **3D geometry preview** — interactive matplotlib viewer embedded in the GUI.
- **ArUco marker generation** — DICT_4X4_50, 20 mm markers by default, named generically
  (`aruco01`, `aruco02`, …) so printed sheets can be reused across sessions.
- **ChArUco camera calibration** — 5×7 board, persistent OpenCV YAML output.
- **Marker-to-mesh registration** — Kabsch / Procrustes rigid alignment between detected
  markers (camera frame) and assigned UNV nodes, with RMS / per-marker / condition-number
  quality metrics.
- **Live AR overlay** — webcam feed with the wireframe projected through the registered
  transform, screenshot capture, session log.
- **Pose estimation** — board-level `solvePnP` (`SOLVEPNP_ITERATIVE` + LM refinement) with
  per-marker `IPPE_SQUARE` fallback, optional Kalman smoothing, optical-flow tracking
  between full detections, optional UDP pose broadcast for downstream consumers.

---

## Repository layout

```
EyeLab/
├── README.md, CHANGELOG.md, CONTEXT.md (verified facts), AGENTS.md (working rules), LICENSE
├── run_eyelab.bat           webcam GUI launcher (venv, deps, GUI)
├── campaign.bat             campaign 0.5 hits GUI on the campaign data folder
├── beampro.bat, validation.bat   Beam Pro and validation launchers
├── python/                  Python code: webcam pipeline, GUI, validation/, campaign/, xreal_gates/, tests (test_*.py)
│   └── config/              cameras, markers, geometry, targets, campaign sheet definitions
├── eyelab_xreal/            Unity project for XREAL One Pro + Eye on the Beam Pro (Assets, Packages, ProjectSettings)
├── native/eyelab_aruco/     native ArUco plugin for Android (OpenCV Android SDK)
├── unity_projects/xreal_pc_gates/   PC-beta gate project (paused 2026-11-10, not used by the campaign)
├── tools/                   build, version, adb pull and patch scripts
├── experiment/              what is needed to run the study again: protocol and guide, sheets, questionnaires, calibration prints
├── docs/                    engineering docs (start at docs/README.md), ADRs, task files, wiki
└── vendor/                  local SDKs (README only is tracked)
```

Not in the repository (gitignored): the campaign data folder (`$EYELAB_CAMPAIGN_DATA`, else
`python/campaign_runs/`), Beam Pro and validation runs (`python/beampro_runs/`, `python/validation_runs/`),
`venv/`, and the private notes in `.docs/`.

Unity-generated folders such as `Library/`, `Logs/`, `Temp/`, `UserSettings/`,
C# project files, builds, and local vendor SDK bundles are ignored. Commit Unity
source assets, scenes, package manifests, and project settings.

The Unity project expects XREAL XR Plugin 3.1.0 to be installed locally as
`eyelab_xreal/Packages/com.xreal.xr/`. That unpacked SDK folder is intentionally
ignored: the SDK is publicly downloadable, but the local package does not include
a license file granting redistribution of modified SDK binaries. After installing
the SDK locally, run `tools/patch_xreal_sdk.ps1` to apply the Android Gradle
namespace compatibility patch needed by Unity 6000.4.5f1.

---

## Quick start (Windows)

1. Install **Python 3.9+** and ensure it is on your `PATH`.
2. Double-click `run_eyelab.bat` (or run it from a terminal in the repo root).
   The script will:
   - verify the Python version,
   - create a `venv/` if one does not already exist,
   - `pip install -r python/requirements.txt`,
   - launch the GUI.
3. In the GUI:
   1. **File → Load UNV…** to import a `.unv` geometry file.
   2. **Markers → Generate…** to print an ArUco sheet (or use existing markers).
   3. **Camera → Calibrate…** to run a ChArUco calibration, saved per camera
      profile to `python/config/cameras/<profile>.yaml` (choose the profile in
      the Calibration panel). All configuration (camera profiles, marker
      configs in `config/markers/`, geometries in `config/geometry/`,
      validation targets in `config/targets/`) lives under `python/config/`
      and is shared by the GUI and the validation scripts
      (`python/eyelab_paths.py`).
   4. **Markers → Edit correspondences…** to assign each marker ID to a UNV node.
   5. Switch to the **AR View** tab and toggle the live overlay.

---

## Quick start (manual / cross-platform)

```bash
python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows
venv\Scripts\activate

pip install -r python/requirements.txt
python python/eyelab_gui.py
```

Standalone CLI pipeline (no GUI):

```bash
python python/webcam_pipeline.py --camera 0 --calibration python/config/cameras/<profile>.yaml
```

---

## Roadmap

**Phase A — Webcam MVP (this repo).** Validate the full UNV → registration → AR overlay
chain on a desktop webcam before any glasses-specific code.

**Phase B — XREAL port.** Move the same pipeline to Unity + XREAL One Pro + Eye,
targeting a generic Android APK. The first bridge is an off-device Python WebSocket
service, with native Android/OpenCV options reserved as pivots if quality requires it.

**Phase C — Impact verification & Testlab integration.** Hammer-tip tracking, hit-point
matching, and a Simcenter Testlab COM bridge for live state synchronisation.

---

## Requirements

- Python 3.9+
- A USB webcam (any resolution; 720p+ recommended for marker detection at distance)
- Printed ArUco markers (DICT_4X4_50, 20 mm default) and a printed ChArUco board for calibration.
  The configured size must match the printed size: a mismatch scales every pose
  linearly and produces no reprojection error, so nothing in the pipeline can
  detect it. Each structure stores its own size in its marker config.

Core Python dependencies: `numpy`, `scipy`, `opencv-python`, `opencv-contrib-python`,
`pyuff`, `pandas`, `matplotlib`, `pyyaml`, `Pillow`. See `python/requirements.txt`.

---

## Status

Phase 1 (Webcam MVP) — feature complete. See `CHANGELOG.md` for release history.

## License

Code: MIT (`LICENSE`). Experimental materials and released data: CC BY 4.0 (`LICENSE-DATA.md`).

## How to cite

See `CITATION.cff` (GitHub shows it as "Cite this repository").
