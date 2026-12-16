# EyeLab — committed engineering docs

This folder holds the **committed, public-safe** engineering documentation for EyeLab. Siemens-confidential collaboration plans (`PROJECT.md`, `TASKS.md`, full `THEORY.md`, original task specs) live in `.docs/` and are gitignored. Working rules and document precedence: [`../AGENTS.md`](../AGENTS.md).

## Where to start (in order)

1. **`../CONTEXT.md`** — verified facts: the XREAL XR Plugin 3.1.0 surface, resolved decisions, Android settings and why, the open-issues board.
2. **`HARDWARE.md`** and **`CAPABILITIES.md`** — what hardware is in hand and what is known to work on it (dated, with evidence).
3. **`tasks/T7.0-campaign-0.5.md`** — the current work: campaign 0.5 (objectives, literature, gates C0-C8, sheets, hit analysis, the 0.5.000 build, lab materials, hand-off to Claude Code §14).
4. **`tasks/T6-beampro-gates.md`** — the Beam Pro gates T6.0-T6.13 (plan, protocols, dated results) in one file: the system characterisation before the campaign.
5. **`adr/`** — architecture decisions; ADR-0001 (bridging staircase) and ADR-0004 (pose on the Beam Pro) are accepted.
6. **`../experiment/`** — what is needed to run the campaign again: protocol and guide, sheets, questionnaires, calibration prints.

Project wiki (EN/IT): **`wiki/index.html`**, a navigable summary of the system, the validation campaign, the XREAL work and the decision record. Sources in `wiki/src/`, rebuild with `python docs/wiki/build_wiki.py`. Where it disagrees with the documents here, the documents win.

## Folder structure

```
docs/
├── README.md                                    # this file
├── HARDWARE.md                                  # machines and the glasses, what each can do
├── CAPABILITIES.md                              # dated capability matrix with evidence labels
├── VERSIONING.md                                # build numbering policy
├── validation.md                                # baseline validation protocol (python/validation/)
├── validation-campaign.md                       # step-by-step campaign guide (validation.bat)
├── wiki/                                        # EN/IT project wiki
├── adr/
│   ├── 0001-opencv-bridging-staircase.md        # accepted
│   ├── 0002-registration-strategy.draft.md      # proposed
│   ├── 0003-eye-pov-rigid-coupling.draft.md     # proposed (S0-S6 stage ladder)
│   └── 0004-on-device-pose-beampro.md           # accepted 2026-11-19
└── tasks/
    ├── T6-beampro-gates.md                      # Beam Pro gates T6.0-T6.13, one section per session, results inside
    └── T7.0-campaign-0.5.md                     # campaign 0.5: plan, gates, build, hand-off (current)
```

ADRs are numbered sequentially (`NNNN-kebab-case-title.md`), Nygard format, append-only: to reverse one, write a new ADR and mark the old one `Status: Superseded by ADR-NNNN`.

## Removed documents

Retired because their work is finished or superseded. Each is still in git. The first group (2026-11-19) is read with `git show 5e9a386:<path>` (5e9a386 = build 0.4.004); the documents retired on 2026-12-16 (build 0.5.024) with `git show "$(git rev-list -n 1 HEAD -- <path>)^:<path>"`. Their conclusions live on where the right column says.

| Path | What it was | Where its content lives now |
|---|---|---|
| `docs/AUDIT-2026-09-18.md` | first code/science/doc audit (S1-S8, D1-D9) | S1-S3 fixed and guarded by tests (`python/test_scale_contracts.py`, `pose_lock`, `registration`); superseded by the 2026-10-08 audit |
| `docs/audit_verify.py` | behavioural cross-check of the 2026-09-18 findings | superseded by the unit tests above |
| `docs/AUDIT-2026-10-08.md` | project audit F01-F14, revised 9 Oct, with a Surface development sequence | F01-F03, F05, F06, F08, F11, F13, F14 corrected on 2026-10-08 (CHANGELOG); F04, F07, F09, F10, F12 on the `CONTEXT.md` open-issues board; the Surface sequence was done as the PC gates and then superseded by the Beam Pro (ADR-0004) |
| `docs/S3-HANDOVER-2026-09-25.md` | Windows native head-pose route, S3/S3b state | dead end: licence-gated IMU, identity poses; `CAPABILITIES.md` rows, `NEBULA-WINDOWS-AUDIT` §§11-14 |
| `docs/XREAL-PC-BETA-2026-10-09.md` | first look at the XREAL 3.1.2 PC beta | followed up by `XREAL-PC-GATES-G1-G3.md`; capabilities in `CAPABILITIES.md` |
| `docs/ar-freeze-diagnostics.md` | 2026-09-18/19 GUI freeze on `Start AR` | fixed 2026-09-19 (`camera_utils.CameraOpener`, paced reader); remaining item on the open-issues board |
| `docs/tasks/T5.1-eye-latency.md` | Eye latency plan for the PC gate project | closed as paused at 0.3.010; results in `XREAL-PC-GATES-G1-G3.md` §23-26, continued as T6.1 on the Beam Pro |
| `docs/BEAMPRO-HANDOVER-2026-11-10.md` | hand-over from the PC gates to the Beam Pro: state on the Surface, decisions, Beam Pro gate table | gate table at the top of `tasks/T6-beampro-gates.md`; decisions in `AGENTS.md` and the ADRs; Surface results in `CAPABILITIES.md` and `CHANGELOG.md` (0.3.x) |
| `docs/XREAL-PC-GATES-G1-G3.md` | guide and run log §1-26 of the PC-beta gate project (`unity_projects/xreal_pc_gates/`, paused 2026-11-10); still cited by that project's code | per-build results in `CHANGELOG.md` (0.2.003-0.3.010); capabilities in `CAPABILITIES.md` rows 16-18 and `HARDWARE.md` |
| `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` | Windows native route (vendor DLLs, S0-S3b); still cited by `python/xreal_native*.py`, `xreal_glasses.py`, `xreal_imu.py` | dead end (licence-gated IMU, identity head pose): `CONTEXT.md` "XREAL Eye access routes", `CAPABILITIES.md` |
| `docs/tasks/T2.6-implementation-checklist.md` | XREAL application plan with an off-device pose bridge (`EwmaStructureAnchor`, calibration scene); never implemented | superseded by ADR-0004 (pose on the Beam Pro) and the Beam Pro app in `eyelab_xreal/Assets/EyeLab/Probes/` |
| `docs/tasks/T6.0-…` to `T6.13-…md` (14 files) | one file per Beam Pro session | merged unchanged into `docs/tasks/T6-beampro-gates.md` |

## Conventions

- **CONTEXT.md** is the single source of truth for verified facts. If a doc disagrees with runtime behaviour, **the runtime wins** — correct the doc in the same change.
- **No code in CONTEXT.md** beyond brief snippets.
- **Task files** (`tasks/T*.md`) are written before a session, carry its "Done when" gates, and get a dated Results section after it. When a task is finished and its results are reflected in `CAPABILITIES.md` / `CONTEXT.md`, it may be retired into the table above.
- **Inline citations**: reference source files as `` `path/to/file.cs` `` so the path stays greppable.
