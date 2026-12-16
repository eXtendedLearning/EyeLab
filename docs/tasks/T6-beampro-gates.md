# T6 - Beam Pro gates (2026-11-16 to 2026-11-25, builds 0.4.000-0.4.018)

All Beam Pro bring-up gates in one file: each section is one session file as it was written (plan, protocol,
"Done when", dated results), merged here on 2026-12-16 (build 0.5.024) without changes except heading levels.
The former per-session files (`docs/tasks/T6.N-*.md`) are in git history. The campaign that followed is
[`T7.0-campaign-0.5.md`](T7.0-campaign-0.5.md); the decision to run the pose on the Beam Pro is
[ADR-0004](../adr/0004-on-device-pose-beampro.md).

## Gate plan (from the Beam Pro hand-over of 2026-11-10)

The same idea as the PC gates G1-G5: one question per gate, a protocol, logs the Python tools
read, and a "Done when".

| gate | question | done when (proposal) |
|---|---|---|
| **B0** | Does the APK install (agent, over adb) and start on the Beam Pro with the glasses as display? | the empty or minimal APK runs; SDK version, firmware and Beam Pro OS recorded in `HARDWARE.md` and `CAPABILITIES.md` |
| **B1** | Eye frames on Android: rate, resolution, format, orientation, `cam_ts` clock domain, decode lag over 5 min | `camera.csv` from the device; the lag growth says whether a decoder queue exists on Android |
| **B2** | 6DoF and 3DoF head pose on the Beam Pro, alone and with B1's camera | tracking ready time, lost events, and camera rate with tracking on |
| **B3** | Step C over Wi-Fi: frame to the PC service and pose back | per-stage table like `stages` (send, network, detection, reply); median and p90; packet loss over 10 min. **This decides C vs A** |
| **B4** | Eye calibration on the Android stream | `calib` RMS; intrinsics compared with the Surface calibration (same camera, possibly a different stream) |
| **B5** | Locked overlay on plate A, with alignment and lock filters | the compare protocol (named, once) gives still error and jitter, and a turning jump, against the Surface 9 Nov reference (§25) |

The Surface 0.3.009 session (guide §25) is still worth one run: its numbers are the PC reference
for B5.

## Sessions

| Task | Title | Former file |
|---|---|---|
| T6.0 | T6.0 — Beam Pro bring-up and host-sensor inventory (gates B0, BS) | §T6.0 |
| T6.1 | T6.1 — Eye frame chain and latency on the Beam Pro (gate B1) | §T6.1 |
| T6.2 | T6.2 — Head pose on the Beam Pro, timecode redo, stereo open (gates B2, B1t, BS-2) | §T6.2 |
| T6.3 | T6.3 — Guided runs with audio cues; motion sync, loop closure, stereo pan (gates B1t, B2, BS-2) | §T6.3 |
| T6.4 | T6.4 — Glasses drawing again, glasses check, cleaner Beam Pro screen, any-direction loop (gates B2, glasses) | §T6.4 |
| T6.5 | T6.5 — Render gate: why the square flickers, and which settings give a stable image | §T6.5 |
| T6.6 | T6.6 — Gate B3a: ArUco detection and pose on the Beam Pro's CPU | §T6.6 |
| T6.7 | T6.7 — Detection within budget on the Beam Pro | §T6.7 |
| T6.8 | T6.8 — Lean region detection on the Beam Pro | §T6.8 |
| T6.9 | T6.9 — Gate B3b: the pose in the glasses, room-fixed | §T6.9 |
| T6.10 | T6.10 — The view offset set by eye, and a solid drawing | §T6.10 |
| T6.11 | T6.11 — Per-eye calibration taps (SPAAM) | §T6.11 |
| T6.12 | T6.12 — Eye calibration on the device: taps, fit, live check, pooled rounds | §T6.12 |
| T6.13 | T6.13 — The Eye camera calibrated on the Beam Pro, with a tape check | §T6.13 |

<a id="t6-0"></a>
## T6.0 — Beam Pro bring-up and host-sensor inventory (gates B0, BS)

> Written 2026-11-16 (Beam Pro picked up that day). Parent plan: `docs/BEAMPRO-HANDOVER-2026-11-10.md`,
> table "Beam Pro bring-up gates". This file covers **B0** and a new gate **BS** (what the Beam Pro's own
> sensors give us). B1 (Eye chain and latency) is §T6.1.
> **Status 2026-11-17:** B0 passed, with step 0's versions recorded in `HARDWARE.md` (glasses SW
> `15.1.03.603_1.9.1.20260914175625_097`). BS passed: the app's inventory and the adb dumps are compared below;
> one follow-up (hidden cameras by id) rides on the next inventory run. Elsewhere "the probe logs X" is what the code is
> written to do; a result is an observation only where it is dated.

### What is in the repo for this

| piece | where | what it does |
|---|---|---|
| probe scene builder | `eyelab_xreal/Assets/EyeLab/Probes/Editor/ProbeSceneBuilder.cs` | menu **EyeLab → Probes → Create Probes Scene**: copies SampleScene to `Assets/EyeLab/Scenes/Probes.unity`, adds a `ProbeRunner`, puts it first in Build Settings |
| probe runner | `.../Probes/ProbeRunner.cs` | reads the probe to run from intent extras, else `probe.json` in the app's files folder, else shows buttons on the Beam Pro screen |
| inventory probe | `.../Probes/BeamProInventoryProbe.cs` + `Assets/Plugins/Android/BeamProInventory.java` | Camera2, sensors, displays, packages, and a timed IMU recording; read-only, opens nothing |
| run folders | `.../Probes/ProbeRun.cs` | `files/BeamProRuns/<stamp>_<probe>/` with `run.json` and CSVs, written off the main thread |
| menu | `beampro.bat` (repo root) | adb check, adb inventory, install APK, choose probe, pull runs, analyse |
| analysis | `python/xreal_gates/beampro.py` (`python -m xreal_gates bp RUN`) | inventory summary, IMU rates and delivery lag, Eye chain and timecode (T6.1); tests in `test_beampro.py` |
| permission | `Assets/XR/Settings/XREALSettings.asset` | `CAMERA` added to the XREAL additional permissions (the SDK prefixes `android.permission.`); asked when a camera probe starts, or granted ahead with `pm grant` |

Runs pulled to `python/beampro_runs/BeamProRuns/` (gitignored); analyse one with
`python -m xreal_gates bp beampro_runs/BeamProRuns/<stamp>_<probe>` from `python/`.

### Step 0 — versions and firmware (Jack; before the glasses touch the Beam Pro)

Decided 2026-11-16: accept the current updates once, record everything, then freeze until the end of the
publication campaign. Reason: SDK, MyGlasses runtime and glasses firmware are a matched set (release notes of
SDK 2.3.x and 3.1.0 tie SDK builds to MyGlasses and firmware versions; 3.1.0's 6DoF with Eye needs current
firmware). A change of firmware can change the Eye stream (exposure, crop, timestamps) and invalidate
calibrations and latency numbers, so it must be a recorded event, not a background one.

1. Record the glasses firmware **now**, on the desktop, before any Beam Pro contact
   (`python python/xreal_probe.py`, S0, or the xreal.com/ota page). It is also the pending S0 re-run.
2. Start the Beam Pro **without the glasses**. Connect Wi-Fi, apply the Beam Pro OS update and the MyGlasses /
   XREAL Store updates.
3. Connect the glasses; let MyGlasses update their firmware (community reports say it starts within
   10-20 min on Wi-Fi). Note the version shown in MyGlasses.
4. Freeze: MyGlasses developer page (tap the glasses icon 10 times with no glasses connected, per the XREAL
   FAQ). Community reports describe an OTA switch there; it is **not** in the official docs, so verify it.
   If there is none, keep the Beam Pro off Wi-Fi during the campaign period except when needed.
5. On the Surface, re-run S1 (glasses as display) to learn whether the PC-beta backup still works on the new
   firmware. Record the answer in `docs/HARDWARE.md`.
6. Write every version into `docs/HARDWARE.md` and `docs/CAPABILITIES.md`: Beam Pro build, MyGlasses,
   glasses firmware, XREAL SDK in the APK (3.1.0), Unity (6000.4.5f1). `beampro.bat` → 2 dumps the package
   versions; the firmware is read by hand from MyGlasses.

### B0 — the APK runs on the Beam Pro with the glasses as display

Prerequisite: Unity 6000.4.5f1 + Android Build Support with OpenJDK and Android SDK & NDK Tools (brings
`adb`, which `beampro.bat` finds). Installed on `lagann-0526` 2026-11-17; the first probe APK built there in
batch mode with 0 errors (compile check of the probes and `BeamProInventory.java` passed).

Steps:

1. Jack: on the Beam Pro, Settings → About → tap build number 7× → Developer options → USB debugging on.
   Connect it to the desktop; accept the RSA prompt. (Device settings are Jack's, AGENTS.md "Unity".)
2. Build the APK. Either the agent, in batch mode (AGENTS.md "Unity" allows it):
   `Unity.exe -batchmode -nographics -quit -projectPath eyelab_xreal -buildTarget Android -executeMethod
   EyeLab.Probes.Editor.ProbeSceneBuilder.BuildApkBatch -logFile eyelab_xreal/build/probes_build.log`
   (creates the Probes scene and writes `eyelab_xreal/build/eyelab_probes.apk`), or by hand: Unity 6000.4.5f1,
   open `eyelab_xreal/`, menu **EyeLab → Probes → Create Probes Scene**, Build Profiles → Android → Build to
   `eyelab_xreal/build/eyelab_probes.apk`. Compile errors in `Assets/EyeLab/Probes/` or
   `BeamProInventory.java` stop the gate: the probes were reviewed against the 3.1.0 SDK sources but not yet
   compiled.
3. `beampro.bat` → 1 (device listed), → 3 (install).
4. MyGlasses developer page → "select other MR App" → EyeLab XREAL. Put the glasses on and start it **once
   with no `probe.json`**. The Beam Pro screen first shows XREAL's controller; tap **App** in the middle to
   reach EyeLab's buttons; press "Inventory + IMU 20 s" with the Beam Pro still on the table, then
   **Quit EyeLab**. The first start also creates the app's files folder; pushing `probe.json`
   (`beampro.bat` → 4) before that would create the folder as the adb shell user, which the app may then not
   be able to read. Use → 4 only from the second start on.

Findings of the first install (2026-11-17):

- The first APK aborted at XR start (`NameResolutionException com/xreal/framework/net/binder/Connection`):
  the old SDK patch script had dropped `libs/framework.jar` from `nr_common.aar`. Fixed in the script; re-run
  `tools/patch_xreal_sdk.ps1` on any clone patched before 0.4.000.
- The Beam Pro cannot have the desktop cable and the glasses connected at once. Install over adb, unplug,
  connect the glasses, start from MyGlasses, run; then reconnect and pull the runs and
  `cache/auto_log`. Started over adb without the glasses the app stays up, but the XREAL loader times out
  waiting for the runtime service and the session is not created (expected, not a defect).
- With the glasses connected the XREAL session came up (display, tracking, IMU, grayscale cameras), but no
  buttons appeared: the player loaded SampleScene. A `data.unity3d` left in Unity's Gradle project by a May 2026
  build was packed into the APK next to the fresh scene files and won. `BuildApkBatch` now removes it before
  every build and fails when an APK holds both (CONTEXT.md, "Android settings"). Two permission dialogs
  (Unity's storage request, CAMERA at start-up) also opened on the Beam Pro screen unseen; both are gone.
- With the right scene the buttons showed (after tapping **App** on the XREAL controller screen, which switches
  the Beam Pro screen to the app's own canvas) but did not react: neither the SDK's virtual controller prefab
  nor the Probes scene has an EventSystem (the SDK samples get one from the XR Interaction Setup prefab). The
  runner now creates one with `InputSystemUIInputModule` (the project uses the Input System only).
  Any future EyeLab scene with phone-screen UI needs the same.
- The app cannot be closed from the glasses: the Beam Pro screen has a **Quit EyeLab** button; the agent can
  also `am force-stop` it. With the Beam Pro screen asleep the activity is paused and nothing runs.
- `MainThreadWatchdog.cs` (diagnostic, tag `[EyeLab watchdog]`) logs the loaded scene with its roots, and the
  main thread's frame rate every 5 s. Kept for B0/B1; remove when the bring-up is closed.
- Unity's "referenced script is missing" warnings on the `XREALVirtualController` object are the SDK's
  Editor-only hand simulator, compiled only with the XR Hands package: harmless.

**Result (2026-11-17):** passed except the last clause. The app runs with the glasses (XREAL
session, display 18, head tracking start), main thread 43-47 fps; the Beam Pro screen shows the status line,
the three probe buttons and Quit, and they react; run `20261117_220142_inventory` pulled and analysed.
Nothing is drawn in the glasses: the Probes scene has no content in front of the user, so the glasses show
only the transparent background. That is expected for these probes; seeing EyeLab content in the glasses is
the next step (B1's timecode and the overlay). Versions of step 0: all in `HARDWARE.md` (Beam Pro build, RAM and
storage, MyGlasses 2.2.2, glasses SW `15.1.03.603_1.9.1.20260914175625_097`). The APK of these runs was
stamped 0.3.012, the uncommitted build that was released as 0.4.000. From 0.4.001 the probes keep the Beam
Pro screen on while EyeLab runs and repeat the status line head-locked in the glasses.

**Done when:** the app runs with the glasses as display; the Beam Pro screen shows the status line and
the three probe buttons and Quit (or runs the chosen probe); `beampro.bat` → 5 pulls a `BeamProRuns/<stamp>_inventory`
folder; the versions of step 0 are in `HARDWARE.md`.

If the buttons do not appear: the virtual controller canvas was not found and the fallback overlay canvas
did not reach the phone screen. Report it; the timecode in T6.1 uses the same canvas.

### BS — what the Beam Pro's own sensors give

#### Questions

1. **Rear cameras.** How many camera ids does a third-party app see? Is there a logical rear camera with two
   physical members? Are the two physical cameras listed in a concurrent-camera set, or reachable as
   physical streams of the logical one? Sensor sync type (`calibrated` = hardware-synchronised exposures,
   `approximate` = not)? Intrinsics (`LENS_INTRINSIC_CALIBRATION`), lens pose
   (`LENS_POSE_TRANSLATION/ROTATION`, reference) and timestamp source (`realtime` = BOOTTIME)?
2. **IMU.** Which accelerometer and gyroscope, at what rate, with how much delivery lag, and are the event
   timestamps on BOOTTIME (they are compared with `SystemClock.elapsedRealtimeNanos` at delivery)?
3. **Displays.** Is the glasses display an Android display, with which modes and presentation deadline?

#### Protocol

- `beampro.bat` → 2: adb dumps (`dumpsys media.camera`, `sensorservice`, `display`, `usb`, getprop, packages).
  These show what the system knows, including cameras an app may not see.
- Start the app and press "Inventory + IMU 20 s" (or, from the second start on, `beampro.bat` → 4 → a and
  start the app); keep the Beam Pro **still on a table** for the 20 s IMU recording, → 5 pull, → 6 analyse.
  This shows what the app sees.
- Compare the two. Where they differ (e.g. a physical camera in dumpsys but not in the app's list) the app's
  view is the one that counts.

**Done when:** `python -m xreal_gates bp <inventory run>` prints the camera table, the IMU rates and lag,
and the displays; the answers to questions 1-3 are written into `docs/CAPABILITIES.md` (new rows) and
`docs/HARDWARE.md`.

#### Results (2026-11-17, run `20261117_220142_inventory`, the app's view)

1. **Rear cameras:** Camera2 lists ids `0` (back) and `1` (front) only. Neither is a logical multi-camera
   (capability 11 absent, no physical ids, no sync type), and the concurrent sets are `[1]` and `[0, 1]`.
   **A third-party app cannot open the second rear camera, so there is no Beam Pro stereo.** Rear `0`: array
   4088x3080, 2.16 mm, f/2.2, factory intrinsics fx 1684 / fy 1683 px at full array, principal point (2040,
   1536), about 101° horizontal field of view; distortion coefficients not given (all zero); lens offset
   (-9.5, -0.1, 0) mm from reference 0; timestamp source `realtime` (BOOTTIME); AE up to 30 fps.
2. **IMU:** ICM-4x6xx accelerometer and gyroscope (and their uncalibrated twins), 401.4 Hz with even periods,
   BOOTTIME stamps, delivered 2.1 ms after the event (median, p95 3.1 ms).
3. **Displays:** the glasses are Android display 18 "HDMI Screen", 3840x1080 @ 60 Hz in use, 1920x1080 @ 90 Hz
   also offered; presentation deadline 16.7 ms.
4. **Clocks (not asked, found):** the XREAL HMD clock in the app equals CLOCK_MONOTONIC (bracketed by two
   MONOTONIC reads at start and at end). BOOTTIME − MONOTONIC = 5969.045 s, constant to 2 µs. Beam Pro camera
   and IMU stamps (BOOTTIME) map onto the HMD clock by that one offset while the device stays awake.

**System view (adb dumps `adb_inventory_20261117_222111`, same evening):** sensors (30, same IMU parts) and
displays (same two, same modes) match the app. Cameras do not: the HAL has **4 devices, 2 of them "normal"**.
`2` is the second rear sensor (S5KJN1, 4088x3080, same reported lens data as `0`), `3` a logical rear camera
of physical `0` + `2` with sensor sync APPROXIMATE (frames not hardware-synchronised), resource cost 66 and in
conflict with `0` and `2`. Only XREAL's own camera app (`com.xreal.evapro.camera`) shows in the service log.
So stereo exists in the system but is hidden from apps, and it would not be hardware-synchronised even if
reached. The 0.4.001 inventory (`20261117_225725_inventory`) asked for ids 2-5 by name: **2 and 3 answer**
(characteristics readable; `3` lists physical `0`, `2`, sync approximate, fx 1687.5 without a principal
point), 4 and 5 do not exist. So BS-2 comes back as a question: can an app *open* `3` and get both physical
streams?

#### What BS decides (and what it cannot)

The Beam Pro's two 50 MP rear cameras are 50 mm apart. They are **not** rigidly attached to the glasses, so by
ADR-003 they cannot give the overlay pose. They can still serve as:

- **an independent fixed observer** on a tripod during validation (an external pose of the plate and,
  if a marker is put on the glasses, of the head), compared with the Eye's chain;
- **a stereo survey** of a structure's marker layout before a test;
- **an IMU / inclinometer** for the setup assistant (as `python/surface_imu.py` does on the Surface).

**Update 2026-11-17: the stereo survey above is out unless the hidden ids answer (Results): an app lists only one rear camera.** The single rear
camera still serves as a fixed observer, for a monocular PnP survey, and its IMU as an inclinometer.
Precision, for orientation only (written before the inventory): with an assumed f ≈ 960 px at 1080p, a 0.3 px
disparity error gives σZ ≈ Z²·σd/(f·B) ≈ 2.3 mm at 0.6 m (the measured rear camera, ~101° wide, has about
f ≈ 790 px at 1920 px width, so worse), worse than single-camera PnP on known markers (0.27 mm median
at 0.6 m in a noise-only synthetic sweep of plate A, 2026-10-08). Stereo's real gain is removing the planar mirror ambiguity
suspected in the B1 webcam campaign (900 mm frontal rotation jitter, October 2026), not depth precision.

**BS-2:** reopened 2026-11-17: the hidden ids answer by name. Next is a ≤ 60 s probe that opens logical
camera `3` with one YUV stream per physical camera and logs both timestamps per pair (offset and its spread
show what APPROXIMATE means here). Even if it works the pair is not hardware-synchronised.

<a id="t6-1"></a>
## T6.1 — Eye frame chain and latency on the Beam Pro (gate B1)

> Written 2026-11-16. Parent: `docs/BEAMPRO-HANDOVER-2026-11-10.md` (B1) and `docs/tasks/T5.1-eye-latency.md` (retired 2026-11-19; `git show 5e9a386:docs/tasks/T5.1-eye-latency.md`)
> (the Surface reference). Jack's direction of 2026-11-16: measure the **on-device** chain; the Surface pose
> service is no longer the target (see `docs/adr/0004-on-device-pose-beampro.md`, accepted 2026-11-19).
> First run 2026-11-17 (build 0.4.001): questions 1-3 answered, question 4 (timecode) failed and is redone in
> T6.2. Results below.

### The latency budget, stage by stage

```
exposure ─► cam_ts ─► arrival in the app ─► detection + PnP ─► lock filter ─► render submit ─► glasses photons
   [B1: clock domain]  [B1: chain probe]      [B3a, needs ADR-0004]           [B5]              [B6, external]
```

On the Surface (guide §25-26): exposure → overlay 330 ms at the 0.3 s restart threshold, of which about 105 ms
was the CPU decoder queue and 55 ms plate detection; 680-700 ms at the 1.0 s threshold. The Beam Pro question
is whether the Android SDK path has that queue at all (`libmedia_codec.so`, possibly hardware decoding).

Why it matters for the overlay: the warp of the XREAL runtime compensates the head pose at display time, not
the age of our marker pose. Each frame is paired with the head pose at its own capture time (proven on the
Surface, §24-26), so the residual depends on how exact the frame age is and how much the head moves within it.

### Questions

1. Rate, resolution, Y-plane layout and row order of the Eye stream on Android.
2. The clock domain and unit of `cam_ts`, and whether `GetHMDTimeNanos` exists and works on Android.
3. Is there a decoder queue (frame age growing over minutes, frames drained per Update)?
4. Exposure → arrival, measured optically.

### Probes (in the APK of T6.0)

- **chain** (5 min): `EyeChainProbe.cs` acquires every Eye frame with the same draining loop as the PC gates
  (acquire until nothing newer is queued, keep the newest, count the drained ones) and logs `cam_ts` next to
  CLOCK_MONOTONIC, CLOCK_BOOTTIME, CLOCK_REALTIME (libc `clock_gettime`), the HMD clock and Unity time, read at
  arrival (`eye_frames.csv`). One full-resolution Y plane every 10 s goes to `snapshots/` for orientation and
  the B4 calibration check. No detection runs.
- **timecode** (60 s): the same chain, plus `TimecodeScreen.cs` drawing a DICT_6X6_1000 marker whose id is a
  counter mod 1000 on the **Beam Pro's own screen** (the virtual controller canvas), redrawn every Unity frame
  and logged on the same clocks (`draws.csv`). Every Eye frame is saved half-size to `frames/` and decoded
  offline. Since draw and arrival are read on the same device and the same clock, no synchronisation is needed.

What the timecode measures is an **upper bound** on exposure → arrival. The excess is the Beam Pro panel's
presentation delay plus the wait for the next exposure (0 to 1 frame period, mean half). The second line,
draw → `cam_ts`, tells what `cam_ts` stamps: if it is exposure time on the arrival clock, it is ≥ 0 and
about panel delay + half a frame.

Arrival is read in Update, so it is quantised to one Unity frame. That bias is in the number and is stated.

#### Protocol (Jack)

Use the buttons on the Beam Pro screen (MyGlasses → EyeLab, then **App**). `beampro.bat` → 4 (`probe.json`)
also works, but the file stays and the probe then starts at every launch until it is removed. From 0.4.001
the status line also shows head-locked in the glasses and the Beam Pro screen stays on.

1. **Chain:** "Eye chain 5 min". Wear the glasses and look around the room normally for 5 minutes, with a
   few still periods of 10-20 s. The status reads "Chain done" at the end. The agent pulls the run over
   wireless adb (or `beampro.bat` → 5, → 6).
2. **Timecode:** "Timecode 60 s". Take the glasses off and hold them (or fix them on a stand) so the Eye looks
   at the Beam Pro screen from 30-40 cm, square in the middle of the view, screen brightness at maximum,
   room lights normal. 60 s. The marker covers the buttons while it runs; they come back at the end.
3. **Inventory again** (adds the hidden-camera check of T6.0 BS): "Inventory + IMU 20 s", Beam Pro on the
   table. Then **Quit EyeLab**.

#### Analysis

`python -m xreal_gates bp RUN` (`python/xreal_gates/beampro.py`):

- tries every clock × unit (ns, µs, ms) for `cam_ts` and keeps the one with a positive, stable age
  (0-5 s, smallest IQR); prints the others that are also plausible. If the Beam Pro has not slept since boot,
  BOOTTIME and MONOTONIC coincide and both will be plausible: that is expected, not a failure.
  *Found in the T6.0 inventory run (2026-11-17):* this Beam Pro had already slept, BOOTTIME − MONOTONIC was
  5969 s, so the two separate cleanly; `GetHMDTimeNanos` works on Android and reads CLOCK_MONOTONIC. A `cam_ts`
  on the HMD clock will therefore show up as MONOTONIC.
- age drift in ms/min (a growing age means a queue), frames drained, kept fps;
- timecode: decoded frames, row order (as delivered or flipped), draw → arrival median / p10 / p90, draw → `cam_ts`.

### Results (2026-11-17, build 0.4.001, glasses SW `15.1.03.603_1.9.1.20260914175625_097`)

Runs `20261117_225102_chain` (5 min worn, looking around) and `20261117_225617_timecode` (60 s); main thread
42 fps throughout (watchdog).

1. **Stream:** 1280x720 Y plane (stride 1280), camera period 33.53 ms (29.8 Hz), 29.2 fps kept. About 2 % of
   frames never reach the app (188 of 8916 in 5 min, longest gap 134 ms): the API hands out only the latest
   image, and the 42 fps loop sometimes misses one. ~~Rows arrive upright (snapshots: shelves, frame and coat
   stand the right way up), unlike the bottom-up Windows buffer.~~ **Corrected 2026-11-19 (T6.6 run 1): the rows
   arrive bottom-up, as on Windows.** Stored as delivered:
   - plate A's markers do not decode, and decode only after a top-to-bottom flip;
   - after that flip the plate's axes come out upright in the camera frame;
   - on a monitor in view, the window controls sit at the bottom right until the image is flipped.

   The snapshot judgement was wrong.
2. **Clock:** `cam_ts` is in ns on the HMD clock, which is CLOCK_MONOTONIC on the Beam Pro (`hmd_ns` and
   `mono_ns` give the same age; BOOTTIME differs by 5969 s and is ruled out). `GetHMDTimeNanos` is non-zero in
   every row. The Windows result (`cam_ts` on the HMD clock) carries over, so `HMD now − cam_ts` is the exact
   frame age here too.
3. **Queue:** none. Age at arrival median 152 ms (p5 127, p95 193, max 269), per fifth of the run 156, 155,
   154, 149, 148 ms: flat, no growth (drift −3 ms/min). 0 drained frames. The Surface had a 0-450 ms decode
   sawtooth on top of a 70-80 ms base; the Beam Pro has no sawtooth but a base about 70 ms higher. The age
   includes up to one Update period (24 ms at 42 fps) of read-out quantisation.
4. **Timecode: 0 of 1725 frames decoded.** The marker was in view (snapshots) but unreadable: the Eye was
   about 60-70 cm away instead of 30-40, so the marker was about 70 px wide; the screen at full brightness in
   a dim room saturated it (black cells read 200+ of 255); and the probe redrew a new id every 20 ms while the
   Eye, auto-exposing for the dark room, integrates up to a whole 33 ms frame, so most exposures held two
   ids. The last one is a design error of the probe, not of the protocol. Fix in T6.2: hold each id for
   ≥ 100 ms (3 camera frames), grey-on-black drawing at lower brightness, and use only the first frame that
   shows a new id.

### Done when

- `eye_frames.csv` from a 5-minute run on the device; resolution, fps, row order, `cam_ts` domain and unit
  written in `docs/CAPABILITIES.md`;
- the age drift says whether a decoder queue exists on Android; drained-frame counts recorded;
- a timecode median and p90 with at least 100 decoded frames;
- `GetHMDTimeNanos` status on Android recorded (works, returns 0, or the export is missing).

### Later: the photon end (B6)

The overlay's motion-to-photon cannot be read from inside the app. Two external methods, neither needed for B1:

- **Photodiode** (BPW34 or similar into an Arduino analog input, sampled ≥ 2 kHz): one diode on the Beam Pro
  screen where the app flashes a patch, one behind a glasses lens where the overlay flashes in response to an
  Eye event. Gives the panel delay that the timecode bound contains, and the full loop (Di Luca 2010,
  Presence 19(6)). Jack has the parts at home; not for tonight.
- **Slow-motion video** of screen and lens together. Galaxy M55: its Camera app has a Slow motion mode, but
  the capture rate was not found in a trusted spec sheet. Check it on the phone (Camera → More → Slow motion →
  settings) and confirm in the file (MediaInfo or `ffprobe`; Android stores the capture rate in the
  `com.android.capture.fps` tag, while the container may say 30 fps). 120 fps gives ±4.2 ms per sample,
  240 fps ±2.1 ms; averaging over ≥ 100 events reduces both.

### Regenerating `TimecodeBits.cs`

The marker table must match OpenCV's DICT_6X6_1000. It was generated with:

```python
import cv2
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
img = cv2.aruco.generateImageMarker(d, marker_id, 8)   # 8x8 cells incl. border
bits = (img[1:7, 1:7] > 127).flatten()                  # row-major, 1 = white, first bit = MSB (bit 35)
```

Checks at generation: id 0 = `0x1E3DD82A6`, id 123 = `0xB0351F9EE`; every 7th id re-rendered from the table and
detected back with `cv2.aruco.ArucoDetector` (0 errors).

<a id="t6-2"></a>
## T6.2 — Head pose on the Beam Pro, timecode redo, stereo open (gates B2, B1t, BS-2)

> Proposed 2026-11-18 after the first B1 runs (§T6.1, Results); accepted by Jack the same
> day. Built as 0.4.002, run by Jack the same afternoon: results below. Follow-up proposed in
> §T6.3.
> Parent: `docs/BEAMPRO-HANDOVER-2026-11-10.md` gate table (B2). **Run length rule (Jack, 2026-11-18):** every
> run ≤ 3 min, normally 1-2; several short runs rather than one long one.

### Why these three

- **B2** is the next gate of the hand-over: the overlay needs the head pose, and on the Surface the Eye stream
  and 6DoF together were the failure point (rows 17-18 of `CAPABILITIES.md`: throttling, a growing queue).
  B1 shows the Beam Pro has no queue; B2 checks that this holds with tracking on, and that each Eye frame can
  be paired with the head pose at its own `cam_ts` (`GetHeadPoseAtTime`, exported by the Android
  `libXREALXRPlugin.so` as on Windows).
- **B1t** finishes B1's question 4: what `cam_ts` stamps and how long exposure → arrival really is. The age
  of 152 ms is arrival − `cam_ts`; the timecode tells how far `cam_ts` is from the light.
- **BS-2** costs one 30 s run: B1's inventory showed the hidden logical rear pair (id `3` = `0` + `2`) answers
  by name. Whether an app may open it decides whether the Beam Pro can be a stereo observer at all.

### Probe changes (one APK, buttons on the Beam Pro screen as now)

| change | detail |
|---|---|
| chain default 2 min | was 5 min; age was flat within the first minute, 2 min is enough for drift |
| **Head pose** probe (new, `HeadPoseProbe.cs`) | every Update: head pose and tracking state from the XR input device, `GetTrackingType`, the HMD clock (`head.csv`); events: mode switch requested and done with its duration, tracked/untracked, jumps > 10 cm in one frame (`events.csv`). With the Eye on: for each kept frame, `GetHeadPoseAtTime(cam_ts)` next to the pose at arrival (`eye_pose.csv`), so the head motion inside the frame age is measured. Each head run sets its own mode first; the 3DoF run switches back to 6DoF at the end |
| **Timecode** fixed | each id held for ≥ 100 ms (3 camera frames); marker grey (about 60 %) on black, not white on white; analysis uses only the first frame that shows a new id. Draw times still logged per Unity frame |
| **Stereo open** probe (new, Java) | opens logical camera `3` with one small YUV stream per physical id (`0`, `2`), 30 s, logs both sensor timestamps per pair and any refusal. Saves a few frame pairs. No other camera use at the same time |
| **glasses view** (new, `GlassesView.cs`) | Jack on 0.4.001: no status in the glasses, only Unity's sky, out of focus and moving with the head. The Probes scene has no tracked camera rig and clears to the skybox. Now the XR camera clears to black (see-through), follows the XR head pose before each render, shows the status as two short lines 2 m ahead, and places a 40 cm blue square and cross 1.5 m ahead **fixed in the room** once tracking is up: the visual check of 6DoF |

### Session (Jack, about 15 min of runs; agent pulls over wireless adb in between)

Start EyeLab from MyGlasses, tap **App**. Each run is one button; the buttons come back when a run ends.
First look in the glasses: the green status and, after a second, the blue square ahead. Say if either is
missing; the runs are still valid without them.

1. **"Timecode 60 s"** (B1t): glasses off, Eye 30 cm from the Beam Pro screen, marker filling a good part of
   the view. Room lights **on**, Beam Pro brightness about half.
2. **"Head 6DoF 2 min"** (B2a, Eye off): stand still 20 s, look around slowly 30 s, turn 90° left and back,
   two steps forward and back, still 20 s. Watch whether the blue square stays where it is.
3. **"Head 6DoF + Eye 2 min"** (B2b): the same moves.
4. **"Head 3DoF + Eye 1 min"** (B2c): the app switches to 3DoF itself (a short black flash), then back to 6DoF
   at the end. Still 20 s, look around 40 s.
5. **"Stereo 30 s (on table)"** (BS-2): Beam Pro on the table, rear cameras towards something with texture
   (the ChArUco board if at hand). Then **Quit EyeLab**.

"Eye chain 2 min" and "Inventory + IMU 20 s" stay on the screen for repeats; not needed this session.

### Done when

- **B1t:** ≥ 100 decoded first-of-id frames; draw → `cam_ts` and draw → arrival medians and p90.
  Tells whether `cam_ts` is exposure time and how much of the 152 ms is before arrival in the app.
- **B2:** tracking-ready time after start and after a mode switch; lost/relocalised events; head pose
  rate; with the Eye on: Eye fps (still ≈ 29), age (still flat), `GetHeadPoseAtTime(cam_ts)` success rate,
  and the head rotation and translation within the frame age while turning (the error a missing
  compensation would leave). Rows in `CAPABILITIES.md` like 17-18 for the Beam Pro.
- **BS-2:** opened or refused (with the error). If opened: rate of each stream and the pair timestamp
  offset (median, spread). A spread of more than a few ms means no stereo for moving scenes.

### Results (Jack's session 2026-11-18, 0.4.002)

Runs `20261118_144846_timecode`, `_145023_head`, `_145231_head_eye`, `_145457_head_eye_3dof`, `_145609_stereo`
(pulled to `python/beampro_runs/`, `python -m xreal_gates bp`). The Unity log was lost: the logcat main buffer
had rolled over by the time of the pull (it starts at 15:03, the app at 14:48).

**B1t, timecode** (done-when met: 523 first-of-id frames). 1160/1720 frames decoded. First frame of each id:
draw → `cam_ts` median 111 ms (p10 95, p90 131), draw → arrival 247 ms (p10 216, p90 267). The p10-p90 spread
(36 ms) is one camera frame, as expected from the 100 ms hold. So `cam_ts` is never before the light; the 95 ms
floor is Beam Pro display latency (Unity set → pixels lit, through the XREAL virtual-controller canvas) plus
whatever `cam_ts` sits after the exposure. **The timecode cannot split those two**: it needs a display whose
latency is known. Next: measure exposure against `cam_ts` with motion instead (head pose vs image motion,
T6.3), which needs no display.

**B2, head pose.**

| run | result |
|---|---|
| 6DoF, Eye off | 48.7 Hz (one per Update), tracked 100 % from the first row, no jumps > 10 cm. Jack was still looking for the square (late, see below), so the moves did not follow the protocol: no still window to judge |
| 6DoF + Eye | Eye 29.2 fps, 0 drained, age 129 ms (IQR 14), drift +0.8 ms/min: **no queue with 6DoF on** (contrast the Surface, row 18). `GetHeadPoseAtTime` answered for 3476/3476 frames at `cam_ts` and at arrival. Head motion within the frame age: rotation median 1.5°, p90 4.9°, max 23°; translation median 7 mm, p90 32 mm (1.5° is 39 mm at 1.5 m: compensation is required, and available). Still phase 0.6° and 2.3 mm over 5 s. **Three silent relocalisation jumps** of 262, 221 and 827 mm at 63-69 s while walking back after a 180° turn, tracking state "tracked" throughout; the end position differs from the start by about 0.9 m and 9 cm in height, unknown whether Jack returned to the same spot |
| 3DoF + Eye | switch to 3DoF 0.68 s (position jumps 0.89 m, to the 3DoF origin), back to 6DoF 2.0 s. Eye 29.3 fps, age 140 ms, no queue. Still 0.45° / 0.4 mm |

**BS-2, stereo: opens.** Logical camera `3` streams both physical ids (`0`, `2`) at 640x360 in one session,
809 captures in 30 s (27.3 Hz), no refusal. The frames show a real baseline (the board shifts sideways between
the two). Both images of a pair carry the **same** image timestamp; the per-physical result timestamps start
equal and settle at exactly 66.322 ms apart (two frames, constant to the nanosecond). Both are HAL stamps, not
measurements: the timestamps cannot say whether the exposures are simultaneous. Next: a pan test (T6.3).

**Glasses view (Jack):** the green status appeared only about a minute after the start, during the timecode
run (glasses off the head then); the blue square appeared after it, not aligned with the wall (by design: it
faces the start direction), and its edges and cross shimmered, while text was clean. Cause of the shimmer: the
Android pipeline asset (`Mobile_RPAsset`) renders at **render scale 0.8 with MSAA off**, so hard-edged thin
quads alias as the head moves; text is soft-edged through the font atlas. The same will hit the overlay
wireframe. Cause of the delay: not known (log lost; one candidate is the glasses' wear sensor blanking the
display while they are off the head). Jack's request: **audio cues and guided prompts**, so he watches the
glasses and not the clock.

### After this

B3 in the hand-over is "Step C over Wi-Fi" (pose computed on the PC). ADR-0004 (draft, proposed) puts the
pose on the device instead; which one B3 measures is Jack's decision (AGENTS.md: changing the ADR-001 bridge
is his). B4 (Eye calibration on the Android stream) needs only the existing calibration capture ported to
the probe APK and is independent of that decision.

<a id="t6-3"></a>
## T6.3 — Guided runs with audio cues; motion sync, loop closure, stereo pan (gates B1t, B2, BS-2)

> Proposed 2026-11-18 after the T6.2 session (§T6.2, Results); accepted by Jack the
> same day. Built as 0.4.003 and installed on the Beam Pro; not run yet. Analyser: `python -m xreal_gates bp RUN`
> (`xreal_gates/guided.py`, tested on synthetic runs: the offset fit recovers a known exposure offset to 1 ms).
> Run length rule (Jack, 2026-11-18): every run ≤ 3 min, normally 1-2.

### Why

- **Jack:** he wants to watch the glasses, not the clock or the Beam Pro screen. The T6.2 head run had no
  usable still window because the moves were not followed, and the relocalisation jumps cannot be judged
  without knowing whether he stood back on the start spot.
- **B1t:** the timecode bounds exposure → `cam_ts` only together with the Beam Pro display latency. Head
  motion seen by the Eye (image shift) against the head pose (IMU-driven, `GetHeadPoseAtTime`) gives the
  exposure time without any display.
- **BS-2:** the rear pair opens, but its stamps are synthetic; only image motion shows whether the two
  exposures are simultaneous.
- **Glasses view:** shimmering square, late first content.

### Changes (one APK)

| change | detail |
|---|---|
| **Cue scripts** (new) | each run is a list of steps (instruction, seconds). At each step: a spoken prompt (Android `TextToSpeech`, English; if no engine is available, beeps only, logged), a tone, the instruction large in the glasses and on the Beam Pro screen, a bar for the step's time left. Three ticks before a move. A long tone at the end. 5 s "get ready" after the button. Every step start is logged in `events.csv` (`cue,<step>`), so the analyser cuts the run into still / turn / walk phases |
| **Head 6DoF loop** (Eye on, as in use) | cued: still 15 s on a marked spot → look left, right, up, down → turn 90° left, back, 90° right, back → walk 2 m forward, turn, walk back to the mark, face the start direction → still 15 s. Analyser: still jitter per still phase, turn angle read vs 90°, **loop closure** (end − start position) and every jump with its phase. About 100 s |
| **Motion sync** (Eye + head) | cued: face a textured wall or the board 1-2 m away, still 5 s, shake left-right 12 s and nod up-down 8 s, about once a second (a soft tick every half second), still between. Saves every frame at 320x180 and the native head pose every 5 ms of HMD time (`pose_grid.csv`). Analyser: image shift between consecutive frames (phase correlation) fitted linearly against the head rotation between the two frame times shifted by a trial offset; the offset with the best fit (R²) is exposure − `cam_ts`. 38 s |
| **Stereo pan** | Beam Pro in hand, rear cameras at a textured scene; cued: still 4 s, pan left-right slowly 10 s, quickly 10 s. Saves every image of both sensors at 160x90 (`stereo_thumbs_<id>.bin`) and records the Beam Pro gyroscope (`imu.csv`). Analyser: the same fit per sensor against the integrated gyroscope; the difference of the two offsets is the exposure offset between the sensors. 33 s |
| **Glasses view** | Android pipeline asset: MSAA 4x and render scale 1.0 (now 0.8, off), recorded in CONTEXT.md as a Beam Pro setting; the square drawn from a soft-edged texture with mipmaps; a **Place square** button puts it 1.5 m ahead again; "EyeLab starting" shown from the first rendered frame |
| **App log file** | every Unity log line also goes to `files/BeamProRuns/app_log_<stamp>.txt`, with the times of the first glasses frame, the first valid head pose and the square placement. The logcat buffer rolls over in about 15 min, so the T6.2 log was lost |

Timecode, 3DoF and the eye chain stay as buttons for repeats.

### Session (about 10 min of runs)

1. Glasses on from the start. Say when the green text and the square appear (the app logs it as well);
   **Place square** if it is in a bad spot.
2. **"1 Guided: head loop + Eye (100 s)"**: put a mark on the floor (tape, a sheet of paper), face a wall, tap,
   follow the voice. Each step comes with a tone; three ticks mean a move is coming.
3. **"2 Guided: motion sync (40 s)"**: face a textured wall or the board, 1-2 m; follow the voice.
4. **"3 Guided: stereo pan (35 s)"**: Beam Pro in hand (glasses can stay on), follow the voice. Then **Quit EyeLab**.

The guided buttons are green on the left; the T6.2 runs stay on the right for repeats.

### Done when

- **Cues:** every step logged; Jack can run without looking at the Beam Pro.
- **B2:** loop closure and jumps per phase; still jitter per still phase; turn angles.
- **B1t:** exposure − `cam_ts` with a correlation peak clearly above its neighbours; then the age at arrival
  splits into before `cam_ts` and after.
- **BS-2:** exposure offset between sensors `0` and `2`: under about 2 ms means a usable stereo pair for
  moving scenes; one or two frames means static scenes only.
- **Glasses:** square edges steady (Jack); time to first glasses frame known.

### Results (Jack's session 2026-11-19, 0.4.003)

Runs `20261119_112804_loop`, `_113001_sync`, `_113047_pan` and `app_log_20261119_112702.txt` (pulled to
`python/beampro_runs/`). Jack: the voice is "perfect"; nothing at all appeared in the glasses for the whole
session; the Beam Pro screen is cluttered and overlaps the XREAL controller's App and Home buttons; the
cues should say beforehand where free space is needed.

**Cues:** done-when met. 16, 6 and 5 steps logged; Google TTS, British English voice. Jack ran without
looking at the Beam Pro.

**B1t, motion sync: closed.** 1094 consecutive Eye frame pairs against the native head pose every 5 ms.
Exposure − `cam_ts` = **−2.5 ms** (block bootstrap p5-p95 −3.5 to −1.5 ms; shake −4.5, nod −3.0, each
still phase within ±3.5). So `cam_ts` is the exposure time (mid-exposure) to within about 3 ms, on the
tracker's own pose clock, which is what the overlay correction needs. Frame age at arrival is then
exposure → app: **110 ms** this session (IQR 10, flat), against 129-152 ms on 17-18 Nov. Read with the
timecode (draw → `cam_ts` 111 ms, T6.2), the Beam Pro screen itself takes about 95-110 ms from Unity's draw
to light. The fit's peak is broad (R² 0.994 at the best, 0.990 at ±10 ms) because the shake is slow against
33 ms frames; the bootstrap, not the width, gives the precision.

**BS-2, stereo pan: closed, static scenes only.** 638 + 637 images at 160x90 (the pair ran at 20 Hz in
hand), Beam Pro gyroscope at 401 Hz. Against each sensor's **own** result timestamp both sensors fit at
+37.0 and +39.5 ms (exposure centre after `SENSOR_TIMESTAMP`, the start of the exposure, at 50 ms frames).
Against the image timestamp, sensor 2 fits at +120 ms: **both images of a pair carry sensor 0's timestamp,
and sensor 2 exposes about 80 ms later** (the results' own stamps: median 76 ms, p5-p95 24-125 ms, so the
offset also varies). The per-sensor result timestamps are true to within about 3 ms. The two rear cameras
are therefore not a synchronised stereo pair: they can triangulate a still scene, not a moving one.

**B2, loop:** tracked 100 %, pose 59 Hz, no jump > 10 cm (the 22-83 cm jumps of T6.2 did not recur).
Still phases: 7.5 and 9.5 mm median spread, yaw range about 2°. Turns read −84°, +88°, +93°, −95° for 90°
moves and +173° for "turn around". **Loop closure after 2 m out and back to the same floor mark: 259 mm
horizontal, +30 mm in height, yaw −1.0°.** Eye 29.7 fps, no queue.

**Glasses: nothing shown, though Unity drew.** The app log has the first glasses frame and the first head
pose at 7.9 s, the square placed at 8.2 s and re-placed six times with the button, the main loop at 58-59
fps throughout. In 0.4.002 the loop ran at 48 Hz with the glasses drawing. The only rendering change in
0.4.003 was MSAA 4x and render scale 1.0 on the Android pipeline, so they are the prime suspect: the XREAL
display path probably does not take multisampled eye buffers, and the loop then ran at the phone's 60 Hz.
Not proven; 0.4.004 reverts both and logs the XR display subsystem's own counters (§T6.4). That Eye age fell
to 110 ms in the same session may be the same cause (less GPU load); to recheck with the glasses drawing.

<a id="t6-4"></a>
## T6.4 — Glasses drawing again, glasses check, cleaner Beam Pro screen, any-direction loop (gates B2, glasses)

> Proposed and accepted by Jack on 2026-11-19, after the T6.3 session (§T6.3, Results).
> Built as 0.4.004; run on 2026-11-19 (Results below). Runs ≤ 3 min (Jack, 2026-11-18).

### Why

- **The glasses showed nothing** in 0.4.003 while Unity drew. The only rendering change was MSAA 4x and
  render scale 1.0 on the Android pipeline asset (`Mobile_RPAsset`), so both are reverted to the 0.4.002
  values (MSAA off, 0.8), which drew. The soft-edged square from 0.4.003 stays: it addresses the shimmer
  without MSAA.
- **Nobody knew what the glasses showed** until Jack said so afterwards.
- **Beam Pro screen (Jack):** too cluttered, and the probe buttons overlapped the XREAL controller's App,
  trigger pad and Home buttons (their layout in the SDK prefab: App 540 px above centre, Home 770 below,
  the trigger pad 555x549 in the middle, on a 1080x2400 reference).
- **Free space (Jack):** the loop said "walk two metres forward" without warning, and depended on direction.

### Changes

| change | detail |
|---|---|
| rendering | `Mobile_RPAsset` back to MSAA off and render scale 0.8 (the 0.4.002 values) |
| XR display counters | every 5 s in the app log: display running, render passes, refresh rate, **frames presented per second**, dropped frames, app and compositor GPU time, motion-to-photon, eye texture size, render scale, Unity fps. Tells whether frames reach the glasses at all |
| glasses check | at start the voice says what should be visible; three buttons at the top of the screen, **I see text + square / Text only / Nothing**; the answer goes into the app log and every run's `run.json` (`glasses_seen`) |
| Beam Pro screen | an opaque cover over the XREAL controller (its buttons cannot be hit by mistake); one centre column: the glasses check, the three guided runs, Place square ahead, **Archive** (the older runs, with Back), Quit |
| loop cues | the first prompt says the space needed: about 1 m of free floor on **any one side**; the walk is two steps towards whichever side is free, a 4 s stop, back onto the mark facing ahead. No direction, no turning round. About 95 s |
| sync, pan cues | say "stand anywhere" / "anywhere" first; sync still needs a textured wall 1-2 m ahead |
| analyser | the loop also reports how far the walk went (the closure is read against it) |

### Session (about 3 min of runs)

1. Glasses on. Start EyeLab from MyGlasses, tap **App**. When the voice asks, tap what you see at the top of
   the screen.
2. **1 Head loop + Eye (95 s)**: put a mark on the floor anywhere with 1 m free on some side; follow the voice.
3. **2 Motion sync (40 s)**: face a textured wall or the board 1-2 m away.
4. **3 Stereo pan (35 s)**: Beam Pro in hand. Then **Quit EyeLab**.

### Done when

- **Glasses:** text and square visible (Jack's answer), presented frames ≈ the refresh rate in the log. If
  not: the counters say whether frames reach the compositor, which separates an app problem from a glasses one.
- **B2:** a second loop closure, with a shorter walk (about 1 m), to compare with 259 mm after 2 m.
- **Repeat check:** motion sync and pan once more, to see that −2.5 ms and the 80 ms sensor offset hold. The Eye
  age should be compared with the glasses drawing (110 ms in T6.3 while they were not).

### Results (2026-11-19 session, 0.4.004)

Runs `20261119_145137_loop`, `20261119_145316_sync` and `20261119_145403_pan`, plus `app_log_20261119_145112.txt`.

- **Glasses draw again.** First glasses frame 8.0 s after start, square placed at 8.3 s. Jack answered
  **I see text + square** at 21 s. Reverting MSAA 4x and render scale 1.0 fixed the empty glasses.
- **The square flickers (Jack).** The display counters show the likely mechanism. The glasses refresh at
  60 Hz, but Unity draws only **41-49 fps**, idle as well as in runs (the watchdog shows 45 fps before any
  probe starts).
  - The present count is 1 or 2 per frame: some frames are shown twice, so world-fixed content stutters
    against the head motion.
  - In 0.4.003, with nothing reaching the glasses, Unity ran at 58 fps. So drawing the stereo view is what
    costs the 13 fps.
  - Dropped frames read a constant 60-61 per sample and motion-to-photon about 33 ms. App and compositor GPU
    times are not reported by the XREAL provider.
  - Not separated yet: frame pacing (45 on 60) versus aliasing (render scale 0.8, eye texture 1968x1134, no
    MSAA). This is the next gate (T6.5).
- **Loop (B2).**
  - Walk: 851 mm from the mark. Closure: **84 mm horizontal**, yaw +0.4 deg, no jumps.
  - **Height: +104 mm.** The height did not move during the walk. It rose by about 120 mm during the
    look up / look down / look centre steps and stayed there, from -27 mm in still_1 to +80 mm from the
    turns onwards.
  - A head pitch cannot lift the glasses 10 cm, so this is a tracker error tied to looking at the floor or
    ceiling. T6.3 had +30 mm. It matters between marker sightings, not once ArUco re-registers.
- **Motion sync.** Eye exposure − `cam_ts` = **−0.5 ms** (R² 0.993, 1070 pairs); T6.3 had −2.5 ms. `cam_ts`
  is the exposure time within about 3 ms.
- **Eye frame age.** 133 ms in the loop and 138 ms in sync while the glasses drew, against 110 ms in T6.3
  while they did not. Drawing costs about 25 ms of Eye latency as well as fps.
- **Stereo pan.**
  - Sensor 2 versus sensor 0: **+14.5 ms** this time, against about 80 ms in T6.3. The two physical result
    timestamps differ by a median 0 ms, p95 70 ms.
  - The fits are wide (peak width about 90 ms, R² changes by 0.001 at ±10 ms), so neither number is sharp.
  - Either way the offset is not fixed: the rear pair stays still-scenes only.

<a id="t6-5"></a>
## T6.5 — Render gate: why the square flickers, and which settings give a stable image

> Asked for by Jack on 2026-11-19 after the T6.4 session ("I see the box but with flickering"), as an extra
> gate next to B3. Built as 0.4.005; run on 2026-11-19 (Results below). From 0.4.006 the run has five settings
> (about 85 s): SMAA and MSAA are gone.
> ADR-0004 (accepted the same day) puts **operable** first: a very stable image and the lowest latency. A
> setting that looks better but costs frame rate is judged against that.

### Why

In T6.4 the glasses drew, but the room-fixed square flickered. The app log shows:

- Unity draws **41-49 fps** against a **60 Hz** display, idle as well as in runs. The compositor shows some
  frames twice (present count 1 or 2).
- Rendering is at **0.8 render scale**, with no MSAA, HDR on, post-processing on and shadows on (URP template
  defaults).

Two causes are possible, and the counters alone cannot separate them:

| cause | what it predicts |
|---|---|
| **frame pacing** (fps below the refresh rate) | room-fixed content stutters or doubles while the head moves; head-locked content is steady; a setting that reaches 60 fps is steady |
| **aliasing** (render scale 0.8, no anti-aliasing) | edges crawl even head-locked and when still; MSAA or SMAA helps the hard grid; the soft, mipmapped square suffers less |

The square is a soft-edged mipmapped texture: MSAA and SMAA act on geometry edges, not on a texture's alpha.
The measurement overlay will be thin geometry. So the glasses now also show a **hard grid** (40 cm, 3 mm
strips and two diagonals) to the right of the square.

### The run (button **4 Rendering**)

Settings are switched live and announced by number only, so the rating is blind. Each setting lasts 15 s:
hold still 5 s, turn slowly 6 s, rate 4 s. During the run the Beam Pro screen shows four buttons:
**Steady / Edges shimmer / Flicker or judder / Nothing visible**. The last tap within a setting is its rating.

| # | id | render scale | MSAA | HDR, post, shadows | other |
|---|---|---|---|---|---|
| 1 | `now` | 0.8 | off | on | the 0.4.004 settings |
| 2 | `head_locked` | 0.8 | off | on | square and grid held 1.5 m ahead of the head |
| 3 | `lean` | 0.8 | off | off | |
| 4 | `lean_06` | 0.6 | off | off | does fps reach 60? |
| 5 | `lean_10` | 1.0 | off | off | |
| 6 | `smaa` | 0.8 | off | off | post-processing with SMAA only (volume off) |
| 7 | `msaa_2` | 0.8 | 2x | off | last: 4x emptied the glasses in 0.4.003 |
| 8 | `lean_again` | 0.8 | off | off | do the glasses come back after MSAA? |

At the end the settings are restored to what they were before the run.

Every frame goes to `render.csv`:

- the setting and cue step, Unity's frame time;
- the XR display's present count, dropped count and motion-to-photon;
- XREAL's extended, early and teared frame counters (`XRStats`);
- render scale and MSAA.

The run's `run.json` also records XREAL's own target frame rate (`XREALPlugin.GetTargetFrameRate`).

Analyse with `python -m xreal_gates bp <run>`. It prints one line per setting: fps, frame time median and
p95, the share of frames over one refresh, frames shown once and twice or more, motion-to-photon, the counter
deltas, and the rating.

### Session

After **Quit**, start EyeLab again from MyGlasses. Answer the glasses check, then tap **4 Rendering** and follow
the voice. Stand anywhere; no walking is needed. If the glasses go blank at setting 7, wait for setting 8 and
rate it.

### Done when

- **Cause named:** pacing, aliasing or both, from the ratings against fps and the present counts.
- **A default chosen** for the overlay build: the cheapest setting rated *steady* for both the square and the
  grid, with its fps. If none is steady, the next step follows from the cause:
  - pacing: cut GPU work further, or try XREAL's target frame rate;
  - aliasing: geometry and line-width rules for the overlay.
- **Margin recorded** for ADR-0004's portability: the fps of the chosen setting, against 60, on the Beam Pro.
  B3a's detection must fit beside it.

### Results (2026-11-19 session, 0.4.005, run `20261119_174142_render`)

Glasses check "all" at 19 s. XREAL's own target frame rate reads −1 (not set); Unity's is 120.

| # | setting | fps | frame time med/p95 ms | > 1 refresh | shown 2x+ | m2p ms | Jack's rating |
|---|---|---|---|---|---|---|---|
| 1 | `now` (0.4.004) | 45.2 | 17.9 / 35.7 | 35 % | 37 % | 33.0 | not rated (he said: flickers) |
| 2 | `head_locked` | 44.7 | 17.8 / 35.9 | 36 % | 25 % | 32.9 | steady |
| 3 | `lean` | **59.9** | 16.9 / 20.3 | 2.8 % | 24 % | 32.9 | steady |
| 4 | `lean_06` | 59.9 | 16.8 / 21.0 | 5.6 % | 14 % | 32.6 | steady |
| 5 | `lean_10` | 59.9 | 16.8 / 20.8 | 4.9 % | 0 % | 31.2 | steady |
| 6 | `smaa` | 31.7 | 33.2 / 40.7 | 86 % | 36 % | 31.7 | edges shimmer / flicker or judder |
| 7 | `msaa_2` | 59.8 | 16.8 / 20.6 | 4.7 % | 25 % | 32.2 | **nothing visible** |
| 8 | `lean_again` | 59.9 | 16.8 / 20.4 | 4.1 % | 7 % | 32.3 | **nothing visible** |

- **Cause: frame pacing.** The 0.4.004 settings draw 45 fps, and a third of the frames take two refreshes. The
  same content head-locked was rated steady at the same 45 fps, so the flicker is room-fixed content juddering
  while the head moves, not edge aliasing. HDR, post-processing and shadows (URP template defaults that EyeLab
  never uses) cost the missing 15 fps; without them Unity holds 59.9 fps at render scale 0.6, 0.8 and 1.0, and
  all three were rated steady. Jack: "We have stability in 2 to 5."
- **SMAA** halves the frame rate (post-processing pass) and brings the judder back. Not used.
- **MSAA blanks the glasses, and they stay blank.** Twice now (4x in 0.4.003, 2x here): Unity keeps drawing at
  60 fps and the XR display reports frames presented, but nothing reaches the glasses. Setting 8 (MSAA off
  again) stayed blank, and so did a restart of EyeLab (app log `174414`: XR display running, 49 fps, glasses
  check "nothing"). Recovery needs the glasses reconnected (or the Beam Pro restarted); that is Jack's. MSAA
  is banned: `RenderProbe.Apply` throws on it. (Jack remembered setting 6 as the black one; his taps put it
  at 7.)
- `present` count and the teared counter do not track the ratings well (`lean` 24 % shown twice at 59.9 fps,
  `lean_10` 0 %); motion-to-photon is 31-33 ms in every setting. Treat them as context, not as the measure.

**Default from 0.4.006: `lean` at render scale 0.8**, applied at start-up by `RenderProbe.ApplyDefaults` (URP HDR,
MSAA, camera post-processing, shadows, anti-aliasing and the global volume off). 0.8 rather than 1.0: both are
rated steady at 59.9 fps, and 0.8 keeps more GPU headroom (fewer frames over one refresh: 2.8 % against 4.9 %);
the overlay's thin lines may ask for 1.0, which T6.6 and the overlay build revisit.

**Margin for ADR-0004:** fps is capped by the 60 Hz display, so it cannot show headroom by itself; the frame
time p95 (20 ms at 0.8) and the share over one refresh are the measure. B3a (T6.6) runs detection beside this
setting and reports the same two numbers.

<a id="t6-6"></a>
## T6.6 — Gate B3a: ArUco detection and pose on the Beam Pro's CPU

> Written 2026-11-19, built as 0.4.006. Run 1 (2026-11-19, 0.4.006): bench done, live found nothing because the
> Eye rows reached the detector bottom-up (results below). Fixed in 0.4.007. Run 2 (2026-11-20, 0.4.007): cost,
> parity and age met, render margin not met (detection keeps the CPU busy); the plugin's ambiguity ratio was wrong,
> fixed in 0.4.008 (plugin ABI 2). Next: T6.7 (§T6.7, built 0.4.009), then B3b. Parent: ADR-0004 (accepted 2026-11-19: the pose runs on the
> device, option A2, OpenCV Android SDK in a native plugin, with a parity test). One run of about 90 s plus a
> bench of a few seconds. Needs plate A (markers 30, 31, 32; 20 mm).

### Why

ADR-0004 puts **operable** first (a stable image, the lowest latency) and **portable** second (no Beam-Pro-only
dependency on the pose path; no frame budget without a measured margin). B3a answers three questions before the
pose path is built on the device:

1. **Cost.** How long do CLAHE, detection and the board pose take on the Beam Pro's CPU, with one thread and
   with OpenCV's default threads?
2. **Margin.** Does the glasses' render loop keep 60 fps (T6.5's lean default) while detection runs on every
   Eye frame beside it? How old is a pose when it is ready (`end − cam_ts`)?
3. **Parity.** Does the device give the same markers, corners and pose as the Python pipeline on the same
   frames? Then the Python tools and tests stay valid for the device.

### What was built (0.4.006)

| part | where |
|---|---|
| native plugin, C ABI: `ela_create`, `ela_set_board`, `ela_process` (CLAHE, `ArucoDetector.detectMarkers`, `Board.matchImagePoints`, IPPE for planar point sets with the ambiguity ratio, else iterative, then `solvePnPRefineLM`, reprojection RMS), `ela_set_threads` | `native/eyelab_aruco/eyelab_aruco.cpp` |
| build: Unity's NDK r27c and SDK CMake, OpenCV 4.13.0 Android SDK static libraries (same version as the Python venv), `c++_static`, `-z max-page-size=16384`; output 6.4 MB, needs only Android system libraries | `tools/build_aruco_plugin.sh`, `native/eyelab_aruco/CMakeLists.txt` |
| C# wrapper | `eyelab_xreal/Assets/EyeLab/Aruco/ArucoNative.cs` |
| probe **5 Detection**: bench, then live | `eyelab_xreal/Assets/EyeLab/Probes/DetectProbe.cs` |
| frame set and report with the parity test | `python/xreal_gates/b3a.py`, `python -m xreal_gates b3a-set`, `python -m xreal_gates bp <run>` |

The OpenCV SDK is not in git: `vendor/opencv-android/` (gitignored), from the official release asset
`opencv-4.13.0-android-sdk.zip` (318,235,406 bytes, SHA-256 `edfda20f…020f0f`, as GitHub publishes it).

Not mirrored yet: board-guided `refineDetectedMarkers`, the pose lock and the Kalman filter. They follow once the
cost is known.

### The frame set (pushed by the agent)

`python -m xreal_gates b3a-set --snapshots <run>/snapshots` writes `python/beampro_runs/b3a_set/`:

- `set.json`: dictionary (DICT_4X4_50), the "balanced" detector tuning, the Eye intrinsics, plate A's marker
  corners in metres (from `config/markers/plate_A.markers.json` through `registration.marker_object_corners`), and
  the frame list;
- 16 synthetic 1280x720 frames of plate A at 0.35-1.0 m with tilts up to 35°, at known poses (`truth.json`), with
  per-pixel noise sigma 0.7 grey levels (0.4.007; it was 3.0, see run 1);
- 8 real Eye frames with plate A from run 1, flipped upright (`eyeplate_*`; `--eye-plate <run>/frames --bottom-up`):
  the cost reference, and parity on real frames with markers;
- 4 empty frames and 4 real Eye snapshots (no plate): the cost when nothing is found.

The agent pushes it with `adb push` to `files/b3a/` in the app's own storage.

The intrinsics are the 2026-10-21 PC-gate Eye calibration (1280x720, RMS 0.47 px). Parity and timing do not
depend on them, because both sides use the same K. Whether they hold for the Beam Pro's stream is B3b's question.

### The run (button **5 Detection**)

1. **Bench** (about 15-25 s; the glasses keep drawing): each set frame processed 3 times (after one warm-up) with 1, 2,
   4 and 8 OpenCV threads, on a worker thread. OpenCV's Android default is 2 threads whatever the core count (run 1).
   Output: `bench.csv`, `bench_corners.csv`.
2. **Live** (about 74 s, spoken cues):

   | step | seconds | OpenCV threads |
   |---|---|---|
   | `ready`: plate A straight ahead, about 50 cm | 8 | 2 |
   | `t2_still`: look at the plate, hold still | 15 | 2 |
   | `t2_move`: move slowly, plate in view | 12 | 2 |
   | `t2_away`: look away | 6 | 2 |
   | `t4_still` | 15 | 4 |
   | `t4_move` | 12 | 4 |
   | `t4_away` | 6 | 4 |

   Run 1 (0.4.006) used 1 thread, then OpenCV's default (2).

   - **Main thread:** acquires the newest Eye frame and copies its Y plane once (about 0.9 MB), rows reversed: the Eye
     stores them bottom-up, and the intrinsics are for the upright image (`python/xreal_gates/eyecam.py`). The time
     of this work is logged per Unity frame (`frames.csv` `eye_ms`, 0.4.007).
   - **Worker thread:** processes the newest frame. A frame that arrives while the worker is busy replaces the waiting one and counts as skipped.
   - **Output:**
     - `live.csv`: per processed frame, the times on CLOCK_MONOTONIC (= the HMD clock), the markers and the pose;
     - `live_corners.csv`;
     - `frames.csv`: every Unity frame's time, by step;
     - every 10th processed frame saved at full resolution for the parity test on real frames.

### Report

`python -m xreal_gates bp <run>` prints:

- **Bench:** per thread mode, the median and p95 of the CLAHE, detect, pose and total times, plus the time on frames without the plate.
- **Parity (bench):** whether the ids are equal, the largest corner difference in px, and the pose difference in mm and degrees against Python. Each side's error against the truth.
- **Live, per step:**
  - frames processed per second and frames skipped;
  - the share of frames with markers, and with a pose;
  - total time and wait;
  - the pose's age when ready;
  - Unity fps and the share of frames over one refresh;
  - for still steps, the pose jitter (std of t in mm).
- **Parity (Eye frames):** the same comparison on the saved real frames.

### Run 1 (2026-11-19 22:30, 0.4.006)

Jack ran it at about 67 cm from plate A (the distance Python finds once the frames are flipped). Report:
`python -m xreal_gates bp python/beampro_runs/BeamProRuns/20261119_223023_detect` (run data gitignored).

**Live detection found nothing, because the frames were mirrored.** 2175 Eye frames, 1156 processed. Plate A was
in view in most of them, but markers were found on only 2 % (false positives, ids 17 and 37), and no pose was found.

- **Cause:** `DetectProbe` copied the Y plane as delivered. The Eye stores its rows bottom-up, which the PC gates
  knew (`eyecam.py`, `beampro.decode_id`). T6.1 had recorded the Beam Pro rows as upright from snapshots, which was
  wrong (corrected there). A vertically mirrored marker does not decode.
  - A top-to-bottom flip, not a left-right one, is right: after it, plate A's axes come out upright in the camera frame
    (plate x to the right, plate y up, markers 30 and 31 at the top as configured). On a monitor in view, the window
    controls move to the top right. The radiator ends up under the window.
- **Proof:** on the saved frames flipped upright, Python finds 30, 31 and 32 and a pose at about 665 mm. Run as
  stored, the same frames give nothing. Of the 113 saved frames without markers, 64 show plate A once flipped.
- **Fix (0.4.007):** the copy reverses the rows. The report now warns when saved frames show the plate only after
  flipping.
- **Run 1 still answers several of the questions:**
  - **Live cost on real frames:** the plugin ran on every frame and the plate rarely changes the cost (desktop: 28-52 ms
    for real frames, with or without the plate found).
  - **Pose age and frame margin.**

**Bench.**

| threads (resolved) | synthetic plate A, total median/p95 | frames without plate A |
|---|---|---|
| 1 (1) | 341/351 ms | 83/146 ms |
| default (2) | 186/193 ms | 47/108 ms |

- **The synthetic frames were not representative.** Their per-pixel noise (sigma 3 grey levels) becomes about 65,000 contours
  after CLAHE and the adaptive threshold, against about 4,000 in a real Eye frame. They take 160-180 ms even on the
  desktop.
  - Fix in 0.4.007: noise 0.7, which gives about 1,500 contours and 10-17 ms on the desktop. Real upright plate frames are
    now added to the set as the cost reference.
  - The finding stands on its own: **the detector's cost rises steeply with fine image noise.** A dim, noisy scene could
    cost several times a well-lit one. Watch for this in B3b.
- **OpenCV's default on Android is 2 threads.** The plugin reports 8 CPUs, but `setNumThreads(-1)` resolves to 2, a
  cap OpenCV sets on Android against overheating. 0.4.007 tries 1, 2, 4 and 8 explicitly.

**Parity on the bench.**

- **Ids:** the same on 24/24 frames.
- **Corners:** within 0.01 px on 12 of the 16 synthetic frames with markers.
- **The other 4:** one corner each differs by 0.18-0.93 px, and the pose by up to 3.0 mm / 2.4° (plate_08, 0.7 m).
- **Neither side is closer to the truth.**
  - Python is closer on 3 of the 4 corners, the device on 1. The distances to the true projection are 0.16-1.16 px for Python and 0.35-1.22 px for the device.
  - The truth error is the same on both sides: t median 0.98 mm, r median 0.58° (device) and 0.63° (Python).
- **Reading:** the same algorithm, with floating-point differences (ARM NEON against x86 SIMD) that can move a
  sub-pixel corner refinement to a neighbouring solution. The size is within the corner noise against the truth.
  This meets "otherwise, the difference is explained". The live Eye frames agree to 0.0001 px, but only 3 frames had
  markers.

**Live.** Medians, by thread count.

| threads | processed/s | processing ms | pose age when ready | arrival + wait + processing | Unity fps | over one refresh |
|---|---|---|---|---|---|---|
| 1 | 11.4-13.1 | 74-89 | 188-199 ms | 96 + 16 + 78 | 58.0-59.9 | 5.8-7.5 % |
| 2 | 19.6-21.8 | 44-50 | 155-164 ms | 98 + 14 + 49 | 59.8-59.9 | 5.8-9.3 % |

- **Arrival:** the Eye frame reaches the app 96 ms after exposure (arrival − `cam_ts`, the same measure as T6.1-T6.4).
  It varies from session to session: 152 ms (T6.1), 110 ms (T6.3), 133-138 ms (T6.4), now 96 ms. On the device the
  pipeline adds wait plus processing to it, about 60-95 ms.
- **Margin not met.**
  - Detection running beside the glasses raises the share of frames over one refresh (over 20.8 ms) from T6.5's 2.8 %
    (lean 0.8, no Eye stream) to 5.8-9.3 %.
  - The saved frames do not explain it: 2.7 % of the frames near a save are late, against 1.7 % elsewhere, by a 25 ms threshold.
  - 0.4.007 times the main thread's Eye work per frame, to separate the copy from CPU contention.
- **The Eye delivers 29 fps;** at 1 thread more than half of the frames are skipped.

### Run 2 (2026-11-20 14:54, 0.4.007)

Jack ran it at about 64 cm from plate A. Report: `python -m xreal_gates bp python/beampro_runs/BeamProRuns/20261120_145429_detect`
(run data gitignored; the 0.4.008 report adds the render, ambiguity and high-pass lines quoted here). The flip fix works:
plate A is found on 97-100 % of the still frames (run 1: 2 %). 2139 Eye frames, 1646 processed, 493 skipped.

#### Cost

**Bench** (median/p95 ms per frame, 3 repetitions after a warm-up; the worker thread, the glasses drawing):

| threads (resolved) | synthetic plate A | real Eye frames with plate A | frames without plate A |
|---|---|---|---|
| 1 (1) | 45/51 | 82/116 | 87/146 |
| 2 (2) | 28/34 | 44/61 | 48/108 |
| 4 (4) | 25/33 | 37/56 | 50/111 |
| 8 (8) | 27/34 | 43/66 | 52/99 |

- **Detection is the cost.** CLAHE takes 6.1 ms at 1 thread and 2.5-3.3 ms with more; the board pose takes 0.25 ms. The rest is
  `detectMarkers` (contours, candidate filtering, bit reading, corner refinement).
- **Beyond 2 threads there is little gain.** 4 threads saves 7 ms on real plate frames and nothing on frames without the plate;
  8 is slower than 4.
- **Frames without the plate cost as much as frames with it**, with a longer tail (p95 about 100-145 ms): the scene's own contours
  are the work, not the markers.
- The synthetic frames (noise 0.7, 0.4.007) now cost about 60 % of a real frame, close enough to serve as the regression set. The
  real Eye frames are the reference.

**Live** (medians; age = `end − cam_ts`; late = Unity frame over 1.25 refreshes, 20.8 ms):

| step | threads | processed/s | processing ms | wait ms | arrival ms | age ready ms | late frames | worker busy |
|---|---|---|---|---|---|---|---|---|
| ready | 2 | 28.9 | 32 | 8 | 103 | 146 | 12.1 % | 85 % |
| t2_still | 2 | 26.0 | 37 | 15 | 105 | 158 | 11.1 % | 99 % |
| t2_move | 2 | 22.4 | 43 | 14 | 106 | 164 | 15.3 % | 99 % |
| t2_away | 2 | 18.4 | 51 | 12 | 105 | 175 | 19.3 % | 99 % |
| t4_still | 4 | 22.0 | 43 | 9 | 108 | 165 | 14.8 % | 99 % |
| t4_move | 4 | 18.8 | 52 | 13 | 110 | 179 | 17.0 % | 100 % |
| t4_away | 4 | 19.9 | 48 | 13 | 110 | 174 | 18.4 % | 99 % |

- **Live processing is 32-52 ms**, a little under the bench's real frames (44 ms at 2 threads): live frames mostly hold the plate
  at one distance.
- **4 threads gains nothing live.** Processing goes up (43-52 ms against 37-51 ms at 2 threads) and so do late frames: the
  extra threads compete with Unity and the XREAL runtime for the cores.
- **The device adds 45-70 ms to the pose's age** (wait plus processing) on top of the Eye's arrival of 103-110 ms. A pose is
  146-179 ms old when ready, before any filter or rendering.
- **The main thread's Eye work is not the cause:** 0.30 ms median, 1.2 ms p95 per Unity frame (the copy with reversed rows).

**Render margin: the detection worker is the cause.**

- The share of late Unity frames rose to 11-19 %, from 2.8 % in T6.5 (lean 0.8, no Eye stream) and 6-9 % in run 1.
- From `t2_still` on, the worker is busy during 99-100 % of the Unity frames. At about 29 frames/s × 32-52 ms it is never idle.
- **Only `ready` has idle time:** late 2.8 % on its 72 idle frames (exactly T6.5's figure) against 13.5 % on its 406 busy frames.
- **Most late frames are pacing jitter, not lost refreshes.**
  - 16-24 % of the frame intervals are 8-14 ms: a late frame is followed by an early one.
  - Gaps of two refreshes (33 ms) are 1-2 %.
  - Whether the glasses showed a judder was not asked in this run.
- **Why run 1 had fewer late frames is not known.** At 2 threads it processed for a similar 44-50 ms and was late 6-9 %.
  - Run 2's bench ran twice as many thread modes before the live part, so the device may have been warmer.
  - Neither run logged CPU temperature or clocks.

#### Pose quality (for B3b, not a B3a criterion)

- **The ambiguity ratio logged by the plugin is wrong (bug, fixed in 0.4.008).**
  - `solvePnPGeneric` returns its reprojection errors in the points' depth, float for `Point2f`/`Point3f`.
  - The plugin read them as double, so `amb_ratio` holds garbage: values below 1, some hugely negative.
  - The pose itself is unaffected: IPPE sorts its solutions, and the plugin takes the first.
  - Fix: convert the errors to double before the division, as `pose_estimator` does. The plugin ABI goes to 2, so a run shows
    which plugin it used, and a stale plugin stops at start-up.
- **Planar ambiguity is common with plate A at 64 cm.**
  - The report recomputes it from the device's corners with Python's solver (`b3a.ambiguity`; thresholds from `PoseLockConfig`:
    ratio < 3 and the two solutions more than 10° apart).
  - Share of ambiguous poses: 67 % (`ready`), 42 % (`t2_still`), 35 % (`t4_still`), 59-67 % while moving or looking away.
  - **Wrong branches:** poses whose plate normal is more than 10° from the step's median number 22/203 (`ready`), 38/376
    (`t2_still`) and 13/276 (`t4_still`). Of these, 20, 36 and 9 are ambiguous.
  - **About 10 % of still poses would put the overlay on the wrong solution** without `PoseLock`'s acquisition gate and a prior.
  - **The bench shows the same at 1 m:** all four synthetic frames at 1.0 m are ambiguous (IPPE ratio 1.0-2.6), and two take the
    wrong solution, with errors of 54 mm / 32° and 79 mm / 50°. This is the "max 79 mm" in the truth line. It happens on both
    sides, so it is not a parity issue.
  - **Plate A is coplanar**: three 20 mm markers across 236 × 140 mm. At the Eye's focal length (624 px) a 20 mm marker is 19 px
    wide at 64 cm (3.2 px per bit cell), and its corners carry the noise that makes the two solutions close.
- **Still jitter.**
  - `t2_still`'s t std of 54 mm is head motion: Jack leaned in from 644 to about 530 mm for 4 s.
  - On unambiguous 3-marker poses, the high-pass std (each pose minus its 9-frame running median) is 1.2-2.1 mm per axis.
  - Over all poses, wrong branches included, it is 8.3 mm (`t2_still`) and 4.7 mm (`t4_still`).
- **Markers:**
  - duplicate ids in about 1 % of frames (e.g. `32 30 31 32`);
  - id 17 false positives when looking away.

#### Parity

- **Bench: exact.**
  - Ids equal on 32/32 frames.
  - Corners within 0.0009 px on 23/23 frames with markers.
  - Poses within 0.001 mm and 0.0005°.
  - Truth error identical on both sides: t median 1.07 mm, r median 0.46°.
  - The 0.2-0.9 px divergences of run 1 came from the noisier synthetic frames.
- **Live Eye frames: explained, not exact.**
  - Ids equal on 164/165 frames: Python also finds id 30 on one frame where the device does not.
  - Corners within 0.01 px on 113/123 frames. The other 10 differ by 0.28-0.77 px in the sub-pixel refinement, the same NEON
    against x86 effect as in run 1.
  - Python's thread count does not change its result.
  - Two of those frames differ by 8.9 mm / 7° and 6.7 mm / 10° in pose: they are ambiguous, and the small corner difference
    tips the choice of IPPE solution.

#### Against "Done when"

| criterion | status |
|---|---|
| Cost known | **met**: the bench and live tables above |
| Margin | **not met**: 11-19 % late against 2.8 %, because the worker is never idle; 4 threads makes it worse |
| Age | **met**: 146-179 ms when ready, of which the device adds 45-70 ms |
| Parity | **met**: exact on the bench; on live frames, explained by the sub-pixel refinement |
| Next step | **cost first**: the pipeline's cost goes down before B3b (below) |

#### Next step: T6.7, detection within budget

Built in 0.4.009 as §T6.7. The replay of run 2 changed item 4: the device uses
`PoseLock`'s trust rule without a prior, because a prior chained wrong poses (56 to 147).

1. **ROI tracking.**
   - Once a pose is found, detect in the plate's projected box plus a margin.
   - Search the full frame only when the plate is lost, or every N frames.
   - Python already has `RoiRedetector` in `pose_lock.py`.
   - Parity check: CLAHE on a crop is not CLAHE on the frame, so the corners can move.
2. **A fixed rate cap** (for example 15 Hz) as the baseline the ROI is compared with.
3. **2 threads at most;** the worker's priority lowered with a native `setpriority` call.
4. **`PoseLock`'s acquisition gate and the IPPE solution nearest the prior,** now that the ratio is valid. Tried offline on
   run 2's corners first.
5. **The head pose at each frame's `cam_ts`,** logged per processed frame, so jitter is measured in the room's frame.
6. **A non-coplanar target beside plate A:** plate L (markers 40-43 on two faces at 90°) has no IPPE ambiguity.

Done when (proposed): late frames ≤ 4 % with a pose at ≥ 15 Hz, no wrong-solution pose on still steps, parity unchanged.

### Done when

- **Cost known:** median and p95 of the total per frame on the Beam Pro, for 1 thread and default threads.
- **Margin:**
  - Unity stays at about 60 fps, with the share over one refresh no worse than T6.5's lean (2.8 %), while detection runs on every Eye frame;
  - otherwise, the thread count or frame rate that keeps it.
- **Age:** the pose's age when ready, against the same run's Eye frame age at arrival (arrival − `cam_ts`): what the device adds.
- **Parity:** the same ids on every frame. Corners within 0.01 px and poses within 0.01 mm of Python on the bench frames (same OpenCV version); otherwise, the difference is explained.
- **Next step named:**
  - B3b: the pose in the glasses with the head-pose correction at `cam_ts`, and the Eye intrinsics checked on the Beam Pro stream;
  - or the pipeline's cost reduced first (ROI tracking, lower resolution).

<a id="t6-7"></a>
## T6.7 — Detection within budget on the Beam Pro

> Written 2026-11-20, built as 0.4.009 (plugin ABI 3). Run 1 (2026-11-22): the region at 1 thread is the only mode
> near the render margin (5-7 % late); plate A is too small at 75 cm; plate L's non-planar solves can diverge. Next: T6.8. Parent: T6.6 run 2
> (§T6.6): cost, parity and age were met, but the render margin was not, because the
> detection worker was busy on 99 % of Unity frames. One run of about 2.5 min plus a bench of a few seconds.
> Needs plate A (markers 30-32, 20 mm), plate L (markers 40-43, 20 mm) and the 25 mm ChArUco board (5×7, 19 mm markers, ids 0-16).
> The cardboard cube is deformed and not used (Jack, 2026-11-20).

### Why

T6.6 run 2 showed that the glasses' render loop loses its margin while detection runs on every Eye frame:
- late Unity frames rose to 11-19 %, against 2.8 % when the worker is idle;
- plate A's poses were IPPE-ambiguous in 35-67 % of frames;
- about 10 % of still poses took the wrong solution.

T6.7 asks:
1. Which way of spending less CPU keeps the margin with a pose at 15 Hz or more?
   - a fixed rate cap;
   - a region of interest (ROI) around the target;
   - a lower worker priority.
2. Does a trust rule remove the wrong-solution poses?
3. Do plate L and the board (more points, not coplanar for L) avoid the ambiguity?

### Replay of run 2 before building (offline, run 2's corners)

- **Most wrong poses are 2-marker poses.** In `t2_still`, 44 of the 58 wrong poses used two markers. For only 8 of those was
  IPPE's other solution the right one, so choosing the solution cannot fix them.
- **A prior makes it worse.** Picking the solution nearest the last trusted pose let one wrong pose seed the next: wrong poses
  went from 56 to 147.
- **PoseLock's rule works:**
  - trust a planar pose only when IPPE's ratio is ≥ 3 or the two solutions are within 10° (`PoseLockConfig`);
  - this left 0-2 wrong poses and kept 52-60 % of them.

So the device marks each pose **trusted** by that rule and does not use a prior. The plugin still accepts a prior
(`ela_process_roi`), and reports whether it was used, for later tests.

### What was built (0.4.009)

| part | where |
|---|---|
| plugin ABI 3: `ela_process_roi` (detection in a region, corners back in frame pixels; optional prior picks the nearer IPPE solution; reports the region, the solution kept and the projected box of the whole target), `ela_set_nice` (`setpriority` on the calling thread) | `native/eyelab_aruco/eyelab_aruco.cpp`, `eyelab_xreal/Assets/EyeLab/Aruco/ArucoNative.cs` |
| probe variant **budget**: three targets from the frame set, a mode per step, the trust rule, the head pose at each frame's `cam_ts` (`head.csv`) | `eyelab_xreal/Assets/EyeLab/Probes/DetectProbe.cs` |
| main page: only **T6.7 Detection budget**; every older gate on **Other runs** (was "Archive") | `eyelab_xreal/Assets/EyeLab/Probes/ProbeRunner.cs` |
| frame set gains `targets` (plate_A, plate_L, board25) and `pose_lock`; the Python pipeline mirrors the region; the report gains mode, region, trust and still lines per target | `python/xreal_gates/b3a.py` |

#### Modes

| mode | what runs | threads | nice |
|---|---|---|---|
| full | every Eye frame, whole frame (T6.6) | 2 | 0 |
| cap | whole frame, at most 15 Hz (frames in between skipped and counted) | 2 | 0 |
| roi | the region around the last projected box (box × 0.5 margin, at least 48 px). Whole frame when there is no box, when the box is older than 0.5 s, or after the target is lost inside a region | 1 | 10 |

#### ROI and CLAHE

CLAHE's 8×8 tiles cover the crop, not the frame, so the contrast and hence some sub-pixel corners change: up to
about 1 px on synthetic frames. Against the true projection the error is the same as on the full frame (1.880 px both). Consequences:
- full-frame parity is checked as in T6.6;
- region parity is checked against Python on **the same crop**;
- the device's own region-against-full difference is reported, not gated.

#### Protocol (about 147 s, voice-guided)

| step | target | mode | s |
|---|---|---|---|
| a_ready | plate A straight ahead, 60 cm | full | 8 |
| a_full_still, a_cap_still, a_roi_still | hold still (three modes, same scene) | full, cap, roi | 10, 10, 12 |
| a_roi_move | slow head moves, plate in view | roi | 12 |
| a_roi_away, a_roi_back | look away, then back | roi | 5, 8 |
| a_full_move | slow head moves | full | 10 |
| l_ready, l_roi_still, l_roi_move | plate L where A was, both faces towards you | roi | 12, 12, 12 |
| b_ready, b_roi_still, b_roi_move | the board, upright, 60 cm | roi | 12, 12, 12 |

The bench runs first, on the pushed frame set: full at 1 and 2 threads, then roi at 1 thread around the full frame's box.

#### Report (`python -m xreal_gates bp <run>`)

- **Bench:**
  - cost by mode and threads;
  - region share of the frame;
  - full parity, region parity on the same crop, and the device's region against the full frame.
- **Live, per step:**
  - cost, rate and age;
  - the render margin split by worker busy or idle;
  - a mode line: region share, frames skipped by the cap, trusted share.
- **Still steps:**
  - wrong-solution poses (normal more than 10° from the median), among all poses and among trusted ones;
  - trusted high-pass jitter;
  - the head's position spread at the same frames.
- **Parity:** eye frames, full and roi, per target.

### Done when

- **Margin:** late Unity frames ≤ 4 % in at least one mode, with a pose at ≥ 15 Hz on still steps.
- **Trust:** no wrong-solution pose among trusted still poses, for each target.
- **Parity unchanged:**
  - exact on the bench full frames;
  - exact against Python on the same region crop.
- **Next step named:** B3b (the pose in the glasses, corrected with the head pose at `cam_ts`), with the mode and target chosen here.

### Run 1 (2026-11-22, 0.4.009, plugin ABI 3)

Run `20261122_095312_budget`, analysed with `python -m xreal_gates bp`. Glasses seen: all. Eye frames 4355,
processed 2776, skipped while busy 1546.

#### Cost

Bench (median ms per frame, 1 thread unless said):

| mode | all frames | real Eye frames with plate A |
|---|---|---|
| full, 1 thread | 47.6 | 79.0 |
| full, 2 threads | 31.6 | 43.0 |
| region, 1 thread (20 % of the frame, median) | 17.7 | 29.4 |

Live, still steps:

| step | mode | poses/s | processing ms | age ms | late Unity frames |
|---|---|---|---|---|---|
| a_full_still | full, 2 threads | 15.4 | 65.8 | 181 | 13.2 % |
| a_cap_still | full, 2 threads, 15 Hz cap | 13.3 | 68.6 | 183 | 12.0 % |
| a_roi_still | region, 1 thread, nice 10 | 28.1 | 35.0 | 148 | 5.1 % |
| l_roi_still | region | 27.4 | 33.1 | 137 | 6.7 % |
| b_roi_still | region | 29.3 | 25.6 | 124 | 5.3 % |

- **The cap does not help.** A full frame at 2 threads takes 69 ms live, so at 15 Hz the worker is still busy on 92 % of
  Unity frames. Late frames follow the threads in use: 12-18 % with full frames at 2 threads, 4-7 % with the region at 1.
- **The region costs 25-35 ms live,** not the 16 % of the full frame its area suggests. In an offline replay on
  this run's 278 saved Eye frames, scaling ArUco's perimeter rates for the crop (they are fractions of the image side, so a
  crop lets smaller contours through) cut detection by 30 % with the same markers found. The adaptive-threshold window step
  changes the full frame's cost by under 1 %.
- **Moving steps** find the target on 30-50 % of frames. A lost region falls back to a full frame at 1 thread
  and nice 10, which costs 94-112 ms.
- **Age:** 124-148 ms with the region (arrival 95-97), against 176-183 ms with full frames.

#### Pose quality

| target | still poses | IPPE-ambiguous | wrong solution, all | trusted | wrong among trusted | trusted high-pass |
|---|---|---|---|---|---|---|
| plate A, 755 mm | 132-338 per step | 82-89 % | 25-28 % | 11-18 % | 0-1 | 3.4-4.2 mm (cap, region) |
| board, 547 mm | 349 | 89 % | 1 % (3) | 11 % | 0 | 7.0 mm (all poses 2.8) |
| plate L, 708 mm | 327 | 97 % of planar | 15 % | 15 % | 17 of 50 | — |

- **Plate A at 75 cm is too small.** Its 20 mm markers are about 18 px wide, so both IPPE solutions sit inside the corner
  noise. A replay that picks the solution nearest a room-fixed normal (the head pose at `cam_ts` with the Unity↔OpenCV flip,
  reference from trusted poses only) lowered the wrong share only from 115 to 91 on `a_roi_still`. These are not clean
  flips that a prior can fix.
- **The board is good** (1 % wrong, 2.8 mm high-pass). However, the ratio rule trusts only 11 % of its poses: near-frontal and
  far, IPPE's two errors stay close even when the best one is right.
- **Plate L standing on the table:** face H (markers 40, 41, normal up) was edge-on. 238 of the 327 still poses came from
  markers 42 and 43 alone. Its non-planar solves (face V plus one face H marker) sometimes diverged, with RMS up to 2198 px.
  The device trusted every non-planar pose, so these passed. PoseLock's `max_acquire_reproj_rms_px` (15 px) would have
  rejected them.
- **Head pose at `cam_ts`:** high-pass 0.06-0.31 mm on still steps. The head is far steadier than any pose.

#### Parity

- **Bench full frames:** exact (0.0009 px, 0.001 mm).
- **Live full frames:** exact on 50/55.
- **Bench region against Python on the same crop:** exact on 20/23, up to 0.74 px (0.22 mm) on 3.
- **Live region:** exact on 110/157, and the ids are equal on 158/163.

Padding the crop with real neighbours instead of reflection does not explain the differences, and neither does the
thread count. Full frames (1280×720, whole 8×8 CLAHE tiles) match exactly, and the differing regions all had sizes that
are not multiples of 8. The likely cause is CLAHE's interpolation over fractional tiles rounding differently on ARM.
From 0.4.010 (plugin ABI 4) every region is grown to multiples of 8.

#### Against "Done when"

| item | result |
|---|---|
| Margin ≤ 4 % with a pose at ≥ 15 Hz | **not met**: best 5.1-6.7 % with the region at 27-29 Hz |
| No wrong solution among trusted still poses | **met** for plate A (0-1) and the board (0); **not met** for plate L (divergent non-planar solves passed) |
| Parity unchanged | full frames yes; region on the same crop not exact (3/23) |
| Next step | T6.8 (§T6.8): the region made cheaper and exact, a capped region, the RMS ceiling, board and tilted plate L |

<a id="t6-8"></a>
## T6.8 — Lean region detection on the Beam Pro

> Written 2026-11-22, built as 0.4.010 (plugin ABI 4). Run 1 (2026-11-22): late frames now sit at the idle-worker
> floor (3-7 %), so detection is no longer what loses the margin; plate L tilted gives non-planar poses with no wrong
> trusted pose; the remaining parity differences are sub-pixel refinement flips, not the crop. Next: B3b, built as T6.9 (§T6.9). The room normals here use the native head
> pose's convention as corrected in 0.4.012 (z flipped). Parent: T6.7 run 1
> (§T6.7). One run of about 2 min plus a bench of a few seconds. Needs the 25 mm ChArUco
> board (5×7, 19 mm markers, ids 0-16) and plate L (markers 40-43, 20 mm). Plate A and the cube are not used.

### Why

T6.7 run 1 found that only the region at 1 thread comes near the render margin: 5-7 % late Unity frames at 27-29 poses/s,
against 12-18 % with full frames. That is still above the ≤ 4 % target. Three things in that run were also fixable:

- **The region cost more than its area suggests** (25-35 ms for 16 % of the frame). ArUco's perimeter limits shrink with the
  crop. Scaled back, detection was 30 % cheaper offline with the same markers found.
- **The region did not match Python exactly** on 3 of 23 bench frames, all with sizes that were not multiples of 8.
- **Plate L's non-planar solves could diverge** (RMS up to 2198 px) and were trusted. Standing on the table, its upward face
  was edge-on, so most poses came from one face only.

Plate A at 75 cm is too small for a stable normal and is dropped. The board gave 1 % wrong poses and 2.8 mm high-pass.

### What changed (0.4.010)

| part | change | where |
|---|---|---|
| plugin ABI 4 | the region is grown to multiples of 8 (CLAHE's tiles), moved back inside the frame if needed | `native/eyelab_aruco/eyelab_aruco.cpp` |
| plugin ABI 4 | ArUco's min/max perimeter rates are scaled by frame side / region side, so a region keeps the frame's pixel limits | same |
| Python mirror | `PythonPipeline` does both when the run's plugin is ABI 4; ABI 3 runs are mirrored as they ran | `python/xreal_gates/b3a.py` |
| trust rule | also needs RMS ≤ `PoseLockConfig.max_acquire_reproj_rms_px` (15 px), for every pose including non-planar ones; the value comes from `set.json` | `DetectProbe.cs`, `b3a.pose_lock_settings` |
| probe variant **lean** | region only: at every Eye frame (`roi`) or capped at 15 Hz (`roi15`), 1 thread, nice 10 | `eyelab_xreal/Assets/EyeLab/Probes/DetectProbe.cs` |
| main page | only **T6.8 Lean detection**; T6.7 moved to Other runs. The glasses check and "Place square ahead" are on Other runs too (Jack, 2026-11-22: the glasses always show the text and the square now) | `ProbeRunner.cs` |

### Protocol (120 s, voice-guided)

| step | target | mode | s |
|---|---|---|---|
| b_ready | board upright, about 60 cm | roi | 10 |
| b_roi_still, b_r15_still | hold still | roi, roi15 | 12, 12 |
| b_roi_move, b_r15_move | slow head moves, board in view | roi, roi15 | 12, 12 |
| l_ready | plate L where the board was, **tilted about 45° towards you so both faces show** | roi | 14 |
| l_roi_still, l_r15_still | hold still | roi, roi15 | 12, 12 |
| l_roi_move, l_r15_move | slow head moves | roi, roi15 | 12, 12 |

The bench runs first on the pushed frame set, as in T6.7: full at 1 and 2 threads, then region at 1 thread.

### Done when

- **Margin:** late Unity frames ≤ 4 % on still steps in at least one region mode, with poses at ≥ 15 Hz.
- **Cost:** region processing on the device lower than T6.7 run 1's 25-35 ms, with the same share of frames finding the target.
- **Parity:**
  - bench full frames exact;
  - bench region exact against Python on the same crop (within 0.01 px on every frame).
- **Trust:** no wrong solution among trusted still poses for the board and for plate L.
- **Plate L:** non-planar poses (both faces) on most still frames.
- **Next step named:**
  - B3b, the pose in the glasses with the head pose at `cam_ts`, using the mode and target chosen here;
  - or the remaining margin, if it is still not met.

### Run 1 (2026-11-22, 0.4.010, plugin ABI 4)

Run `20261122_153358_lean`, analysed with `python -m xreal_gates bp` (0.4.011 report: still metrics skip each step's
first second and take the normal in the room; parity counts refinement flips). Eye frames 3549, processed 1810, skipped
while busy 1139. Placing plate L took longer than `l_ready`: it came into view about 8 s into `l_roi_still`, so that step
is mostly placement, and the plate L comparison uses `l_r15_still`.

#### Cost

| | T6.7 run 1 | T6.8 run 1 |
|---|---|---|
| bench region, 1 thread, real Eye frames | 29.4 ms | 21.2 ms (−28 %) |
| bench region, all frames | 17.7 ms | 16.3 ms |
| live region on the board, still | 25.6 ms | 24.9 ms |
| live region on plate L, still (`l_r15_still`) | 33.1 ms (standing) | 50.3 ms (tilted, 23 % of the frame) |

- **The bench got cheaper, the live board did not move.** The board's region is 17 % of the frame either way.
- **Capped steps cost more per frame:** 42.7 ms against 24.9 ms on the same board region. Most likely the cores clock
  down between frames at an 11 Hz duty; not checked.
- **The 15 Hz cap gives 11 Hz.** It skips a frame when less than 1/15 s has passed since the last start, so two Eye
  frames 66.6 ms apart are one too few and every third frame runs. A tolerance fixes it, if the cap is kept.

#### Render margin

| step | mode | poses/s | late Unity frames | late when the worker is idle |
|---|---|---|---|---|
| b_roi_still | region | 27.6 | 4.7 % | 5.3 % |
| b_r15_still | region, cap | 10.9 | 5.1 % | 5.7 % |
| l_r15_still | region, cap | 11.0 | 4.3 % | 3.0 % |
| b_ready, b_roi_move | region | 17-20 | 6.7-8.6 % | 4.1-7.6 % |

- **Late frames on still steps no longer follow the worker.** On the board they are as frequent with the worker idle as
  busy (4.0-6.2 % against 5.3-7.6 %).
- **The floor without detection is now 3-7 %,** against 2.8 % in T6.6 run 2. So ≤ 4 % is not reachable by cheaper
  detection alone. A step with detection off in the same session is needed to measure the floor; it goes in B3b.

#### Pose quality (still steps, first second skipped, normal in the room)

| target | step | poses | non-planar | wrong, all | trusted | wrong among trusted | high-pass |
|---|---|---|---|---|---|---|---|
| board, 510 mm | b_roi_still | 292 | — | 3 | 6 | 0 | 3.8 mm all poses |
| board | b_r15_still | 118 | — | 0 | 2 | 0 | 1.4 mm all poses |
| plate L tilted, 618 mm | l_r15_still | 119 | 116 of 130 | 2 | 112 | 0 | 4.6 mm trusted |

- **The board's 14 wrong trusted poses (report before 0.4.011) all fell in the first 0.4 s of `b_roi_still`,** while the
  head was still settling (head position std 57 mm in that step, 3 mm in `b_r15_still`). Counted in camera coordinates,
  a head turn also reads as a wrong normal. From 0.4.011 the report skips each step's first second and carries the normal
  into the room with the head pose at `cam_ts`.
- **The board is right but rarely trusted.** Near-frontal at 51 cm, IPPE's two solutions are about 15° apart with a ratio
  of 1.6, so the ratio rule trusts 2 % of the poses while only 1 % are wrong. For the board, the rule needs to depend on
  how many markers the pose uses: with all 17 markers, `b_r15_still` had 0 wrong in 110.
- **Plate L tilted 45° works.** 89 % of its still poses use both faces, 94 % are trusted, none of the trusted ones is
  wrong, with a 4.6 mm trusted high-pass. Its remaining wrong poses are planar poses from one to three markers.

#### Parity

- **Bench full frames:** exact (0.0009 px, 0.001 mm).
- **Bench region:** 22/23 exact; the one difference (0.74 px) is a refinement flip.
- **Live:** ids equal on 112/112 region frames and 68/69 full frames. Of the 92 differing region corners, 74 are
  refinement flips; all 3 differing full-frame corners are.

**What a refinement flip is.** ArUco's sub-pixel refinement keeps a corner on one side and rejects it on the other:
one side has the unrefined corner, which is why the differences stay under 1 px. It happens on full frames as well, and
with regions that are multiples of 8, so the T6.7 hypothesis (CLAHE over fractional tiles) is refuted. Both sides run
OpenCV 4.13.0 with the same parameters, so the likely cause is floating point (NEON against x86) near the accept
threshold. It cannot be made exact. The report now counts the flips, and parity means exact apart from them.

#### Against "Done when"

| item | result |
|---|---|
| Margin ≤ 4 % on still steps in a region mode at ≥ 15 Hz | **not met**: 4.7 % at 27.6 Hz (board). But with the worker idle it is 3-7 %, so the remainder is not detection |
| Region cost below T6.7's 25-35 ms, same share found | bench −28 %; live board unchanged (24.9 ms); plate L tilted 50 ms on a larger region |
| Parity: bench full exact, region exact on the same crop | full exact; region exact apart from refinement flips (1/23 bench) |
| No wrong solution among trusted still poses | **met**: board 0/6 and 0/2, plate L 0/112 |
| Plate L non-planar on most still frames | **met**: 116/130 |
| Next step | **B3b**: the pose in the glasses, corrected with the head pose at `cam_ts`; region at every Eye frame, 1 thread, nice 10; plate L tilted as the main target; a detection-off step for the render floor; a board trust rule that depends on marker count |

<a id="t6-9"></a>
## T6.9 — Gate B3b: the pose in the glasses, room-fixed

> Written 2026-11-22, built as 0.4.012. Run 1 (2026-11-22): the drawing is room-fixed to 1-6 mm and "very stable",
> but clearly off the markers; camera and head chain verified, so the offset is the display's. Next: T6.10
> (§T6.10).
> Parent: T6.8 run 1 (§T6.8).
> One run of about 2 min plus the bench. Needs plate L (markers 40-43, 20 mm), tilted about 45° so both faces show,
> and the 25 mm ChArUco board (5×7, 19 mm markers, ids 0-16). Plate A and the cube are not used.

### Why

T6.8 run 1 settled detection:
- the region at every Eye frame, 1 thread, nice 10, gives 27.6 poses/s;
- late frames are at the idle-worker level;
- plate L tilted gives non-planar poses with no wrong trusted pose.

The next question is the one EyeLab exists for. When the pose is drawn in the glasses, does it sit on the specimen and
stay there while the head moves? That is B3b: the pose carried into the room with the head pose at the frame's
exposure (`cam_ts`), as proven on the Surface (`docs/BEAMPRO-HANDOVER-2026-11-10.md`, turning jump 1.3-1.8 mm).

### The chain

```
world = head(cam_ts) · rgb_from_head · (F·R·F, F·t)
```

| link | source | checked |
|---|---|---|
| `R, t` | the plugin's pose of the target in the Eye camera (OpenCV, metres) | parity with Python (T6.6-T6.8) |
| `F = diag(1, −1, 1)` | OpenCV to Unity (THEORY §6.3, PC gate `CvRotationToUnity`) | Surface G5 |
| `rgb_from_head` | `XREALPlugin.GetDevicePoseFromHead(XREAL_COMPONENT_RGB_CAMERA)`, read once per run, in `run.json` | new on the Beam Pro |
| `head(cam_ts)` | the native `GetHeadPoseAtTime(cam_ts)`: Unity's tracking pose with z flipped, position (x, y, −z), rotation S·R·S, S = diag(1, 1, −1) | **fitted 2026-11-22** on the T6.3 loop run (2 m walk): 0.0 mm and 0.01° median against Unity's head pose; identity and the x and y flips are 178-262 mm off |

The drawing jumps to each trusted pose, with no filter, so the wearer sees the raw chain. The wearer's view offset (the
PC's 1.3° boresight, set by eye) is not applied yet. If the drawing is off by a fixed angle, that is the next gate.

#### Found while building

- **The T6.8 report's room normal used the wrong flip** (`F` on the native head rotation). Corrected to the fitted
  convention in 0.4.012; T6.8's numbers barely change (plate L `l_r15_still`: 2 wrong of 119, was 1).
- **5 trusted plate L poses in T6.8 run 1 were behind the camera** (t_z ≈ −0.56 m, RMS 0.6-3 px): non-planar solves
  through the camera centre. In the room they sat 1.2 m off. The trust rule now needs t_z > 0. On T6.8's data without
  them, plate L stays within 8 mm in the room while the head moves 10-13 cm, and within 3.0 mm (1.0 mm high-pass) held
  still, with `rgb_from_head` taken as identity.

### What changed (0.4.012)

| part | change | where |
|---|---|---|
| overlay | marker outlines of each target (2 mm strips on a world-space canvas), placed at the room pose of the latest trusted detection; green live, orange while detection is off | `eyelab_xreal/Assets/EyeLab/Probes/PoseOverlay.cs` |
| probe variant **overlay** | region at every Eye frame, 1 thread, nice 10; steps with detection off; `overlay.csv` with each shown pose and Unity's head pose at that moment; vendor Eye intrinsics in `run.json` | `DetectProbe.cs` |
| trust rule | t_z > 0 for every pose; for the overlay variant, a planar pose on ≥ 12 markers is trusted (the board) | `DetectProbe.Trusted` |
| glasses layout | during the run the cue moves 10° up and the room square is hidden | `GlassesView.SetOverlayLayout` |
| Beam Pro screen | main page: only **T6.9 Overlay**; T6.8 moved to Other runs. During the run: five rating buttons | `ProbeRunner.cs` |
| report | room pose of each trusted pose by the same chain; per step std, high-pass and orientation spread in the room, the head's range, a scale fit; device chain against Python; detection-off steps' frame rate and late frames; the ratings | `python/xreal_gates/b3a.py` `overlay_report` |

#### The scale fit

A wrong marker size, K or unit factor scales the camera translation only, and reprojects perfectly (AGENTS.md
invariant). In the room, it shows as the target moving when the head translates. The report fits the factor `s` on the
camera translation that keeps the target stillest over a step where the head moved more than 5 cm. `s` far from 1 names
a scale error, or an `rgb_from_head` lever arm error, which are separated only by moving more in translation than in
rotation.

### Protocol (121 s, voice-guided)

| step | target | detection | s | what Jack does |
|---|---|---|---|---|
| l_ready | plate L, about 60 cm, tilted 45° | region | 14 | place it; green squares appear |
| l_still | | region | 12 | hold still, look where the squares sit |
| l_still_rate | | region | 6 | rate on the screen |
| l_move | | region | 12 | slow head moves, plate in view |
| l_move_rate | | region | 6 | rate |
| l_off_still | | **off** | 10 | hold still; the squares turn orange and stay by head tracking only |
| l_off_move | | **off** | 12 | slow head moves: do they stay on the markers? |
| l_off_rate | | off | 6 | rate |
| b_ready | board upright where the plate was | region | 12 | place it |
| b_still, b_still_rate | | region | 12, 6 | hold still, rate |
| b_move, b_move_rate | | region | 12, 6 | slow head moves, rate |

Ratings: *on the markers*, *a few mm off*, *clearly off*, *swims when I move*, *not shown*. Each tap is logged with
the step it falls in.

### Report (`python -m xreal_gates bp <run>`)

Everything from T6.8, plus:
- the room lines per step;
- the device chain against Python;
- exposure to drawing;
- the detection-off steps (the render floor);
- the ratings.

### Done when

- **Seen:** Jack rates plate L still as *on the markers* or *a few mm off*.
- **Room-fixed:** plate L still within 3 mm (std) in the room, and within 10 mm while the head moves slowly.
- **Head tracking alone (detection off):** the orange drawing stays where it was while the head moves, rated the same as
  with detection on.
- **Scale:** the fit within 0.95-1.05 on plate L's move step, or the deviation explained (lever arm against size).
- **Render floor:** late frames with detection off measured; with detection on, at most 1 point above it.
- **Next step named:**
  - the view offset set by eye on the Beam Pro, if the drawing is off by a fixed angle;
  - else a lock filter (One Euro, as on the Surface) and the first EyeLab geometry from a `.unv` file.

### Run 1 (2026-11-22, 0.4.012)

Run `20261122_192507_overlay`. Eye frames 3724, processed 2095. Jack: "very stable, both L and ChArUco, but clearly off
the markers (calibration?). Much more stable than with the Surface." Also: "our artefacts are clearly 2D even if in a
3D environment."

#### Room-fixed (first second of each step skipped)

| step | target | poses | std in the room | high-pass | orientation | head range |
|---|---|---|---|---|---|---|
| l_still | plate L, 650 mm | 297 | 6.0 mm | 1.0 mm | 1.9° | 11 mm, 1.7° |
| l_still_rate | | 144 | 1.4 mm | 0.8 mm | 0.9° | 7 mm |
| l_move | | 31 | 3.6 mm | 3.4 mm | 0.8° | 94 mm |
| b_still | board, 504 mm | 301 | 3.9 mm | 0.6 mm | 0.6° | 36 mm |
| b_move | | 99 | 5.4 mm | 3.4 mm | 0.7° | 77 mm, 10° |

- **The drawing is room-fixed to a few millimetres.** Most of the still std is a slow drift of about 3 mm along the line
  of sight over 10 s, on both targets. That is 6DoF tracking drift, as on the Surface (§26), not detection noise
  (high-pass 0.6-1.0 mm). Plate L's across-view part (5 mm) follows its marker count switching between 3 and 4.
- **The device's chain matches Python exactly:** 1426 shown poses, 0.000 mm.
- **Exposure to drawing: 138 ms median** (169 p95), applied on the main thread.
- **Wrong solutions:** 0 among 297 trusted plate L still poses, 0 among 301 on the board. The board is now trusted on
  99 % of still frames (rule: 12 markers or more).
- **Scale fit:** 1.14 (plate L move), 1.50 (board move). Weakly determined: it lowers the std only from 3.6 to 2.9 mm
  and from 5.4 to 3.7 mm, because the head turned as much as it moved. Inconclusive, not evidence of a scale error.

#### Why the drawing is off

The camera side checks out:
- **Intrinsics:** the SDK's Eye intrinsics on the Beam Pro are the Surface's to 0.1 px (fx 607.23, fy 607.40,
  cx 638.26, cy 359.81, 1280×720). The same sensor and crop, so the Surface calibration (fx 623.9) holds.
- **Camera-from-head:** `rgb_from_head` puts the Eye 28 mm ahead of the head and rotated 1.3°, as on the Surface.
- **Room-fixed:** the drawing does not swim, so the head pose at `cam_ts` and its convention are right.

What is left is the display side: XREAL's eye and display model against Jack's eyes. On the Surface this was a view
offset of about 1.3°, set by eye (§23-24, `ViewOffset.cs`). That is about 15 mm at 65 cm, so "clearly off". Ratings:
*clearly off* on 5 of 7, *a few mm off* on 2.

#### Render

| | late Unity frames |
|---|---|
| detection off (l_off_still, l_off_move, l_off_rate) | 6.5-7.5 % |
| detection on, still (l_still, b_still) | 2.8 %, 6.3 % |

The render floor without detection is as high as with it. Detection does not cost the margin any more; the late
frames come from elsewhere (the XR compositor or the Beam Pro's scheduling), and they did not show as judder.

#### Parity

- **Bench:** unchanged (full exact; region 22/23, the rest a refinement flip).
- **Live region:** ids equal on 171/171. 95 of 132 differing corners are refinement flips. One frame's pose differs by
  1235 mm, 180°: a non-planar solve with the target behind the camera on one side, which the trust rule rejects (t_z > 0).

#### Against "Done when"

| item | result |
|---|---|
| Seen: plate L still *on the markers* or *a few mm off* | **not met**: *clearly off*, a constant offset |
| Room-fixed: ≤ 3 mm still, ≤ 10 mm moving | still 1.4-6.0 mm (6DoF drift); moving 3.6 mm: **met** for moving, still within the drift |
| Head tracking alone holds the drawing | rated the same as with detection on (*clearly off*, stable) |
| Scale within 0.95-1.05 | inconclusive (weakly determined) |
| Render floor measured, detection at most 1 point above | **met**: floor 6.5-7.5 %, detection on 2.8-6.3 % |
| Next step | **T6.10**: the view offset set by eye on the Beam Pro, a one-eye check (stereo against boresight), checks at two distances, and a 3D drawing style |

<a id="t6-10"></a>
## T6.10 — The view offset set by eye, and a solid drawing

> Written 2026-11-22, built as 0.4.013. Run 1 (2026-11-23): a rigid view offset cannot align the drawing at arm's length (the
> error is depth-dependent); solid style preferred. Next: T6.11 (§T6.11). Parent: T6.9 run 1 (§T6.9).
> One run of about 5 minutes (the alignment step can end early with Done). Needs the 25 mm ChArUco board (5×7, 19 mm
> markers, ids 0-16) and plate L (markers 40-43, 20 mm), tilted about 45°.

### Why

T6.9 run 1:
- the drawing was room-fixed to a few millimetres;
- Jack called it "very stable", more than on the Surface;
- but it was *clearly off* the markers, by a constant offset.

The camera side is verified:
- the Beam Pro's vendor Eye intrinsics equal the Surface's;
- `rgb_from_head` is 28 mm ahead of the head and rotated 1.3°;
- the device chain equals Python's to 0.000 mm.

What remains is the display: XREAL's eye and display model against Jack's eyes. On the Surface this was a view offset
of about 1.3°, set by eye (`docs/BEAMPRO-HANDOVER-2026-11-10.md`, PC gate `ViewOffset.cs`).

Jack also said: "our artefacts are clearly 2D even if in a 3D environment". The flat outlines carry stereo and motion
parallax, but no thickness, shading or depth extent. A solid style tests whether those help.

### The chain

```
world = head(cam_ts) · view_offset · rgb_from_head · F·cam·F
```

`view_offset` is a rigid correction in the head frame (Unity: x right, y up, z forward):
- translation in mm, rotation as yaw, pitch and roll in degrees;
- applied between the head and the camera, so it holds when the wearer walks;
- saved to `files/calibration/view_offset.json` in the app's storage and loaded at the start of the next align run.

`overlay.csv` logs the offset each pose was drawn with:
- `off_tx_mm`, `off_ty_mm`, `off_tz_mm`, `off_qx` … `off_qw`;
- `style` (flat or solid).

The report rebuilds the chain with it.

#### Two kinds of correction

| control | what it does | grows with distance |
|---|---|---|
| **TURN** (default) | rotates the drawing about the head origin: R' = dq·R, t' = dq·t. Left/right = yaw, up/down = pitch, roll left/right | yes: the shift is the angle times the distance |
| **MOVE** | shifts the drawing in the head frame: left/right = x, up/down = y, nearer/farther = z | no |

A display boresight error is an angle, so TURN should fix it at every distance. If the drawing is right at 50 cm after
TURN but off at 35 cm or 1 m, part of the error is a shift (an eye position or IPD error), and MOVE is needed.

Steps:
- coarse: 0.5° or 5 mm;
- fine: 0.1° or 1 mm.

**Zero** clears the offset. **Save** writes it. **Done** ends the alignment step early.

### The solid style

| | flat (T6.9) | solid (T6.10) |
|---|---|---|
| outline | 2 mm strips, flat in the marker plane | 2.5 mm square bars |
| depth cue | stereo and motion parallax only | plus a 25 mm post with a 5 mm cap out of each marker along its outward normal, the way an impact direction will be drawn |
| shading | one colour | faces shaded by a fixed light (vertex colours, unlit), depth-tested (`Resources/EyeLabVertexColor.shader`) |

The posts point towards the viewer at the first sighting, since a face that is seen faces the camera. Green while live,
as in T6.9.

### What changed (0.4.013)

| part | change | where |
|---|---|---|
| view offset | head-frame correction: load or zero, TURN about the head, MOVE, save | `eyelab_xreal/Assets/EyeLab/Probes/ViewOffset.cs` |
| overlay | the offset in the chain; the solid style next to the flat one; the drawing re-placed at once when the offset changes | `PoseOverlay.cs` |
| probe variant **align** | region at every Eye frame, 1 thread, nice 10; the cues below; offset and style per row in `overlay.csv`; offset events in `events.csv`; `view_offset_start`, `view_offset_saved`, `view_offset_end` in `run.json` | `DetectProbe.cs` |
| cue player | a step can end early (`cue_skip`) | `CuePlayer.cs` |
| Beam Pro screen | main page: only **T6.10 Align**; T6.9 moved to Other runs. During the run, one page: the five ratings, the align controls in the align step, and flat-or-solid answers in `l_style` | `ProbeRunner.cs` |
| report | accepts the align variant, applies each row's offset, distance per step, style per step, the offset's story and its angle as a shift at 35, 50 and 100 cm | `python/xreal_gates/b3a.py` `overlay_report`, `align_lines` |

### Protocol (about 5 min, voice-guided)

| step | target | s | what Jack does | answer |
|---|---|---|---|---|
| b_ready | board upright, about 50 cm | 12 | place it | |
| b_both | | 10 | both eyes open | rating |
| b_left_only | | 10 | right eye closed | rating |
| b_right_only | | 10 | left eye closed | rating |
| b_align | | up to 150 | TURN until the squares sit on the markers, MOVE only if TURN cannot; Save, then Done | |
| b_check_still | | 10 | hold still | rating |
| b_check_move | | 12 | slow head moves | rating |
| b_near_ready, b_near | board at about 35 cm | 10, 10 | hold still | rating |
| b_far_ready, b_far | board at about 1 m | 12, 10 | hold still | rating |
| l_ready | plate L tilted 45°, about 60 cm | 12 | place it | |
| l_flat | | 10 | flat style, small head moves | |
| l_solid | | 12 | solid style, small head moves | |
| l_style | | 8 | | *solid helps*, *flat better*, *about the same*, *solid confusing* |

Ratings: *on the markers*, *a few mm off*, *clearly off*, *swims when I move*, *not shown*.

#### What the one-eye check separates

| left only | right only | reading |
|---|---|---|
| off the same way | off the same way | a boresight error: TURN |
| off in opposite directions, both eyes in between | | a stereo or IPD error: the wearer's eyes against the display model; TURN cannot fix both eyes |
| one eye on, the other off | | the dominant eye decides what "on" looks like; a stereo error |

Please also say in the chat which way the squares sat (left, right, up, down, nearer) with each eye.

### Done when

- **Aligned:** after the alignment, the board at 50 cm is rated *on the markers* or *a few mm off*, still and moving.
- **Distance:** at 35 cm and 1 m it is rated the same. Otherwise the error is not a pure angle, and the report's
  angle-to-shift line gives the size of the rest.
- **One eye:** the answers place the error as a boresight error or a stereo error.
- **Saved:** `view_offset.json` holds the offset, and the next align run starts from it (`view_offset_start`).
- **Style:** Jack's answer on flat against solid decides the drawing used for the first `.unv` geometry.
- **Next step named:**
  - if aligned at every distance: a lock filter (One Euro, as on the Surface), and the first EyeLab geometry from a
    `.unv` file drawn in the chosen style;
  - if not: per-eye display model or IPD work.

### Run 1 (2026-11-23, 0.4.013)

Run `20261123_100028_align`. Jack: "The projections are stable and the solid view may really help. However
calibration was impossible."
- At 50 cm the parallax was overwhelming. Alignment only became possible around 1 m, where the drawing was less stable.
- The board's grid looked the right size, but it seemed to sit between him and the board, like a HUD rather than on
  the object.
- Plate L (off-centre, farther away) showed much less parallax than the board straight ahead.

#### Data

| | result |
|---|---|
| room-fixed, still | board 1.4-1.6 mm std (0.5-0.6 mm high-pass) at 495 mm; 2.3 mm at 660 mm |
| device chain against Python | 5647 shown poses, 0.000 mm, with the offset applied |
| exposure to drawing | 132 ms median, 159 ms p95 |
| one-eye check (offset zero) | both eyes, left only, right only: all *clearly off* |
| alignment | 62 presses in 137 s, ended with Done. Saved: x +7 mm, z **−43 mm** (nearer), pitch +1.0°, roll +1.0°. Jack stepped back during it (board at 660 mm afterwards) |
| after alignment | 38 cm *clearly off*; 96 cm *a few mm off* |
| style | *solid helps*. The depth-tested shader loaded on the device (`EyeLab/VertexColorUnlit`) |

#### Reading

A rigid head-frame offset is the wrong model at arm's length. The error grows as the target comes nearer, and a
correction set at one distance fails at another. That is the signature of a **viewpoint error**: the eye's real centre
of projection is not where the SDK's per-eye render camera sits. The angular error of such an error scales with
`(1/d − 1/D)`, with `D` the display's focal distance (several metres for the One series). So it vanishes far away and
dominates in the 35-70 cm range where hammer testing happens.

Three things add to it:
- **Focal rivalry:** the display's focus is fixed at a few metres, while the board at 50 cm needs about 2 dioptres more.
  The eye cannot hold both sharp, which matches the "HUD" impression (Condino et al., IEEE TBME 2020: HoloLens,
  focus 2 m, errors up to 5.9 mm at arm's length).
- **The board's periodic grid:** 17 like squares let binocular fusion lock onto the wrong pair (the wallpaper effect).
  Plate L's four distinct markers on two faces cannot do that.
- **What Jack's saved correction mostly did:** the 43 mm "nearer" scales the drawing by about 7 % at 660 mm. That is a
  size knob, and it hints at a per-eye field-of-view (projection scale) error as well as a position error. Neither is a
  rigid head-frame offset.

#### Against "Done when"

| item | result |
|---|---|
| Aligned at 50 cm | **not met**: alignment by eye with a rigid offset was not possible |
| Same rating at 35 cm and 1 m | **not met**: near *clearly off*, far *a few mm off*, a depth-dependent error |
| One eye places the error | ratings all *clearly off*; Jack afterwards: left eye's grid right of the marker, right eye's left of it, so the drawing floats in front: an eye-position (spacing) error, not a boresight |
| Saved and reloaded | saved (`view_offset.json`); its use is doubtful |
| Style | **solid helps** |
| Next | per-eye calibration of the eye-display model (SPAAM family) at several depths, data first, then a per-eye correction in the overlay shader; and the cheap checks (dominant eye only, a non-periodic target, the SDK's own per-eye display poses and projections) |

<a id="t6-11"></a>
## T6.11 — Per-eye calibration taps (SPAAM)

> Written 2026-11-23, built as 0.4.014. Run 1 (2026-11-23): the eye-position model predicts a fresh tap to 2-3 mm
> against 12-14 mm for the SDK; next T6.12 (§T6.12). Parent: T6.10 run 1 (§T6.10).
> One run of about 4 minutes. Needs the 25 mm ChArUco board (5×7, ids 0-16), upright on a table. The real point is the
> centre of the board's **middle square**: marker 8, at (62.5, 87.5) mm in the board frame.

### Why

T6.10 run 1 showed that a rigid head-frame offset cannot align the drawing at arm's length:
- the error grows as the target comes nearer (38 cm *clearly off*, 96 cm *a few mm off*);
- each eye's drawing is off the opposite way. Jack, 2026-11-23: "right eye grid was left of marker, left eye grid was
  right of marker". The two lines of sight cross in front of the board, so the drawing floats nearer ("like a HUD").

That is the signature of the eye's centre of projection differing from the SDK's per-eye render camera. In the
off-axis pinhole model of an optical see-through display (Cutolo et al. 2020), an eye `C_x` off sideways moves the
drawing by about `C_x (1 − d/D)` at distance `d`, with `D` the display's focal distance. That is zero at `D` and
largest at arm's length.

Drawing right of the point in the left eye and left of it in the right eye puts both eyes **inward** of the SDK's: Jack's
eye spacing is smaller than the SDK's. The glasses are a One Pro M (57-66 mm, centre 63 mm). Jack does not know his own
IPD.

SPAAM (Tuceryan & Navab 2000; survey: Grubert et al. 2017) measures the eye-display model one eye at a time. A
crosshair is fixed in one eye's display; the wearer moves the head until it covers a tracked real point, and taps. Taps
at several display positions and depths constrain the eye's position, the display's distance and its angular scale.

### What changed (0.4.014)

| part | change | where |
|---|---|---|
| crosshair | fixed in ONE eye's display, along (tan x, tan y, 1) from the SDK eye (`GetDevicePoseFromHead(DISPLAY_LEFT/RIGHT)`), drawn 1.5 m out with a 0.5° gap in the centre; the other eye does not draw it (`_EyeMask` in the shader, Unity eye index 0 = left) | `SpaamCrosshair.cs`, `Resources/EyeLabVertexColor.shader` |
| SDK eye model logged | both displays' poses from the head, their projection matrices and resolution, Unity's XR eye positions, the camera's stereo separation | `run.json` |
| probe variant **spaam** | region detection of the board at every Eye frame (no drawing); a step per tap that ends on the tap; `spaam.csv` per tap: eye, crosshair angles, head pose at the tap, board age | `DetectProbe.cs` |
| Beam Pro screen | one big **ALIGNED** button (tap anywhere on it) and **Last tap was bad**; in the eye check, which eye sees the crosshair. Main page: only **T6.11**; T6.10 moved to Other runs | `ProbeRunner.cs` |
| fit | per eye: the SDK model's error by depth (signed, mm at the target); the eye-display model fitted with the display at 4 m and with its distance free; a DLT (textbook SPAAM) centre of projection; the fitted eye spacing against the SDK's | `python/xreal_gates/spaam.py` |

#### The model

In the SDK eye's frame (x right, y up, z forward):
- a display pixel (u, v) (tan units) is the point `X = D (s·u + p_x, s·v + p_y, 1)`;
- the wearer sees a real point `P` aligned with it when the true eye centre `C`, `X` and `P` are collinear.

Parameters per eye:
- `C` (3);
- `1/D` (1);
- `s` (1);
- `p` (2).

With `C = 0`, `s = 1`, `p = 0` this is the SDK's own model. The real point comes from the trusted board poses of the two
seconds before each tap, carried into the room by the overlay's chain, then into the head at the tap.

### Protocol (about 4 min, voice-guided, self-paced)

| step | s | what Jack does |
|---|---|---|
| s_ready | 14 | board upright on the table, about 60 cm |
| chk_L | 12 | the crosshair should be in the **left** eye only: close each eye in turn, answer on the screen |
| d60_place | 10 | stand with the board at about 60 cm |
| d60_L_1 … d60_L_4 | ≤ 40 each | right eye closed: move the head until the crosshair's centre is on the centre of the middle square, then tap. The crosshair moves to the next display position |
| d60_R_1 … d60_R_4 | ≤ 40 each | the same with the left eye closed |
| d35_…, d100_… | | the same at about 35 cm and about 1 m |

That gives 24 taps, 12 per eye. Notes for Jack:
- Look at the square, not the crosshair: the crosshair will be a little blurred (the display focuses far away).
- Tap only when it sits still on the centre. If a tap was off, press **Last tap was bad**.

### Done when

- **Eye check:** the crosshair is in the left eye only during chk_L (else the eye mask or the eye index is wrong).
- **Taps:** at least 10 good taps per eye with the board seen.
- **SDK error by depth:** the signed error per eye at 35, 60 and 100 cm shows the depth trend. The expected sign from
  Jack's report: the left eye's drawing right of the point, the right eye's left of it, larger at 35 cm.
- **Fit:** the model's residual per eye is clearly below the SDK model's, with an eye centre and spacing in a
  plausible range (eye spacing 50-75 mm, eye 0-30 mm from the SDK's).
- **Next step named:**
  - if the fit holds: T6.12 draws each eye with the fitted model (a per-eye correction in the overlay shader) and repeats
    the T6.10 distance checks;
  - if not: more taps, or a full 3x4 per eye.

### Run 1 (2026-11-23, 0.4.014)

Run `20261123_105645_spaam`. 24 taps, none marked bad.
- **Eye check:** Jack answered *both eyes*, then *left eye only*. The fit's opposite signs per eye show the mask works.
- **SDK eye model:**
  - eyes at ±31.57 mm (eye spacing 63.1 mm, the M size's centre);
  - per-eye projection about 48° × 29° (focal 2.23 / 3.91);
  - display 1968×1134.

**Found while analysing:** the board rule (12+ markers trusted) applied on the device only to the drawing variants. The
60 cm and two 1 m taps had 16-marker board poses marked untrusted, so the first report used 14 taps. The report now
applies the rule offline (`spaam.trusted_board`), giving 24 of 24. The device applies it from 0.4.015.

#### Where the SDK draws the board's centre against where Jack sees it

| eye | 35 cm | 50 cm | 73 cm | SDK median |
|---|---|---|---|---|
| left | (+8.2, −6.6) mm | (+8.1, −5.7) mm | (+9.6, −8.3) mm | 11.9 mm |
| right | (−10.7, −6.6) mm | (−10.7, −8.7) mm | (−11.4, −11.0) mm | 14.3 mm |

x is right and y up; + means the drawing is right of or above the point. Tap spread per depth: 1.6-3.6 mm.

- The error is nearly **constant in millimetres** across depths, so it grows in angle as the target comes nearer.
  That is a translation of the eye-display centre (`C (1 − d/D)` ≈ `C` at arm's length), not a boresight angle,
  which would double from 35 to 73 cm.
- Opposite signs per eye: the drawing floats in front. Both eyes' drawings are 6-11 mm low.

#### The fit (display at 4 m)

| model | left eye centre from the SDK's | right | fresh-tap error (leave-one-out, median / max) |
|---|---|---|---|
| SDK | 0 | 0 | 11.9 / 14.3 mm (all taps) |
| eye position only (3 per eye) | (+9.4, −7.4, −14.8) mm | (−12.1, −8.7, −12.4) mm | L 1.9 / 7.2 mm, R 2.9 / 5.4 mm |
| eye, scale, centre (6 per eye) | (+6.9, −5.2, −27.9) mm | (−9.9, −2.7, −16.6) mm | L 1.7 / 8.1 mm, R 2.5 / 3.7 mm |

- A DLT (11 parameters, textbook SPAAM) gives the same centres to 1-3 mm in x and y.
- With the display distance free, the fit runs off (scale 0.53, centre 15°): 34-73 cm cannot pin `D`, so it stays
  fixed at 4 m.

**The model predicts a tap it has not seen to 2-3 mm, against 12-14 mm for the SDK's model.** That is about the tap
noise (1.6-3.6 mm per depth), so this many taps resolve the eye model as far as the taps allow.

The fitted centres are not anatomical: 41.8 mm between them is below any adult IPD. They are the effective centres of
eye plus display, and absorb the displays' own alignment and how the glasses sit (eyes 7-9 mm lower and 12-15 mm
further back than the SDK assumes). That is enough for drawing, not a measurement of Jack's IPD.

#### Against "Done when"

| item | result |
|---|---|
| Eye check | crosshair in one eye (answers ambiguous; the fit confirms it) |
| ≥ 10 good taps per eye | **met**: 12 and 12 (with the offline board rule) |
| SDK error by depth | **met**: left right of the point, right left of it, as Jack reported, about constant in mm |
| Fit clearly better than the SDK | **met**: fresh-tap error 1.9 / 2.9 mm against 11.9 / 14.3 mm |
| Next | **T6.12**: the fit on the device right after the taps, rounds pooled across sessions, and the overlay drawn per eye with the model, checked live against the SDK's |

<a id="t6-12"></a>
## T6.12 — Eye calibration on the device: taps, fit, live check, pooled rounds

> Written 2026-11-23, built as 0.4.015. Run 1 (2026-11-23): "This round" on the markers at 35-60 cm, but the store was not
> written, the seed taps lacked the camera extrinsic, and a tape check found the Eye camera model 25-28 % short in focal
> length on the Beam Pro; next T6.13 (§T6.13). **Corrected by T6.13 run 1
> (2026-11-24):** the camera was right, and the ChArUco board's squares are 34.17 mm, not 25 mm. Run 2 below re-poses the
> taps at the true size: the SDK's eye positions are right, and a fixed angle and scale per eye is left. The device fits
> that from 0.4.017. Parent: T6.11 run 1 (§T6.11). There, an
> eye-position model fitted offline predicted a fresh tap to 2-3 mm, against 12-14 mm for the SDK's model.
> Two runs:
> - **T6.12 Eye calibration** (about 6 min): taps, a fit on the Beam Pro, then a live check.
> - **T6.12 Check only** (about 3 min): the saved calibration checked after re-wearing the glasses, with no taps.
>
> Needs the 25 mm ChArUco board upright on a table, and plate L.

### Why

T6.11 showed the eye-display model can be measured, but only offline. Jack (2026-11-23) asked three things:
- whether one session is enough;
- whether the calibration's quality can be seen at once, to redo it if poor;
- whether several calibrations can be averaged.

This gate answers all three on the device:

1. **Quality at once.**
   - After the taps, the Beam Pro fits the model per eye and shows its **fresh-tap error**: the leave-one-out median
     and max, in mm at the target, next to the SDK model's error on the same taps.
   - A poor round (median above about 4 mm, or one tap far off) is visible before leaving the board.
2. **Pooling.**
   - Every round's taps are appended to `calibration/spaam_taps.csv`, each round tagged with its own wearing id.
   - The fit is made twice: on **this round** and on **all rounds**.
   - More taps from several wearings average out tap noise and how the glasses happened to sit.
   - Per-wearing fits measure repeatability (`python -m xreal_gates spaam-pool`).
3. **Trying it.**
   - The board and plate L are drawn per eye with the fitted model (a vertex warp in the shader).
   - On the Beam Pro screen, the drawing switches live between **SDK**, **This round** and **All rounds**, and is
     rated at 60, 35 and 100 cm and on plate L. Each rating is logged with the model in use.

The store is seeded with T6.11 run 1's 24 taps (`spaam-export`, pushed into the app's `files/calibration/`), so the first
T6.12 run already pools two wearings.

### The model and the correction

The model is T6.11's eye-display model with the display at 4 m (`w = 1/D = 0.25`).

- **Parameters:** only the eye centre `C`, in the SDK eye's frame (x right, y up, z forward). Scale and principal point
  stay at the SDK's. In T6.11 the 6-parameter fit gained under 0.5 mm, so 3 parameters keep each round stable from 12
  taps.
- **Fit:** damped Gauss-Newton on the tap residuals in tan units; the error is reported in mm at the target.
- **Prediction:** a real point `P` in eye coordinates is seen through display position
  `uv = w·C_xy + (1 − w·C_z)·(P_xy − C_xy)/(P_z − C_z)`.
- **Drawing:** to make the eye see a drawn vertex at `P`, the SDK's own projection must put it at `uv`. So the vertex
  is drawn at `Q = (uv·P_z, P_z)` in the SDK eye's frame: same depth, shifted laterally.

On the device:
- `EyeModel.cs`: the fit, leave-one-out, the tap store, `eye_model.json`.
- `EyeWarp.cs`: per frame, the world ↔ SDK eye matrices from the head pose and `GetDevicePoseFromHead(DISPLAY_L/R)`,
  set as shader globals.
- `EyeLabVertexColor.shader`: `_EyeWarp` on the overlay material; the eye is picked by `unity_StereoEyeIndex`
  (single-pass instanced).
- **SDK mode:** the warp is the identity (`C = 0`), so the switch compares only the eye model.

The tap's real point is the board's middle square. Its head-frame position is the median of the trusted board poses of
the last 2 s, carried through the overlay chain into the head and then into the SDK eye. The board rule (12+ markers
trusted) now applies to SPAAM runs too.

### Protocol

**T6.12 Eye calibration** (about 6 min, voice-guided):

| step | s | what Jack does |
|---|---|---|
| s_ready, chk_L | 14, 12 | board at about 60 cm; the crosshair is in the **left** eye only (close each eye in turn) |
| d60/d35/d100 taps | ≤ 40 each | as T6.11: 4 taps per eye per distance, 24 in all |
| fit | 10 | read the fit on the Beam Pro screen: this round and all rounds, per eye, fresh-tap error against the SDK's |
| c60_place, c60 | 12, 25 | board at 60 cm: press **SDK**, **This round**, **All rounds** in turn, look with both eyes, rate each |
| c35, c100 | 10+25, 12+25 | the same at 35 cm and 1 m |
| l_ready, l_check | 12, 25 | plate L tilted 45°, about 60 cm: switch, move the head a little, rate each |

**T6.12 Check only** (about 3 min): s_ready, then the check steps above with the saved calibration. Use it after taking
the glasses off and on, to see whether the calibration survives a re-wearing.

### Done when

- **Fit on the device**
  - It matches Python's fit of the same taps to 0.5 mm in `C`. The report prints the device's and Python's fits side
    by side.
  - The fresh-tap error is shown on the Beam Pro.
- **Pooling**
  - The tap store holds both wearings.
  - The all-rounds fresh-tap error is at most about 3 mm per eye.
  - The two wearings' eye centres agree within about 3 mm; if not, a calibration per wearing is needed.
- **Live check**
  - At 35 and 60 cm, **This round** or **All rounds** is rated clearly better than **SDK**.
  - At 1 m all three may be close, since the error shrinks in angle there.
  - On plate L, the corrected model is not worse.
- **Check only**
  - After re-wearing, **All rounds** still rates better than **SDK**.
  - If it does not, the wearing position dominates, and a short re-tap per wearing (one depth) is the next step.
- **Next step named**
  - if the correction holds: carry the warp into the EyeLab overlay (UNV wireframe on the specimen);
  - if not: the display distance from a far tap set (2-3 m), or eye-relief cues.

### Notes

- **The fitted centres are effective, not anatomical.** The T6.11 eye spacing of 42 mm is too small for a real IPD.
  The centres include the displays' alignment and the fit of the frame on the nose.
- **Depth cues are not corrected.** Focal rivalry (display focus at about 4 m against a target at arm's length) and
  the board's periodic grid remain; the solid style helps.
- **Literature:**
  - Cutolo et al. 2020 (off-axis eye-display model);
  - Tuceryan & Navab 2000 (SPAAM);
  - Grubert et al. 2017 (survey);
  - Condino et al. 2020 (focal rivalry at arm's length; one eye no worse than two).

### Run 1 (2026-11-23, 0.4.015)

Two runs on one day:
- **Eye calibration** `20261123_113604_eyecal`: 24 taps, then the check.
- **Check only** `20261123_114158_eyecheck`: after re-wearing the glasses.

#### What Jack saw

| run | SDK | This round | All rounds |
|---|---|---|---|
| Eye calibration | *clearly off* everywhere | **on the markers** at 60 and 35 cm; *a few mm off* or *swims when I move* at 1 m and on plate L | *clearly off*; swims at 1 m |
| Check only | *clearly off* | not available (it did nothing) | *a few mm off* at 35 cm and 1 m, *clearly off* elsewhere; swims |

In Jack's words: "This round" was very precise on the board but not stable. The SDK seemed more stable but clearly off.

#### Three defects found

1. **The store was never written.**
   - The seed `spaam_taps.csv` had been pushed over adb, so it belonged to the shell user. The app could read it but not
     append to it (`Access ... is denied`, logged as `spaam_taps_save_error`).
   - So "All rounds" in the check-only run was T6.11's 24 taps alone, and "This round" had no model and did nothing.
2. **The seed taps were computed with the wrong extrinsic.**
   - T6.11's `spaam` variant did not log `rgb_from_head`, and the offline tap points fell back to identity. That left out a
     1.1° pitch and a 28 mm lever arm.
   - With the device's real extrinsic (the same in every run since 0.4.012):
     - the two wearings' SDK errors agree: left (+4.5, +8.8) against (+3.8, +9.4) mm, right (−15.2, +6.6) against
       (−16.2, +7.9) mm;
     - one wearing's model predicts the other's taps to 3.1-3.8 mm, against 17 mm before.
   - **The calibration carries over between wearings.** The pooling failed only because of the bad seed.
3. **The Eye camera model is 25-28 % short in focal length on the Beam Pro.** This is the main finding. *(Wrong, see
   Run 2 and T6.13 run 1: the board's squares are 34.17 mm, and the caliper value below was a marker. The symptoms below
   are real; their cause is the board's scale, not the camera's.)*
   - **Board stability:** whenever Jack walked to a new distance, the room-stability fit wanted the camera translation
     scaled by 1.34-1.39 (e.g. 49 → 5 mm std while walking from 35 cm to 1 m). That is far beyond T6.9's inconclusive
     1.14/1.50, and well determined here (translation-dominated moves of 0.3-0.5 m).
   - **The board print:** Jack measured the middle square with a caliper, 25.97 × 25.98 mm. The print is 3.9 % over the
     nominal 25 mm, which is real but does not explain 1.35.
   - **Tape check** (glasses on the table, run `20261123_124113_eyecheck`): with the lens at 500 and 1000 mm, the device's
     camera model (the Surface calibration, fx 624) puts the board's plane at 398.7 and 785.7 mm. That is 1.254× and 1.273×
     short, so fx about 790 px.
   - **A self-calibration** on 1761 saved board views from all Beam Pro runs gives fx 695. It is weak (42 % coverage, the
     board mostly square-on to the camera) but also above 624.
   - **Conclusion:** the Beam Pro's 1280×720 Eye stream does not have the field of view the vendor's intrinsics and the
     Surface calibration describe. It is about 78° wide, not 93°.

A focal-length error reprojects perfectly (AGENTS.md), so detection, parity and RMS never showed it. It accounts for
most of what T6.9-T6.12 measured:
- **Opposite-eye error.** A point placed about 25 % too near along the camera ray, seen from eyes about 32 mm either side
  of the camera, is off by about 32 × 0.27 ≈ 9 mm per eye. The two eyes are off in opposite directions, by an amount
  constant in mm with distance. That is the T6.10/T6.11 signature, and the fitted 41-42 mm "eye spacing" (with the
  board scaled back up, the spacing comes to 58-61 mm).
- **"Swims when I move."** The drawing's room position moves with the head by about a quarter of the distance change.
  It is most visible when the drawing is otherwise right.
- **T6.9's "constant offset".**

So the eye-display model fitted here partly absorbed the camera error. It is refitted after T6.13.

#### Against "Done when"

| item | result |
|---|---|
| Fit on the device = Python's | **met**: device tap points against Python median 0.08 mm, max 0.62 mm; same fit |
| Pooling, repeatability | **not met as run** (store not written, seed wrong); with both fixed offline, the two wearings agree to 3-4 mm |
| Live check better than the SDK | **met within a wearing**: "This round" *on the markers* at 35 and 60 cm |
| Check only after re-wearing | not testable (no round model, bad pool) |
| Next | **T6.13**: Eye calibration on the Beam Pro with a tape check, then T6.12 again under the new camera model |

### Run 2 (2026-11-24, 0.4.016 on the device, analysed in 0.4.017)

Two runs after T6.13's camera calibration. The new frame set had not been pushed yet, so both still posed board25 at the
nominal 25 mm:
- **Eye calibration** `20261124_173002_eyecal`: 24 taps, then the check.
- **Check only** `20261124_173521_eyecheck`: after re-wearing.

#### What Jack saw

| run | SDK | This round | All rounds |
|---|---|---|---|
| Eye calibration | *clearly off* | *on the markers* or *a few mm off* at 35 cm; *a few mm off* and swims at 60 cm and 1 m; plate L *a few mm off* to *clearly off* | *a few mm off*, swims at 1 m |
| Check only | *clearly off* (12 of 13) | not available (no taps this run) | **on the markers** 8 of 10 at 60 cm; *a few mm off* at 35 cm and 1 m; plate L *a few mm off* or swims |

Jack's words on plate L: the left eye was clearly off target, the right eye less off.

The board checks are circular. The board was drawn from the same too-near poses the model was fitted on, so a model can
look right on the board and still be wrong. Plate L is the honest check, and on it the model was off.

#### The board's true size

T6.13 run 1 found the board's squares are 34.17 mm. Python now re-poses board25 at the printed size for every run, from
the board centre the run logged (`spaam.board_scale`: ×1.367 for runs at 25 mm, ×1.316 for 0.4.016's 25.97 mm). The
results below re-pose the 72 taps of three wearings:
- T6.11 run 1;
- T6.12 run 1;
- T6.12 run 2.

#### The SDK's error at the true size

The error is the same direction in both eyes and grows with distance, so it is an angle.

| eye | ~52 cm | ~80 cm | ~103 cm |
|---|---|---|---|
| L | (−4.6, +7.4) mm | (−6.3, +11.1) mm | (−8.3, +14.1) mm |
| R | (−7.4, +6.3) mm | (−10.3, +7.7) mm | (−13.9, +11.8) mm |

(+x: the drawing right of the point; +y: above it.) At the wrong scale the error had been opposite in the two eyes, with
an eye spacing of 41 mm. At the true scale the fitted eye spacing is 59 mm.

#### Which model

Median error for a fresh tap, mm at the target:

| model (per eye) | parameters | same wearing (L / R) | another wearing (L / R) |
|---|---|---|---|
| SDK | 0 | 12.7 / 13.3 | 13.3 / 14.1 |
| eye centre (the device's in 0.4.015-0.4.016) | 3 | 5.2 / 4.9 | 5.3 / 4.6 |
| **display: scale and centre** | 3 | **3.2 / 2.7** | **3.0 / 3.1** |
| eye, scale and centre | 6 | 3.1 / 3.2 | 2.8 / 3.1 |

The pooled display model (36 taps per eye, leave-one-out 2.7 / 2.6 mm):

| eye | centre | scale |
|---|---|---|
| left | (−0.49°, +0.81°) | 0.978 |
| right | (−0.79°, +0.65°) | 0.975 |

Per wearing, the centre repeats within 0.06° horizontally and 0.1° vertically, and the scale within 0.971-0.981. This is
a property of the device (each display's alignment against the SDK's projection), not of how the glasses sit. One
calibration should serve every wearing.

*(Run 3 correction: these centres are under the Surface calibration's principal point, with which these runs were posed.
Re-solved under the Beam Pro calibration they are left (−0.03°, +1.14°) and right (−0.36°, +0.97°), and they still repeat
per wearing. The conclusion holds; the values and the seed store did not.)*

Plate L explained: the eye-centre model fitted at the wrong scale moved the left eye's drawing about 5 mm sideways the
wrong way (about 11 mm off), and left the right eye about 6 mm off.

#### What changed (0.4.017)

| part | change |
|---|---|
| `EyeModel.cs` | parameters `[C, s, p]`; the fit frees s and p (`Free`), the eye centre stays the SDK's; generic damped Gauss-Newton; `DiffMm` for round against all |
| `EyeWarp.cs`, shader | `_EyeDisplay*` = (p_x, p_y, s, 0) per eye; uv = (uv − p) / s after the eye term |
| `spaam.py` | `board_scale`, `tap_points` re-poses at the printed size; `MODELS["display"]`, `DEVICE_MODEL`; reports fit the display model first |
| `spaam-export --camera` | keys re-posed taps to the current calibration; the device store is seeded with the 72 taps (`cameras/beampro_eye.json 20261124_172652_camcal`). *(Wrong: the relabelled taps kept the old camera's principal point, see Run 3.)* |

#### Next

Run under 0.4.017, with the new set and the seeded store:
1. **Eye calibration.** The taps are now under the true board size. Expect:
   - "This round" and "All rounds" *on the markers* at 35-100 cm and on plate L;
   - the fit about −0.5/+0.8° and −0.8/+0.65°;
   - the room-stability scale fit near 1.0, which it has never been for the board.
2. **Check only** after re-wearing. "All rounds" should hold on plate L.

If both hold, the correction is a device constant, and 0.4 closes.

### Run 3 (2026-11-25, 0.4.017 on the device, analysed in 0.4.018)

This is the first run under the Beam Pro camera (`cameras/beampro_eye.json 20261124_172652_camcal`) with board25 at its
printed size:
- **Eye calibration** `20261125_120406_eyecal`: 24 taps, then the check.
- **Check only:** not run. Jack restarted the app to take the glasses off. That cut off `20261125_121032_eyecheck`: it
  has no `run.json` and nothing usable.

#### What Jack saw

| step | SDK | This round | All rounds |
|---|---|---|---|
| 60 cm | *clearly off* | **on the markers** (twice) | *a few mm off* |
| 35 cm | *clearly off* | **on the markers** (twice) | *a few mm off* |
| 1 m | *clearly off* | **on the markers** (twice) | *a few mm off* |
| plate L | *clearly off* | **on the markers** (twice) | *a few mm off* (twice) |

No step was rated as swimming. The board's room-stability scale fit is 0.96-1.07 at every step, against 1.24-1.39
before T6.13, so the board's size and the camera are now right together.

In Jack's words: "This round" of the eye calibration was very good. After the restart only "All rounds" (a few mm off) and
SDK (clearly off) were left.

#### Why "All rounds" was off

The round's fit, per eye:

| eye | this round (12 taps) | the store at start (72 seed taps) |
|---|---|---|
| L | (−0.03°, +1.17°), scale 0.976 | (−0.49°, +0.81°), scale 0.978 |
| R | (−0.37°, +0.97°), scale 0.966 | (−0.79°, +0.65°), scale 0.975 |

Both eyes are shifted by the same amount, about +0.45° horizontally and +0.35° vertically. At 60 cm that is about 5 mm,
which matches "a few mm off" and the device's own "round vs all 4.9 / 5.4 mm at 60 cm". The left-right difference is
unchanged.

**The cause is the seed, not the wearing.** The three seed wearings had been posed under the Surface calibration:
- the Surface calibration's principal point is (646.4, 357.2);
- the Beam Pro's is (641.3, 360.8);
- the difference is −5.1 px and +3.6 px, which is 0.47° and 0.33°.

0.4.017 re-posed the seed taps at the board's true size but kept their camera, and relabelled them as the Beam Pro's on
the tape check's 0.5 % agreement. A tape check tests the scale, not the principal point. A principal-point error turns
every camera ray, the same way in both eyes.

**Re-solved under one camera.** `spaam.tap_points(repose=...)` re-solves each board pose from the run's logged corners
with a frame set's camera and board. From the logged corners, under the Beam Pro camera:

| wearing | L centre | R centre | L − R | scale L / R |
|---|---|---|---|---|
| T6.11 run 1 (11-23) | (+0.01°, +1.09°) | (−0.32°, +0.88°) | (0.33°, 0.21°) | 0.974 / 0.970 |
| T6.12 run 1 (11-23) | (−0.03°, +1.10°) | (−0.34°, +0.95°) | (0.31°, 0.15°) | 0.968 / 0.965 |
| T6.12 run 2 (11-24) | (−0.05°, +1.20°) | (−0.39°, +1.07°) | (0.34°, 0.13°) | 0.975 / 0.972 |
| T6.12 run 3 (11-25) | (−0.03°, +1.17°) | (−0.37°, +0.97°) | (0.34°, 0.20°) | 0.976 / 0.966 |

**Four wearings on three days agree within 0.06° horizontally and 0.11° vertically.** The display correction is a
device constant.

Pooled over 48 taps per eye:

| eye | centre | scale | fresh tap (leave-one-out) | SDK |
|---|---|---|---|---|
| L | (−0.03°, +1.14°) | 0.973 | 3.0 mm | 14.9 mm |
| R | (−0.36°, +0.97°) | 0.969 | 2.5 mm | 13.3 mm |

The re-solved points of run 3 equal the device's own tap points to 0.16 mm median (0.78 mm max).

#### What changed (0.4.018)

| part | change |
|---|---|
| `spaam.py` | `repose_set`, `_resolve`; `tap_points(repose=...)` re-solves each pose from `live_corners.csv`, starting from the logged pose so the same planar solution is kept |
| `spaam-pool`, `spaam-export` | `--repose [SET]` (default: the current frame set); the export keys the taps with that set's camera |
| device store | `calibration/eye_taps.csv` replaced by the 96 re-solved taps of the four wearings (`beampro_runs/eye_taps_0.4.018.csv`), app-writable; the old store is kept as `beampro_runs/device_eye_taps_20261125.csv` |

`eye_model.json` on the device still holds run 3's fit of the wrong pool. It is only a record: at start the device refits
"All rounds" from the store.

#### Against "Done when"

| item | result |
|---|---|
| Fit on the device = Python's | **met**: tap points 0.17 mm median; the device's round and all fits equal Python's |
| Pooling | **met offline**: four wearings within 0.1°; pooled fresh tap 3.0 / 2.5 mm. On the device, the pooled model was a few mm off because of the seed. The store is now fixed, but not yet seen in the glasses |
| Live check | **met** for "This round": *on the markers* at 35, 60 and 100 cm and on plate L, with the SDK clearly off |
| Check only after re-wearing | not run on the device. The offline answer is that the wearing does not move the correction |
| Next step | carry the display warp into the EyeLab overlay |

#### Open for 0.5

1. **Check only** under the fixed store. "All rounds" should be *on the markers* without new taps. This is the first
   run of 0.5.
2. **Keep the round model across a restart.** This also covers a "use this round" choice.
3. **Carry the display warp** (`EyeWarp`, `_EyeDisplay*`) into the EyeLab overlay: the UNV wireframe on the specimen.
4. **Re-solve taps whenever the camera changes.** A new Eye calibration must re-pose the store (`spaam-export --repose`),
   not relabel it.

<a id="t6-13"></a>
## T6.13 — The Eye camera calibrated on the Beam Pro, with a tape check

> Written 2026-11-23, built as 0.4.016. Parent: T6.12 run 1 (§T6.12): a tape check found
> the device's Eye camera model 25-28 % short in focal length.
>
> **Run 1 (2026-11-24, 0.4.017) overturned that premise.** The Eye on the Beam Pro has fx 627, the same as the Surface
> calibration. What was wrong was the board's size. Its squares are 34.17 mm: the 25.97 mm caliper value was a black
> marker, which is 19/25 of a square. Every board25 pose was therefore 1.37× too near. "Why" below is kept as written; see
> "Run 1".
>
> One run of about 4 minutes. The glasses lie on the table (not worn). You need the 25 mm ChArUco board and a tape
> measure. The last step of 0.4: T6.12 is run again afterwards under the new camera model.

### Why

Every Beam Pro probe posed with the set's camera model: the Surface PC-gate calibration of 2026-10-21 (fx 624 px at
1280×720), which the vendor's own intrinsics (fx 607) roughly match. On the Beam Pro, a tape check (T6.12 run 1) put the
board's plane at:
- 398.7 mm with the lens at 500 mm;
- 785.7 mm with the lens at 1000 mm.

That needs fx about 790 px. A focal-length error scales every distance from the camera and reprojects perfectly, so
nothing on the device showed it (AGENTS.md: check an absolute distance). It explains:
- T6.9's constant offset;
- T6.10's opposite-eye error;
- T6.11's 42 mm "eye spacing";
- T6.12's "swims when I move".

Along the way:
- **The board print** measures 25.97 mm per square (caliper, 2026-11-23), 3.9 % over nominal. Poses of board25 now use
  the printed size: `gui_common.CHARUCO_SQUARE_PRINTED_M`, one definition. The nominal size still draws the board.
- **`rgb_from_head`** is now logged by every variant (T6.11's `spaam` variant logged none).

### What changed (0.4.016)

| part | change | where |
|---|---|---|
| probe variant **camcal** | full-frame detection of board25 at 2 threads, every 4th processed frame saved (about 5 a second); voice-guided moves through the view; tape steps ended by **NEXT** on the Beam Pro screen | `DetectProbe.cs` `CamcalCues`, `ProbeRunner.cs` |
| every variant | logs `rgb_from_head`, the vendor's Eye intrinsics and `board_centre_m` (marker 8's centre from the set, so the tap point follows the set's board size) | `DetectProbe.cs` |
| eye-tap store | `calibration/eye_taps.csv`, each tap keyed by the camera calibration it was measured under (the set's `calibration`); a fit uses only the current one's; an adb-pushed store is replaced by an app-owned copy instead of failing | `EyeModel.cs` |
| screen | eye-model buttons without a model say "(none)" | `ProbeRunner.cs` |
| Python | `bp-calib RUN [--write]`: calibrate from the move steps, tape check, write `config/cameras/beampro_eye.{yaml,json}` and update the frame set (`b3a.update_set`: new K and dist, synthetic frames re-rendered, real frames kept); `spaam` fills `rgb_from_head` for runs that lack it, and reads the logged board centre | `xreal_gates/calib.py`, `b3a.py`, `spaam.py`, `__main__.py` |
| board size | board25 posed at the printed size in the frame set, the gate targets and the Eye calibration | `gui_common.py`, `xreal_gates/targets.py`, `b3a.py`, `calib.py` |

#### The tape check

The scale is taken from the *difference* of the two tape distances:
`scale = (1000 − 500) / (d100 − d50)`, where d50 and d100 are the board-plane distances under the new model.

That does not depend on where the camera's centre sits behind the lens. The offset `tape − d` estimates that distance,
which should be a few millimetres and the same at both distances.

A calibration is accepted when:
- |scale − 1| ≤ 3 %;
- the views cover at least 35 % of the image.

### Protocol (about 4 min, voice-guided)

| step | s | what Jack does |
|---|---|---|
| s_ready | 14 | glasses on the table, lenses facing you, still; board in both hands about 40 cm in front |
| m_centre | 8 | board in the middle of the camera's view, facing it |
| m_tl, m_tr, m_bl, m_br | 10 each | into each corner of the view, tilted a little ("your right" is the camera's left) |
| m_edges | 10 | slowly along all four edges |
| m_tilt_v, m_tilt_h | 10 each | tilt the top towards and away, then turn left and right, about 45° |
| m_near, m_far | 10 each | about 25 cm, then about 70 cm, moving and tilted |
| t50_place | ≤ 90 | board upright on the table; set the lens **exactly 50.0 cm** from the board with the tape, facing it; **NEXT** |
| t50 | 10 | keep still |
| t100_place, t100 | ≤ 90, 10 | the same at **exactly 100.0 cm** |

After the run, the agent runs `bp-calib`, writes the profile, updates the frame set and pushes it to `files/b3a/`. Then
come T6.12 Eye calibration and Check only.

### Done when

- **Calibration:**
  - RMS below 0.6 px;
  - coverage at least 35 %;
  - fx near the tape check's 790 px (expected 770-810). *(Wrong premise; met instead by a tape check at the board's true
    size, see Run 1.)*
- **Tape check under the new model:** scale within 3 % of 1, the lens-to-centre offset a few mm and equal at both
  distances.
- **Pushed:** the frame set carries the new model, and the next run's `set` line names it.
- **T6.12 again (Eye calibration, then Check only after re-wearing):**
  - "This round" is *on the markers* at 35-60 cm;
  - the SDK is closer than before (most of its error was the camera);
  - "swims when I move" is gone or rare;
  - after re-wearing, "All rounds" is still *on the markers* or *a few mm off*.
- **0.4 closes:** a MINOR cut to 0.5.000 with the result (`docs/VERSIONING.md`).

### Run 1 (2026-11-24, 0.4.016 on the device, analysed in 0.4.017)

Run `20261124_172652_camcal`: 651 frames saved, 270 move views with the board, 60 used.

#### The calibration

| | value |
|---|---|
| model | standard (k1, k2, p1, p2, k3); the rational model gained nothing |
| RMS | 0.435 px |
| coverage | 77 % of the image |
| fx, fy | 627.1, 625.7 px |
| cx, cy | 641.3, 360.8 px |
| dist | −0.0208, 0.0551, 0.0004, 0.0006, −0.0226 |

This is the Surface calibration's fx 624, not 790. The first tape check (board at 25.97 mm squares) still came out 1.285
short with this model. A camera that is right on its own cannot be 28 % short on the tape, so the board size was the
suspect.

#### The board's true size

Jack measured with a ruler (2026-11-24):
- 5 squares across: 170 mm;
- 7 squares tall: about 240 mm.

That makes the squares 34.0-34.3 mm. The caliper's 25.97 × 25.98 mm (2026-11-23) was a black ArUco marker. The board's
markers are 19/25 of a square, so a square is 25.97 × 25/19 = **34.17 mm**, and the print is 1.367× nominal.

`gui_common` now defines the measured marker (`CHARUCO_MARKER_PRINTED_M = 0.02597`) and derives the square from it, one
definition.

#### Tape check at the true size

| model | t50 | t100 | scale | lens to camera centre |
|---|---|---|---|---|
| this calibration (fx 627) | 491.4 mm | 1003.2 mm | 0.977 | 8.6 / −3.2 mm |
| the set's (Surface, fx 624) | 490.2 mm | 999.5 mm | 0.982 | 9.8 / 0.5 mm |

**Accepted.** It was written to `python/config/cameras/beampro_eye.{yaml,json}`, and the frame set
(`beampro_runs/b3a_set`, with K, dist and board25 at the printed size) was pushed to `files/b3a/`.

The two models agree within 0.5 %. The lens offsets differ by about 12 mm between the steps, which is about how well a
tape can be set to the lens by hand.

#### What this explains

A scale error in the board reprojects perfectly (AGENTS.md), so no residual showed it. Every board pose up to 0.4.015 was
1.367× too near the camera (1.316× in 0.4.016, which used 25.97 mm squares). The tap point of each eye therefore sat on
the camera's ray but too near. Seen from eyes about 32 mm either side of the camera, that is an error opposite in the two
eyes. It explains:
- T6.10's opposite-eye error;
- T6.11's 42 mm "eye spacing", which is 59 mm at the true size;
- "swims when I move";
- the room-stability scale fits of 1.24-1.39.

Plate L was always about right (scale fit 1.0-1.08), since its print was measured separately.

#### Against "Done when"

| item | result |
|---|---|
| calibration RMS < 0.6 px, coverage ≥ 35 % | **met**: 0.435 px, 77 % |
| fx near 790 | wrong premise; fx 627 |
| tape check within 3 % | **met** at the true board size: 0.977 |
| frame set pushed | **met**: the next run's `set` line names `cameras/beampro_eye.json 20261124_172652_camcal` |
| T6.12 again | the 2026-11-24 runs still used the old set (nominal board). Re-posed offline, see T6.12 "Run 2". Next: T6.12 under the new set |

#### T6.12 run 3 under this calibration (2026-11-25, analysed in 0.4.018)

| item | result |
|---|---|
| "This round" *on the markers* at 35-60 cm | **met**, at 1 m and on plate L too |
| the SDK closer than before | **not met, wrong premise**: the SDK is still about 13-15 mm off, since its error is the display's angle and scale, not the camera's |
| "swims when I move" gone or rare | **met**: no step rated as swimming; the board's room-stability scale 0.96-1.07 |
| after re-wearing, "All rounds" holds | not run. Offline, four wearings re-solved under this camera agree within 0.1° (T6.12 "Run 3") |
| 0.4 closes | 0.4.018 is the last 0.4 build; the MINOR cut to 0.5.000 follows |

**One lesson for this calibration's use:** a tape check confirms the scale, not the principal point. Moving taps to a
new camera model means re-solving their poses (`spaam-export --repose`); relabelling them left a 0.5° error (T6.12 run 3).
