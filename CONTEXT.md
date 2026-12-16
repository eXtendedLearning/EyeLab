# EyeLab — domain context (XREAL phase)

> Living glossary and shared-mental-model notes. Captures terms, decisions, and open issues surfaced during grilling. Authoritative scope/plan lives in `.docs/PROJECT.md`, theory in `.docs/THEORY.md`, task plan in `.docs/TASKS.md`, decisions in `.docs/adr/`. This file holds **deltas the project plan does not capture** plus the live "open question" board.
>
> Last updated: 2026-12-16, build 0.5.024 (repository layout: `experiment/`, Beam Pro gates merged into `docs/tasks/T6-beampro-gates.md`, PC-path docs retired). Facts last verified at 2026-12-11, build 0.5.021 (T7.0 §14.24). The per-build history that used to follow here is in `CHANGELOG.md`.
)
>
> Older history of this file: `CHANGELOG.md` and `git log CONTEXT.md`. Retired documents: `docs/README.md` "Removed documents".

## Status

**Current status lives in two places: `docs/HARDWARE.md` (machines, what each can do) and `docs/CAPABILITIES.md` (dated capability matrix with evidence).** The **Beam Pro is in hand** (2026-11-16) and is the reference host; it runs the EyeLab probe APK with the glasses as display. The Beam Pro gates (plan, gate table, results) are in `docs/tasks/T6-beampro-gates.md`; campaign 0.5 in `docs/tasks/T7.0-campaign-0.5.md`. ADR-0004 (accepted 2026-11-19): the live pose runs on the Beam Pro (OpenCV Android SDK in a native plugin). The Python webcam pipeline is an implemented research prototype, not a validated metrological system (deferred audit findings: open issue 7). The Unity project is a scaffold and plan; only its Beam Pro probes run. The PC-beta gate project (`unity_projects/xreal_pc_gates/`, Surface) proved the correction chain and is paused (its guide `XREAL-PC-GATES-G1-G3.md` is retired, see `docs/README.md` "Removed documents").

## Verified XREAL XR Plugin 3.1.0 surface

Source: local `eyelab_xreal/Packages/com.xreal.xr/Runtime/Scripts/` SDK install. Namespace `Unity.XR.XREAL`. Static facade `XREALPlugin`. **None of the legacy `NR*` names exist in this version** — see open issue 1.

- **Native head pose at an HMD time** — `GetHeadPoseAtTime(ulong ns, float[16])` (export of `libXREALXRPlugin.so`, `ProbeClocks.HeadPoseAt`): 4x4 column-major, right-handed. **Unity's tracking pose is the same pose with z flipped:** position (x, y, −z), rotation S·R·S with S = diag(1, 1, −1). Fitted 2026-11-22 on the T6.3 loop run (2 m walk): 0.0 mm and 0.01° median against `InputDevices` head pose. `GetDevicePoseFromHead(RGB_CAMERA)` gives the Eye camera in the head frame, Unity-handed (used since T6.9).
- **Raw RGB camera (XREAL Eye)** — `XREALPlugin.StartRGBCameraDataCapture(callback)` → `RGBCameraDataFrame { ulong timeStamp, Vector2Int resolution, ulong rawDataSize, IntPtr rawData }`. Poll path: `TryAcquireLatestImage` → `TryGetRGBCameraDataPlane(handle, planeIdx, out IntPtr, out size)`.
- **High-level texture path** — `XREALRGBCameraTexture.CreateSingleton().GetYUVFormatTextures()` → 3× `Texture2D` (Y/U/V, YUV_420_888) ready to bind to materials. Sample: `RGBCameraExample.cs`.
- **Capture pixel formats** — `BGRA32 | NV12 | JPEG | PNG`. Stereo: `CaptureSide { Single, Both, Left, Right }`.
- **AR Foundation extensions** — anchors with persistence, planes, image tracking via `XRReferenceImageLibrary`, mesh subsystem with semantic face classification, session/tracking states.
- **Capture pipeline** — `XREALPhotoCapture`, `XREALVideoCapture`, `XREALAudioCapture`, hardware-encoder bindings, frame blender.
- **Editor mock** — `EditorFrameProvider` provides mock frames so camera scenes can run in Editor without device.
- **Bundled `MarkerTracking` sample** — XREAL-branded interactive cards. **Not ArUco.** Different image targets, different protocol.
- **Local Android build compatibility patch** — in the local, gitignored SDK copy, `Runtime/Plugins/Android/nr_common.aar` was patched so its manifest package is `nrsdk.pack.common`; the original duplicated `nr_loader.aar`'s `nrsdk.pack`, which fails manifest merging under Unity 6000.4.5f1 / Android Gradle tooling. Reapply on other machines with `tools/patch_xreal_sdk.ps1`; the script keeps `nr_common.aar.original` locally as the restore point. The successful empty APK build still warns that `libXREALXRPlugin.so`, `libmedia_codec.so`, and `libVulkanSupport.so` are not 16 KB page-size aligned for some Android 15+ ARM64 devices.

## XREAL Eye access routes (history)

From September to November 2026, Eye frames and head pose were sought on Windows: the unofficial NCM/TCP grayscale feed, the vendor native libraries (S0-S3b, ADR-003 stage ladder; the raw IMU is licence-gated and the fused head pose stayed at identity, `docs/NEBULA-WINDOWS-AUDIT-2026-09-21.md` §§9-14), and the XREAL 3.1.2 PC beta, which worked (`docs/XREAL-PC-GATES-G1-G3.md`, gates G1-G5 on the Surface). Since 2026-11-10 the route is the official Android SDK 3.1.0 on the Beam Pro. The original survey (UVC-over-USB Android route, `xr-tools`, NCM port map) is in git: `git show 5e9a386:CONTEXT.md`.

## Workspace / collaboration constraints

What an agent may do (Unity CLI, APK builds, adb deploy to the Beam Pro) and what stays Jack's (wearing the glasses, Play mode, device settings, firmware) is in `AGENTS.md` "Unity"; parallel sessions in `AGENTS.md` "Parallel sessions". Python: work in a venv (`python/venv/`).

## Deployment / host-device decision (2026-05-08)

- **Host (Jack, 2026-11-10, AGENTS.md "Unity"):** the XREAL Beam Pro is the reference host, replacing the 2026-05-08 "generic Android APK, not Beam-Pro-specific" decision. Beam-Pro-specific settings are allowed when needed and are recorded here with their reason. Other Android hosts are not a goal, but are not broken without a reason.
- **Android settings in `eyelab_xreal` and why (2026-11-17):** `android.permission.CAMERA` through `XREALSettings.AddtionalPermissions`, needed for the Eye capture and the probes' Camera2 access. The entry must be written as `CAMERA`: the SDK's `XREALManifestProvider` prepends `android.permission.` itself, and `android.permission.CAMERA` gave `android.permission.android.permission.CAMERA` in the first probe APK (seen with `aapt2 dump badging`). Unchanged and not Beam-Pro-specific: IL2CPP, arm64-v8a only, min SDK 29, target SDK 34, `UnityPlayerActivity` (not GameActivity), debug-key signing. **Rendering:** `Mobile_RPAsset` (the Android quality level) MSAA off and render scale 0.8, the template values. 0.4.003 (2026-11-18) set MSAA 4x and scale 1.0 against shimmering thin lines; with that build **nothing reached the glasses** for a whole session while Unity drew at 59 fps (T6.3 Results), so 0.4.004 reverted both. Shimmer is handled with soft-edged, mipmapped textures instead; the overlay wireframe will need the same. **T6.4 (2026-11-19):** with these settings the glasses draw, but Unity reaches only 41-49 fps against the 60 Hz display (some frames shown twice) and Jack saw the square flicker; HDR, post-processing and shadows are still on (URP template defaults). T6.5 (`docs/tasks/T6-beampro-gates.md (T6.5)`) tries the alternatives live before the default changes. **T6.5 result (2026-11-19, from 0.4.006):** the flicker was frame pacing; HDR, post-processing, shadows and the global volume are switched off at start-up (`RenderProbe.ApplyDefaults`), render scale 0.8, and Unity holds 59.9 fps, rated steady. **Never use MSAA on the Beam Pro with the One Pro:** 2x and 4x both left the glasses blank, and they stayed blank after MSAA was off again and after an app restart, until reconnected. SMAA halves the frame rate. **Native plugin (0.4.006):** `Assets/Plugins/Android/libs/arm64-v8a/libeyelab_aruco.so`, built by `tools/build_aruco_plugin.sh` (gitignored), Android ARM64 only, set by `ProbeSceneBuilder` before each build; linked with `-z max-page-size=16384` for 16 KB-page Android 15+ devices. **Manifest (2026-11-18):** `<queries>` for `android.intent.action.TTS_SERVICE`, added by `Probes/Editor/AndroidManifestQueries.cs` after the Gradle export, for the spoken cues (target SDK 34 hides TTS engines without it). `ForceSDCardPermission` off (was on): with it on, Unity asks for storage permission at start-up, the dialog opens on the Beam Pro screen while the user looks at the glasses, and the app waits behind it; EyeLab writes only its own app folders, which need no permission. No permission is requested at start-up at all: the camera probes ask when they start, or `pm grant` grants CAMERA in advance. Build hygiene: a stale `data.unity3d` from a May 2026 export sat in `Library/Bee/Android/Prj/IL2CPP/Gradle/unityLibrary/src/main/assets`, was packed into every APK next to the fresh loose scene files, and won at run time (the probes APK ran SampleScene); `ProbeSceneBuilder.BuildApkBatch` now deletes that folder before the build and fails if an APK holds both.
- **Primary lab setup (2026-05-08 vision):** phone-as-host connected to XREAL One Pro via USB-C DP-Alt, paired (over local network) with a Windows PC running Simcenter Testlab + the .NET COM/WebSocket bridge.
- **Hardware power note (deployment, not software):** most phone DP-Alt ports can't simultaneously deliver enough power to drive the glasses while running the app. A DP+PD splitter plus a 30 W+ PD power bank is required for sustained sessions. User-manual concern, not architecture.
- **iOS:** out of scope. XREAL One Pro works as a display from iPhone 15+ but XREAL has no public iOS SDK for camera/SLAM access.

## Glossary (deltas / clarifications beyond `.docs/PROJECT.md` and `.docs/THEORY.md`)

- **`IArucoPoseBridge`** — Unity-side C# interface introduced by ADR-001. Three implementations (`WebSocketPoseBridge`, `NativePluginPoseBridge`, `OpenCVForUnityBridge`) plus `MockPoseBridge` for Editor smoke tests. The rest of the Unity app only depends on the interface, so swapping bridges is a 1–2 day change rather than a rewrite.
- **Step C / Step A / Step B** — the three rungs of ADR-001's OpenCV bridging staircase. C: off-device Python service over WebSocket. A: DIY native .aar. B: OpenCV for Unity ($95).
- **EyeLab Service** (preliminary name) — the standalone Python WebSocket process running an extended `webcam_pipeline.py`. Receives frames, returns poses. Lives on the Testlab PC at lab and on Jack's Surface Pro 7 for remote dev.

## Resolved decisions (2026-05-08)

- **OpenCV bridge:** staircase **C → A → B**, captured in [`docs/adr/0001-opencv-bridging-staircase.md`](docs/adr/0001-opencv-bridging-staircase.md). Pivot from C is quality-driven (latency, accuracy, Wi-Fi reliability), not calendar-driven. **On the Beam Pro, ADR-0004 (2026-11-19) goes straight to on-device (Step A, option A2: OpenCV Android SDK in a native plugin)**; Step C and the frame transport below remain the design for the Editor and other hosts.
- **Editor iteration:** USB webcam in Editor → `WebCamTexture` → JPEG → same WebSocket service used on-device. `MockPoseBridge` for camera-free smoke tests. Recorded-clip regression harness (deterministic replay into both Python service and Unity, accuracy assertions) added in week 2 of bring-up. Cameras identify themselves to the Python service in the connection handshake (`unity-editor-webcam-<model>` vs `unity-android-xreal-eye`) so the service picks the right calibration YAML.
- **Frame transport protocol (v0):**
  - **Pixel data:** grayscale Y-plane, 8-bit single channel, JPEG quality 85, **1280×720** baseline (configurable up to 1080p).
  - **Frame rate:** 15 fps initial, configurable up to 30. Bandwidth ~5–7 Mbps.
  - **Wire format (corrected 2026-10-08, audit F08):** uplink = WS *binary* frame, **20-byte** header (`<4sB3xIQ`: magic/version/3 reserved/seq/`timestamp_ns`) + JPEG bytes. Downlink = WS *text* frame, snake_case JSON; a `pose` carries `{ type, schema, session_id, seq, timestamp_ns, clock_id, rvec, tvec, marker_ids, rms_reproj_px, registration_rms_mm, latency_ms, calibration_hash, geometry_hash }`, and an explicit `no_pose` replaces silence. The executable definition (schema + golden fixtures) is specified in `docs/tasks/T2.6-implementation-checklist.md` §1.2.
  - **Handshake:** client sends `hello` JSON; service replies with `ready` carrying calibration intrinsics + ArUco board config. Eliminates the "two copies of calibration drift apart" risk; Unity does not own a YAML.
  - **Heartbeat:** WS ping/pong every 5 s.
  - **Reconnect:** exponential backoff 250 ms → 5 s cap. Re-handshake on each reconnect.
  - **Concurrency:** sync from Unity's POV (`EstimatePoseAsync`); 200 ms timeout per frame. Service keeps depth-2 frame queue, drops oldest on overflow.
  - **Observability:** every pose response includes `latency_ms`; Unity logs end-to-end latency. Both flushed to CSV per run for the regression harness.

## Open issues still to resolve

1. *(Resolved; the T2.6 plan it referred to is retired, superseded by ADR-0004.)*
2. *(Resolved: the `unity_projects/My project` MR-template folder no longer exists.)*
3. **Pose application timing in Unity — RESOLVED 2026-05-09.** Chosen: **option (iii)** — plain GameObject `StructureAnchor` whose pose is updated on each ArUco pose received, EWMA-filtered (α=0.4 warmup, 0.15 steady-state) with outlier rejection (>3σ delta). Head-pose ring buffer (~1 s) keyed by an explicitly mapped clock lets us compose `T_world_from_structure(t_capture) = T_world_from_head(t_capture) * T_head_from_camera * T_camera_from_structure(t_capture)` at the time the frame was actually captured; times the buffer does not bracket are rejected, not clamped (audit F05). The head-camera extrinsic is an identity *placeholder* for v0 (an unquantified bias); Phase 8 now means a verified extrinsic plus a separately specified per-eye display calibration, not a four-point "SPAAM nudge" (audit F13). **Future upgrade path:** option (i) AR Foundation `XRAnchor` is reserved as the backup if SLAM drift over long sessions becomes measurable; the `IStructureAnchor` interface in Phase 5 leaves room for swap. Documented in [`docs/tasks/T2.6-implementation-checklist.md`](docs/tasks/T2.6-implementation-checklist.md) Phase 5.
4. **Camera intrinsics for XREAL Eye — DESIGN RESOLVED.** Calibration scene `10_Calibration.unity` runs the service in `mode:calibration`; service runs `cv2.aruco.calibrateCameraCharuco` and stores YAML keyed by client ID. Documented in [`docs/tasks/T2.6-implementation-checklist.md`](docs/tasks/T2.6-implementation-checklist.md) Phase 6.

5. **`Start AR` / calibration froze the GUI - root cause found and fixed (2026-09-19).** The AR watchdog log (`.logs/ar_debug_20260919_113447.jsonl`) showed two defects: `cv2.VideoCapture(index, CAP_DSHOW)` blocking the tk main thread for up to 32 s at every call site (startup scan, calibration window, `Start AR`), and a capture that reported `isOpened()` while never delivering a frame, read in a loop with no pause - 70 905 456 failed reads in 30 s, which starved the UI and left the webcam needing a replug. Camera opens and scans now run on worker threads with a delivery check and backend fallback (`camera_utils.CameraOpener`, `open_camera_result`), and the reader paces retries and gives up with a reportable error. Full evidence and the remaining freeze candidates: `git show 5e9a386:docs/ar-freeze-diagnostics.md`. **Open:** why this webcam delivers no frames through DSHOW at all - the next run's `camera_open_result` record names the backend that works.

6. **AR loop latency - tier 1 landed 2026-09-19, tier 2 open.** Measured from
   `.logs/ar_debug_20260919_115730.jsonl`: `ui_fps` 20-24 idle, 10.5-15 with
   two or three markers in view; `frame.process` 3-12 ms idle and 25-56 ms with
   markers; `frame.display` 4.5-5.5 ms. Tier 1 (done): `Loop ms` reinterpreted
   as a frame period rather than an idle gap, the occluded notebook canvas no
   longer painted, `refineDetectedMarkers` duty-cycled, CLAHE object cached,
   per-stage `timings_ms` added so the next measurement can attribute cost.
   **Open (tier 2):** decouple display from detection - display at capture rate
   on the main thread, detection on a worker, overlay drawn from the most
   recent pose, so the *video* stops waiting for ArUco and only the overlay
   lags one detection period (this is the async shape ADR-001 already specifies
   for Unity); and detect at reduced resolution with scaled intrinsics,
   refining corners at full resolution, which is also the rehearsal for a
   512x378 Eye feed. **Also open:** the confound - the X1 reprojects the
   DisplayPort image against head motion, which adds perceived latency that no
   OpenCV change can touch. Compare the GUI's own FPS readout on the host panel
   against the same run seen through the glasses before attributing lag to the
   pipeline.

7. **Deferred findings of the 2026-10-08 audit** (audit retired 2026-11-19; full text `git show 5e9a386:docs/AUDIT-2026-10-08.md`).
   - **F04 (P1) uncertainty verdicts exceed their evidence:** `python/validation/uncertainty.py` and `fold.py` use assumed print, flatness and intrinsics-bias terms and treat correlated frames as independent. No unconditional metrological PASS while budget terms are unverified; independent physical checks before claiming 1 mm.
   - **F07 (P2) capture shutdown:** `pose_estimator.py` calls `cap.release()` after a 2 s wait even if the reader is still alive. One owner for the device lifecycle, or a child process with bounded termination.
   - **F09 (P2) probe success too weak:** `xreal_headpose.py` passes on one non-identity sample. Applies to the paused Windows native probes only.
   - **F10 (P2) calibration compatibility contract:** profiles do not bind device identity, mode, crop, rotation or focus; legacy profiles without dimensions pass as a match. Decision: legacy profiles are "unverified: diagnostic only".
   - **F12 (P2) provenance of dirty runs:** `validation/capture.py` records commit + dirty flag only. Decision: snapshot provenance (configs, targets, dependency versions, source diff) into the run directory.

## Doc visibility (2026-05-09)

- **Committed (`docs/`):** ADRs, task files (`docs/tasks/`), and any future agent-facing implementation guides. Reach Surface Pro 7 / future contributors via `git pull`.
- **Private (`.docs/`, gitignored):** PROJECT.md, TASKS.md, THEORY.md, the original task specs (T1.2 / T1.3 / T2.1 / T2.2 / T2.3 / T3.1 / T4.1), and `.archive/`. Contain Siemens collaboration scope, dates, prices, internal references — not for the public repo. Mirror these to Surface Pro 7 manually (OneDrive / Dropbox / cp).
- The `.docs/` files that have committed `docs/` counterparts are now **redirect stubs** so there is one source of truth.

## Portable distribution (Phase 1A) — planned, not built

*(2026-11-19: `tools/build_portable.py` has never existed in the repo; this section is a design, not a description.)*

- The EyeLab Service ships as a download-and-run zip from GitHub Releases (USMA pattern). Embedded Python 3.11 + pre-installed wheels + .bat launchers + default calibration YAMLs. No host Python needed, no admin rights, no internet at runtime.
- Build script `tools/build_portable.py` (run on dev machine) downloads the embed Python, configures `python311._pth` to enable site-packages, bootstraps pip, installs `python/requirements.txt` into the bundle, copies project sources, writes launchers, zips to `dist/EyeLab-portable-vX.Y.Z.zip`.
- Coexists with the existing `run_eyelab.bat` (venv-from-system-Python, for dev workflow).
- Surface Pro 7 can use either: pull from git for source, OR download the latest portable bundle from Releases.

## How this file relates to the rest

- `.docs/PROJECT.md` — authoritative scope, architecture, milestones (19-month UNIVPM × Siemens DI collaboration).
- `.docs/THEORY.md` — theory reference (camera model, ArUco, PnP, Kabsch, SLAM, hammer tracking).
- `.docs/TASKS.md` — full task plan, WP1–WP6, T1.1–T6.3.
- `docs/tasks/` — implementation plans with "Done when" gates; `docs/adr/` — committed ADRs.
- `python/` — webcam-phase code, the validation package and the gate analysers (`python/xreal_gates/`).
- `eyelab_xreal/` — the Unity app (Beam Pro probes today).
