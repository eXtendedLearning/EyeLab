# EyeLab campaign 0.5 - experimenter's guide

How to run one participant through the EyeLab campaign session, from the welcome to the data backup. It is written
so that an experimenter who did not build the system can follow it. Background and the reasons behind each step are in
`docs/tasks/T7.0-campaign-0.5.md` §14.17-14.21.

<!-- Links ({{form_a}} ...) and the QR codes come from python/campaign_runs/forms/links.json, which is gitignored:
     the repository is public. Image slots: "> IMAGE file | height mm | description"; drop the file into
     experiment/protocol/guide/images/ and run `python -m campaign guide` again. -->

**The session in one line:** Form A on the Surface, glasses on, visual test (and trim if needed), one practice sheet,
five or six sheets hit with the mock hammer (printed and AR), Form B asked aloud, symptoms, goodbye with the Form C
link by e-mail. **Promise the participant 60 minutes and book 65-minute slots.** A typical session takes about 40.

> QR form_a, form_b, form_c, ipd

> NOTE Form A is filled in by the participant on the Surface. Form B is filled in by **you**, reading the questions
> aloud while the participant keeps the glasses on. Form C is sent by e-mail at the goodbye. The IPD page measures
> the distance between the pupils with the Surface's camera.

## 1. What you need

> IMAGE 01_kit.png | 70 | The complete kit laid out on the table, each item labelled: Beam Pro with the XREAL One Pro glasses and the Eye camera attached; the Surface (Form A, Form B, campaign.bat); the mock hammer; the 0.5 mm ink pen; the stacks of unused T, P and M sheets; A40 (and C40) on its glass-plate stand; the information sheet and consent form; a clock or timer.

- [ ] **Beam Pro** charged (above 60 %), XREAL One Pro + Eye connected, EyeLab app installed (version 0.5.015 or the one written in the campaign log).
- [ ] **Surface** charged, with the three forms open in tabs, the IPD page, and the Form C links sheet.
- [ ] **Sheets for this participant:** 1 T (practice), 2 P (printed), 4 M (AR), all unused. Sheet numbers: T 1-10, P 11-40, M 41-100.
- [ ] **A40** standing upright on its glass plate, square to the participant, its centre at eye height. **C40** too, if printed.
- [ ] **Mock hammer** and the **0.5 mm pen**.
- [ ] **Information sheet and consent form** on paper. Consent forms are filed apart from the data.
- [ ] A clock you can read at a glance: the M4 decision depends on it.

## 2. The room

> IMAGE 02_room_layout.png | 80 | Top-view scheme of the room. The table with the sheet position marked by tape. The participant's chair (or standing place) facing the table. A40 upright on its glass plate beyond the sheet, centre at eye height, about 35 cm from the eyes. The experimenter beside the participant on the free-hand side, holding the Beam Pro, with the Surface within reach. Room lights on, no strong light behind A40.

- The sheets (T, P, M) lie **flat on the table**, always at the same taped position.
- A40 and C40 stand **upright** on a glass plate, square to the wearer, centre at eye height.
- Keep the lighting the same for every participant: the overlay's visibility depends on it.

> IMAGE 03_sheet_kinds.png | 60 | The sheet kinds side by side, each with its name and use: A40 (visual test and trim, upright), C40 (calibration, upright, central crosshair and rings), T (practice, AR), P (printed crosses numbered 1-12), M (AR, markers only, no visible targets). The sheet-ID marker is circled on each.

## 3. Before the first participant of the day

1. On the Surface: `git pull`, then run `campaign.bat` once to check that it opens.
2. Connect the Surface to the Beam Pro over Wi-Fi debugging. Run `beampro.bat` and choose 1: the Beam Pro must be listed as *device*.
3. Start EyeLab on the Beam Pro with the glasses connected. The main page shows CALIBRATION, CAMPAIGN 0.5, Other runs and Quit.
4. Check the free space. `beampro.bat` option N prints it. Each participant needs about 3 GB on the Beam Pro and on the Surface.
5. Lay out the sheets for the first participant and write their numbers in the sheet log (section 9).

> IMAGE 04_beampro_home.png | 55 | Screenshot of the Beam Pro's EyeLab main page with its four buttons: CALIBRATION (per participant), CAMPAIGN 0.5 (hammering trials), Other runs, Quit EyeLab. Arrows to the two used in the campaign.

## 4. The participant ID and the sheet order

- IDs are **P01 to P60**. **Skip P13**: the pre-campaign used it.
- The app opens on **the last ID used**. Always set the new ID with *Participant +/-* before anything else.
- The order of the sheets depends on whether the ID is odd or even:

| ID | 1st | 2nd | 3rd | 4th | 5th | 6th, if the clock allows |
|---|---|---|---|---|---|---|
| odd (P01, P03 ...) | P1 | M1 | M2 | P2 | M3 | M4 |
| even (P02, P04 ...) | M1 | P1 | M2 | P2 | M3 | M4 |

P2 is always fourth. **M4 runs only if the clock reads less than 48 minutes when the fifth sheet is done.** This keeps
the 60-minute promise.

> IMAGE 05_sheet_order.png | 75 | Infographic of the session as a vertical flow with minutes: Form A, glasses and ID, visual test (OK / trim / calibrate), T practice, then the five sheets for odd and even IDs in two coloured lanes, the Form B (printed) stop after P2, the M4 decision diamond at 48 min, Form B (AR) after the last M, SSQ after, goodbye and Form C. The existing chart experiment/protocol/session_workflow.png can be the base.

---pagebreak---

## 5. The session, step by step

### Step 1 - Welcome and consent (2-3 min)

> SAY Thank you for coming. Today you will mark points on paper sheets with this mock hammer, in two ways: with points
> printed on the sheet, and with points shown by these AR glasses. We are testing the system, not you: if something
> does not work, a low mark is as useful to us as a high one. The whole session takes less than an hour.

- Give the information sheet, answer questions, and collect the signed consent form.
- Ask the participant not to talk about the task with colleagues who have not done it yet.

### Step 2 - Form A on the Surface (8-10 min)

The participant fills in Form A ({{form_a}}). Help with three fields:

- **Participant ID** and the **sheet order** (odd or even), as in section 4.
- **Dominant eye (Miles test).** The participant stretches both arms and makes a small triangle with the hands. With
  both eyes open, they look through it at a distant object, then close one eye at a time. The eye that still sees the
  object in the triangle is the dominant eye.
- **IPD.** Open the IPD page ({{ipd}}) on the Surface, let the participant face the camera, and measure **three to four
  times**. Enter the mean to one decimal (for example 59, 61, 60, 61: enter 60.3).
- **Posture.** The participant chooses standing or sitting now, and keeps it for the whole session: the calibration
  and the visual test depend on the head height.

> IMAGE 06_miles_test.png | 55 | Miles test in three panels: (1) arms stretched, hands forming a small triangle, both eyes open, a distant object centred in it; (2) left eye closed: the object stays in the triangle, so the right eye is dominant; (3) right eye closed: the object jumps out of the triangle.

> IMAGE 07_ipd_camera.png | 55 | The Surface showing the XREAL IPD camera page, the participant facing it at arm's length, face centred in the guide. A note box: measure 3-4 times, enter the mean.

### Step 3 - Glasses on and the ID (1.5-2 min)

1. Put the glasses on the participant: nose pad adjusted, the image sharp and centred, the Eye camera unobstructed.
   Participants who wear glasses keep them on under the AR glasses, if they fit.
2. On the Beam Pro, open **CALIBRATION** and set the ID with **Participant +/-**. Check the number on the screen.
3. Tell the participant: the glasses show no text. Instructions come from you and the voice, and the point numbers are
   on the Beam Pro screen. A small eye in the top right corner means the glasses are working. It is green while the
   sheet is tracked and the crosshair is drawn, and grey otherwise. (App 0.5.018 and later; up to 0.5.015 the glasses
   showed the step and point numbers.)

> IMAGE 08_glasses_fit.png | 60 | Fitting the XREAL One Pro with the Eye camera: the nose pad, the cable to the Beam Pro running behind the ear, the Eye camera on the bridge, and correction glasses worn underneath.

> IMAGE 09_cal_page.png | 65 | Screenshot of the CALIBRATION page, each button labelled: Participant -/+, VISUAL TEST on A40, TRIM on A40, NEW CALIBRATION on C40, LOAD + CHECK, the personal/device-pool toggle, Back.

### Step 4 - Visual test on A40 (1-1.5 min)

1. The participant faces A40 upright, at about 35 cm.
2. Press **VISUAL TEST on A40**. The glasses draw crosshairs on A40's corners. The screen switches between the SDK
   display and the participant's AR display, and each can be rated.
3. **OK** if every crosshair sits on its corner, or within about 5 mm. Go to step 6.
4. Otherwise go to step 5.

> IMAGE 10_visual_test_view.png | 60 | Two panels. Left: an isometric side view of the participant 35 cm from A40 upright at eye height. Right: what the participant sees through the glasses, crosshairs on A40's four corners: one example on the corners (OK), one example several millimetres off (trim needed).

### Step 5 - If the test is not OK: trim or new calibration (0-6.5 min)

- **TRIM on A40** (2-3 min, no taps). The participant closes the right eye. You press the buttons they ask for
  (Left, Right, Up, Down; Smaller, Larger; Turn) until the crosshair sits on the corner. Then the same with the left
  eye closed. *Left side larger*, *Right side larger*, *Top larger* and *Bottom larger* only matter at the edges of
  the view: use them last, and only if the corners still disagree. Press **DONE**, check, then **SAVE** under the
  participant's ID.
- **NEW CALIBRATION on C40** (about 5 min), if C40 is printed: a crosshair is shown at four places in the view, one eye at a time, at 35 and
  60 cm; the participant taps when it sits on C40's centre, and then trims. **SAVE** under the ID.
- Saving makes it the participant's display for all AR sheets. Note in Form B which one was used: POOLED (the test
  was OK), TRIM, CAL-C40 or SDK.

> NOTE If the corners are off only in one direction, check first that A40 stands square to the participant's line of
> sight. A sheet seen at an angle is not something the trim should absorb.

> IMAGE 11_trim_buttons.png | 65 | Screenshot of the trim page with its button groups framed: shift (Left, Up, Down, Right), size (Smaller, Larger), turn (anticlockwise, clockwise), edges (Left/Right side larger, Top/Bottom larger), fine/coarse, Reset to fit, DONE. An inset shows the participant closing one eye.

### Step 6 - The practice sheet T (1.5-2 min)

1. Place the T sheet flat at the taped position.
2. Open **CAMPAIGN 0.5**. Check the ID, choose **Practice**, set the sheet number with **Sheet +/-**, and check that
   the AR calibration button shows the participant's display. Press **START TRIAL**.
3. Explain the task with the words below. Then press **NEXT** to show the first point.

> SAY A crosshair will appear on the sheet. Hit its centre once with the hammer tip, as precisely as you can at your
> normal working pace. After each hit I press next, and the next point appears. At the end, look straight down at the
> sheet from about twenty centimetres and hold still for a few seconds.

> IMAGE 12_campaign_page.png | 65 | Screenshot of the CAMPAIGN 0.5 set-up page: the info text (participant, condition, sheet, display), Participant -/+, the four condition buttons (AR, AR-SDK, Printed, Practice) with the right one highlighted, Sheet -/+, the AR calibration toggle, START TRIAL. A red callout: check the condition at every sheet.

> IMAGE 13_trial_page.png | 50 | Screenshot of the trial page: the big NEXT (target hit / start) button, "Last hit was BAD" and "Abort trial". Callouts: NEXT after every hit; BAD if the hammer slipped or hit twice; Abort only if the trial cannot go on.

### Step 7 - The five sheets, P and M (12-20 min)

For each sheet, in the order of section 4:

1. Place the sheet flat at the taped position.
2. On the set-up page choose the condition: **Printed for a P sheet, AR for an M sheet.** **Check it every time.** The
   app accepts *Practice* on an M sheet, and those hits would then be logged as practice.
3. Set the sheet number, press **START TRIAL**, then **NEXT** for the first point.
4. After each hit, press **NEXT**. On a P sheet the app names the printed cross to hit. On an M sheet the
   crosshair shows where to hit.
5. If the hammer slipped or hit twice, press **Last hit was BAD** right away, then go on.
6. At the end the app asks for the **review look**: the participant looks straight down at the sheet from about
   20 cm and holds still for 6 s.

> IMAGE 14_hitting_posture.png | 70 | Isometric side view of a participant hitting a sheet flat on the table with the mock hammer: head about 40 cm above the sheet, hammer at about 70 degrees to the sheet, the free hand resting on the sheet's edge, the experimenter beside them holding the Beam Pro. Labels: hitting angle, free hand, head distance.

> IMAGE 15_review_look.png | 50 | The review look: the participant bends to look straight down at the sheet from about 20 cm, so the sheet fills the view, and holds still for 6 s. Green check: straight down, 20 cm. Red cross: looking from an angle or from far away.

> NOTE Printed sheets get the same care as AR sheets. If a participant rushes them (2 s per point), ask for the same
> pace as with the glasses, or the printed control looks worse than it is.

### Step 8 - The sheet swap and the dent check (about 45 s each)

1. Remove the sheet and check that **every dent is visible**.
2. Fill each dent with the **0.5 mm pen**: a small dot exactly in the dent.
3. Write the ID and the date on the back, and put the sheet in the participant's folder.
4. Place the next sheet.

> IMAGE 16_dent_check.png | 55 | Close-up of a used sheet: a dent left by the mock hammer, then the same dent filled with a small dot by the 0.5 mm pen. An inset shows the back of the sheet with "P07 02/12" written on it.

### Step 9 - After P2: Form B, printed part, asked aloud (1.5-2 min)

Open Form B ({{form_b}}) on the Surface, enter the ID and the order, and read the **printed** questions aloud. Type
the answers. The glasses stay on.

> SAY Please answer from 0 to 100, in steps of 5. For mental demand, physical demand, time pressure, effort and
> frustration, 0 means very low and 100 very high. For performance it is the other way round: 0 means perfect and
> 100 means failure.

> NOTE Read the two ends of every scale aloud each time, and the performance one twice. In the first test it was
> answered the wrong way round.

### Step 10 - M4, only if the clock reads less than 48 min (3-5 min)

Look at the clock when the fifth sheet is done. Under 48 min: run M4 as in step 7. Otherwise skip it, and tick "No"
in Form B with the reason "time".

### Step 11 - After the last M sheet: Form B, AR part, asked aloud (3-4 min)

Read the **AR** questions, the overlay statements and the open questions aloud, and type the answers. Use the same
words for the scales as in step 9.

### Step 12 - Glasses off: symptoms, and your section (1.5-2 min)

1. Take the glasses off. The participant ticks the **symptoms (SSQ)** in Form B on the Surface.
2. Meanwhile, fill in the experimenter's section from memory and the sheet log: posture and table height, the
   hitting angle and the side the hammer came from, where the free hand was, the sheets done and their IDs, whether
   M4 ran, whether the dents were checked and inked, and any lock losses or interruptions.
3. Submit Form B.

### Step 13 - Goodbye and Form C (0.5-1 min)

1. Open the **Form C links** sheet in the forms folder. Copy the participant's link: it has the ID already filled in.
2. Send it from your own mailbox, to be filled within the hour. If it is not done after an hour, send one reminder.
   Do not write the participant's name or e-mail address in any form or data file.

> SAY Thank you, this was very helpful. You will get a short final questionnaire by e-mail now: please fill it in
> within the hour. And please do not tell colleagues about the task until they have done it too.

### Step 14 - Reset for the next participant (3-4 min)

1. Pull the data: `beampro.bat`, option **N**. It copies only the new runs and prints the free space left.
2. File the used sheets together with the sheet log.
3. Lay out new sheets (1 T, 2 P, 4 M) and set the next ID on the Beam Pro.

---pagebreak---

## 6. After the session: scans, analysis, backup

1. **Scan** every used sheet on a flatbed: **600 dpi, greyscale, PNG** (not PDF, not JPEG). Name each file after its
   sheet and save it in `python\campaign_runs\scans\<ID>\<ddmmyy>\`, for example `scans\P07\021226\M045.png`.
2. Run `campaign.bat`. It analyses every new scan and run. Open each sheet and check that every dot was found on the
   right target. Confirm or correct it, and save.
3. Download the three response sheets as CSV (File - Download - CSV) into `python\campaign_runs\forms\` as
   `form_a.csv`, `form_b.csv` and `form_c.csv`.
4. Make the participant's two-page report: `python -m campaign report P07`. It is written to
   `python\campaign_runs\reports\`.
5. At the end of each block, copy `python\campaign_runs` to the cloud backup.

> IMAGE 17_scanning.png | 55 | The flatbed scanner's settings dialog (600 dpi, greyscale, PNG), a sheet face down on the glass, and the target folder tree scans > P07 > 021226 > M045.png.

> IMAGE 18_data_flow.png | 65 | Data-flow scheme. Beam Pro (runs) to the Surface over Wi-Fi adb (beampro.bat option N, into campaign_runs\runs). Scanner to campaign_runs\scans. online questionnaires to the responses sheet, then CSV into campaign_runs\forms. campaign.bat analyses everything into results. `python -m campaign report` makes the PDF. campaign_runs goes to the cloud backup and on to the desktop.

## 7. When something goes wrong

| What you see | What to do |
|---|---|
| No eye mark in the top right of the glasses | The glasses are not drawing. Check the cable and that EyeLab is in front on the Beam Pro. |
| No crosshair, or it jumps | The Eye camera must see the sheet's markers: keep the hands and the hammer off the markers, and the sheet inside the taped area. Wait 2-3 s. If it does not come back, press *Last hit was BAD* and go on. |
| The crosshair is off on every sheet | Stop between sheets, run the visual test again, and trim if needed. Write it in Form B's notes. |
| The wrong condition was set for a sheet | Finish the sheet, and write the sheet ID and the condition it should have had in Form B's notes. |
| The participant feels unwell (nausea, headache, dizziness) | Stop at once, take the glasses off, and let them sit. Fill in the SSQ, and write it in the notes. Do not continue. |
| The app freezes | Note the time. Quit EyeLab, start it again, and check the ID and the next sheet. Repeat the interrupted sheet on a new sheet of the same kind. |
| `beampro.bat` N finds no device | On the Beam Pro, turn wireless debugging off and on, then reconnect from the Surface: the port changes each time. |
| A dent is not visible | Mark it from the participant's description if they are sure, otherwise write "missing dent, target N" in the notes. |

## 8. What the participant must not do

- Look at their own results before the session ends.
- Change between standing and sitting during the session.
- Hit a point a second time to correct it. One hit per point: a correction is a BAD hit.

---pagebreak---

## 9. Sheet log (print one per participant)

| Field | |
|---|---|
| Participant ID | |
| Date, start time | |
| Order (odd / even) | |
| Posture (standing / sitting) | |
| AR display (POOLED / TRIM / CAL-C40 / SDK) | |
| T sheet | |
| 1st sheet: ID, condition, BAD hits | |
| 2nd sheet: ID, condition, BAD hits | |
| 3rd sheet: ID, condition, BAD hits | |
| 4th sheet (P2): ID, BAD hits | |
| 5th sheet: ID, condition, BAD hits | |
| Clock after the 5th sheet (min) | |
| M4: ID, BAD hits, or "skipped" | |
| Dents checked and inked | |
| Form C link sent at | |
| Data pulled (beampro.bat N) | |
| Notes | |
