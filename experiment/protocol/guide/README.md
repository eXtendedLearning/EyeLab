# Experimenter's guide - source and images

`GUIDE.md` is the source of the experimenter's guide for campaign 0.5 (T7.0 §14.21). It is readable here as it is.
The printable PDF is made with:

```
cd python
python -m campaign guide
```

This writes `EyeLab_experimenter_guide.pdf` in the campaign data folder (`$EYELAB_CAMPAIGN_DATA`, else `python/campaign_runs/`; gitignored).

**Links and QR codes:**
- The form links and the IPD page are not in this repository, because it is public: anyone could fill in the forms.
- They are read from `questionnaires/links.json` in the campaign data folder (gitignored), in this form:

  ```json
  {"form_a": {"url": "https://example.org/...", "caption": "Form A - before the session"},
   "form_b": {"url": "...", "caption": "..."}, "form_c": {"url": "...", "caption": "..."},
   "ipd":    {"url": "https://www.xreal.com/ipd/ipd-camera", "caption": "IPD measurement"}}
  ```

- Without that file, the PDF prints "link not set" where each QR code would be.

## Images (to be drawn)

**What a slot is:** each `> IMAGE NN_name.png | height | description` line in `GUIDE.md` is a slot. Until
`images/NN_name.png` exists (`images/` is local, gitignored), the PDF draws a blank frame of that height, in mm, with the description under it. Once
the file is there, it is placed in the frame and the description becomes its caption.

**Format:**
- PNG, at least 200 dpi at the printed size.
- The text column is 174 mm wide, so a full-width image is 174 mm by the slot's height.
- Keep one visual style across all 18: flat colours, the same labels font, and EyeLab blue `#1f4e79` for callouts.

**Where the pictures come from:**
- **Screenshots of the Beam Pro screens** (slots 04, 09, 11, 12, 13) need the device. Ask Jack for them, or for the
  go-ahead to capture them, because a screen capture acts outside the EyeLab app (AGENTS.md). Annotate them
  afterwards.
- **Schemes and isometric views** (02, 05, 10, 14, 15, 18) are drawings: no photographs of real people.
- **Slot 05** can start from `experiment/protocol/session_workflow.png` (`python -m campaign flow`).
- **Photographs of the kit and the sheets** (01, 03, 16, 17) can be taken by Jack, or drawn instead.

`python -m campaign guide` then rebuilds the PDF with whatever images exist.
