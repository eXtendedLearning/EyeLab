# EyeLab campaign forms

`eyelab_forms.gs` is a Google Apps Script. It creates the three campaign questionnaires as new Google Forms in your
Drive (T7.0 §14.17-14.18):

| form | who fills it | when |
|---|---|---|
| A: Before the session | participant, on the Surface | at the start (8-10 min) |
| B: During the session | experimenter, reading each question aloud | section P after P2, section M after the last M sheet; then the participant ticks the SSQ; then the experimenter's section |
| C: Final questions | participant, from an e-mailed link | within 30 min - 1 h after the session |

Run it once:
1. Open https://script.google.com and make a new project. Paste the file over `Code.gs`.
2. Run `createEyeLabForms` and allow the access it asks for: Forms, Drive and Sheets.
3. The execution log lists each form's edit and fill-in links.

Everything goes into the Drive folder "EyeLab campaign 0.5 forms":
- the three forms;
- one response spreadsheet, with a tab per form;
- "Form C links": one pre-filled link per ID (P01-P60), to paste into the goodbye e-mail.

The forms ask for no names or e-mail addresses. The participant ID is the only key.

Running the script again makes a new set and leaves the old one alone.
