/**
 * EyeLab campaign 0.5 questionnaires (T7.0 §14.17-14.18): creates three Google Forms in your Drive.
 *
 *   Form A  - before the session, the participant on the Surface (about 8-10 min)
 *   Form B  - live, the experimenter reads the questions aloud and types the answers (P section after P2,
 *             M section after the last M sheet), then the participant ticks the SSQ after, then the
 *             experimenter's own section
 *   Form C  - after the session, sent by e-mail, filled within 30 min - 1 h (about 6-8 min)
 *
 * How to run (once):
 *   1. https://script.google.com  -> New project; paste this file over Code.gs; save.
 *   2. Choose createEyeLabForms in the function list, Run, and allow the access it asks for (Forms, Drive, Sheets).
 *   3. The log (View -> Logs, or the Execution log) lists each form's edit and fill-in links and the response sheet.
 *      All of it lands in the Drive folder "EyeLab campaign 0.5 forms".
 * Running it again makes a new set; it does not change or delete the old one.
 *
 * Form C links: the sheet "Form C links" in the same folder has one pre-filled link per participant ID (P01-P60),
 * so the e-mail at the goodbye carries the participant's ID already filled in. No names or e-mail addresses are
 * collected by any form; the participant ID is the only key.
 */

var FOLDER_NAME = 'EyeLab campaign 0.5 forms';
var MAX_ID = 60;

var SSQ_ITEMS = ['General discomfort', 'Fatigue', 'Headache', 'Eyestrain', 'Difficulty focusing', 'Increased salivation',
  'Sweating', 'Nausea', 'Difficulty concentrating', 'Fullness of head', 'Blurred vision', 'Dizzy (eyes open)',
  'Dizzy (eyes closed)', 'Vertigo', 'Stomach awareness', 'Burping'];
var SSQ_LEVELS = ['None', 'Slight', 'Moderate', 'Severe'];

var TLX = [
  ['Mental demand', 'How mentally demanding was the task? 0 = very low, 100 = very high'],
  ['Physical demand', 'How physically demanding was the task? 0 = very low, 100 = very high'],
  ['Temporal demand', 'How hurried or rushed was the pace of the task? 0 = very low, 100 = very high'],
  ['Performance', 'How successful were you in accomplishing what you were asked to do? 0 = perfect, 100 = failure'],
  ['Effort', 'How hard did you have to work to accomplish your level of performance? 0 = very low, 100 = very high'],
  ['Frustration', 'How insecure, discouraged, irritated, stressed and annoyed were you? 0 = very low, 100 = very high']];

function createEyeLabForms() {
  var folder = getFolder_();
  var a = buildFormA_();
  var b = buildFormB_();
  var c = buildFormC_();
  [a, b, c].forEach(function (f) { moveToFolder_(f.form, folder); });
  var sheet = SpreadsheetApp.create('EyeLab campaign 0.5 responses');
  moveToFolder_(sheet, folder);
  a.form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
  b.form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
  c.form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
  var links = writeFormCLinks_(c, folder);
  [['Form A', a.form], ['Form B', b.form], ['Form C', c.form]].forEach(function (x) {
    Logger.log(x[0] + '  edit: ' + x[1].getEditUrl() + '\n        fill: ' + x[1].getPublishedUrl());
  });
  Logger.log('Responses: ' + sheet.getUrl());
  Logger.log('Form C pre-filled links: ' + links.getUrl());
}

// ------------------------------------------------------------------------------------------------ Form A

function buildFormA_() {
  var f = FormApp.create('EyeLab - Form A: Before the session');
  f.setDescription('Thank you for taking part. Your answers are linked only to a participant number. There are no right ' +
    'or wrong answers. About 8-10 minutes.');
  f.setProgressBar(true);
  f.addSectionHeaderItem().setTitle('A1. Experimenter section').setHelpText('To be filled by the experimenter.');
  idItem_(f);
  f.addDateItem().setTitle('Session date').setRequired(true);
  choice_(f, 'Dominant eye (Miles test)', ['Left', 'Right', 'Unclear'], true);
  f.addTextItem().setTitle('Interpupillary distance (mm)').setHelpText('Optional, if measured.')
    .setValidation(FormApp.createTextValidation().requireNumberBetween(45, 80).build());
  choice_(f, 'Posture for the whole session', ['Standing', 'Sitting'], true,
    'Chosen by the participant before the glasses go on, kept for the whole session.');
  choice_(f, 'Sheet order', ['Odd ID: P1 M1 M2 P2 M3 (M4)', 'Even ID: M1 P1 M2 P2 M3 (M4)'], true);
  f.addParagraphTextItem().setTitle('Notes');

  f.addPageBreakItem().setTitle('A2. About you');
  choice_(f, 'Age', ['18-24', '25-34', '35-44', '45-54', '55+', 'Prefer not to say'], true);
  choice_(f, 'Current role', ['BSc/MSc student', 'PhD student', 'Postdoc or researcher', 'Faculty', 'Technician',
    'Industry engineer', 'Other'], true);
  choice_(f, 'Main field', ['Mechanical', 'Civil', 'Aerospace', 'Electronics or automation', 'Computer science', 'Other'], true);
  choice_(f, 'Which hand do you write with?', ['Right', 'Left', 'Both'], true);

  f.addPageBreakItem().setTitle('A3. Vision');
  choice_(f, 'Do you normally wear vision correction?', ['None', 'Glasses', 'Contact lenses', 'Both'], true);
  choice_(f, 'What are you wearing today under the AR glasses?', ['Nothing', 'Contact lenses', 'Prescription inserts', 'My glasses'], true);
  choice_(f, 'Do you have any known issue with depth perception or binocular vision (e.g. lazy eye, strabismus)?',
    ['No', 'Yes', 'Not sure'], true);
  scale_(f, 'How susceptible are you to motion sickness (car, boat, VR)?', 1, 5, 'Not', 'Very', true);

  f.addPageBreakItem().setTitle('A4. Experience with XR and technology');
  choice_(f, 'How often have you used VR or AR headsets?', ['Never', '1-5 times', '6-20 times', 'More than 20 times',
    'Regularly (weekly)'], true);
  checks_(f, 'Which device types have you used? (select all that apply)', ['VR headset (Quest, Vive, ...)',
    'Video see-through AR (phone, tablet)', 'Optical see-through glasses (HoloLens, XREAL, Magic Leap, ...)', 'None'], true);
  choice_(f, 'Hours per week playing video games', ['0', 'Less than 1', '1-5', '6-15', 'More than 15'], true);
  choice_(f, 'How often do you do precise manual work (marking out, soldering, machining, technical drawing, model building)?',
    ['Never', 'A few times a year', 'Monthly', 'Weekly', 'Daily'], true);

  f.addPageBreakItem().setTitle('A5. Interaction with technical systems');
  grid_(f, 'Please indicate how much you agree with each statement.', [
    'I like to occupy myself in greater detail with technical systems.',
    'I like testing the functions of new technical systems.',
    'I predominantly deal with technical systems because I have to.',
    'When I have a new technical system in front of me, I try it out intensively.',
    'I enjoy spending time becoming acquainted with a new technical system.',
    "It is enough for me that a technical system works; I don't care how or why.",
    'I try to understand how a technical system exactly works.',
    'It is enough for me to know the basic functions of a technical system.',
    'I try to make full use of the capabilities of a technical system.'],
    ['Completely disagree', 'Largely disagree', 'Slightly disagree', 'Slightly agree', 'Largely agree', 'Completely agree'], true,
    "'Technical systems' means apps and other software, and whole digital devices (mobile phone, computer, TV, car navigation).");

  f.addPageBreakItem().setTitle('A6. Experimental modal analysis (EMA)');
  scale_(f, 'How familiar are you with EMA concepts (FRF, mode shapes, MAC)?', 1, 5, 'Not', 'Expert', true);
  var everQ = f.addMultipleChoiceItem().setTitle('Have you ever taken part in an EMA test?').setRequired(true);
  var details = f.addPageBreakItem().setTitle('A6. EMA experience details');
  choice_(f, 'About how many EMA tests have you taken part in?', ['1-2', '3-10', '11-50', 'More than 50'], false);
  choice_(f, 'When was the last one?', ['Within the last 6 months', '6-24 months ago', 'More than 2 years ago'], false);
  checks_(f, 'Which tasks have you done? (select all that apply)', ['Impact hammer excitation', 'Shaker excitation',
    'Accelerometer placement', 'Defining and marking the measurement grid', 'DAQ setup', 'Modal parameter estimation',
    'Test-model correlation (MAC, updating)'], false);
  checks_(f, 'Which test configurations have you used?', ['Roving hammer', 'Roving accelerometer', 'Fixed shaker', "Don't know"], false);
  choice_(f, 'About how many manual hammer impacts have you performed in total?', ['None', 'Fewer than 100', '100-1000',
    'More than 1000'], false);
  f.addCheckboxItem().setTitle('How were impact or sensor points usually located?').showOtherOption(true)
    .setChoiceValues(['Grid drawn by hand with rule and square', 'Printed template or stickers',
      'Coordinates measured from a drawing with tape or caliper', 'Laser or projector', 'Visual estimate']);
  scale_(f, 'How precise do you consider your manual hammer hits?', 1, 7, 'Very imprecise', 'Very precise', false);
  f.addTextItem().setTitle('In your experience, what point-location error (mm) is acceptable for an impact or accelerometer ' +
    'point on a structure like a plate?').setHelpText('Number in mm. Leave empty if you have no opinion.')
    .setValidation(FormApp.createTextValidation().requireNumber().build());
  f.addParagraphTextItem().setTitle('Comment on the acceptable error (optional)');
  f.addCheckboxItem().setTitle('Types of structures tested').showOtherOption(true)
    .setChoiceValues(['Beams or plates', 'Automotive', 'Aerospace', 'Civil', 'Machinery']);
  var feel = f.addPageBreakItem().setTitle('A7. How do you feel right now?');
  ssq_(f);
  everQ.setChoices([everQ.createChoice('Never', feel), everQ.createChoice('Observed only', details),
    everQ.createChoice('Assisted', details), everQ.createChoice('Performed tests myself', details),
    everQ.createChoice('Planned and led tests', details)]);
  return { form: f };
}

// ------------------------------------------------------------------------------------------------ Form B

function buildFormB_() {
  var f = FormApp.create('EyeLab - Form B: During the session (experimenter, asked aloud)');
  f.setDescription('Filled by the experimenter. Read each question aloud and type the answer; the participant keeps the ' +
    'glasses on. Section P right after P2, section M right after the last M sheet, then hand over the Surface for the ' +
    'symptoms, then your own section. Tell the participant once: low marks for the AR system are as useful as high ones.');
  f.setProgressBar(true);
  f.addSectionHeaderItem().setTitle('B1. Session');
  idItem_(f);
  choice_(f, 'Sheet order', ['Odd ID: P1 M1 M2 P2 M3 (M4)', 'Even ID: M1 P1 M2 P2 M3 (M4)'], true);
  choice_(f, 'AR display used on the M sheets', ['POOLED (device pool, visual test OK)', 'TRIM (hand trim on A40)',
    'CAL-C40 (new calibration)', 'SDK (no model)'], true);

  f.addPageBreakItem().setTitle('B2. PRINTED sheets (after P2)')
    .setHelpText('Say: "Think about the two printed sheets you just did."');
  conditionBlock_(f, 'printed');

  f.addPageBreakItem().setTitle('B3. AR sheets (after the last M sheet)')
    .setHelpText('Say: "Think about the AR sheets, where the crosshair was in the glasses."');
  conditionBlock_(f, 'AR');
  grid_(f, 'Overlay: how much do you agree? (1 strongly disagree - 7 strongly agree)', [
    'The crosshair appeared exactly on the target point on the sheet.',
    'The crosshair stayed stable while I held my head still.',
    'When I moved my head, the crosshair slid relative to the sheet.',
    'I could see the crosshair and the sheet sharply at the same time.',
    'The crosshair appeared at the same depth as the sheet surface.',
    'My hand or the hammer interrupted or disturbed the overlay.',
    'The overlay was easy to see under the room lighting.',
    'Aiming the hammer tip at the crosshair was easy.',
    'The glasses were comfortable to wear during the task.'], ['1', '2', '3', '4', '5', '6', '7'], true);
  choice_(f, 'Did you ever see two crosshairs (double image)?', ['Never', 'Sometimes', 'Often'], true);
  choice_(f, 'Which eye did you mainly aim with?', ['Left', 'Right', 'Both', "Don't know"], true);
  f.addParagraphTextItem().setTitle('Did you use any strategy to align the hammer with the crosshair (e.g. closing one eye, moving your head)?');
  f.addParagraphTextItem().setTitle('Anything about the overlay that made aiming harder?');

  f.addPageBreakItem().setTitle('B4. How do you feel right now? (participant, glasses off)')
    .setHelpText('Hand the Surface to the participant for this page.');
  ssq_(f);

  f.addPageBreakItem().setTitle('B5. Experimenter section').setHelpText('Filled by the experimenter while or after the participant answers B4.');
  choice_(f, 'Posture', ['Standing', 'Sitting'], true);
  f.addTextItem().setTitle('Table height, if it was changed (cm)');
  f.addTextItem().setTitle('Hitting angle: the hammer to the sheet, and the side it came from')
    .setHelpText('e.g. "about 70 deg, from the front right"').setRequired(true);
  f.addTextItem().setTitle('Non-hitting hand: where it was')
    .setHelpText('e.g. "holding the Beam Pro at the waist", "flat on the table, left of the sheet"').setRequired(true);
  checks_(f, 'Sheets done', ['T', 'P1', 'P2', 'M1', 'M2', 'M3', 'M4'], true);
  f.addTextItem().setTitle('Sheet IDs used').setHelpText('e.g. T003 P014 P015 M047 M048 M049 M050');
  choice_(f, 'M4 run?', ['Yes', 'No: the clock was over the cut-off', 'No: other reason (notes)'], true);
  choice_(f, 'Dents: all visible and inked?', ['Yes, all', 'No (say which in the notes)'], true);
  f.addParagraphTextItem().setTitle('Lock losses, interruptions, notes');
  f.addTextItem().setTitle('Form C link sent at (time)');
  return { form: f };
}

/** The questions of one condition (B2/B3): workload (NASA-TLX, raw), ease, own accuracy, confidence. */
function conditionBlock_(f, which) {
  TLX.forEach(function (t) {
    f.addListItem().setTitle(t[0] + ' (' + which + ')').setHelpText(t[1]).setRequired(true)
      .setChoiceValues(range_(0, 100, 5));
  });
  scale_(f, 'Overall, how difficult or easy was this task? (' + which + ')', 1, 7, 'Very difficult', 'Very easy', true);
  choice_(f, 'On average, how far from the target points do you think your hits were? (' + which + ')',
    ['Less than 1 mm', '1-2 mm', '2-5 mm', '5-10 mm', 'More than 10 mm'], true);
  scale_(f, 'How confident are you in the accuracy of your hits? (' + which + ')', 1, 7, 'Not', 'Completely', true);
}

// ------------------------------------------------------------------------------------------------ Form C

function buildFormC_() {
  var f = FormApp.create('EyeLab - Form C: Final questions');
  f.setDescription('Thank you for taking part. These questions are about the AR guidance system (glasses and overlay) as a ' +
    'whole. Please fill them in within an hour of your session. About 6-8 minutes.');
  f.setProgressBar(true);
  var id = idItem_(f);
  f.addPageBreakItem().setTitle('C1. Usability of the AR system');
  grid_(f, 'The following statements refer to the AR guidance system (glasses and overlay) you used today.', [
    'I think that I would like to use this system frequently.',
    'I found the system unnecessarily complex.',
    'I thought the system was easy to use.',
    'I think that I would need the support of a technical person to be able to use this system.',
    'I found the various functions in this system were well integrated.',
    'I thought there was too much inconsistency in this system.',
    'I would imagine that most people would learn to use this system very quickly.',
    'I found the system very cumbersome to use.',
    'I felt very confident using the system.',
    'I needed to learn a lot of things before I could get going with this system.'],
    ['1 Strongly disagree', '2', '3', '4', '5 Strongly agree'], true);
  f.addPageBreakItem().setTitle('C2. Trust in the AR system');
  grid_(f, 'Please rate each statement about the AR guidance system.', [
    'The system is deceptive.', 'The system behaves in an underhanded manner.',
    "I am suspicious of the system's intent, action, or outputs.", 'I am wary of the system.',
    "The system's actions will have a harmful or injurious outcome.", 'I am confident in the system.',
    'The system provides security.', 'The system has integrity.', 'The system is dependable.',
    'The system is reliable.', 'I can trust the system.', 'I am familiar with the system.'],
    ['1 Not at all', '2', '3', '4', '5', '6', '7 Extremely'], true);
  f.addPageBreakItem().setTitle('C3. Usefulness');
  grid_(f, 'Please indicate how much you agree with each statement.', [
    'Using this system would let me locate measurement points more quickly.',
    'Using this system would improve the accuracy of my point placement.',
    'Using this system would make EMA test preparation easier.',
    'I would find this system useful in a laboratory or industrial test.',
    'If it were available, I would use this system for my next EMA test.'],
    ['1 Strongly disagree', '2', '3', '4', '5', '6', '7 Strongly agree'], true);
  f.addPageBreakItem().setTitle('C4. Comparison and comments');
  choice_(f, 'Which method would you prefer for locating points?', ['Printed points', 'AR overlay', 'No preference'], true);
  choice_(f, 'With which method do you think you were more accurate?', ['Printed points', 'AR overlay', 'About the same'], true);
  choice_(f, 'With which method do you think you were faster?', ['Printed points', 'AR overlay', 'About the same'], true);
  choice_(f, 'Would you rather do this task standing or sitting?', ['Standing', 'Sitting', 'No preference'], false);
  f.addParagraphTextItem().setTitle('What was the biggest problem with the AR system?').setRequired(true);
  f.addParagraphTextItem().setTitle('What would you change first?').setRequired(true);
  f.addParagraphTextItem().setTitle('Where would you use a system like this in your lab or company?').setRequired(true);
  f.addParagraphTextItem().setTitle('Anything else?');
  return { form: f, idItem: id };
}

/** A sheet with one pre-filled Form C link per participant ID. */
function writeFormCLinks_(c, folder) {
  var ss = SpreadsheetApp.create('EyeLab campaign 0.5 - Form C links');
  moveToFolder_(ss, folder);
  var rows = [['Participant', 'Form C link (ID filled in)']];
  for (var i = 1; i <= MAX_ID; i++) {
    var pid = 'P' + (i < 10 ? '0' : '') + i;
    var r = c.form.createResponse().withItemResponse(c.idItem.createResponse(pid));
    rows.push([pid, r.toPrefilledUrl()]);
  }
  var sh = ss.getActiveSheet();
  sh.setName('Form C links');
  sh.getRange(1, 1, rows.length, 2).setValues(rows);
  sh.autoResizeColumns(1, 2);
  return ss;
}

// ------------------------------------------------------------------------------------------------ helpers

function idItem_(f) {
  return f.addTextItem().setTitle('Participant ID').setHelpText('P01, P02, ... as on the Beam Pro').setRequired(true)
    .setValidation(FormApp.createTextValidation().requireTextMatchesPattern('^P[0-9]{2}$')
      .setHelpText('Two digits after P, e.g. P07').build());
}

function choice_(f, title, values, required, help) {
  var it = f.addMultipleChoiceItem().setTitle(title).setChoiceValues(values).setRequired(!!required);
  if (help) it.setHelpText(help);
  return it;
}

function checks_(f, title, values, required) {
  return f.addCheckboxItem().setTitle(title).setChoiceValues(values).setRequired(!!required);
}

function scale_(f, title, lo, hi, loLabel, hiLabel, required) {
  return f.addScaleItem().setTitle(title).setBounds(lo, hi).setLabels(loLabel, hiLabel).setRequired(!!required);
}

function grid_(f, title, rows, cols, required, help) {
  var it = f.addGridItem().setTitle(title).setRows(rows).setColumns(cols).setRequired(!!required);
  if (help) it.setHelpText(help);
  return it;
}

function ssq_(f) {
  return grid_(f, 'Symptoms (SSQ): how much does each symptom affect you right now?', SSQ_ITEMS, SSQ_LEVELS, true);
}

function range_(lo, hi, step) {
  var out = [];
  for (var v = lo; v <= hi; v += step) out.push(String(v));
  return out;
}

function getFolder_() {
  var it = DriveApp.getFoldersByName(FOLDER_NAME);
  return it.hasNext() ? it.next() : DriveApp.createFolder(FOLDER_NAME);
}

function moveToFolder_(obj, folder) {
  DriveApp.getFileById(obj.getId()).moveTo(folder);
}
