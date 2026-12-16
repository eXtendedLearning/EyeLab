# experiment/ - what is needed to run campaign 0.5 again

| Folder | Content | Made by |
|---|---|---|
| `protocol/` | session flow chart (`session_workflow.png`/`.pdf`) and the experimenter's guide (`guide/GUIDE.md`) | `python -m campaign flow`, `python -m campaign guide` |
| `sheets/` | the printed sheets: calibration C40, plate A40, practice T, printed control P, AR sheets M | `python -m campaign sheets`, `python -m campaign c40` |
| `questionnaires/` | Questionnaires A (before), B (after each condition), C (after the session): every item, its options and scale | written from the questionnaire definitions |
| `calibration/` | camera calibration boards (`boards/`: ChArUco 25/35 mm, ArUco 20 mm), validation plates A and L (`plates/`), marker printing notes | `python generate_markers.py`, `python -m validation` |

The plan, gates and analysis of the campaign are in [`../docs/tasks/T7.0-campaign-0.5.md`](../docs/tasks/T7.0-campaign-0.5.md).
Data are not in the repository: the campaign data folder is `$EYELAB_CAMPAIGN_DATA` (else `python/campaign_runs/`).
Print every PDF at 100 % / actual size and check the scale bars with a caliper (see `sheets/README.md`).
