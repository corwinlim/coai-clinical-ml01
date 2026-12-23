# ML-01 Official Rules Evidence Matrix

Last checked: 2026-12-24. Sources: https://www.kaggle.com/competitions/hack-ieee-ml-challenge/rules and https://www.kaggle.com/competitions/hack-ieee-ml-challenge/data

| Item | Evidence | Status | Consequence |
|---|---|---|---|
| Kaggle hosting / URL | `https://www.kaggle.com/competitions/hack-ieee-ml-challenge` | CONFIRMED | Use this competition only |
| Kaggle registration | Join Competition and accept the rules; portal registration is mandatory for prizes | HOLD | User login/entry still required |
| Leaderboard | Real-time leaderboard with private verification | CONFIRMED | Preserve reproducible code/notebook |
| Multiple accounts/private sharing | Prohibited | CONFIRMED | Use one registered identity; no shared private data |
| Pre-existing project/code | Submitted pre-existing projects are disqualifying | CONFIRMED | This repository is a research blueprint, not a contest submission |
| Official metric | ROC-AUC on `tkr_48m`; public leaderboard uses `val_public`, private uses `test_private` | CONFIRMED | Train probabilities in [0,1] |
| Schema / patient ID / temporal cutoff | 6 CSVs; 28 feature columns; `src_subject_id` participant grouping; v00/v01 only | CONFIRMED | E01 can run after download |
| External-data rule | Public/no-cost data may be used, but external OAI/clinical datasets and withheld labels are prohibited; no fitting on `val_public_labels` | CONFIRMED | Record any external dependency |
| Submission format | `submission.csv`, 5,544 rows, `id,tkr_48m`; max 5/day and up to 2 finals | CONFIRMED | Validate exact sample order |
| Timeline | Kaggle page shows competition active; exact dates are authoritative on Overview | CONFIRMED | Check before submission |

## Evidence Gate

`submit_allowed=false` until the user joins the competition, downloads the six official CSVs, and real-data E01–E05 evidence is generated. The official metric and data contract are now captured; the current code and synthetic test still do not establish real-data performance.

## Rule-safe operating boundary

Before the official build window, retain only specifications, audit checklists, environment notes, and synthetic tests unless organizers confirm reusable code is allowed. During the window, create the competition implementation in a fresh workspace and declare permitted libraries, APIs, models, and coding assistants.
