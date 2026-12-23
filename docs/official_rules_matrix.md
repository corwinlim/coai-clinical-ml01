# ML-01 Official Rules Evidence Matrix

Last checked: 2026-12-24. Source: https://hack.ieeenirma.org/terms

| Item | Evidence | Status | Consequence |
|---|---|---|---|
| Kaggle hosting | Terms 2.2 says ML Track is hosted on Kaggle | PARTIAL | Official Kaggle URL still required |
| Kaggle registration | Teams must register on the official Kaggle competition portal | HOLD | Cannot submit without the competition page |
| Leaderboard | Real-time leaderboard with private verification | CONFIRMED | Preserve reproducible code/notebook |
| Multiple accounts/private sharing | Prohibited | CONFIRMED | Use one registered identity; no shared private data |
| Pre-existing project/code | Submitted pre-existing projects are disqualifying | CONFIRMED | This repository is a research blueprint, not a contest submission |
| Official metric | Not stated on the public terms page | HOLD | Do not assume ROC-AUC until Kaggle rules confirm it |
| Schema / patient ID / temporal cutoff | Not stated on the public terms page | HOLD | Real-data E01 cannot run yet |
| External-data rule | Not stated on the public terms page | HOLD | Require written/Kaggle confirmation |
| Deadline/runtime/submission format | Event window is Jan 2–3, 2027; Kaggle specifics absent | PARTIAL | Confirm exact Kaggle deadline and format |

## Evidence Gate

`submit_allowed=false` until the official Kaggle page is accessible, the team is registered, and the data contract plus metric are captured from official competition materials. The current code and synthetic test establish engineering readiness only; they do not establish contest eligibility or real-data performance.

## Rule-safe operating boundary

Before the official build window, retain only specifications, audit checklists, environment notes, and synthetic tests unless organizers confirm reusable code is allowed. During the window, create the competition implementation in a fresh workspace and declare permitted libraries, APIs, models, and coding assistants.
