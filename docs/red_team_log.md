# Red-Team Log

## Current run — local only

- Repository commit: `7646ed7`
- Data: local Kaggle competition files; raw data is not committed
- Model: ExtraTrees + HistGradientBoosting, 50/50 OOF ensemble
- Validation: 5-fold `StratifiedGroupKFold`, group=`src_subject_id`
- Seed stability: 42 / 123 / 2027; OOF ensemble `0.91726 ± 0.00024`
- Public validation: `0.91824` for the seed-42 run; used only once for evaluation
- Submission contract: 5,544 rows, ordered IDs, finite probabilities in `[0,1]`
- Kaggle submission: **PAUSED**
- Red-team verdict: **BUILD GO / SUBMIT HOLD**

Before any future submission, append the exact commit, run directory, model metrics, SHA256, rule review date, and human confirmation to this file.

## Runtime evidence — 2026-12-27

- Run directory: `evidence/runtime2`
- Code revision at execution: `3005208`
- E01 schema/leakage: **PASS**; E02 grouped CV: **PASS**; E03 baseline/OOF: **PASS**
- E04 public validation: **PASS**; E05 submission contract: **PASS**
- OOF ensemble ROC-AUC: `0.9174884539985041`
- Public validation ROC-AUC: `0.918235472881112`
- Submission: 5,544 rows; 5,544 unique IDs; probabilities `[0.0026537, 0.9925406]`; no NaN/inf
- `submission.csv` SHA256: `F2707584C982DB35092EB1E5F603C79DA7817E3C093CEE93134C384ACA6A37F5`
- `schema_audit.json` SHA256: `E375ACC1849E2F954A06AFA58D05C4C13E70BEEB41B02F1431A4745952B6A698`
- E00 eligibility/portal registration: **HOLD**; Kaggle submission: **NO-GO**

## Portal registration — 2026-12-27

- HackIEEE team: `COAI Clinical ML-01`
- Team code: `TM-MVXE`
- Track: `ML — Machine Learning`
- Leader Kaggle ID: `corwinlim`
- Portal team roster shows the Kaggle handle; Kaggle ID ownership verification: **HOLD** because the portal reports `Verification opens soon`
- No Kaggle submission was made for HackIEEE in this step.

## Official Kaggle submission — 2026-12-27

- Competition: `hack-ieee-ml-challenge`
- Artifact: `evidence/runtime2/submission.csv`
- Submission ref: `60530660`
- Kaggle status: **Success / Complete**
- Public score: `0.91823`
- CLI reported: 4 submissions remaining today
- Portal Kaggle ID ownership verification: **HOLD**; portal still reports `Verification opens soon`
