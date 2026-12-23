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
