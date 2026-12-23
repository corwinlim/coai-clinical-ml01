# Champion MVP Definition

This is an evidence standard, not a promise of rank.

## Included in the current MVP

- exact row/key/split/leakage audit before fitting;
- only v00/v01 covariates, with `tkr_days`, target columns, and future suffixes excluded;
- `StratifiedGroupKFold` by `src_subject_id`;
- missingness-preserving imputation with indicators;
- leakage-safe subject-level covariate means;
- ExtraTrees and HistGradientBoosting component models;
- fixed-seed OOF ensemble predictions and a 3-seed stability check;
- feature-group ablation, fixed-fold model search, calibration diagnostics, and split distribution audit;
- reproducible generated artifacts and a synthetic end-to-end test in CI.

## Current evidence

The 50/50 ensemble has OOF ROC-AUC 0.91749 at seed 42 and 0.91726 ± 0.00024 across seeds 42, 123, and 2027. Public validation ROC-AUC is 0.91824 for the seed-42 run. These are local evidence only and are not a private leaderboard claim.

## Submit gate

Do not submit while any of the following is unresolved: official rule/time-window review, reproducibility from a clean environment, a failing E01–E05 check, unexplained split drift, or a model change supported only by public-validation tuning. Final Kaggle submission requires a separate human confirmation immediately before the action.
