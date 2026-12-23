# COAI Clinical ML-01 — Evidence-First TKR Prediction

Research MVP for knee-level 12–48 month TKR risk prediction. The CPU-first pipeline performs a schema/leakage audit, subject-grouped stratified CV, leakage-safe subject-level covariate aggregates, ExtraTrees and HistGradientBoosting comparison, and OOF/submission-contract checks.

## Reproduce

```text
python -m pytest -q
python code/ml01_build01.py --data-dir PATH_TO_KAGGLE_DATA --outdir evidence --audit-only
python code/ml01_build01.py --data-dir PATH_TO_KAGGLE_DATA --outdir evidence
python code/ml01_build01.py --data-dir PATH_TO_KAGGLE_DATA --outdir evidence_seed123 --seed 123
```

Training stops if E01 fails. `evidence/model_metrics.json` records component fold AUCs, ensemble OOF AUC, public-validation AUC, and feature importance. `evidence/oof.csv` contains each training prediction and both component predictions. Raw Kaggle data and generated evidence are excluded from Git.

## Current real-data evidence

The current local run is a research baseline, not a leaderboard claim: ExtraTrees OOF AUC 0.9158, HistGradientBoosting OOF AUC 0.9157, 50/50 ensemble OOF AUC 0.9175, and public-validation AUC 0.9182. These figures are subject-grouped and use only observed v00/v01 covariates; `val_public_labels.csv` is used once for evaluation and never for fitting or tuning.

Across seeds 42, 123, and 2027, ensemble OOF AUC was 0.91726 ± 0.00024 (range 0.91700–0.91749). This supports stability of the current MVP, but is not evidence of private-leaderboard performance.

The feature ablation at seed 42 supports retaining subject aggregates: ExtraTrees OOF AUC was 0.9157 with all features versus 0.9129 without subject aggregates. Radiographic-only scored 0.9073 and the clinical/function-only group 0.8794. The ablation artifact is generated as `evidence/ablation_report.json` and is not used to tune on the public labels.

`code/model_search.py` records a fixed-fold ExtraTrees search. Among the tested candidates, `min_samples_leaf=2, max_features=sqrt` scored 0.91595 OOF AUC; `leaf=1` scored 0.90984. The main ensemble is not silently replaced by this single search winner; model changes require repeat-seed confirmation.

`code/calibration_report.py` provides an OOF-only probability audit. The current OOF Brier score is 0.08639; this is diagnostic evidence, not a tuned calibration claim. Any Platt/isotonic calibration must be fitted inside each training fold before it is considered valid.

`code/distribution_report.py` audits covariate means and missingness across train, public, and private features without reading labels. The current maximum standardized mean shift is 0.0488; this is a “no obvious mean drift” finding, not a guarantee of private-holdout generalization.

Kaggle submission is intentionally paused. The competition data is synthetic and explicitly not for clinical use. Any future submission requires a fresh rule/time-window review and an explicit human decision at the final Submit action.
