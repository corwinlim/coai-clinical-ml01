# Evidence Gates

E00 official rules/registration; E01 schema, keys, leakage, missingness and split isolation; E02 subject-grouped 5-fold CV; E03 baseline and OOF; E04 one-time public validation; E05 submission row/ID/probability contract. Any failure stops Submit. Synthetic PASS proves only the code path.

The Build MVP retains component-model evidence, not only an ensemble score: `model_metrics.json` records fold AUCs for ExtraTrees and HistGradientBoosting, ensemble OOF AUC, public validation AUC, the exact feature list, and top ExtraTrees importances. Subject-level aggregates use covariates only; subject-grouped folds prevent participant leakage.
