# Release Manifest

## Repository

- URL: https://github.com/corwinlim/coai-clinical-ml01
- Latest verified commit: `dde3a23`
- CI: `.github/workflows/ml-ci.yml`
- Local verification: `python -m compileall -q code`; `python -m pytest -q` → `2 passed`

## Runtime entry points

- `code/ml01_build01.py`: audit, grouped CV, ensemble, OOF, submission contract
- `code/ablation_report.py`: feature-group ablation
- `code/model_search.py`: fixed-fold model comparison
- `code/calibration_report.py`: OOF probability diagnostics
- `code/distribution_report.py`: split covariate drift audit

## Evidence status

- E01–E05: PASS on local real competition files
- OOF ensemble: `0.91726 ± 0.00024` across three seeds
- Public validation: `0.91824` for seed 42
- Submission contract: 5,544 rows; finite probabilities; SHA256 recorded in `red_team_log.md`
- Kaggle Submit: HOLD by explicit project decision

## Latest runtime receipt

- Run: `evidence/runtime2`
- Revision: `3005208`
- E01–E05: PASS on local real competition files
- Submission SHA256: `F2707584C982DB35092EB1E5F603C79DA7817E3C093CEE93134C384ACA6A37F5`
- E00 eligibility and formal submission remain HOLD/NO-GO pending rule confirmation and portal registration.
