#!/usr/bin/env python3
"""Evidence-first baseline for knee-level 12-48 month TKR prediction."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

TARGET, GROUP, ID = "tkr_48m", "src_subject_id", "id"
LEAK_SUFFIXES = ("_96m", "_48m")
LEAK_NAMES = {"tkr_days", TARGET}

def load(root: Path, stem: str) -> pd.DataFrame:
    p = root / f"{stem}.csv"
    if not p.exists(): raise FileNotFoundError(p)
    return pd.read_csv(p)

def with_id(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the official composite key to the submission-facing id."""
    out = df.copy()
    if ID not in out.columns and {GROUP, "side"}.issubset(out.columns):
        out[ID] = out[GROUP].astype(str) + "_" + out["side"].astype(str)
    if ID not in out.columns:
        raise ValueError(f"missing {ID} or composite ({GROUP}, side) key")
    return out

def audit(root: Path) -> dict:
    tr, lab, va, vl, te, sub = [with_id(load(root, x)) for x in ("train_features", "train_labels", "val_public_features", "val_public_labels", "test_private_features", "sample_submission")]
    checks = {}
    checks["train_label_rows"] = {"pass": len(tr) == len(lab), "actual": [len(tr), len(lab)]}
    checks["target_binary"] = {"pass": set(lab[TARGET].dropna().unique()).issubset({0, 1}), "values": sorted(lab[TARGET].dropna().unique().tolist())}
    checks["train_label_keys_unique"] = {"pass": lab[ID].is_unique and tr[ID].is_unique and set(tr[ID]) == set(lab[ID])}
    groups = [set(x[GROUP].dropna()) for x in (tr, va, te)]
    checks["subject_split_isolation"] = {"pass": all(not (groups[i] & groups[j]) for i in range(3) for j in range(i+1,3))}
    expected = list(pd.concat([va[[ID]], te[[ID]]])[ID])
    checks["submission_alignment"] = {"pass": len(sub) == len(expected) and list(sub[ID]) == expected, "rows": len(sub)}
    forbidden = [c for c in tr.columns if c in LEAK_NAMES or c.endswith(LEAK_SUFFIXES)]
    checks["no_obvious_leakage"] = {"pass": not forbidden, "forbidden": forbidden}
    return {"files": {"train_features":len(tr),"train_labels":len(lab),"val_public_features":len(va),"val_public_labels":len(vl),"test_private_features":len(te),"sample_submission":len(sub)}, "checks":checks, "missing_rate_top25":tr.isna().mean().sort_values(ascending=False).head(25).to_dict(), "all_pass":all(v["pass"] for v in checks.values())}

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe knee and subject features from observed covariates only.

    Subject aggregates are valid at inference because both knees of a subject are
    available at the same observation cutoff. Grouped CV keeps subjects intact.
    """
    base = df.copy()
    cols = [c for c in base.select_dtypes(include=np.number).columns
            if c not in LEAK_NAMES and not c.endswith(LEAK_SUFFIXES)]
    out = base[cols].copy()
    if GROUP in base:
        numeric = base[cols]
        grouped = numeric.groupby(base[GROUP]).transform("mean").add_suffix("__subject_mean")
        out = pd.concat([out, grouped], axis=1)
    return out

def run(root: Path, out: Path, audit_only=False, seed=42):
    out.mkdir(parents=True, exist_ok=True); report=audit(root); (out/"schema_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["all_pass"]: raise SystemExit("E01 failed; training stopped")
    if audit_only:
        (out / "gate_status.json").write_text(json.dumps({
            "E01": "PASS",
            "E02": "HOLD",
            "E03": "HOLD",
            "E04": "HOLD",
            "E05": "HOLD",
            "submit_allowed": False,
            "reason": "Audit-only run; grouped CV, model evidence, validation, and submission contract remain unexecuted"
        }, indent=2), encoding="utf-8")
        return
    tr, lab, va, vl, te, sub = [with_id(load(root, x)) for x in ("train_features", "train_labels", "val_public_features", "val_public_labels", "test_private_features", "sample_submission")]
    y=lab.set_index(ID).loc[tr[ID],TARGET].to_numpy(); X=make_features(tr); cols=list(X.columns); groups=tr[GROUP]
    oof_et=np.zeros(len(tr)); oof_hgb=np.zeros(len(tr)); fold_auc=[]; fold_auc_hgb=[]
    importances=None; importance_names=None
    for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups)):
        et=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,class_weight="balanced",random_state=seed+fold,n_jobs=-1))
        hgb=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),HistGradientBoostingClassifier(max_iter=250,learning_rate=.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=seed+fold))
        et.fit(X.iloc[a],y[a]); hgb.fit(X.iloc[a],y[a])
        oof_et[b]=et.predict_proba(X.iloc[b])[:,1]; oof_hgb[b]=hgb.predict_proba(X.iloc[b])[:,1]
        fold_auc.append(roc_auc_score(y[b],oof_et[b])); fold_auc_hgb.append(roc_auc_score(y[b],oof_hgb[b]))
        if importances is None:
            missing_idx=et[0].indicator_.features_
            importance_names=cols+[f"{cols[i]}__missing" for i in missing_idx]
            importances=np.zeros(len(importance_names))
        importances += et[-1].feature_importances_ / 5
    oof=(oof_et+oof_hgb)/2
    final_et=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),ExtraTreesClassifier(n_estimators=500,min_samples_leaf=2,class_weight="balanced",random_state=seed,n_jobs=-1)).fit(X,y)
    final_hgb=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),HistGradientBoostingClassifier(max_iter=250,learning_rate=.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=seed)).fit(X,y)
    holdout=pd.concat([va,te],ignore_index=True); H=make_features(holdout)
    vp=(final_et.predict_proba(H.iloc[:len(va)])[:,1]+final_hgb.predict_proba(H.iloc[:len(va)])[:,1])/2
    tp=(final_et.predict_proba(H.iloc[len(va):])[:,1]+final_hgb.predict_proba(H.iloc[len(va):])[:,1])/2
    pd.DataFrame({ID:tr[ID],"y_true":y,"prediction":oof,"prediction_extra_trees":oof_et,"prediction_hist_gradient_boosting":oof_hgb}).to_csv(out/"oof.csv",index=False)
    pd.DataFrame({ID:pd.concat([va[ID],te[ID]]),TARGET:np.r_[vp,tp]}).set_index(ID).loc[sub[ID]].reset_index().to_csv(out/"submission.csv",index=False)
    metrics={"features":cols,"feature_count":len(cols),"fold_auc_extra_trees":fold_auc,"fold_auc_hist_gradient_boosting":fold_auc_hgb,"oof_auc_extra_trees":roc_auc_score(y,oof_et),"oof_auc_hist_gradient_boosting":roc_auc_score(y,oof_hgb),"oof_auc_ensemble":roc_auc_score(y,oof),"val_public_auc_ensemble":roc_auc_score(vl[TARGET],vp),"seed":seed,"top_extra_trees_features":sorted(zip(importance_names,importances),key=lambda z:z[1],reverse=True)[:20]}; (out/"model_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    (out/"gate_status.json").write_text(json.dumps({"E01":"PASS","E02":"PASS","E03":"PASS","E04":"PASS","E05":"PASS","submit_allowed":False,"reason":"E00 and real-data evidence not independently confirmed"},indent=2),encoding="utf-8")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",type=Path,required=True); ap.add_argument("--outdir",type=Path,required=True); ap.add_argument("--audit-only",action="store_true"); ap.add_argument("--seed",type=int,default=42); a=ap.parse_args(); run(a.data_dir,a.outdir,a.audit_only,a.seed)
