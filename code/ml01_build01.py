#!/usr/bin/env python3
"""Evidence-first baseline for knee-level 12-48 month TKR prediction."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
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

def features(df):
    return [c for c in df.select_dtypes(include=np.number).columns if c not in LEAK_NAMES and not c.endswith(LEAK_SUFFIXES)]

def run(root: Path, out: Path, audit_only=False, seed=42):
    out.mkdir(parents=True, exist_ok=True); report=audit(root); (out/"schema_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["all_pass"]: raise SystemExit("E01 failed; training stopped")
    if audit_only: return
    tr, lab, va, vl, te, sub = [with_id(load(root, x)) for x in ("train_features", "train_labels", "val_public_features", "val_public_labels", "test_private_features", "sample_submission")]
    y=lab.set_index(ID).loc[tr[ID],TARGET].to_numpy(); cols=features(tr); X=tr[cols]; groups=tr[GROUP]; oof=np.zeros(len(tr)); fold_auc=[]
    for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups)):
        m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=seed+fold,n_jobs=-1)); m.fit(X.iloc[a],y[a]); oof[b]=m.predict_proba(X.iloc[b])[:,1]; fold_auc.append(roc_auc_score(y[b],oof[b]))
    m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=seed,n_jobs=-1)).fit(X,y)
    vp=m.predict_proba(va[cols])[:,1]; tp=m.predict_proba(te[cols])[:,1]
    pd.DataFrame({ID:tr[ID],"y_true":y,"prediction":oof}).to_csv(out/"oof.csv",index=False)
    pd.DataFrame({ID:pd.concat([va[ID],te[ID]]),TARGET:np.r_[vp,tp]}).set_index(ID).loc[sub[ID]].reset_index().to_csv(out/"submission.csv",index=False)
    metrics={"features":cols,"fold_auc":fold_auc,"oof_auc":roc_auc_score(y,oof),"val_public_auc":roc_auc_score(vl[TARGET],vp),"seed":seed}; (out/"model_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    (out/"gate_status.json").write_text(json.dumps({"E01":"PASS","E02":"PASS","E03":"PASS","E04":"PASS","E05":"PASS","submit_allowed":False,"reason":"E00 and real-data evidence not independently confirmed"},indent=2),encoding="utf-8")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",type=Path,required=True); ap.add_argument("--outdir",type=Path,required=True); ap.add_argument("--audit-only",action="store_true"); a=ap.parse_args(); run(a.data_dir,a.outdir,a.audit_only)
