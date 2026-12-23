"""Small, reproducible feature-group ablation for the ML-01 Build MVP."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from ml01_build01 import load, with_id, make_features, TARGET, GROUP, ID

def main(root: Path, out: Path, seed: int):
    tr, lab = with_id(load(root, "train_features")), with_id(load(root, "train_labels"))
    y=lab.set_index(ID).loc[tr[ID],TARGET].to_numpy(); groups=tr[GROUP]; X=make_features(tr)
    groupspec={
      "all": lambda c: True,
      "no_subject_aggregates": lambda c: "__subject_mean" not in c,
      "radiographic_only": lambda c: c.startswith(("xr", "jsw", "w20mpace")),
      "clinical_function": lambda c: c.startswith(("age_", "pase_", "charlson_", "womkp_", "med_count_", "e_cohort", "side")),
      "baseline_plus_delta": lambda c: ("_v00" in c or "_delta_" in c or c in ("age_v00","side","e_cohort")),
    }
    report={}
    for name,keep in groupspec.items():
        cols=[c for c in X.columns if keep(c)]; pred=np.zeros(len(y)); scores=[]
        for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups)):
            m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),ExtraTreesClassifier(n_estimators=350,min_samples_leaf=2,class_weight="balanced",random_state=seed+fold,n_jobs=-1))
            m.fit(X.iloc[a][cols],y[a]); pred[b]=m.predict_proba(X.iloc[b][cols])[:,1]; scores.append(roc_auc_score(y[b],pred[b]))
        report[name]={"feature_count":len(cols),"oof_auc":roc_auc_score(y,pred),"fold_auc":scores,"features":cols}
    out.mkdir(parents=True,exist_ok=True); (out/"ablation_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--outdir",type=Path,required=True); p.add_argument("--seed",type=int,default=42); a=p.parse_args(); main(a.data_dir,a.outdir,a.seed)
