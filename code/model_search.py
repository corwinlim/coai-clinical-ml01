"""Fixed-fold CPU model search; selection is based on training OOF only."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from ml01_build01 import load, with_id, make_features, TARGET, GROUP, ID

def main(root: Path, out: Path, seed: int):
    tr, lab=with_id(load(root,"train_features")),with_id(load(root,"train_labels")); X=make_features(tr); y=lab.set_index(ID).loc[tr[ID],TARGET].to_numpy(); groups=tr[GROUP]
    configs=[{"name":"et_leaf1","min_samples_leaf":1,"max_features":1.0},{"name":"et_leaf2_sqrt","min_samples_leaf":2,"max_features":"sqrt"},{"name":"et_leaf2_all","min_samples_leaf":2,"max_features":1.0},{"name":"et_leaf4_all","min_samples_leaf":4,"max_features":1.0}]
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,groups)); report=[]
    for cfg in configs:
        pred=np.zeros(len(y)); fs=[]
        for k,(a,b) in enumerate(folds):
            m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),ExtraTreesClassifier(n_estimators=450,min_samples_leaf=cfg["min_samples_leaf"],max_features=cfg["max_features"],class_weight="balanced",random_state=seed+k,n_jobs=-1)); m.fit(X.iloc[a],y[a]); pred[b]=m.predict_proba(X.iloc[b])[:,1]; fs.append(roc_auc_score(y[b],pred[b]))
        report.append({"name":cfg["name"],"min_samples_leaf":cfg["min_samples_leaf"],"max_features":cfg["max_features"],"fold_auc":fs,"oof_auc":roc_auc_score(y,pred)})
    out.mkdir(parents=True,exist_ok=True); (out/"model_search.json").write_text(json.dumps({"seed":seed,"folds":5,"results":report},indent=2),encoding="utf-8")
if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--outdir",type=Path,required=True); p.add_argument("--seed",type=int,default=42); a=p.parse_args(); main(a.data_dir,a.outdir,a.seed)
