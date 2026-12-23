"""Feature distribution and missingness drift audit across competition splits."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from ml01_build01 import load, with_id, make_features

def main(root: Path, out: Path):
    frames={n:with_id(load(root,n)) for n in ("train_features","val_public_features","test_private_features")}
    cols=[c for c in make_features(frames["train_features"]).columns if "__subject_mean" not in c]; rows=[]
    for c in cols:
        base=frames["train_features"][c]; bmean=base.mean(); bstd=base.std() or 1.0
        for name,df in frames.items():
            x=df[c]; rows.append({"feature":c,"split":name,"missing_rate":float(x.isna().mean()),"mean":float(x.mean()),"std":float(x.std()),"mean_shift_vs_train":float((x.mean()-bmean)/bstd) if name!="train_features" else 0.0})
    d=pd.DataFrame(rows); summary=d[d.split!="train_features"].assign(abs_shift=lambda x:x.mean_shift_vs_train.abs()).sort_values("abs_shift",ascending=False)
    report={"features":len(cols),"max_abs_mean_shift":float(summary.abs_shift.max()),"top_mean_shifts":summary.head(20).to_dict(orient="records"),"missingness":d[d.missing_rate.gt(0)].sort_values(["feature","split"]).to_dict(orient="records")}
    out.mkdir(parents=True,exist_ok=True); (out/"distribution_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--outdir",type=Path,required=True); a=p.parse_args(); main(a.data_dir,a.outdir)
