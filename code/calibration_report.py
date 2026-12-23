"""OOF-only probability calibration diagnostics; no fitting on public labels."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve

def main(oof_path: Path, out: Path):
    d=pd.read_csv(oof_path); y=d["y_true"].to_numpy(); p=d["prediction"].clip(0,1).to_numpy()
    frac, mean=calibration_curve(y,p,n_bins=10,strategy="quantile")
    bins=pd.qcut(p,10,duplicates="drop"); grouped=pd.DataFrame({"y":y,"p":p,"bin":bins}).groupby("bin",observed=True).agg(count=("y","size"),observed_rate=("y","mean"),mean_prediction=("p","mean")).reset_index()
    report={"rows":len(d),"oof_auc":roc_auc_score(y,p),"brier_score":brier_score_loss(y,p),"calibration_curve_observed_rate":frac.tolist(),"calibration_curve_mean_prediction":mean.tolist(),"quantile_bins":grouped.to_dict(orient="records")}
    out.mkdir(parents=True,exist_ok=True); (out/"calibration_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
if __name__ == "__main__":
    a=argparse.ArgumentParser(); a.add_argument("--oof",type=Path,required=True); a.add_argument("--outdir",type=Path,required=True); x=a.parse_args(); main(x.oof,x.outdir)
