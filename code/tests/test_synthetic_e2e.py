import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from ml01_build01 import run, make_features
import numpy as np, pandas as pd
def test_e2e(tmp_path):
    n=50; s=pd.DataFrame({"src_subject_id":[f"OAI_{i:06d}" for i in range(n)],"side":1,"x":np.arange(n,dtype=float),"m":np.where(np.arange(n)%3==0,np.nan,np.arange(n))}); labels=pd.DataFrame({"src_subject_id":s.src_subject_id,"side":1,"tkr_48m":np.arange(n)%2,"tkr_days":0}); val=s.iloc[:10].copy(); val["src_subject_id"]=[f"OAI_V{i:06d}" for i in range(10)]; vl=pd.DataFrame({"src_subject_id":val.src_subject_id,"side":1,"tkr_48m":np.arange(10)%2}); te=val.copy(); te["src_subject_id"]=[f"OAI_T{i:06d}" for i in range(10)]; sub=pd.DataFrame({"id":list(val.src_subject_id+"_1")+list(te.src_subject_id+"_1"),"tkr_48m":0.0})
    for name,obj in [("train_features",s),("train_labels",labels),("val_public_features",val),("val_public_labels",vl),("test_private_features",te),("sample_submission",sub)]: obj.to_csv(tmp_path/f"{name}.csv",index=False)
    out=tmp_path/"out"; run(tmp_path,out); assert len(pd.read_csv(out/"submission.csv"))==20

def test_feature_contract_is_leakage_safe():
    df=pd.DataFrame({"src_subject_id":["A","A","B"],"side":[1,2,1],"age_v00":[60,62,70],"xrkl_v01":[2,3,1],"tkr_days":[0,500,0],"tkr_48m":[0,1,0],"future_48m":[1,1,1]})
    x=make_features(df)
    assert "tkr_days" not in x.columns
    assert "tkr_48m" not in x.columns
    assert not any(c.endswith("_48m") or c.endswith("_96m") for c in x.columns)
    assert "age_v00__subject_mean" in x.columns
    assert x.loc[0,"age_v00__subject_mean"] == 61
