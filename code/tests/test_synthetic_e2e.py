import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from ml01_build01 import run
import numpy as np, pandas as pd
def test_e2e(tmp_path):
    n=50; ids=[f"OAI_{i:06d}_L" for i in range(n)]; s=pd.DataFrame({"id":ids,"src_subject_id":range(n),"x":np.arange(n,dtype=float),"m":np.where(np.arange(n)%3==0,np.nan,np.arange(n))}); labels=pd.DataFrame({"id":ids,"tkr_48m":np.arange(n)%2,"tkr_days":0}); val=s.iloc[:10].copy(); val["id"]=[f"OAI_V{i:06d}_L" for i in range(10)]; val["src_subject_id"]+=100; vl=pd.DataFrame({"id":val.id,"tkr_48m":np.arange(10)%2}); te=val.copy(); te.id=[f"OAI_T{i:06d}_L" for i in range(10)]; te.src_subject_id+=100; sub=pd.DataFrame({"id":list(val.id)+list(te.id),"tkr_48m":0.0})
    for name,obj in [("train_features",s),("train_labels",labels),("val_public_features",val),("val_public_labels",vl),("test_private_features",te),("sample_submission",sub)]: obj.to_csv(tmp_path/f"{name}.csv",index=False)
    out=tmp_path/"out"; run(tmp_path,out); assert len(pd.read_csv(out/"submission.csv"))==20
