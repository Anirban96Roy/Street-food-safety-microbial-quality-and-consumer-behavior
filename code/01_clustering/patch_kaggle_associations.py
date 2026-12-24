"""Run on the original Kaggle session (or a locally extracted copy of the ZIP).
Usage: python patch_kaggle_associations.py /kaggle/working/Nir_Final_Validation
No clustering/permutation rerun; original incorrect CSV saved as an audit copy.
"""
from pathlib import Path
import sys,zipfile,shutil
import pandas as pd
import numpy as np
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/kaggle/working/Nir_Final_Validation')
out=ROOT/'final_results'; path=out/'heldout_behaviour_associations.csv'
assert path.is_file(), f'Missing {path}'
a=pd.read_csv(path)
assert len(a)==48 and a.groupby('candidate_id').size().eq(3).all()
def bh(p):
    p=np.asarray(p,float)
    assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    order=np.argsort(p); n=len(p); q=np.empty(n)
    q[order]=np.minimum(1,np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1])
    return q
assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
backup=out/'heldout_behaviour_associations_original_incorrect.csv'
if not backup.exists(): shutil.copy2(path,backup)
a['bh_q_all_reported']=bh(a.permutation_p)
a['bh_q_within_model']=a.groupby('candidate_id').permutation_p.transform(bh)
assert (a.bh_q_all_reported>=.05).all()
tmp=path.with_suffix('.tmp');a.to_csv(tmp,index=False);tmp.replace(path)
dest=ROOT.parent/'Nir_Final_Validation_Results_Corrected.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for parent in ('final_results','final_figures'):
        for p in (ROOT/parent).glob('*'):
            if p.is_file():z.write(p,p.relative_to(ROOT))
print('Min corrected all-reported q:',a.bh_q_all_reported.min())
print('Corrected ZIP (contains respondent-level data; keep private):',dest)
