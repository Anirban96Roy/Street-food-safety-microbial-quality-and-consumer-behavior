"""Exploratory consumer segmentation. No behavior item used in clustering.
All candidate metrics, labels, sensitivity analyses and full audit are saved.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import warnings, itertools, json, time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy import stats
from sklearn.cluster import (KMeans,AgglomerativeClustering,DBSCAN,OPTICS,HDBSCAN,SpectralClustering,Birch,MeanShift,AffinityPropagation)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.exceptions import ConvergenceWarning
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import sklearn, scipy, platform
ROOT=Path(__file__).resolve().parent; D=ROOT/'data'; R=ROOT/'results'; F=ROOT/'figures'
R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
SEED=20261225; STABILITY_REPS=24; NULL_REPS=99; NULL_SEED=14971; BEHAVIOUR_PERMS=4999
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'font.family':'DejaVu Sans'})
def csv(x,name): x.to_csv(R/(name+'.csv'),index=False)
def save(fig,name):
    fig.tight_layout(); fig.savefig(F/(name+'.png'),bbox_inches='tight'); fig.savefig(F/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
SOURCE_OPTIONS=['Unclean hands of food handlers','Contaminated water','Dirty utensils','Uncovered food','Improper waste disposal']
FOODS=['Fuchka','Chotpoti','Chola','Chicken Fry','Alur Chop','Singhara','Others']
AWARE=['hygiene_importance','uncovered_contamination','foodborne_awareness','contamination_sources','amr_awareness','amr_exposure_belief']
ORD={'hygiene_importance':{'Not important':0,'Moderately important':1,'Important':2,'Very important':3},
     'foodborne_awareness':{'No, not aware':0,'Heard about them but know slightly':1,'Yes, Well aware':2},
     'amr_awareness':{'No, not aware':0,'Have heard about it but know little':1,'Yes, well aware':2}}
def tokens(v): return [t.strip().rstrip(',').strip() for t in v.split(', ') if t.strip().rstrip(',').strip()]
df=pd.read_csv(D/'consumer_responses.csv')
assert len(df)==144 and df.record_id.is_unique and not df[AWARE+['frequency','reason','foods','checks_cleanliness']].isna().any().any()
cohorts={'primary_136':df.iloc[:136].copy().reset_index(drop=True),'all_144':df.copy().reset_index(drop=True),
         'timestamp_exclusion_134':df.iloc[:136].loc[~df.iloc[:136].shared_timestamp_flag].copy().reset_index(drop=True)}
base=cohorts['primary_136']
def source_matrix(sub):
    return np.column_stack([sub.contamination_sources.map(lambda x:o in tokens(x)).astype(int).to_numpy() for o in SOURCE_OPTIONS])
def represent(sub):
    # Gower-type dissimilarity: each of six survey questions has equal weight.
    # Importance, illness awareness and AMR awareness use ordinal rank distance;
    # belief questions use nominal mismatch; Q8 uses Jaccard distance for the entire set.
    n=len(sub); dist=np.zeros((n,n)); cols=[]; weights=[]; names=[]
    for c in AWARE:
        if c=='contamination_sources':
            Y=source_matrix(sub); inter=Y@Y.T; uni=Y.sum(axis=1)[:,None]+Y.sum(axis=1)[None,:]-inter
            sim=np.divide(inter,uni,out=np.ones_like(inter,dtype=float),where=uni!=0); dist+=1-sim
            for j,o in enumerate(SOURCE_OPTIONS):
                # Five yes/no items but total MCA question weight 1.
                for v in sorted(np.unique(Y[:,j])):
                    cols.append((Y[:,j]==v).astype(float)); weights.append(.2); names.append(f'Q8:{o}={int(v)}')
        else:
            a=sub[c].to_numpy()
            if c in ORD:
                x=sub[c].map(ORD[c]).to_numpy(float)/max(ORD[c].values())
                assert np.isfinite(x).all(); dist+=np.abs(x[:,None]-x[None,:])
            else: dist+=(a[:,None]!=a[None,:])
            for v in sorted(set(a)):
                cols.append((a==v).astype(float)); weights.append(1.); names.append(f'{c}={v}')
    dist/=len(AWARE); np.fill_diagonal(dist,0)
    # Question-weighted MCA through weighted complete-disjunctive CA.
    Z=np.column_stack(cols)*np.asarray(weights)
    P=Z/Z.sum(); r=P.sum(axis=1); c=P.sum(axis=0)
    S=(P-np.outer(r,c))/np.sqrt(np.outer(r,c))
    U,s,Vt=np.linalg.svd(S,full_matrices=False); rank=(s>1e-10).sum()
    s=s[:rank]; U=U[:,:rank]; Vt=Vt[:rank,:]
    coords=U*s[None,:]/np.sqrt(r[:,None])
    # deterministic sign convention for axes
    for j in range(rank):
        if Vt[j,np.argmax(np.abs(Vt[j]))]<0: coords[:,j]*=-1; Vt[j]*=-1
    catcoords=Vt.T*s[None,:]/np.sqrt(c[:,None])
    return {'G':dist,'M':coords[:,:min(4,rank)],'allcoords':coords,'s':s,'catcoords':catcoords,'names':names,'mass':c}
def kmedoids(G,k,seed):
    # Alternate medoid update algorithm, multiple starts (not exhaustive PAM swap).
    rng=np.random.default_rng(seed); n=len(G); best=None
    for _ in range(6):
        med=[int(rng.integers(n))]
        while len(med)<k:
            d=G[:,med].min(axis=1)**2; d[med]=0
            if d.sum()<=0: nxt=rng.choice([i for i in range(n) if i not in med])
            else: nxt=rng.choice(n,p=d/d.sum())
            med.append(int(nxt))
        med=np.array(med)
        for _it in range(50):
            lab=np.argmin(G[:,med],axis=1); lab[med]=np.arange(k)
            new=med.copy()
            for j in range(k):
                ids=np.flatnonzero(lab==j)
                if len(ids)>0: new[j]=ids[np.argmin(G[np.ix_(ids,ids)].sum(axis=1))]
            if np.array_equal(new,med): break
            med=new
        lab=np.argmin(G[:,med],axis=1); lab[med]=np.arange(k)
        cost=G[np.arange(n),med[lab]].sum()
        if best is None or cost<best[0]: best=(cost,lab.copy())
    return best[1]
def candidate(family,representation,**params):
    return dict(id=f'{family}|{representation}|'+','.join(f'{k}={v}' for k,v in params.items()),family=family,representation=representation,params=params)
C=[]
for k in range(2,7):
    C += [candidate('K-means','MCA4',k=k),candidate('K-medoids','Gower',k=k),
          candidate('Hierarchical ward','MCA4',k=k),candidate('Hierarchical average','Gower',k=k),
          candidate('Hierarchical complete','Gower',k=k),candidate('Hierarchical single','Gower',k=k),
          candidate('Spectral','Gower',k=k)]
    for cov in ['diag','full']: C.append(candidate('Gaussian mixture','MCA4',k=k,cov=cov))
    for scale in [.2,.45]: C.append(candidate('BIRCH','MCA4',k=k,scale=scale))
for rep in ['Gower','MCA4']:
    for m in [4,6,8]:
        for q in [.35,.55,.75,.90]: C.append(candidate('DBSCAN',rep,min_samples=m,quantile=q))
for m in [5,8]:
    for xi in [.05,.10]: C.append(candidate('OPTICS','Gower',min_samples=m,xi=xi))
for m in [8,12,16]:
    for ms in [4,6]: C.append(candidate('HDBSCAN','Gower',min_cluster_size=m,min_samples=ms))
for q in [.15,.30,.50]: C.append(candidate('Mean shift','MCA4',quantile=q))
for q in [.15,.40,.60]: C.append(candidate('Affinity propagation','Gower',quantile=q))
assert len({x['id'] for x in C})==len(C)
byid={c['id']:c for c in C}
def fit(c,rep,seed=SEED):
    f=c['family']; p=c['params']; G=rep['G'].copy(); M=rep['M'].copy(); n=len(G)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        if f=='K-means': l=KMeans(n_clusters=p['k'],n_init=20,random_state=seed).fit_predict(M)
        elif f=='K-medoids': l=kmedoids(G,p['k'],seed)
        elif f.startswith('Hierarchical'):
            method=f.split()[-1]
            l=AgglomerativeClustering(n_clusters=p['k'],linkage=method,metric='euclidean' if method=='ward' else 'precomputed').fit_predict(M if method=='ward' else G)
        elif f=='Spectral':
            sigma=np.median(G[G>0]); A=np.exp(-G**2/(2*sigma**2)); l=SpectralClustering(n_clusters=p['k'],affinity='precomputed',assign_labels='kmeans',n_init=15,random_state=seed).fit_predict(A)
        elif f=='Gaussian mixture': l=GaussianMixture(n_components=p['k'],covariance_type=p['cov'],reg_covar=.01,n_init=5,random_state=seed).fit_predict(M)
        elif f=='BIRCH':
            scale=np.median(pdist(M)); l=Birch(threshold=max(.001,p['scale']*scale),n_clusters=p['k']).fit_predict(M)
        elif f=='DBSCAN':
            dist=G if c['representation']=='Gower' else squareform(pdist(M))
            # min_samples includes self. Epsilon defined relative to kth nearest-neighbour distribution, recompute in subsamples.
            kth=np.sort(dist,axis=1)[:,p['min_samples']-1]; eps=max(1e-6,float(np.quantile(kth,p['quantile'])))
            l=DBSCAN(eps=eps,min_samples=p['min_samples'],metric='precomputed').fit_predict(dist)
        elif f=='OPTICS': l=OPTICS(min_samples=p['min_samples'],xi=p['xi'],metric='precomputed',cluster_method='xi').fit_predict(G)
        elif f=='HDBSCAN': l=HDBSCAN(min_cluster_size=p['min_cluster_size'],min_samples=p['min_samples'],metric='precomputed',allow_single_cluster=False).fit_predict(G)
        elif f=='Mean shift':
            bandwidth=max(1e-6,np.quantile(pdist(M),p['quantile']))
            l=MeanShift(bandwidth=bandwidth,bin_seeding=False,cluster_all=True,max_iter=200).fit_predict(M)
        elif f=='Affinity propagation':
            sim=-(G**2); pref=np.quantile(sim[np.triu_indices(n,1)],p['quantile'])
            l=AffinityPropagation(affinity='precomputed',preference=pref,damping=.85,max_iter=300,random_state=seed).fit_predict(sim)
        else: raise ValueError(f)
    return np.asarray(l,dtype=int),'; '.join(sorted({str(x.message)[:160] for x in w}))
def score(l,rep):
    ok=l>=0; y=l[ok]; ks,count=np.unique(y,return_counts=True); n=len(l)
    row=dict(k=int(len(ks)),coverage=float(ok.mean()),noise=int((~ok).sum()),min_size=int(count.min()) if len(count) else 0,
             max_size=int(count.max()) if len(count) else 0,cluster_sizes=json.dumps(sorted(count.tolist())),silhouette_gower=np.nan,
             silhouette_mca=np.nan,davies_bouldin=np.nan,calinski_harabasz=np.nan,dunn_gower=np.nan)
    if len(ks)>1 and len(ks)<len(y):
        G=rep['G'][np.ix_(ok,ok)]; M=rep['M'][ok]
        row['silhouette_gower']=silhouette_score(G,y,metric='precomputed')
        row['silhouette_mca']=silhouette_score(M,y)
        row['davies_bouldin']=davies_bouldin_score(M,y)
        row['calinski_harabasz']=calinski_harabasz_score(M,y)
        diam=max(G[np.ix_(y==i,y==i)].max() for i in ks)
        sep=min(G[np.ix_(y==i,y==j)].min() for i,j in itertools.combinations(ks,2))
        row['dunn_gower']=sep/diam if diam>0 else np.nan
    return row
def structural_ok(r): return 2<=r['k']<=6 and r['coverage']>=.90 and r['min_size']>=10 and np.isfinite(r['silhouette_gower']) and r['silhouette_gower']>0
def fit_safe(c,rep,seed):
    try: return fit(c,rep,seed)
    except Exception as e: return np.full(len(rep['G']),-1,dtype=int),f'ERROR: {type(e).__name__}: {e}'
