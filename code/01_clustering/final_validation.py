"""Exploratory clustering hyperparameter and feature-encoding sensitivity.
Silhouette on full six-question Gower reference scores every partition, including partitions
fit on reduced/weighted features. Candidate selection never uses behaviour descriptors.
The primary cohort remains the first 136 rows. No clinical/risk claims.
"""
from profile_methods import *
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import connected_components
import argparse, hashlib
# Full analysis defaults. Use --quick for syntax/smoke validation only.
parser=argparse.ArgumentParser()
parser.add_argument('--quick', action='store_true')
parser.add_argument('--stability-reps',type=int,default=60)
parser.add_argument('--null-permutations',type=int,default=0,help='Optional expensive complete-grid permutation benchmark; 99 recommended for a manuscript.')
parser.add_argument('--top-stability',type=int,default=35)
args=parser.parse_args()
OUT=ROOT/'final_results'; FIG=ROOT/'final_figures'; OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def put(df,name): df.to_csv(OUT/(name+'.csv'),index=False)
def figure(fig,name):
    fig.tight_layout(); fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
# Same explicit six-question reference and fixed question order as Phase 3.
Q=list(AWARE)
# Weight variants test coding sensitivity, not a new validated scoring system.
variants={'full_equal':(Q,[1]*6)}
for q in Q:
    variants['omit_'+q]=([v for v in Q if v!=q],[1]*5)
variants['omit_both_amr']=([v for v in Q if not v.startswith('amr_')],[1]*4)
variants['amr_only']=(['amr_awareness','amr_exposure_belief'],[1,1]) # diagnostic only
variants['amr_downweight']=(Q,[1,1,1,1,.5,.5])
variants['amr_upweight']=(Q,[1,1,1,1,2,2])
variants['sources_downweight']=(Q,[1,1,1,.5,1,1])
def weighted_rep(sub,variant):
    qs,weights=variants[variant]; weights=np.asarray(weights,float)
    n=len(sub); dist=np.zeros((n,n)); cols=[]; ws=[]
    for q,w in zip(qs,weights):
        if q=='contamination_sources':
            Y=source_matrix(sub); inter=Y@Y.T; union=Y.sum(1)[:,None]+Y.sum(1)[None,:]-inter
            dist+=w*(1-np.divide(inter,union,out=np.ones_like(inter,dtype=float),where=union!=0))
            for j in range(Y.shape[1]):
                for v in np.unique(Y[:,j]): cols.append((Y[:,j]==v).astype(float)); ws.append(w/Y.shape[1])
        else:
            a=sub[q].to_numpy()
            if q in ORD:
                x=sub[q].map(ORD[q]).to_numpy(float)/max(ORD[q].values())
                assert np.isfinite(x).all(); dist+=w*np.abs(x[:,None]-x[None,:])
            else: dist+=w*(a[:,None]!=a[None,:])
            for v in sorted(set(a)): cols.append((a==v).astype(float)); ws.append(w)
    dist/=weights.sum(); np.fill_diagonal(dist,0)
    Z=np.column_stack(cols)*np.asarray(ws); P=Z/Z.sum(); r=P.sum(1); c=P.sum(0)
    S=(P-np.outer(r,c))/np.sqrt(np.outer(r,c)); U,s,Vt=np.linalg.svd(S,full_matrices=False)
    rank=(s>1e-10).sum(); A=U[:,:rank]*s[None,:rank]/np.sqrt(r[:,None])
    for j in range(rank):
        if Vt[j,np.argmax(np.abs(Vt[j]))]<0: A[:,j]*=-1
    return {'G':dist,'coords':A,'M':A[:,:min(4,rank)],'inertia':s[:rank]**2}
def reps_for(sub,needed):return {v:weighted_rep(sub,v) for v in needed}
# Compare many parameter/representation combinations, not alternate outcomes.
specs=[]
def add(family,variant='full_equal',**p):
    key=f'{family}|{variant}|'+','.join(f'{k}={v}' for k,v in p.items())
    specs.append(dict(id=key,family=family,variant=variant,params=p))
for k in range(2,7):
    # Full feature spectral bandwidth, nearest-neighbour and locally scaled affinity.
    for scale in [.2,.35,.5,.75,1,1.5,2,3]: add('Spectral RBF',k=k,scale=scale)
    for neigh in [5,10,15,25,40,60]: add('Spectral kNN',k=k,neighbors=neigh)
    for neigh in [5,10,20,35]: add('Spectral local scale',k=k,neighbors=neigh)
    for link in ['average','complete','single']: add('Gower hierarchy',k=k,linkage=link)
    add('K-medoids',k=k)
    for d in [2,3,4,6,8,12]:
        add('K-means MCA',k=k,dim=d); add('Ward MCA',k=k,dim=d)
    for d in [2,4,6,8]:
        for cov in ['diag','full','tied','spherical']: add('GMM MCA',k=k,dim=d,cov=cov)
    for d in [2,4,6]:
        for scale in [.15,.3,.45]: add('BIRCH MCA',k=k,dim=d,threshold_scale=scale)
# Density settings deliberately allow noise, evaluated subject to coverage.
for m in [3,4,5,6,8,10,12]:
    for q in [.35,.5,.65,.8,.9,.95]:
        add('DBSCAN Gower',min_samples=m,quantile=q)
        for d in [2,4,6]:add('DBSCAN MCA',min_samples=m,quantile=q,dim=d)
for size in [8,10,12,15,20]:
    for ms in [3,5,8]: add('HDBSCAN Gower',min_cluster_size=size,min_samples=ms)
for ms in [4,6,8,10]:
    for xi in [.03,.05,.1,.2]:add('OPTICS Gower',min_samples=ms,xi=xi)
# Representation ablation search: same Gower reference for every partition.
for v in variants:
    if v=='full_equal':continue
    for k in [2,3,4]:
        for scale in [.5,1,2]:add('Spectral RBF',v,k=k,scale=scale)
        for link in ['average','complete']:add('Gower hierarchy',v,k=k,linkage=link)
        add('K-medoids',v,k=k)
        for d in [2,4,6]:add('K-means MCA',v,k=k,dim=d)
BASELINE_ID='Spectral RBF|full_equal|k=2,scale=1'
# Debug subset is not valid for final reporting.
assert len({s['id'] for s in specs})==len(specs)
byid={s['id']:s for s in specs}
def fit_tuned(c,r,seed):
    p=c['params']; fam=c['family']; G=r['G'].copy(); M=r['coords'][:,:min(p.get('dim',4),r['coords'].shape[1])].copy()
    n=len(G); warn=''; graph_components=np.nan
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        if fam.startswith('Spectral'):
            if fam=='Spectral RBF':
                sigma=np.median(G[G>0])*p['scale']; A=np.exp(-G**2/(2*sigma*sigma))
            elif fam=='Spectral kNN':
                k=min(p['neighbors'],n-1); gd=G.copy(); np.fill_diagonal(gd,np.inf)
                nei=np.argsort(gd,axis=1,kind='stable')[:,:k]
                A=np.zeros_like(G); A[np.arange(n)[:,None],nei]=1.; A=(A+A.T)/2; np.fill_diagonal(A,1)
            else:
                k=min(p['neighbors'],n-1); sig=np.maximum(np.sort(G,axis=1)[:,k],1e-6)
                A=np.exp(-G**2/np.maximum(np.outer(sig,sig),1e-12)); np.fill_diagonal(A,1)
            graph_components=connected_components(A>1e-10,directed=False,return_labels=False)
            l=SpectralClustering(n_clusters=p['k'],affinity='precomputed',assign_labels='kmeans',n_init=20,random_state=seed).fit_predict(A)
        elif fam=='Gower hierarchy': l=AgglomerativeClustering(n_clusters=p['k'],linkage=p['linkage'],metric='precomputed').fit_predict(G)
        elif fam=='K-medoids': l=kmedoids(G,p['k'],seed)
        elif fam=='K-means MCA': l=KMeans(n_clusters=p['k'],n_init=25,random_state=seed).fit_predict(M)
        elif fam=='Ward MCA': l=AgglomerativeClustering(n_clusters=p['k'],linkage='ward').fit_predict(M)
        elif fam=='GMM MCA': l=GaussianMixture(n_components=p['k'],covariance_type=p['cov'],reg_covar=.01,n_init=5,random_state=seed).fit_predict(M)
        elif fam=='BIRCH MCA': l=Birch(n_clusters=p['k'],threshold=max(.001,np.median(pdist(M))*p['threshold_scale'])).fit_predict(M)
        elif fam.startswith('DBSCAN'):
            dd=G if fam=='DBSCAN Gower' else squareform(pdist(M))
            ms=p['min_samples']; ep=max(1e-6,np.quantile(np.sort(dd,axis=1)[:,ms-1],p['quantile']))
            l=DBSCAN(eps=ep,min_samples=ms,metric='precomputed').fit_predict(dd)
        elif fam=='HDBSCAN Gower': l=HDBSCAN(min_cluster_size=p['min_cluster_size'],min_samples=p['min_samples'],metric='precomputed').fit_predict(G)
        elif fam=='OPTICS Gower': l=OPTICS(min_samples=p['min_samples'],xi=p['xi'],metric='precomputed',cluster_method='xi').fit_predict(G)
        else: raise ValueError(fam)
        warn='; '.join(sorted({str(x.message)[:180] for x in w}))
    return np.asarray(l,int),warn,graph_components
def evaluate(c,l,r,reference,warn,components):
    good=l>=0; y=l[good]; labs,counts=np.unique(y,return_counts=True); coverage=good.mean()
    row=dict(candidate_id=c['id'],family=c['family'],variant=c['variant'],params=json.dumps(c['params']),n_clusters=len(labs),coverage=coverage,
             noise=int((~good).sum()),min_cluster_size=int(counts.min()) if len(counts) else 0,cluster_sizes=json.dumps(sorted(counts.tolist())),
             full_silhouette=np.nan,native_gower_silhouette=np.nan,native_mca_silhouette=np.nan,full_mca_davies_bouldin=np.nan,full_mca_calinski_harabasz=np.nan,
             full_gower_dunn=np.nan,graph_components=components,warning=warn)
    if len(labs)>=2 and len(labs)<len(y):
        fG=reference['G'][np.ix_(good,good)]; G=r['G'][np.ix_(good,good)]
        fM=reference['M'][good]; M=r['coords'][good,:min(c['params'].get('dim',4),r['coords'].shape[1])]
        row.update(full_silhouette=silhouette_score(fG,y,metric='precomputed'),native_gower_silhouette=silhouette_score(G,y,metric='precomputed'),
                   native_mca_silhouette=silhouette_score(M,y),full_mca_davies_bouldin=davies_bouldin_score(fM,y),
                   full_mca_calinski_harabasz=calinski_harabasz_score(fM,y))
        diam=max(fG[np.ix_(y==i,y==i)].max() for i in labs)
        sep=min(fG[np.ix_(y==i,y==j)].min() for i,j in itertools.combinations(labs,2))
        row['full_gower_dunn']=sep/diam if diam>0 else np.nan
    row['eligible']=(2<=len(labs)<=6 and coverage>=.90 and row['min_cluster_size']>=10 and np.isfinite(row['full_silhouette']) and row['full_silhouette']>0
        and not warn.startswith('ERROR') and 'did not converge' not in warn.lower() and (not np.isfinite(components) or components<=len(labs)))
    # AMR-only is a deliberate diagnostic, never an upgraded whole-survey solution.
    row['selection_eligible']=row['eligible'] and c['variant']!='amr_only'
    return row
def safe(c,r,reference,seed):
    try:l,w,g=fit_tuned(c,r,seed)
    except Exception as e:l=np.full(len(r['G']),-1); w=f'ERROR: {type(e).__name__}: {e}'; g=np.nan
    return l,evaluate(c,l,r,reference,w,g)
def part_signature(l):
    canon={}; signature=[]
    for x in l:
        if x<0:signature.append(-1)
        else:
            if x not in canon: canon[x]=len(canon)
            signature.append(canon[x])
    return hashlib.sha256(np.array(signature,dtype=np.int16).tobytes()).hexdigest()
# Add fixed, outcome-blind refinements. Original 791 configurations retained for the null.
for w in [.25,.5,.75,1,1.5,2,2.5,3]:
    v={.5:'amr_downweight',1:'full_equal',2:'amr_upweight'}.get(w, f'amr_weight_{w:g}')
    if v not in variants: variants[v]=(Q,[1,1,1,1,w,w])
    for k in [2,3,4]:
        for scale in [.5,.75,1,1.25,1.5,2,2.5]:
            key=f'Spectral RBF|{v}|k={k},scale={scale}'
            if not any(c['id']==key for c in specs): add('Spectral RBF',v,k=k,scale=scale)
# float/int key normalization (same numerical configuration can have distinct text IDs)
dedup={}
for c in specs:
    key=(c['family'],c['variant'],tuple(sorted(c['params'].items())))
    dedup.setdefault(key,c)
specs=list(dedup.values())
for k in [2,3,4]: add('LCA','full_equal',k=k)
add('Consensus','full_equal',k=2)
add('Single question','full_equal',k=2)
LOCKED=['Spectral RBF|omit_both_amr|k=2,scale=1','Spectral RBF|amr_upweight|k=2,scale=1','Spectral RBF|amr_downweight|k=2,scale=2','Spectral RBF|omit_both_amr|k=2,scale=2',BASELINE_ID]
CONSENSUS=LOCKED[:3]
byid={c['id']:c for c in specs}
# LCA uses six categorical question blocks (multi-select question coded as ONE response pattern).
# This preserves question-level weighting; 0.1 pseudocounts stabilize sparse category estimates.
def lca(sub,k,seed,n_init=12):
    X=np.column_stack([pd.factorize(sub[q],sort=True)[0] if q!='contamination_sources' else
                       pd.factorize(source_matrix(sub)@(2**np.arange(len(SOURCE_OPTIONS))),sort=True)[0] for q in Q])
    sizes=X.max(0)+1; n=len(X); rng=np.random.default_rng(seed)
    best=None
    from scipy.special import logsumexp
    for _ in range(n_init):
        resp=rng.dirichlet(np.ones(k)*.5,size=n); last=-np.inf
        for it in range(150):
            pi=(resp.sum(0)+.1)/(n+.1*k); log=np.tile(np.log(pi),(n,1)); probs=[]
            for j,m in enumerate(sizes):
                one=np.eye(m)[X[:,j]]; p=resp.T@one+.1; p/=p.sum(1,keepdims=True); probs.append(p)
                log+=np.log(p[:,X[:,j]].T)
            norm=logsumexp(log,axis=1); ll=norm.sum(); resp=np.exp(log-norm[:,None])
            if abs(ll-last)<1e-6: break
            last=ll
        if best is None or ll>best[0]:
            best=(ll,resp.copy(),it<149)
    ll,resp,converged=best; d=(k-1)+k*sum(sizes-1)
    return resp.argmax(1),dict(lca_loglik=ll,lca_aic=2*d-2*ll,lca_bic=np.log(n)*d-2*ll,
                               lca_mean_max_posterior=resp.max(1).mean(),lca_converged=converged),resp

def build_reps(sub,cs):
    needed={c['variant'] for c in cs}|{'full_equal'}|{byid[x]['variant'] for x in CONSENSUS}
    return reps_for(sub,needed)

def fit_any(c,sub,rs,seed):
    try:
        fam=c['family']; r=rs[c['variant']]; extra={}; post=None
        if fam=='LCA':
            l,extra,post=lca(sub,c['params']['k'],seed); w='' if extra['lca_converged'] else 'LCA did not converge'; comp=np.nan
        elif fam=='Consensus':
            ls=[fit_tuned(byid[x],rs[byid[x]['variant']],seed)[0] for x in CONSENSUS]
            co=np.mean([x[:,None]==x[None,:] for x in ls],axis=0)
            l=AgglomerativeClustering(n_clusters=2,metric='precomputed',linkage='average').fit_predict(1-co); w='';comp=np.nan
        elif fam=='Single question':
            l=(sub.uncovered_contamination!='Yes').astype(int).to_numpy();w='';comp=np.nan
        else: l,w,comp=fit_tuned(c,r,seed)
        return l,w,comp,extra,post
    except Exception as e: return np.full(len(sub),-1),f'ERROR: {type(e).__name__}: {e}',np.nan,{},None

def score(c,l,rs,w,comp,extra,fast=False):
    good=l>=0; y=l[good]; labs,counts=np.unique(y,return_counts=True)
    r=dict(candidate_id=c['id'],family=c['family'],variant=c['variant'],params=json.dumps(c['params']),
           n_clusters=len(labs),coverage=good.mean(),min_cluster_size=int(counts.min()) if len(counts) else 0,
           cluster_sizes=json.dumps(sorted(counts.tolist())),warning=w,full_silhouette=np.nan,
           macro_silhouette=np.nan,worst_cluster_silhouette=np.nan,negative_fraction=np.nan,**extra)
    r['eligible']=bool(2<=len(labs)<=6 and good.mean()>=.9 and len(counts) and counts.min()>=10 and
                       c['variant']!='amr_only' and not w.startswith('ERROR') and 'did not converge' not in w.lower() and
                       (not np.isfinite(comp) or comp<=len(labs)))
    if 2<=len(labs)<len(y):
        G=rs['full_equal']['G'][np.ix_(good,good)]; si=silhouette_samples(G,y,metric='precomputed')
        means=[si[y==j].mean() for j in labs]
        r.update(full_silhouette=si.mean(),macro_silhouette=np.mean(means),worst_cluster_silhouette=min(means),negative_fraction=(si<0).mean())
        if not fast:
            rr=evaluate(c,l,rs[c['variant']],rs['full_equal'],w,comp)
            for key in ['native_gower_silhouette','full_mca_davies_bouldin','full_mca_calinski_harabasz','full_gower_dunn']:r[key]=rr[key]
    r['eligible']=bool(r['eligible'] and np.isfinite(r['full_silhouette']) and r['full_silhouette']>0)
    return r

def scan(sub,cs,seed,fast=False):
    rs=build_reps(sub,cs); rows=[]; labels={}; posts={}
    for c in cs:
        l,w,comp,extra,post=fit_any(c,sub,rs,seed)
        r=score(c,l,rs,w,comp,extra,fast); rows.append(r)
        if not fast:
            labels[c['id']]=l
            if post is not None: posts[c['id']]=post
    return pd.DataFrame(rows),labels,posts

# Full observed scan
if args.quick:
    specs=[byid[x] for x in LOCKED]+[c for c in specs if c['family'] in ['LCA','Consensus','Single question']]
    # quick mode explicitly not valid for inference.
start=time.time()
g,labels,posts=scan(base,specs,SEED)
g['partition_hash']=[part_signature(labels[x]) for x in g.candidate_id]
put(g,'observed_grid')
put(pd.DataFrame([dict(candidate_id=x,record_id=int(i),cluster=int(j)) for x,l in labels.items() for i,j in zip(base.record_id,l)]),'all_assignments')
for x,p in posts.items():
    pd.DataFrame(p,columns=[f'class_{j}' for j in range(p.shape[1])]).assign(record_id=base.record_id).to_csv(OUT/f"lca_k{p.shape[1]}_posteriors.csv",index=False)
eligible=g[g.eligible & (g.family!='Single question')].copy()
if eligible.empty: raise RuntimeError('No eligible model')
# Shortlist: strongest distinct partitions for each criterion and all LCA/consensus/reference models.
short=pd.concat([eligible.sort_values(key,ascending=False).drop_duplicates('partition_hash').head(10)
                 for key in ['full_silhouette','macro_silhouette','worst_cluster_silhouette']]+
                [g[g.candidate_id.isin(LOCKED)],g[g.family.isin(['LCA','Consensus','Single question'])],
                 eligible.sort_values('macro_silhouette',ascending=False).groupby('family').head(1)]).drop_duplicates('candidate_id')
print('Observed configurations:',len(g),'eligible:',len(eligible),'stability shortlist:',len(short),flush=True)
nrep=3 if args.quick else args.stability_reps; rng=np.random.default_rng(SEED+908); stab=[]
for j in range(nrep):
    idx=np.sort(rng.choice(len(base),int(.8*len(base)),replace=False)); sub=base.iloc[idx].reset_index(drop=True)
    cs=[byid[x] for x in short.candidate_id]; rs=build_reps(sub,cs)
    for c in cs:
        cid=c['id']; l,w,comp,extra,_=fit_any(c,sub,rs,SEED+j+1); orig=labels[cid][idx]; ok=(l>=0)&(orig>=0)
        valid=ok.sum()>=20 and len(np.unique(l[ok]))>=2 and len(np.unique(orig[ok]))>=2 and not w.startswith('ERROR') and 'did not converge' not in w.lower()
        ari=adjusted_rand_score(orig[ok],l[ok]) if valid else np.nan
        # Minority cluster membership reproducibility: best matching resampled cluster by Jaccard.
        old_labs,old_counts=np.unique(labels[cid][labels[cid]>=0],return_counts=True) if np.any(labels[cid]>=0) else ([],[])
        minor=old_labs[np.argmin(old_counts)] if len(old_labs) else -999
        a=(orig==minor)&ok
        jac=max([np.sum(a&(l==cl))/np.sum(a|(l==cl)&ok) for cl in np.unique(l[ok]) if np.sum(a|(l==cl)&ok)>0],default=np.nan) if a.any() and valid else np.nan
        stab.append(dict(candidate_id=cid,resample=j+1,ari=ari,minority_jaccard=jac,comparable_fraction=ok.mean(),coverage=(l>=0).mean()))
    if (j+1)%10==0: print('Stability',j+1,'/',nrep,flush=True)
raw=pd.DataFrame(stab);put(raw,'stability_resamples')
ss=raw.groupby('candidate_id').agg(median_ari=('ari','median'),ari_p10=('ari',lambda x:x.quantile(.1)),valid_resamples=('ari','count'),median_minority_jaccard=('minority_jaccard','median'),mean_overlap=('comparable_fraction','mean')).reset_index()
g=g.merge(ss,on='candidate_id',how='left')
g['stable']=g.eligible & (g.valid_resamples>=.8*nrep)&(g.mean_overlap>=.8)&(g.median_ari>=.65)&(g.ari_p10>=.35)
# Predefined primary ranking: equal weighting of overall and macro silhouette, with robustness screen.
g['balanced_score']=(g.full_silhouette+g.macro_silhouette)/2
g['minority_guard']=(g.min_cluster_size>=10)&(g.worst_cluster_silhouette>0)&(g.median_minority_jaccard>=.6)
g['final_eligible']=g.stable & g.minority_guard & (g.coverage==1.0) & (g.family!='Single question')
put(g,'all_metrics_final')
rank=g[g.final_eligible].sort_values(['balanced_score','median_ari'],ascending=False)
put(rank,'final_ranked')
if rank.empty: print('No candidate passed full guard; fallback exploratory only',flush=True); rank=g[g.stable & (g.family!='Single question')].sort_values('balanced_score',ascending=False)
if rank.empty: rank=g[g.eligible & (g.family!='Single question')].sort_values('balanced_score',ascending=False)
best=rank.iloc[0]; bestid=best.candidate_id
# Three comparison views; LCA BIC is approximate due to smoothing, and only comparable across LCA fits.
comparison=pd.concat([g[g.candidate_id.isin(LOCKED)],rank.head(8),g[g.family.isin(['Consensus','LCA','Single question'])],
                      g[g.stable].nlargest(1,'full_silhouette'),g[g.stable].nlargest(1,'macro_silhouette')]).drop_duplicates('candidate_id')
put(comparison,'key_model_comparison')
print(comparison[['candidate_id','cluster_sizes','full_silhouette','macro_silhouette','median_ari','median_minority_jaccard','balanced_score','final_eligible']].to_string(index=False))
# Cohort sensitivity and profiles of locked / primary / LCA / simple-rule candidates
cohort_rows=[]; profile=[]; assoc=[]; assignments=[]; silrows=[]
def bh_adjust(p):
    p=np.asarray(p,float); ix=np.argsort(p); m=len(p); out=np.empty(m)
    out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*m/np.arange(1,m+1))[::-1])); return out
def assoc_test(l,q,seed):
    ok=l>=0; tab=pd.crosstab(l[ok],base.loc[ok,q]); a=pd.Categorical(l[ok]).codes; b=pd.Categorical(base.loc[ok,q]).codes
    dims=tab.shape
    if min(dims)<2:return None
    def stat(b):
        t=np.bincount(a*dims[1]+b,minlength=dims[0]*dims[1]).reshape(dims)
        e=np.outer(t.sum(1),t.sum(0))/t.sum();return np.sum((t-e)**2/e)
    chi=stat(b); rng=np.random.default_rng(seed); draws=199 if args.quick else 4999
    p=(1+sum(stat(rng.permutation(b))>=chi-1e-10 for _ in range(draws)))/(draws+1)
    return dict(variable=q,n=int(ok.sum()),cramers_v=np.sqrt(chi/(ok.sum()*min(dims[0]-1,dims[1]-1))),permutation_p=p,table=tab.to_json())
for cid in comparison.candidate_id:
    c=byid[cid]; l=labels[cid]; good=l>=0
    if len(np.unique(l[good]))<2: continue
    for cn,sub in cohorts.items():
        rs=build_reps(sub,[c]); ll,w,comp,extra,_=fit_any(c,sub,rs,SEED)
        r=score(c,ll,rs,w,comp,extra)
        aa=pd.Series(l,index=base.record_id); bb=pd.Series(ll,index=sub.record_id); common=aa.index.intersection(bb.index)
        a=aa.loc[common].to_numpy();b=bb.loc[common].to_numpy();ok=(a>=0)&(b>=0)
        r.update(cohort=cn,n=len(sub),ari_shared=adjusted_rand_score(a[ok],b[ok]) if ok.sum()>1 else np.nan,common_assigned=int(ok.sum()))
        cohort_rows.append(r); assignments.extend(dict(candidate_id=cid,cohort=cn,record_id=int(i),cluster=int(j)) for i,j in zip(sub.record_id,ll))
    for cl in np.unique(l[good]):
        ix=l==cl
        for q in Q+['frequency','reason','checks_cleanliness']:
            for val,count in base.loc[ix,q].value_counts().items():
                profile.append(dict(candidate_id=cid,cluster=int(cl),n=int(ix.sum()),question=q,response=val,count=int(count),proportion=count/ix.sum()))
    for q in ['frequency','reason','checks_cleanliness']:
        r=assoc_test(l,q,SEED+700)
        if r: assoc.append(dict(candidate_id=cid,**r))
    si=silhouette_samples(weighted_rep(base,'full_equal')['G'][np.ix_(good,good)],l[good],metric='precomputed')
    silrows.extend(dict(candidate_id=cid,record_id=int(i),cluster=int(j),silhouette=float(s)) for i,j,s in zip(base.record_id[good],l[good],si))
put(pd.DataFrame(cohort_rows),'cohort_sensitivity');put(pd.DataFrame(profile),'profiles_long');put(pd.DataFrame(assignments),'key_assignments');put(pd.DataFrame(silrows),'individual_silhouettes')
a=pd.DataFrame(assoc)
if len(a):
    a['bh_q_all_reported']=bh_adjust(a.permutation_p);a['bh_q_within_model']=a.groupby('candidate_id').permutation_p.transform(bh_adjust);put(a,'heldout_behaviour_associations')
# Diagnostics: agreement with simple question and all retained models
agree=[]; simple=labels['Single question|full_equal|k=2']
for cid in comparison.candidate_id:
    l=labels[cid];ok=(l>=0)&(simple>=0)
    agree.append(dict(candidate_id=cid,ari_vs_single_question=adjusted_rand_score(l[ok],simple[ok]) if ok.sum()>1 else np.nan))
put(pd.DataFrame(agree),'single_question_agreement')
# Figures
p=g[g.median_ari.notna()];fig,ax=plt.subplots(figsize=(7,5));sc=ax.scatter(p.full_silhouette,p.macro_silhouette,c=p.median_ari,vmin=0,vmax=1,cmap='viridis',alpha=.8);ax.scatter(best.full_silhouette,best.macro_silhouette,marker='*',s=230,c='orange',edgecolor='black',label='Selected');ax.set(xlabel='Overall silhouette (common Gower)',ylabel='Macro silhouette (common Gower)');ax.legend();fig.colorbar(sc,ax=ax,label='Median ARI');figure(fig,'01_quality_tradeoff')
p=comparison.sort_values('balanced_score');fig,ax=plt.subplots(figsize=(10,max(4,.35*len(p))));y=np.arange(len(p));ax.barh(y-.17,p.full_silhouette,.32,label='Overall');ax.barh(y+.17,p.macro_silhouette,.32,label='Macro');ax.set_yticks(y,p.candidate_id,fontsize=7);ax.legend();ax.set_xlabel('Common Gower silhouette');figure(fig,'02_model_comparison')
l=labels[bestid];good=l>=0;full=weighted_rep(base,'full_equal');fig,ax=plt.subplots(figsize=(6.5,5))
for cl in np.unique(l): ax.scatter(full['coords'][l==cl,0],full['coords'][l==cl,1],s=25,alpha=.65,label=f'C{cl} (n={(l==cl).sum()})')
ax.set(xlabel='MCA axis 1',ylabel='MCA axis 2');ax.legend();figure(fig,'03_selected_mca')
si=silhouette_samples(full['G'][np.ix_(good,good)],l[good],metric='precomputed');fig,ax=plt.subplots(figsize=(6,5));pos=0
for cl in np.unique(l[good]):
    v=np.sort(si[l[good]==cl]);ax.fill_betweenx(np.arange(pos,pos+len(v)),0,v,alpha=.8,label=f'C{cl}');pos+=len(v)+3
ax.axvline(si.mean(),ls='--',color='black',label='Mean');ax.set(xlabel='Common Gower silhouette',ylabel='Respondents');ax.legend();figure(fig,'04_selected_silhouettes')
flags=pd.DataFrame({'Hygiene very important':base.hygiene_importance.eq('Very important'),'Uncovered contamination awareness':base.uncovered_contamination.eq('Yes'),'Foodborne illness well aware':base.foodborne_awareness.eq('Yes, Well aware'),'At least 3 sources':source_matrix(base).sum(1)>=3,'AMR well aware':base.amr_awareness.eq('Yes, well aware'),'AMR exposure belief yes':base.amr_exposure_belief.eq('Yes'),'Always checks cleanliness (held out)':base.checks_cleanliness.eq('Always'),'Frequent consumption (held out)':base.frequency.isin(['Daily','3-5 times a week'])})
pr=pd.DataFrame({f'C{cl} (n={(l==cl).sum()})':flags.loc[l==cl].mean()*100 for cl in np.unique(l[good])})
pr.to_csv(OUT/'selected_profile_heatmap_values.csv');fig,ax=plt.subplots(figsize=(8,5));im=ax.imshow(pr,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto');ax.set_xticks(range(pr.shape[1]),pr.columns);ax.set_yticks(range(pr.shape[0]),pr.index)
for i in range(pr.shape[0]):
    for j in range(pr.shape[1]):ax.text(j,i,f'{pr.iloc[i,j]:.0f}%',ha='center',va='center',color='white' if pr.iloc[i,j]>70 else 'black')
fig.colorbar(im,ax=ax,label='% within cluster');figure(fig,'05_selected_profile')
# Record enough provenance for permutation checkpoint validation.
manifest=dict(n=len(base),data_sha256=hashlib.sha256((D/'consumer_responses.csv').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),ids=[c['id'] for c in specs],seed=SEED,quick=args.quick,sklearn=sklearn.__version__)
summary=dict(selected=bestid,final_eligible=bool(best.final_eligible),n_configs=len(specs),n_stability=len(short),full_silhouette=float(best.full_silhouette),macro_silhouette=float(best.macro_silhouette),median_ari=float(best.median_ari) if np.isfinite(best.median_ari) else None,cluster_sizes=json.loads(best.cluster_sizes),balanced_score=float(best.balanced_score),null_permutations=0,quick=args.quick,scope='Exploratory, same-sample selection; no independent validation.')
(OUT/'selection_summary.json').write_text(json.dumps(summary,indent=2));(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(summary,indent=2),flush=True)
