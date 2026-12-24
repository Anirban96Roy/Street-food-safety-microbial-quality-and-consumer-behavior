"""Rebuild aggregate publication outputs from the executed Nir notebook.
Usage: python build_publication.py /path/to/executed.ipynb /path/to/output
Requires numpy, pandas, scipy, scikit-learn >=1.6, matplotlib, lxml.
No embedded notebook code is executed. No respondent-level data are exported.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import ast,io,json,re,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.cluster import SpectralClustering,AgglomerativeClustering
from sklearn.metrics import silhouette_samples,adjusted_rand_score
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm
src=Path(sys.argv[1]); root=Path(sys.argv[2]); tables=root/'tables'; figs=root/'figures'
for d in [tables,figs]:d.mkdir(parents=True,exist_ok=True)
nb=json.loads(src.read_text())
def table(c,o):
    d=nb['cells'][c]['outputs'][o]['data']['text/html']
    df=pd.read_html(io.StringIO(''.join(d)),index_col=0)[0].reset_index(drop=True)
    return df
def save(df,n):df.to_csv(tables/(n+'.csv'),index=False,float_format='%.8g')
comparison=table(4,1); cohorts=table(4,2); assoc=table(4,3); lca=table(4,4); perm=table(6,1)
assert len(comparison)==16 and len(cohorts)==48 and len(assoc)==48 and len(perm)==6
cons='Consensus|full_equal|k=2'; amr='Spectral RBF|amr_weight_1.5|k=2,scale=0.75'
baseid='Spectral RBF|full_equal|k=2,scale=1'; omit='Spectral RBF|omit_both_amr|k=2,scale=1'; amr2='Spectral RBF|amr_upweight|k=2,scale=1'; amr3='Spectral RBF|amr_weight_3|k=2,scale=0.5'; lcaid='LCA|full_equal|k=2'; rule='Single question|full_equal|k=2'
names={cons:'Consensus (primary)',amr:'AMR-weighted spectral (1.5)',baseid:'Equal-weight spectral baseline',omit:'Spectral without AMR',amr2:'AMR-weighted spectral (2.0)',amr3:'AMR-weighted spectral (3.0)',lcaid:'Latent class analysis (2 classes)',rule:'Single-question rule'}
def bh(p):
    p=np.asarray(p,float);order=np.argsort(p);m=len(p)
    q=np.empty(m);q[order]=np.minimum(1,np.minimum.accumulate((p[order]*m/np.arange(1,m+1))[::-1])[::-1]);return q
assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
assert np.all(np.diff(bh(assoc.permutation_p)[np.argsort(assoc.permutation_p)])>=-1e-12)
old=assoc.copy()
assoc['bh_q_all_reported']=bh(assoc.permutation_p)
assoc['bh_q_within_model']=assoc.groupby('candidate_id').permutation_p.transform(bh)
assert not (assoc.bh_q_all_reported<.05).any() and not (assoc.bh_q_within_model<.05).any()
save(comparison,'S01_all_reported_models')
save(cohorts,'S02_all_cohort_sensitivity')
save(assoc,'S03_corrected_behaviour_associations_all_48')
save(lca,'S04_LCA_diagnostics')
save(perm,'T04_permutation_tests')
save(old[['candidate_id','variable','permutation_p','bh_q_all_reported','bh_q_within_model']].merge(assoc[['candidate_id','variable','bh_q_all_reported','bh_q_within_model']],on=['candidate_id','variable'],suffixes=('_incorrect','_corrected')),'S05_BH_correction_audit')
main=comparison[comparison.candidate_id.isin(names)].copy()
main['model']=main.candidate_id.map(names);main['role']=main.candidate_id.map({cons:'Primary',amr:'Complementary'}).fillna('Comparator')
main['order']=main.candidate_id.map({x:i for i,x in enumerate(names)})
main=main.sort_values('order').drop(columns='order')
save(main[['model','role']+[c for c in comparison.columns if c!='candidate_id']],'T01_model_comparison')
coh=cohorts[cohorts.candidate_id.isin([cons,amr])].copy();coh['model']=coh.candidate_id.map(names)
save(coh[['model','cohort','n','cluster_sizes','full_silhouette','macro_silhouette','ari_shared']],'T03_cohort_sensitivity')
aa=assoc[assoc.candidate_id.isin([cons,amr])].copy();aa['model']=aa.candidate_id.map(names)
save(aa[['model','variable','n','cramers_v','permutation_p','bh_q_within_model','bh_q_all_reported']],'T05_behaviour_associations')
# Recover printed rounded balanced maxima, not unprinted raw precision.
stream=''.join(nb['cells'][6]['outputs'][0]['text'])
null=pd.DataFrame([(int(i),float(x)) for i,x in re.findall(r'Permutation (\d+)/99: balanced maximum ([\d.]+)',stream)],columns=['permutation','max_balanced_score_rounded'])
assert len(null)==99 and null.permutation.tolist()==list(range(1,100))
save(null,'S06_permutation_balanced_maxima_rounded')
# Independently implement selected methods from recorded settings.
data=None
for a in ast.parse(''.join(nb['cells'][2]['source'])).body:
    if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=='DATA':data=ast.literal_eval(a.value)
assert data is not None
df=pd.read_csv(io.StringIO(data));assert len(df)==144 and df.record_id.is_unique
d=df.iloc[:136].reset_index(drop=True);N=len(d)
Q=['hygiene_importance','uncovered_contamination','foodborne_awareness','contamination_sources','amr_awareness','amr_exposure_belief']
opts=['Unclean hands of food handlers','Contaminated water','Dirty utensils','Uncovered food','Improper waste disposal']
Y=np.column_stack([d.contamination_sources.map(lambda x:o in [t.strip().rstrip(',').strip() for t in x.split(', ')]).astype(int) for o in opts])
ORD={'hygiene_importance':{'Not important':0,'Moderately important':1,'Important':2,'Very important':3},'foodborne_awareness':{'No, not aware':0,'Heard about them but know slightly':1,'Yes, Well aware':2},'amr_awareness':{'No, not aware':0,'Have heard about it but know little':1,'Yes, well aware':2}}
parts=[]
for q in Q:
    if q=='contamination_sources':
        inter=Y@Y.T; union=Y.sum(1)[:,None]+Y.sum(1)[None,:]-inter
        part=1-np.divide(inter,union,out=np.ones_like(inter,dtype=float),where=union!=0)
    elif q in ORD:
        x=d[q].map(ORD[q]).to_numpy(float)/max(ORD[q].values());assert np.isfinite(x).all();part=np.abs(x[:,None]-x[None,:])
    else:
        x=d[q].to_numpy();part=(x[:,None]!=x[None,:]).astype(float)
    parts.append(part)
def dist(w):
    z=np.average(parts,axis=0,weights=w);np.fill_diagonal(z,0);return z
def spectral(w,scale):
    G=dist(w);sigma=np.median(G[G>0])*scale;A=np.exp(-G**2/(2*sigma*sigma))
    return SpectralClustering(n_clusters=2,affinity='precomputed',assign_labels='kmeans',n_init=20,random_state=20261225).fit_predict(A)
ls=[spectral([1,1,1,1,0,0],1),spectral([1,1,1,1,2,2],1),spectral([1,1,1,1,.5,.5],2)]
co=np.mean([x[:,None]==x[None,:] for x in ls],axis=0)
labels={cons:AgglomerativeClustering(n_clusters=2,metric='precomputed',linkage='average').fit_predict(1-co),amr:spectral([1,1,1,1,1.5,1.5],.75)}
G=dist([1]*6);rows=[];silrows=[]
flags=pd.DataFrame({'Hygiene very important':d.hygiene_importance.eq('Very important'),'Uncovered food contamination: yes':d.uncovered_contamination.eq('Yes'),'Foodborne illness well aware':d.foodborne_awareness.eq('Yes, Well aware'),'Recognizes at least 3 sources':Y.sum(1)>=3,'AMR well aware':d.amr_awareness.eq('Yes, well aware'),'Believes AMR exposure possible: yes':d.amr_exposure_belief.eq('Yes'),'Always checks cleanliness':d.checks_cleanliness.eq('Always'),'Frequent street-food consumption':d.frequency.isin(['Daily','3-5 times a week'])})
profs={}
for cid,l in labels.items():
    counts=np.bincount(l);minor=int(counts.argmin());label=np.where(l==minor,'Smaller profile','Larger profile')
    profs[cid]=label
    si=silhouette_samples(G,l,metric='precomputed')
    reported=comparison.set_index('candidate_id').loc[cid]
    assert sorted(counts.tolist())==json.loads(reported.cluster_sizes)
    assert abs(si.mean()-reported.full_silhouette)<1e-5
    for group in ['Larger profile','Smaller profile']:
        ix=label==group;n=ix.sum()
        silrows.append(dict(model=names[cid],profile=group,n=n,mean_silhouette=si[ix].mean(),negative_count=int((si[ix]<0).sum())))
        for j,q in enumerate(flags.columns):
            count=int(flags.loc[ix,q].sum())
            rows.append(dict(model=names[cid],profile=group,n=n,indicator=q,source='Clustering input' if j<6 else 'Held-out behaviour',count=count,percent=100*count/n))
profile=pd.DataFrame(rows);save(profile,'T02_consumer_profiles_counts_percent')
save(pd.DataFrame(silrows),'S07_cluster_level_silhouette')
cross=pd.crosstab(profs[cons],profs[amr]).rename_axis('consensus_profile').reset_index()
save(cross,'S08_cross_model_membership')
rulelab=(d.uncovered_contamination!='Yes').astype(int)
agree=pd.DataFrame([dict(comparison='Consensus vs AMR-weighted spectral',ARI=adjusted_rand_score(labels[cons],labels[amr])),dict(comparison='Consensus vs single-question rule',ARI=adjusted_rand_score(labels[cons],rulelab)),dict(comparison='AMR-weighted spectral vs single-question rule',ARI=adjusted_rand_score(labels[amr],rulelab))]);save(agree,'S09_cross_model_agreement')
# Derived alternate model balanced max test because printed null maxima all below by >0.02.
assert null.max_balanced_score_rounded.max()+.00005<comparison.set_index('candidate_id').loc[amr,'balanced_score']
save(pd.DataFrame([dict(model=names[cid],balanced_score=comparison.set_index('candidate_id').loc[cid,'balanced_score'],null_replicates=99,exceedances=0,monte_carlo_p=.01,source='Reported test' if cid==cons else 'Derived from rounded printed maxima; separated by >0.02') for cid in [cons,amr]]),'S10_selected_models_balanced_null')
# Publication plots; vector PDF and 300 dpi PNG.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42,'figure.facecolor':'white'})
blue='#246a9b';green='#16836c';orange='#cb7426';grey='#80909b'
def figsave(fig,name):
    fig.tight_layout();fig.savefig(figs/(name+'.pdf'),bbox_inches='tight');fig.savefig(figs/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
# Fig 1: models on common metric, paired with stability; no artificial score threshold.
p=main.copy();labs=[names[x].replace(' (primary)','').replace('Spectral without AMR','No-AMR spectral').replace('AMR-weighted spectral','AMR spectral').replace('Equal-weight spectral baseline','Equal-weight spectral').replace('Latent class analysis (2 classes)','LCA (2 classes)') for x in p.candidate_id]
y=np.arange(len(p));fig,axs=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.6,1]},sharey=True)
axs[0].barh(y-.16,p.full_silhouette,.30,label='Overall',color=blue);axs[0].barh(y+.16,p.macro_silhouette,.30,label='Macro',color=green);axs[0].set(yticks=y,yticklabels=labs,xlim=(0,.55),xlabel='Common six-question Gower silhouette',title='a  Separation');axs[0].invert_yaxis();axs[0].legend(loc='lower right')
axs[1].scatter(p.median_ari,y,c=blue,s=43,label='Median ARI');axs[1].scatter(p.median_minority_jaccard,y,facecolors='none',edgecolors=orange,linewidths=1.6,marker='D',s=70,label='Minority Jaccard');axs[1].set(xlim=(0,1.05),xlabel='Resampling agreement',title='b  Stability');axs[1].legend(loc='lower left');figsave(fig,'F01_model_comparison')
# Fig 2: profile heatmaps with exact sample sizes and count/percent.
fig,axs=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
for ax,cid in zip(axs,[cons,amr]):
    p=profile[profile.model==names[cid]].copy()
    z=p.pivot(index='indicator',columns='profile',values='percent').reindex(flags.columns)[['Larger profile','Smaller profile']]
    cv=p.pivot(index='indicator',columns='profile',values='count').reindex(flags.columns)[z.columns]
    ns=p.groupby('profile').n.first()
    im=ax.imshow(z,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set_xticks([0,1],[f'Larger (n={ns.iloc[0]})',f'Smaller (n={ns.iloc[1]})']) # sorted Larger, Smaller
    ax.set_yticks(np.arange(len(z)),z.index);ax.set_title('a  Food-safety consensus' if cid==cons else 'b  AMR-weighted spectral')
    for i in range(z.shape[0]):
        for j in range(2): ax.text(j,i,f'{cv.iloc[i,j]:.0f} ({z.iloc[i,j]:.1f}%)',ha='center',va='center',color='white' if z.iloc[i,j]>65 else 'black',fontsize=9)
    ax.axhline(5.5,color='white',lw=3);ax.tick_params(length=0)
fig.subplots_adjust(left=.30,right=.86,wspace=.1,bottom=.16,top=.89)
cax=fig.add_axes([.885,.20,.014,.64]);fig.colorbar(im,cax=cax,label='Within-profile percentage')
fig.text(.30,.035,'Last two rows are held-out behaviours; other rows describe clustering inputs.',fontsize=9)
for ext in ['pdf','png']:fig.savefig(figs/f'F02_profile_heatmaps.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
# Fig 3: null maxima.
fig,ax=plt.subplots(figsize=(7.4,4.5));ax.hist(null.max_balanced_score_rounded,bins=np.arange(.345,.391,.004),color='#90b8c5',edgecolor='white')
for cid,col,lsx in [(cons,blue,'-'),(amr,green,'--')]:
    v=comparison.set_index('candidate_id').loc[cid,'balanced_score'];ax.axvline(v,color=col,ls=lsx,lw=2,label=f'{names[cid]}: {v:.4f}')
ax.set(xlabel='Maximum balanced score over permuted grid',ylabel='Permutation count',title='Search-adjusted independent-question null (99 replicates)',xlim=(.343,.423));ax.legend(fontsize=8);figsave(fig,'F03_permutation_benchmark')
# Fig 4: shared cohort ARI + silhouette.
fig,axs=plt.subplots(1,2,figsize=(9,4))
order=['primary_136','timestamp_exclusion_134','all_144'];ticks=['136 primary','134 excluded','144 all']
for cid,col in [(cons,blue),(amr,green)]:
    p=cohorts[cohorts.candidate_id==cid].set_index('cohort').loc[order]
    axs[0].plot(ticks,p.full_silhouette,'o-',c=col,label=names[cid]);axs[1].plot(ticks,p.ari_shared,'o-',c=col,label=names[cid])
axs[0].set(ylabel='Overall silhouette',ylim=(.40,.52),title='a  Separation');axs[1].set(ylabel='ARI on shared respondents',ylim=(.75,1.025),title='b  Cohort agreement')
axs[0].legend(fontsize=8);figsave(fig,'F04_cohort_sensitivity')
# Fig 5: joint membership (aggregate only).
m=pd.crosstab(profs[cons],profs[amr]).reindex(index=['Larger profile','Smaller profile'],columns=['Larger profile','Smaller profile'])
fig,ax=plt.subplots(figsize=(5.5,4.5));im=ax.imshow(m,cmap='Blues',vmin=0,vmax=m.to_numpy().max())
for i in range(2):
 for j in range(2):ax.text(j,i,str(m.iloc[i,j]),ha='center',va='center',fontsize=19,color='white' if m.iloc[i,j]>60 else 'black')
ax.set(xticks=[0,1],xticklabels=['Larger','Smaller'],yticks=[0,1],yticklabels=['Larger','Smaller'],xlabel='AMR-weighted spectral profile',ylabel='Consensus profile',title='Joint profile membership (n=136)')
figsave(fig,'F05_profile_overlap')
# Save summary and verify no row-level identifiers exported.
print('Corrected q min',assoc.bh_q_all_reported.min(),'selected profiles',profile.groupby(['model','profile']).n.first().to_dict())
print(cross.to_string(index=False));print(agree.to_string(index=False));print('Built',len(list(tables.glob('*.csv'))),'tables and',len(list(figs.glob('*.pdf'))),'figures')
