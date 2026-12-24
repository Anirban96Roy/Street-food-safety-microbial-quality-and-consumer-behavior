"""Reproduce secondary analyses using de-identified consumer_responses.csv.
Usage: python analysis.py --data consumer_responses.csv --out results
No individual-level responses or predictions are exported.
"""
import argparse, itertools, json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score,
    average_precision_score, accuracy_score, matthews_corrcoef, confusion_matrix,
    brier_score_loss, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
SEED=42
N_PERM=4999
N_BOOT=4000
FOODS={'Fuchka':'fuchka','Alur chop':'alur chop','Chola':'chola',
       'Chotpoti':'chotpoti','Singara':'singhara','Chicken fry':'chicken fry'}
LOADS=[1780000,358400,227000,7980,2667,1600]
AWARE={
 'Hygiene very important':('hygiene_importance','very important'),
 'Uncovered-food contamination belief':('uncovered_contamination','yes'),
 'Well aware of foodborne diseases':('foodborne_awareness','yes, well aware'),
 'Well aware of AMR':('amr_awareness','yes, well aware'),
 'Belief in AMR exposure via street food':('amr_exposure_belief','yes')
}
CAT=['frequency','reason']+[v[0] for v in AWARE.values()]
PREF=['select_'+k.replace(' ','_') for k in FOODS.values()]+['select_others']
MODEL_FEATURES=CAT+PREF

def normalize(v): return str(v).strip().lower()
def bh(p):
 p=np.array(p,dtype=float); o=np.argsort(p); q=np.empty(len(p))
 q[o]=np.minimum(1,np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
 return q
def wilson(k,n,z=1.959963984540054):
 p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return max(0,c-r),min(1,c+r)
def mm(x):
 x=np.asarray(x,dtype=float); span=x.max()-x.min()
 return (x-x.min())/span if span else np.zeros_like(x)
def cramer(x,y,perms,rng):
 a,xi=np.unique(x,return_inverse=True); b,yi=np.unique(y,return_inverse=True)
 n=len(x); r=len(a); k=len(b)
 if min(r,k)<2:return 0.,1.
 exp=np.outer(np.bincount(xi),np.bincount(yi))/n
 den=min(r-(r-1)**2/(n-1)-1,k-(k-1)**2/(n-1)-1)
 def stat(ys):
  obs=np.bincount(xi*k+ys,minlength=r*k).reshape(r,k)
  return np.sum((obs-exp)**2/exp)
 v=stat(yi)
 corrected=np.sqrt(max(0,v/n-(k-1)*(r-1)/(n-1))/den) if den>0 else 0
 p=(1+sum(stat(rng.permutation(yi))>=v-1e-10 for _ in range(perms)))/(perms+1)
 return corrected,p

def prep(raw):
 d=raw.copy().reset_index(drop=True)
 for k in d.columns:
  if k not in ['record_id','shared_timestamp_flag']: d[k]=d[k].map(normalize)
 assert not d[list(AWARE.values())[0][0]].isna().any()
 for label,(col,val) in AWARE.items():
  assert val in set(d[col]);d[label]=d[col].eq(val).astype(int)
 d['Always checks']=d.checks_cleanliness.eq('always').astype(int)
 d['Frequent consumption']=d.frequency.isin(['daily','3-5 times a week']).astype(int)
 choices=d.foods.map(lambda s:{v.strip() for v in s.split(',')})
 for food in list(FOODS.values())+['others']: d['select_'+food.replace(' ','_')]=choices.map(lambda s:int(food in s))
 return d

def descriptive(d,out,tag,rng):
 rows=[]
 for label in AWARE:
  a=d[label].eq(1); y=d['Always checks'].eq(1); n=a.sum(); k=(a&~y).sum();lo,hi=wilson(k,n)
  tab=np.array([[(a&y).sum(),k],[(~a&y).sum(),(~a&~y).sum()]])
  odds,p=fisher_exact(tab)
  rows.append(dict(indicator=label,positive_n=int(n),not_always_n=int(k),
    gap_pct=100*k/n,gap_ci_low=100*lo,gap_ci_high=100*hi,
    always_positive_n=int(tab[0,0]),always_other_n=int(tab[1,0]),
    other_n=int((~a).sum()),always_positive_pct=100*tab[0,0]/n,
    always_other_pct=100*tab[1,0]/(~a).sum(),odds_ratio=odds,p=p))
 gap=pd.DataFrame(rows);gap['q_BH']=bh(gap.p);gap.to_csv(out/f'{tag}_awareness_gap.csv',index=False)
 assoc=[]
 for col in MODEL_FEATURES:
  v,p=cramer(d[col],d.checks_cleanliness,N_PERM,rng)
  assoc.append(dict(feature=col,cramers_v=v,p=p,valid_n=len(d)))
 assoc=pd.DataFrame(assoc);assoc['q_BH']=bh(assoc.p);assoc.sort_values('cramers_v',ascending=False).to_csv(out/f'{tag}_associations.csv',index=False)
 rules=[]
 for size in [1,2]:
  for labels in itertools.combinations(list(AWARE)+['Frequent consumption'],size):
   a=d[list(labels)].eq(1).all(axis=1); y=d['Always checks'].eq(1)
   n=int(a.sum())
   if not n or n==len(d):continue
   for outcome in [0,1]:
    b=y if outcome else ~y; k=int((a&b).sum());base=b.mean()
    tab=[[k,n-k],[int(b.sum())-k,len(d)-n-int(b.sum())+k]]
    _,p=fisher_exact(tab)
    rules.append(dict(antecedent=' AND '.join(labels),outcome='Always' if outcome else 'Not always',antecedent_n=n,joint_n=k,support=k/len(d),confidence=k/n,lift=k/n/base,p=p))
 rules=pd.DataFrame(rules);rules['q_BH_all_tested']=bh(rules.p)
 rules['meets_display_threshold']=(rules.antecedent_n>=15)&(rules.support>=.1)
 rules.sort_values(['q_BH_all_tested','lift'],ascending=[True,False]).to_csv(out/f'{tag}_rules.csv',index=False)
 print(tag,'gap\n',gap.to_string(index=False),flush=True)
 print(tag,'association min q',assoc.q_BH.min(),'rules min q',rules.q_BH_all_tested.min(),flush=True)
 return gap,assoc,rules

def model(d,out,tag):
 X=d[MODEL_FEATURES];y=d['Always checks'].to_numpy()
 pre=ColumnTransformer([('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),CAT),
                         ('foods',SimpleImputer(strategy='most_frequent'),PREF)])
 models={
 'Dummy':(DummyClassifier(strategy='prior'),{}),
 'Logistic regression':(LogisticRegression(max_iter=2500,random_state=SEED),{'model__C':[.01,.1,1,10], 'model__class_weight':[None,'balanced']}),
 'Random forest':(RandomForestClassifier(n_estimators=80,random_state=SEED,n_jobs=1),{'model__max_depth':[2,5], 'model__min_samples_leaf':[5,10], 'model__class_weight':[None,'balanced']})}
 vals=[];features=[];params=[]; rr=[]
 cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=SEED)
 for fold,(tr,te) in enumerate(cv.split(X,y)):
  for name,(clf,grid) in models.items():
   g=GridSearchCV(Pipeline([('preprocess',pre),('model',clf)]),grid,
       scoring='roc_auc',cv=StratifiedKFold(3,shuffle=True,random_state=SEED+fold),n_jobs=4,error_score='raise')
   g.fit(X.iloc[tr],y[tr]);p=g.predict_proba(X.iloc[te])[:,1]; pred=g.predict(X.iloc[te])
   trainp=g.predict_proba(X.iloc[tr])[:,1]
   vals.append(dict(model=name,repeat=fold//5,fold=fold%5,auroc=roc_auc_score(y[te],p),
       balanced_accuracy=balanced_accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average='macro'),
       accuracy=accuracy_score(y[te],pred),ap=average_precision_score(y[te],p),mcc=matthews_corrcoef(y[te],pred),
       brier=brier_score_loss(y[te],p),train_auroc=roc_auc_score(y[tr],trainp)))
   params.append(dict(model=name,repeat=fold//5,fold=fold%5,parameters=str(g.best_params_)))
   if name!='Dummy':
    imp=permutation_importance(g.best_estimator_,X.iloc[te],y[te],scoring='roc_auc',n_repeats=10,random_state=SEED+fold,n_jobs=1)
    features.extend(dict(model=name,repeat=fold//5,fold=fold%5,feature=f,importance=float(v)) for f,v in zip(MODEL_FEATURES,imp.importances_mean))
   rr.extend((name,fold//5,int(i),int(t),float(z),int(h)) for i,t,z,h in zip(te,y[te],p,pred))
  print(tag,'outer fold',fold+1,flush=True)
 a=pd.DataFrame(vals);a.to_csv(out/f'{tag}_ml_folds.csv',index=False)
 summ=a.groupby('model')[['auroc','balanced_accuracy','macro_f1','accuracy','ap','mcc','brier','train_auroc']].agg(['mean','std'])
 summ.columns=['_'.join(v) for v in summ.columns];summ=summ.reset_index();summ.to_csv(out/f'{tag}_ml_summary.csv',index=False)
 pd.DataFrame(params).to_csv(out/f'{tag}_ml_parameters.csv',index=False)
 inst=pd.DataFrame(features);inst.to_csv(out/f'{tag}_ml_importance_folds.csv',index=False)
 inst.groupby(['model','feature']).importance.agg(['mean','std']).reset_index().to_csv(out/f'{tag}_ml_importance_summary.csv',index=False)
 # Only aggregate discrimination curve & confusion matrix, not individual predictions.
 oof=pd.DataFrame(rr,columns=['model','repeat','row','actual','prob','pred']); curves=[];cms=[]
 for name,h in oof[oof.repeat==0].groupby('model'):
  fpr,tpr,_=roc_curve(h.actual,h.prob); prec,rec,_=precision_recall_curve(h.actual,h.prob)
  curves.extend(dict(model=name,curve='ROC',x=x,y=y) for x,y in zip(fpr,tpr))
  curves.extend(dict(model=name,curve='PR',x=x,y=y) for x,y in zip(rec,prec))
  tn,fp,fn,tp=confusion_matrix(h.actual,h.pred,labels=[0,1]).ravel()
  cms.append(dict(model=name,tn=tn,fp=fp,fn=fn,tp=tp))
 pd.DataFrame(curves).to_csv(out/f'{tag}_ml_curves_repeat1.csv',index=False)
 pd.DataFrame(cms).to_csv(out/f'{tag}_ml_confusion_repeat1.csv',index=False)
 print(tag,'ML\n',summ.to_string(index=False),flush=True)
 return summ

def priorities(d,out,tag,rng):
 ind=d[['select_'+v.replace(' ','_') for v in FOODS.values()]].to_numpy()
 names=list(FOODS); pp=ind.mean(axis=0); logs=np.log10(LOADS); L=mm(logs); P=mm(pp)
 score=.5*L+.5*P
 res=pd.DataFrame(dict(food=names,cfu_g=LOADS,log10_cfu_g=logs,selection_n=ind.sum(axis=0),selection_pct=pp*100,score=score,rank=rankdata(-score,method='min')))
 ci=np.array([wilson(int(n),len(d)) for n in ind.sum(axis=0)]);res['pop_ci_low']=ci[:,0]*100;res['pop_ci_high']=ci[:,1]*100
 res['product_rank']=rankdata(-(L*P),method='min')
 res['rank_average_rank']=rankdata(-(rankdata(logs)+rankdata(pp)),method='min')
 res.sort_values('rank').to_csv(out/f'{tag}_priority.csv',index=False)
 weights=np.linspace(0,1,21);stress=[]
 for w in weights:
  s=w*L+(1-w)*P
  for n,v,r in zip(names,s,rankdata(-s,method='min')):stress.append(dict(food=n,microbial_weight=w,score=v,rank=r))
 pd.DataFrame(stress).to_csv(out/f'{tag}_weight_sensitivity.csv',index=False)
 boot=np.zeros((N_BOOT,len(names))); ranks=np.zeros_like(boot)
 for i in range(N_BOOT):
  ppb=ind[rng.integers(0,len(d),len(d))].mean(axis=0)
  boot[i]=.5*L+.5*mm(ppb);ranks[i]=rankdata(-boot[i],method='min')
 b=pd.DataFrame(dict(food=names,mean_score=boot.mean(axis=0),ci_low=np.quantile(boot,.025,axis=0),ci_high=np.quantile(boot,.975,axis=0),top_rank_frequency=(ranks==1).mean(axis=0),top_two_frequency=(ranks<=2).mean(axis=0),median_rank=np.median(ranks,axis=0),rank_low=np.quantile(ranks,.025,axis=0),rank_high=np.quantile(ranks,.975,axis=0)))
 b.to_csv(out/f'{tag}_priority_bootstrap.csv',index=False)
 rho=spearmanr(pp,logs).statistic
 null=np.array([spearmanr(pp,p).statistic for p in itertools.permutations(logs)])
 pd.DataFrame([dict(food_categories=6,rho=rho,p_exact=(np.abs(null)>=abs(rho)-1e-10).mean())]).to_csv(out/f'{tag}_food_correlation.csv',index=False)
 print(tag,'PRIORITY\n',res.sort_values('rank').to_string(index=False),'\n',b.to_string(index=False),'rho',rho,flush=True)
 return res,b

def figures(out,gap,assoc,ml,res,b):
 sns.set_theme(style='whitegrid',context='paper',font='DejaVu Sans')
 # Main-paper plot: paired gap + two-axis monitoring visualization
 fig,axs=plt.subplots(1,2,figsize=(10.2,4.55),gridspec_kw={'width_ratios':[1.18,1]})
 ax=axs[0];labels=['Hygiene very important','Uncovered-food belief','Foodborne disease awareness','AMR awareness','AMR exposure belief']
 y=np.arange(5);v=gap.gap_pct.to_numpy();lower=gap.gap_ci_low.to_numpy();upper=gap.gap_ci_high.to_numpy()
 ax.barh(y,v,color='#536c90',height=.55,xerr=np.array([v-lower,upper-v]),capsize=3);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100)
 ax.set_xlabel('Positive response but not always\nchecking cleanliness (%)')
 for i,(n,k,x) in enumerate(zip(gap.positive_n,gap.not_always_n,v)):ax.text(2.0,i,f'{k}/{n} ({x:.1f}%)',va='center',color='white',fontweight='bold',fontsize=8)
 ax.set_title('A   Awareness–practice gap',loc='left',fontweight='bold')
 ax=axs[1];ax.scatter(res.selection_pct,res.log10_cfu_g,c='#a65334',s=42,zorder=3)
 # Explicit label offsets for the six points.
 from matplotlib.transforms import offset_copy
 offsets={'Fuchka':(4,5),'Alur chop':(5,4),'Chola':(5,-10),'Chotpoti':(5,4),'Singara':(-5,7),'Chicken fry':(5,-12)}
 for _,r in res.iterrows():
  dx,dy=offsets[r.food];ax.annotate(r.food,(r.selection_pct,r.log10_cfu_g),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',fontsize=8)
 ax.set_xlabel('Consumers selecting food (%)');ax.set_ylabel('Recorded TVC (log₁₀ CFU/g)');ax.set_xlim(0,max(res.selection_pct)+12);ax.set_ylim(2.85,6.7)
 ax.set_title('B   Selection and sample TVC',loc='left',fontweight='bold')
 fig.tight_layout(pad=1.4)
 for ext in ['png','pdf']:fig.savefig(out/f'Fig_4_computational_analysis.{ext}',dpi=400,bbox_inches='tight')
 plt.close(fig)
 # supplementary diagnostics
 fig,ax=plt.subplots(figsize=(7.2,3.5));k=np.arange(len(ml));ax.barh(k,ml.auroc_mean,xerr=ml.auroc_std,color='#536c90',capsize=4);ax.set_yticks(k,ml.model);ax.axvline(.5,color='k',linestyle='--');ax.set_xlim(0,1);ax.set_xlabel('Outer-fold AUROC (mean ± SD)');fig.tight_layout();fig.savefig(out/'ML_AUROC.png',dpi=300);plt.close(fig)
 weight=pd.read_csv(out/'original_136_weight_sensitivity.csv');p=weight.pivot(index='food',columns='microbial_weight',values='rank').loc[res.sort_values('rank').food]
 fig,ax=plt.subplots(figsize=(10,3.5));sns.heatmap(p,annot=True,fmt='.0f',cmap='YlGnBu_r',ax=ax,cbar_kws={'label':'Rank'});ax.set_xticklabels([f'{v:.2f}' for v in p.columns],rotation=60);ax.set_xlabel('Weight on log₁₀ TVC');ax.set_ylabel('');fig.tight_layout();fig.savefig(out/'Food_priority_weight_sensitivity.png',dpi=300);plt.close(fig)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
 raw=pd.read_csv(a.data);assert len(raw)==144 and raw.record_id.is_unique
 assert raw.cohort.value_counts().to_dict()=={'original_136':136,'later_8':8}
 assert not raw.isna().any().any()
 d=prep(raw.loc[raw.cohort.eq('original_136')]);full=prep(raw)
 print('cohort:',len(d),'positive outcome',d['Always checks'].sum(),flush=True)
 gap,assoc,rules=descriptive(d,out,'original_136',np.random.default_rng(SEED))
 res,b=priorities(d,out,'original_136',np.random.default_rng(SEED))
 descriptive(full,out,'all_144',np.random.default_rng(SEED))
 priorities(full,out,'all_144',np.random.default_rng(SEED))
 ml=model(d,out,'original_136')
 model(full,out,'all_144')
 figures(out,gap,assoc,ml,res,b)
 import sklearn,scipy
 (out/'analysis_metadata.json').write_text(json.dumps(dict(seed=SEED,permutations=N_PERM,bootstraps=N_BOOT,n_primary=136,n_sensitivity=144,python=__import__('sys').version,pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,caution='Secondary exploratory analysis; not representative or externally validated. Priority ranks conditional on fixed individual-sample TVCs; not health-risk estimates.'),indent=2))
if __name__=='__main__':main()
