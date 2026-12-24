"""Regenerate figures from aggregate outputs of analysis.py."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def main(out):
 out=Path(out)
 gap=pd.read_csv(out/'original_136_awareness_gap.csv')
 assoc=pd.read_csv(out/'original_136_associations.csv')
 rule=pd.read_csv(out/'original_136_rules.csv')
 ml=pd.read_csv(out/'original_136_ml_summary.csv')
 res=pd.read_csv(out/'original_136_priority.csv')
 boot=pd.read_csv(out/'original_136_priority_bootstrap.csv')
 sns.set_theme(style='whitegrid',context='paper',font='DejaVu Sans')
 plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42})
 def save(fig,name):
  for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=400,bbox_inches='tight')
  plt.close(fig)
 fig,axs=plt.subplots(2,1,figsize=(6.5,6.25),gridspec_kw={'height_ratios':[1.12,1]})
 ax=axs[0]; labels=['Hygiene very important','Uncovered-food belief','Foodborne disease awareness','AMR awareness','AMR exposure belief']
 y=np.arange(5);v=gap.gap_pct.to_numpy();lower=gap.gap_ci_low.to_numpy();upper=gap.gap_ci_high.to_numpy()
 ax.barh(y,v,color='#536c90',height=.58,xerr=np.array([v-lower,upper-v]),capsize=3,edgecolor='none');ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100)
 ax.set_xlabel('Affirmative respondents not always checking cleanliness (%)')
 for i,(n,k,x) in enumerate(zip(gap.positive_n,gap.not_always_n,v)):ax.text(2.0,i,f'{k}/{n} ({x:.1f}%)',va='center',color='white',fontweight='bold',fontsize=9)
 ax.set_title('A. Awareness–practice gap',loc='left',fontweight='bold')
 ax=axs[1];ax.scatter(res.selection_pct,res.log10_cfu_g,c='#a65334',s=49,zorder=3,edgecolor='white',linewidth=.6)
 offsets={'Fuchka':(6,5),'Alur chop':(6,4),'Chola':(-6,4),'Chotpoti':(6,5),'Singara':(-5,5),'Chicken fry':(-6,4)}
 for _,r in res.iterrows():
  dx,dy=offsets[r.food];ax.annotate(r.food,(r.selection_pct,r.log10_cfu_g),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',fontsize=9)
 ax.set_xlabel('Consumers selecting food (%)');ax.set_ylabel('Recorded TVC (log₁₀ CFU/g)');ax.set_xlim(15,75);ax.set_ylim(2.85,6.7);ax.set_title('B. Consumer selection and recorded microbial load',loc='left',fontweight='bold')
 sns.despine(fig=fig);fig.tight_layout(pad=1.45)
 save(fig,'Fig_4_computational_analysis')
 # Feature-level associations
 a=assoc.sort_values('cramers_v');fig,ax=plt.subplots(figsize=(6.6,5.0));ax.barh(a.feature.str.replace('_',' '),a.cramers_v,color='#536c90');ax.set_xlabel("Bias-corrected Cramér's V");ax.set_xlim(0,max(a.cramers_v)*1.2)
 ax.set_title('Association with four-level cleanliness checking');fig.tight_layout();save(fig,'Consumer_associations')
 rule=rule[rule.meets_display_threshold]
 fig,ax=plt.subplots(figsize=(6.0,4)); scat=ax.scatter(rule.support,rule.confidence,c=rule.lift,cmap='viridis',s=30+rule.antecedent_n*.45,edgecolor='white',linewidth=.5);fig.colorbar(scat,ax=ax,label='Lift');ax.set_xlabel('Support');ax.set_ylabel('Confidence');ax.set_title('Exploratory association rules (none significant after BH adjustment)');fig.tight_layout();save(fig,'Association_rules')
 # ML training-vs-test diagnostics
 fig,ax=plt.subplots(figsize=(6.5,3.6));k=np.arange(len(ml));ax.barh(k-.18,ml.train_auroc_mean,.35,xerr=ml.train_auroc_std,label='Training',color='#999999',capsize=3);ax.barh(k+.18,ml.auroc_mean,.35,xerr=ml.auroc_std,label='Outer test',color='#536c90',capsize=3);ax.set_yticks(k,ml.model);ax.axvline(.5,ls='--',color='k',lw=1);ax.set_xlim(0,1);ax.set_xlabel('AUROC (fold mean ± SD)');ax.legend(frameon=False);fig.tight_layout();save(fig,'ML_overfitting_diagnostic')
 c=pd.read_csv(out/'original_136_ml_curves_repeat1.csv');fig,axs=plt.subplots(1,2,figsize=(7.6,3.8))
 for name,g in c.groupby('model'):
  for ax,typ in zip(axs,['ROC','PR']):
   v=g[g.curve==typ];ax.plot(v.x,v.y,label=name)
 axs[0].plot([0,1],[0,1],ls='--',color='k',lw=1);axs[1].axhline(42/136,ls='--',color='k',lw=1)
 axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC')
 axs[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall')
 axs[1].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'ML_out_of_fold_curves_repeat1')
 imp=pd.read_csv(out/'original_136_ml_importance_summary.csv')
 fig,axs=plt.subplots(1,2,figsize=(9,5.4),sharey=True)
 features=list(imp[imp.model=='Logistic regression'].sort_values('mean').feature)
 for ax,(model,g) in zip(axs,imp.groupby('model')):
  g=g.set_index('feature').loc[features];ax.barh(np.arange(len(features)),g['mean'],xerr=g['std'],color='#536c90',capsize=2);ax.axvline(0,color='k',lw=1);ax.set_yticks(np.arange(len(features)),[v.replace('_',' ') for v in features]);ax.set_title(model);ax.set_xlabel('Decrease in held-out AUROC')
 fig.suptitle('Permutation importance (diagnostic only; near-chance discrimination)',fontsize=11);fig.tight_layout();save(fig,'ML_permutation_importance')
 cm=pd.read_csv(out/'original_136_ml_confusion_repeat1.csv');fig,axs=plt.subplots(1,3,figsize=(8,3))
 for ax,(_,r) in zip(axs,cm.iterrows()):
  sns.heatmap([[r.tn,r.fp],[r.fn,r.tp]],annot=True,fmt='d',square=True,cbar=False,cmap='Blues',ax=ax,xticklabels=['Not always','Always'],yticklabels=['Not always','Always']);ax.set_title(r.model,fontsize=9);ax.set_xlabel('Predicted')
 axs[0].set_ylabel('Observed');fig.tight_layout();save(fig,'ML_confusion_matrices_repeat1')
 b=res.merge(boot,on='food').sort_values('score');fig,ax=plt.subplots(figsize=(6,3.5));y=np.arange(len(b));ax.scatter(b.score,y,color='#536c90',label='Observed score')
 for i,r in enumerate(b.itertuples()):ax.plot([r.ci_low,r.ci_high],[i,i],color='#536c90',lw=2)
 ax.set_yticks(y,b.food);ax.set_xlim(-.03,1.03);ax.set_xlabel('Equal-weight priority score');ax.set_title('Observed score and conditional bootstrap 95% range');fig.tight_layout();save(fig,'Food_priority_bootstrap')
 p=res.sort_values('rank').set_index('food')[['rank','product_rank','rank_average_rank']];fig,ax=plt.subplots(figsize=(5.3,3.6));sns.heatmap(p,annot=True,fmt='.0f',cmap='YlGnBu_r',ax=ax,cbar_kws={'label':'Rank'});ax.set_xticklabels(['Additive','Product','Mean rank'],rotation=0);ax.set_ylabel('');fig.tight_layout();save(fig,'Alternative_priority_method_ranks')
if __name__=='__main__':main(sys.argv[1])
