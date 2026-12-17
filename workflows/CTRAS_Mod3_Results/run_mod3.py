import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import zipfile,json,hashlib,sys
import numpy as np,pandas as pd,xgboost as xgb
from threadpoolctl import threadpool_limits
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path('/mnt/data')
out=root/'CTRAS_Mod3_Results';out.mkdir(exist_ok=True)
os.chdir(root)
zv=zipfile.ZipFile(root/'Task2_Final_Verification_Results.zip');zr=zipfile.ZipFile(root/'Task2_RSF_Completion_Results.zip');zext=zipfile.ZipFile(root/'CTRAS_V2_Exploratory_Results.zip')
for z in (zv,zr,zext):assert z.testzip() is None
name=next(n for n in zext.namelist() if n.endswith('run_ctras_v2.py'))
exec(zext.read(name).decode().split('t0=time.time()')[0],globals())
exec(zv.read('Task2_Final_Verification/base.py').decode().replace('from core import *',''),globals())
el=pd.read_csv(zv.open('Task2_Final_Verification/elastic_net_likelihood_parity.csv')).set_index('cohort')
rs=pd.read_csv(zr.open('Task2_RSF_Completion/rsf_selected_parameters.csv')).set_index('outer')
old=pd.read_csv(zr.open('Task2_RSF_Completion/expanded_wp2/cohort_metrics.csv'))
prev=pd.read_csv(zext.open(next(n for n in zext.namelist() if n.endswith('mask_stress.csv') and not n.endswith('summary.csv'))))
try:
 from sksurv.ensemble import RandomSurvivalForest
 from sksurv.util import Surv
 HAS_RSF=True
except ImportError: HAS_RSF=False

def scores(d,S):
 t=d.time_months.to_numpy()/12;e=d.event_recorded.to_numpy(int);u,v=km(t,1-e);gt=step(u,v,t,True);bs=[];au=[]
 for k,h in enumerate(TAU[1:]):
  ca=(t<=h)&(e==1);co=t>h;valid=ca|co;gh=float(step(u,v,np.array([h]))[0]);w=np.zeros(len(t));w[ca]=1/gt[ca];w[co]=1/gh
  bs.append(np.mean(w*(co.astype(float)-S[:,k])**2));au.append(roc_auc_score(ca[valid],1-S[valid,k],sample_weight=w[valid]))
 return np.mean(bs),np.mean(au)
def xfit(X,t,e,depth,rounds):
 return xgb.train(dict(objective='survival:cox',eta=.05,max_depth=depth,seed=42,nthread=1,tree_method='hist',verbosity=0),xgb.DMatrix(X,label=np.where(e==1,t,-t)),num_boost_round=rounds)
def xpred(m,X,rounds):return m.predict(xgb.DMatrix(X),output_margin=True,iteration_range=(0,rounds))
rows=[];tuning=[];sel=[];replay=[];masks_meta=[]
with threadpool_limits(1):
 for g in sorted(df.Cohort.unique()):
  tr=df[df.Cohort!=g];te=df[df.Cohort==g];p=Prep().fit(tr);X=p.transform(tr);t,e=trunc(tr)
  for h in sorted(tr.Cohort.unique()):
   a=tr[tr.Cohort!=h];b=tr[tr.Cohort==h];pp=Prep().fit(a);A=pp.transform(a);B=pp.transform(b);ta,ea=trunc(a)
   for dep in (1,2,3):
    mm=xfit(A,ta,ea,dep,160)
    for nr in (80,160):
     S=breslow(ta,ea,xpred(mm,A,nr),xpred(mm,B,nr));bs,au=scores(b,S);tuning.append(dict(outer=g,inner=h,depth=dep,rounds=nr,brier=bs,auc=au))
  grid=pd.DataFrame(tuning).query('outer==@g').groupby(['depth','rounds']).brier.mean().reset_index().sort_values(['brier','depth','rounds']);d,n=map(int,grid.iloc[0][['depth','rounds']]);mx=xfit(X,t,e,d,n);rx=xpred(mx,X,n)
  l,alpha=el.loc[g,['lambda_','l1_ratio']];beta,kkt=coxfit(X,t,e,l,alpha);rc=X@beta
  sel.append(dict(cohort=g,depth=d,rounds=n,elastic_lambda=l,elastic_l1_ratio=alpha,elastic_kkt=kkt,inner_brier=grid.iloc[0].brier))
  if HAS_RSF:
   leaf,mf=json.loads(rs.loc[g,'params']);forest=RandomSurvivalForest(n_estimators=300,min_samples_leaf=leaf,max_features=mf,random_state=42,n_jobs=1).fit(X,Surv.from_arrays(e.astype(bool),t))
  for rep in range(10):
   rnd=np.random.default_rng(12300+int(g)*10+rep).random((len(te),len(mol)))
   for rate in [0,.25,.5,.75,1]:
    if rate in (0,1) and rep>0:continue
    zz=te.copy();drop=rnd<rate;natural=te[mol].notna().to_numpy()
    for j,f in enumerate(mol):zz.loc[drop[:,j],f]=np.nan
    Z=p.transform(zz);pred={'elastic_net_cox':breslow(t,e,rc,Z@beta),'xgb_cox_reconstructed':breslow(t,e,rx,xpred(mx,Z,n))}
    if HAS_RSF:pred['rsf']=np.array([fn(TAU[1:]) for fn in forest.predict_survival_function(Z)])
    masks_meta.append(dict(cohort=g,rate=rate,rep=rep,observed_blocks=int(natural.sum()),removed_observed_blocks=int((natural&drop).sum())))
    for model,S in pred.items():
     assert np.isfinite(S).all() and (np.diff(S,axis=1)<=1e-10).all();bs,au=scores(te,S);rows.append(dict(cohort=g,model=model,rate=rate,rep=rep,brier=bs,auc=au))
     if rate==0:
      orig=model.replace('_reconstructed','');ref=old.query('cohort==@g and model==@orig').iloc[0]
      replay.append(dict(cohort=g,model=model,brier=bs,archived_brier=ref.brier,brier_diff=bs-ref.brier,auc=au,archived_auc=ref.auc,auc_diff=au-ref.auc))
  for nm,tab in [('baseline_mask_stress',rows),('xgb_inner_tuning',tuning),('selected_settings',sel),('natural_replay',replay),('mask_audit',masks_meta)]:pd.DataFrame(tab).to_csv(out/f'{nm}.csv',index=False)
  print('Completed cohort',g,'XGB',d,n,flush=True)
new=pd.DataFrame(rows);allm=pd.concat([prev,new],ignore_index=True);allm.to_csv(out/'all_mask_stress.csv',index=False)
co=allm.groupby(['model','rate','cohort'])[['brier','auc']].mean().reset_index();co.to_csv(out/'cohort_mask_means.csv',index=False)
s=co.groupby(['model','rate'])[['brier','auc']].mean().reset_index();s['brier_degradation']=s.brier-s.groupby('model').brier.transform('first');s['auc_change']=s.auc-s.groupby('model').auc.transform('first');s.to_csv(out/'robustness_summary.csv',index=False)
rng=np.random.default_rng(20261208);ix=rng.integers(0,7,(20000,7));ci=[]
for cand in ['smooth','mean_matched','V2-B_anchor','V2-C_combined']:
 for ref in new.model.unique():
  a=co[co.model==cand].pivot(index='cohort',columns='rate',values='brier');b=co[co.model==ref].pivot(index='cohort',columns='rate',values='brier')
  for rate in a.columns:
   for metric,delta in [('absolute_brier',a[rate]-b[rate]),('degradation',(a[rate]-a[0])-(b[rate]-b[0]))]:
    v=delta.to_numpy();lo,hi=np.quantile(v[ix].mean(1),[.025,.975]);ci.append(dict(candidate=cand,reference=ref,rate=rate,contrast=metric,difference=v.mean(),lo=lo,hi=hi))
pd.DataFrame(ci).to_csv(out/'paired_cohort_bootstrap.csv',index=False)
protocol=dict(status='post-lock exploratory; not independent confirmation',cohort_hash=hashlib.sha256(raw).hexdigest(),masks='identical V2 seeds; natural missingness retained; expected molecular-block removal 0/25/50/75/100%; 10 reps intermediate, one each endpoint',elastic='archived fold settings and original Prep/Cox solver',xgb='reconstructed source-only inner LOCO grid; archived WP1b selected settings unavailable; hist tree method and installed version; not guaranteed exact replay',rsf_executed=HAS_RSF,rsf='archived params and 300 trees if scikit-survival installed',training='natural availability for conventional comparators; CTRAS structured masking; no retuning under test missingness; compare whole pipelines not masking mechanism alone',metric='equal cohort/horizon means IPCW Brier and AUC, paired fixed-prediction cohort bootstrap, descriptive only',versions={'xgboost':xgb.__version__,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__})
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(s.to_string(index=False));print(pd.DataFrame(replay).to_string(index=False))
