import os, io, json, hashlib, zipfile, sys, shutil, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn, sksurv
from sklearn.metrics import roc_auc_score
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from threadpoolctl import threadpool_limits
from google.colab import files
print('Versions:', platform.python_version(), np.__version__, pd.__version__, scipy.__version__, sklearn.__version__, sksurv.__version__)
assert sksurv.__version__ == '0.28.0'
name='CTRAS_Mod3_RSF_Colab_Inputs.zip'
# Input archive is extracted by the Colab launcher.
assert Path(name).exists(), 'Upload the supplied input ZIP with its original filename.'
z=zipfile.ZipFile(name); assert z.testzip() is None
hashes=json.loads(z.read('input_hashes.json'))
for k,v in hashes.items(): assert hashlib.sha256(z.read(k)).hexdigest()==v, k
raw=z.read('frozen_cohort.csv')
assert hashlib.sha256(raw).hexdigest()=='3ff7e807c518655f3ed87d6bef03ccc6e7c2361d53f788db5c350935b9cd2f2b'
df=pd.read_csv(io.BytesIO(raw)); assert len(df)==2330 and df.event_recorded.sum()==944 and df['Patient ID'].is_unique
manifest=pd.read_csv(z.open('feature_manifest.csv'))
fs=manifest.feature.tolist(); mol=manifest.query("group=='molecular'").feature.tolist()
nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count']
TAU=np.array([0.,1.,3.,5.]); groups=sorted(df.Cohort.unique()); assert groups==[1,2,3,4,5,8,9] and len(fs)==17 and len(mol)==5
settings=pd.read_csv(z.open('rsf_selected_parameters.csv')).set_index('outer'); archived=pd.read_csv(z.open('rsf_predictions.csv')); old=pd.read_csv(z.open('cohort_metrics.csv')).query("model=='rsf'").set_index('cohort')
prev=pd.read_csv(z.open('all_mask_stress.csv')); audit=pd.read_csv(z.open('mask_audit.csv'))
assert 'rsf' not in prev.model.unique() and len(audit)==224 and len(prev)==1792
out=Path('CTRAS_Mod3_RSF_Results'); out.mkdir(exist_ok=True)
print('Frozen cohort verified:',len(df),'patients;',df.event_recorded.sum(),'events;',groups)
display(settings)

# Original archived preprocessing and censoring estimator

from sklearn.preprocessing import OneHotEncoder, StandardScaler
class Prep:
 def fit(self,d):
  self.med={f:float(pd.to_numeric(d[f]).median()) if d[f].notna().any() else 0. for f in nums};self.mode={f:str(d[f].dropna().astype(str).mode().iloc[0]) if d[f].notna().any() else '__ALL_MISSING__' for f in fs if f not in nums}; self.scaler=StandardScaler().fit(self.numeric(d));self.ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(self.cat(d));return self
 def numeric(self,d):return np.column_stack([pd.to_numeric(d[f]).fillna(self.med[f]) for f in nums])
 def cat(self,d):return np.column_stack([d[f].astype('string').fillna(self.mode[f]).astype(str) for f in self.mode])
 def transform(self,d):return np.column_stack([self.scaler.transform(self.numeric(d)),self.ohe.transform(self.cat(d)),d[fs].isna().to_numpy(float)])
def trunc(d):
 t=d.time_months.to_numpy()/12;e=d.event_recorded.to_numpy(int);return np.minimum(t,5),e*(t<=5)

def km(t,e):
 u=np.unique(t); risk=np.array([(t>=v).sum() for v in u]); d=np.array([((t==v)&(e==1)).sum() for v in u]); return u,np.cumprod(1-d/risk)
def step(u,v,h,left=False):
 ix=np.searchsorted(u,h,side='left' if left else 'right')-1; return np.where(ix>=0,v[np.maximum(ix,0)],1.)

def scores(d,S):
 t=d.time_months.to_numpy()/12; e=d.event_recorded.to_numpy(int); u,v=km(t,1-e); gt=step(u,v,t,True); rows=[]
 for k,h in enumerate(TAU[1:]):
  ca=(t<=h)&(e==1); co=t>h; valid=ca|co; gh=float(step(u,v,np.array([h]))[0]); assert ca.any() and co.any() and gh>1e-8 and (gt[ca]>1e-8).all()
  w=np.zeros(len(t)); w[ca]=1/gt[ca]; w[co]=1/gh
  rows.append(dict(year=h,brier=np.mean(w*(co.astype(float)-S[:,k])**2),auc=roc_auc_score(ca[valid],1-S[valid,k],sample_weight=w[valid])))
 return rows


rows=[]; hrows=[]; replay=[]; masks=[]
with threadpool_limits(1):
 for g in groups:
  tr=df[df.Cohort!=g]; te=df[df.Cohort==g]; p=Prep().fit(tr); X=p.transform(tr); t,e=trunc(tr)
  leaf,mf=json.loads(settings.loc[g,'params'])
  forest=RandomSurvivalForest(n_estimators=300,min_samples_leaf=leaf,max_features=mf,random_state=42,n_jobs=1).fit(X,Surv.from_arrays(e.astype(bool),t))
  for rep in range(10):
   rnd=np.random.default_rng(12300+int(g)*10+rep).random((len(te),len(mol)))
   for rate in [0,.25,.5,.75,1]:
    if rate in (0,1) and rep>0: continue
    zz=te.copy(); drop=rnd<rate; natural=te[mol].notna().to_numpy()
    for j,f in enumerate(mol): zz.loc[drop[:,j],f]=np.nan
    obs=int(natural.sum()); removed=int((natural&drop).sum()); a=audit.query('cohort==@g and rate==@rate and rep==@rep'); assert len(a)==1 and obs==a.iloc[0].observed_blocks and removed==a.iloc[0].removed_observed_blocks
    masks.append(dict(cohort=g,rate=rate,rep=rep,observed_blocks=obs,removed_observed_blocks=removed))
    S=np.array([fn(TAU[1:]) for fn in forest.predict_survival_function(p.transform(zz))]); assert np.isfinite(S).all() and (np.diff(S,axis=1)<=1e-10).all() and ((S>=0)&(S<=1)).all()
    hr=scores(te,S); bs=np.mean([x['brier'] for x in hr]); au=np.mean([x['auc'] for x in hr]); rows.append(dict(cohort=g,model='rsf',rate=rate,rep=rep,brier=bs,auc=au))
    hrows.extend(dict(cohort=g,model='rsf',rate=rate,rep=rep,**x) for x in hr)
    if rate==0:
     ref=archived.query('cohort==@g').set_index('patient_id'); ids=te['Patient ID']; assert set(ids)==set(ref.index)
     archived_S=ref.loc[ids,['S1','S3','S5']].to_numpy(); replay.append(dict(cohort=g,brier=bs,archived_brier=old.loc[g,'brier'],brier_diff=bs-old.loc[g,'brier'],auc=au,archived_auc=old.loc[g,'auc'],auc_diff=au-old.loc[g,'auc'],max_abs_survival_diff=np.max(abs(S-archived_S))))
  for fn,data in [('rsf_mask_stress',rows),('rsf_horizon_metrics',hrows),('natural_replay',replay),('mask_audit',masks)]: pd.DataFrame(data).to_csv(out/f'{fn}.csv',index=False)
  print('Completed cohort',g, 'settings',leaf,mf,flush=True)
assert len(rows)==224 and len(hrows)==672
replay_df=pd.DataFrame(replay); display(replay_df)
# Strict replay criterion chosen as a numerical check, not a clinical threshold.
exact_replay=bool((replay_df.max_abs_survival_diff<=1e-8).all())
print('Natural predictions replay within 1e-8:',exact_replay)
if not exact_replay: print('WARNING: environment or implementation differences; treat RSF as a rerun, not an exact reproduction.')

# Merge with existing stress-test results; equal-weight cohorts and horizons.
new=pd.DataFrame(rows); allm=pd.concat([prev,new],ignore_index=True); assert len(allm)==2016 and not allm.duplicated(['model','cohort','rate','rep']).any()
allm.to_csv(out/'all_mask_stress.csv',index=False)
co=allm.groupby(['model','rate','cohort'])[['brier','auc']].mean().reset_index(); co.to_csv(out/'cohort_mask_means.csv',index=False)
s=co.groupby(['model','rate'])[['brier','auc']].mean().reset_index(); s['brier_degradation']=s.brier-s.groupby('model').brier.transform('first'); s['auc_change']=s.auc-s.groupby('model').auc.transform('first'); s.to_csv(out/'robustness_summary.csv',index=False)
rng=np.random.default_rng(20261208); ix=rng.integers(0,7,(20000,7)); ci=[]
for cand in ['smooth','mean_matched','V2-B_anchor','V2-C_combined','uniform_matched']:
 a=co[co.model==cand].pivot(index='cohort',columns='rate',values='brier').reindex(groups); b=co[co.model=='rsf'].pivot(index='cohort',columns='rate',values='brier').reindex(groups)
 assert not a.isna().any().any() and not b.isna().any().any()
 for rate in a.columns:
  for metric,delta in [('absolute_brier',a[rate]-b[rate]),('degradation',(a[rate]-a[0])-(b[rate]-b[0]))]:
   v=delta.to_numpy(); lo,hi=np.quantile(v[ix].mean(1),[.025,.975]); ci.append(dict(candidate=cand,reference='rsf',rate=rate,contrast=metric,difference=v.mean(),lo=lo,hi=hi))
pd.DataFrame(ci).to_csv(out/'rsf_paired_cohort_bootstrap.csv',index=False)
protocol={'status':'post-lock exploratory; not independent validation','cohort_sha256':hashlib.sha256(raw).hexdigest(),'rsf_fit_count':7,'rsf_stress_evaluations':len(new),'combined_evaluations':len(allm),'natural_replay_within_1e_8':exact_replay,'mask_audit':'all 224 observed/removed counts matched existing masks','training':'natural availability RSF; CTRAS structured masking; whole-pipeline comparison, not isolated mechanism','metric':'equal cohort/horizon mean IPCW Brier and AUC; paired fixed-prediction cohort bootstrap; descriptive only','versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'sksurv':sksurv.__version__}}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)); settings.to_csv(out/'rsf_selected_parameters.csv')
display(s.pivot(index='rate',columns='model',values='brier').round(6)); display(pd.DataFrame(ci).query('rate==1'))


# Download the output archive for review in ChatGPT.
archive=shutil.make_archive('CTRAS_Mod3_RSF_Results','zip',root_dir=out.parent,base_dir=out.name)
files.download(archive)