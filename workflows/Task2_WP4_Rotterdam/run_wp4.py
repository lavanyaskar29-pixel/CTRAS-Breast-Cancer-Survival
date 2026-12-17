import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd, json, hashlib, zipfile, io, sys, pathlib, time, warnings
from scipy.optimize import minimize, brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
threadpool_limits(1)
NAME='Task2_Phase2_Survival_Baseline_Results.zip'
ROOT=next(p for p in [Path('/content'),Path('/mnt/data'),Path.cwd()] if (p/NAME).exists())
OUT=Path(os.environ.get('WP4_OUTPUT',str(ROOT/'Task2_WP4_Rotterdam'))); OUT.mkdir(exist_ok=True,parents=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
# On reproduction, core and protocol are bundled in the notebook or package.
PROTOCOL=Path(OUT/'protocol.json'); assert PROTOCOL.exists()
protocol=json.loads(PROTOCOL.read_text()); print('Locked protocol hash',sha(PROTOCOL.read_bytes()),flush=True)
protected={str(p):sha(p.read_bytes()) for p in ROOT.glob('Task[12]*') if p.is_file() and 'WP4' not in p.name}
for folder in ROOT.glob('Task[12]*'):
 if folder.is_dir() and 'WP4' not in folder.name:
  for p in folder.rglob('*'):
   if p.is_file(): protected[str(p)]=sha(p.read_bytes())
for p in [ROOT/'rotterdam_breast_cancer.csv',ROOT/'Breast Cancer METABRIC.csv.xlsx']:
 if p.exists(): protected[str(p)]=sha(p.read_bytes())
with zipfile.ZipFile(ROOT/NAME) as z:
 pre='Task2_Phase2_Outputs/'; raw=z.read(pre+'frozen_cohort.csv'); df=pd.read_csv(io.BytesIO(raw)); manifest=pd.read_csv(z.open(pre+'feature_manifest.csv'))
assert sha(raw)=='3ff7e807c518655f3ed87d6bef03ccc6e7c2361d53f788db5c350935b9cd2f2b' and len(df)==2330 and df.event_recorded.sum()==944
with zipfile.ZipFile(ROOT/'Task2_Phase6_CTRAS_S_Results.zip') as z:
 pre='Task2_Phase6_Outputs/'; selected=pd.read_csv(z.open(pre+'selected_parameters.csv')); archived=pd.read_csv(z.open(pre+'predictions.csv')); original_protocol=z.read(pre+'protocol.json').decode()
fs=manifest.feature.tolist(); mol=manifest.query("group=='molecular'").feature.tolist(); nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count']
TAU=np.array([0.,1.,3.,5.]); K=3; PI=np.array([.5,.2,.2,.1]); SEED=42; LAM=.01; GAM=.1; RHO=4.; EPS=1e-6
exec((OUT/'phase6_core.py').read_text(),globals())
# Only read target predictors, not target outcomes, until predictions are frozen.
rotpath=ROOT/'rotterdam_breast_cancer.csv'; target=pd.read_csv(rotpath,usecols=['pid','age','meno','size','nodes','year'])
assert len(target)==2982 and target.pid.is_unique and target.notna().all().all() and set(target.meno)=={0,1} and set(target['size'])=={'<=20','20-50','>50'}
assert (target.nodes>=0).all() and (target.age>0).all()
common=['Age at Diagnosis','Inferred Menopausal State','Tumor Size','Lymph nodes examined positive']; cat='Size category'; f4=[common[0],common[1],cat,common[3]]; n4=[common[0],common[3]]; labels=['<=20','20-50','>50']; modes=['uniform','hard','mean_matched','mean','smooth']; cols=['S1','S3','S5']
def categorize(s): return pd.cut(s,[-np.inf,20,50,np.inf],labels=labels).astype(object)
def proxy_table(tr):
 a=tr.assign(**{cat:categorize(tr['Tumor Size'])}); vals=a.groupby(cat)['Tumor Size']; ans=pd.DataFrame({'n':vals.size(),'mean':vals.mean(),'q25':vals.quantile(.25),'q75':vals.quantile(.75),'min':vals.min(),'max':vals.max()}).reindex(labels); assert (ans.n>=20).all(); return ans

def external_inputs(mapping,col):
 d=pd.DataFrame(np.nan,index=target.index,columns=fs); d[common[0]]=target.age.astype(float); d[common[1]]=target.meno.map({0:'Pre',1:'Post'}); d[common[2]]=target['size'].map(mapping[col]) if col!='absent' else np.nan; d[common[3]]=target.nodes.astype(float); d[cat]=target['size']; return d

def source_inputs(d,mapping=None,col=None):
 a=d.copy(); a[cat]=categorize(a['Tumor Size']);
 if mapping is not None: a['Tumor Size']=a[cat].map(mapping[col])
 return a

def mask_columns(d,keep):
 a=d.copy(); a.loc[:,[f for f in fs if f not in keep]]=np.nan; return a

def pr(enc,d,a,B): return predict(enc.transform(d)[0],a,B)
source_rows=[]; target_rows=[]; maps=[]; checks=[]; models=[]; reli=[]
def frame_source(g,d,model,scenario,S):
 return pd.DataFrame({'patient_id':d['Patient ID'].to_numpy(),'cohort':g,'model':model,'scenario':scenario,'time_months':d.time_months.to_numpy(),'event_recorded':d.event_recorded.to_numpy(),'complete_four':d[common].notna().all(axis=1).to_numpy(),**{c:S[:,k] for k,c in enumerate(cols)}})
def frame_target(g,model,scenario,S):
 return pd.DataFrame({'pid':target.pid,'fold_excluded':g,'model':model,'scenario':scenario,**{c:S[:,k] for k,c in enumerate(cols)}})
for g in sorted(df.Cohort.unique()):
 tr=df[df.Cohort!=g].copy(); te=df[df.Cohort==g].copy(); mp=proxy_table(tr); maps.append(mp.reset_index(names='size_category').assign(fold_excluded=g)); enc=Encoder().fit(tr,fs,nums); X,_=enc.transform(tr); D,Y,*_=outcomes(tr); R,ev,det=reliability(tr,fs,nums,mol); mat=matrices(R,det,len(fs));
 for model in modes:
  p=selected[(selected.outer==g)&(selected.model==model)].iloc[0]; key='mean' if model=='mean_matched' else model; a,B,di=fit(X,D,Y,enc,weights(mat[key],4),lam=p.lam,gam=p.gamma,mol=mol)
  natural=pr(enc,te,a,B); old=archived[(archived.cohort==g)&(archived.model==model)].set_index('patient_id').loc[te['Patient ID'],cols].to_numpy(); err=float(abs(natural-old).max()); assert err<1e-7,(g,model,err)
  checks.append(dict(fold_excluded=int(g),model=model,archived_max_abs_difference=err,lam=p.lam,gamma=p.gamma,**di))
  source_rows.append(frame_source(g,te,model,'natural',natural))
  for scenario,inp in [('molecular_absent',mask_columns(te,[f for f in fs if f not in mol])),('four_exact',mask_columns(te,common)),('four_proxy_mean',mask_columns(source_inputs(te,mp,'mean'),common))]:
   source_rows.append(frame_source(g,te,model,scenario,pr(enc,inp,a,B)))
  for scenario,mpcol in [('proxy_mean','mean'),('proxy_q25','q25'),('proxy_q75','q75'),('size_absent','absent')]: target_rows.append(frame_target(g,model,scenario,pr(enc,external_inputs(mp,mpcol),a,B)))
 # Four categorical-input reference, fixed uniform parameters and same source folds.
 tr4=source_inputs(tr); te4=source_inputs(te); en4=Encoder().fit(tr4,f4,n4); A,_=en4.transform(tr4); p=selected[(selected.outer==g)&(selected.model=='uniform')].iloc[0]; a,B,di=fit(A,D,Y,en4,np.ones((4,K)),lam=p.lam,gam=p.gamma,mol=[])
 checks.append(dict(fold_excluded=int(g),model='reference4',archived_max_abs_difference=np.nan,lam=p.lam,gamma=p.gamma,**di)); source_rows.append(frame_source(g,te,'reference4','four_category',pr(en4,te4,a,B))); target_rows.append(frame_target(g,'reference4','category',pr(en4,external_inputs(mp,'mean'),a,B)))
 print('Reconstructed source fold',g,flush=True)
M=pd.concat(maps,ignore_index=True); M.to_csv(OUT/'size_mapping_by_fold.csv',index=False); pd.DataFrame(checks).to_csv(OUT/'reconstruction_checks.csv',index=False)
SP=pd.concat(source_rows,ignore_index=True); SP.to_csv(OUT/'source_masking_predictions.csv',index=False)
TP=pd.concat(target_rows,ignore_index=True); assert not TP.duplicated(['pid','model','scenario','fold_excluded']).any(); assert TP.groupby(['pid','model','scenario']).size().eq(7).all(); ensemble=TP.groupby(['pid','model','scenario'],sort=True)[cols].mean().reset_index(); assert np.all(np.diff(ensemble[cols],axis=1)<=1e-12)
TP.to_csv(OUT/'target_fold_predictions.csv',index=False); ensemble.to_csv(OUT/'target_locked_predictions.csv',index=False); lock_hash=sha((OUT/'target_locked_predictions.csv').read_bytes()); print('All target predictions locked before outcomes read:',lock_hash,flush=True)
# Outcomes read only after scoring and source mapping are finalized.
rot=pd.read_csv(rotpath,usecols=['pid','rtime','recur','dtime','death']); assert len(rot)==2982 and rot.pid.is_unique and rot.recur.sum()==1518 and rot.death.sum()==1272 and (rot.rtime>0).all() and set(rot.recur)=={0,1}
rot=rot.set_index('pid').loc[target.pid].reset_index(); assert np.array_equal(rot.pid,target.pid)
gap=(rot.recur==0)&(rot.death==1)&(rot.rtime<rot.dtime); assert gap.sum()==43
T=rot.rtime.to_numpy()/365.25; E=rot.recur.to_numpy()
def fast_km(t,e):
 u,idx,cnt=np.unique(t,return_inverse=True,return_counts=True); d=np.bincount(idx,weights=e,minlength=len(u)); r=len(t)-np.r_[0,np.cumsum(cnt)[:-1]]; return u,np.cumprod(1-d/r)
def weights_at(t,e):
 u,v=fast_km(t,1-e); gt=step(u,v,t,True); W=[]; Y=[]; sup=[]
 for h in TAU[1:]:
  ca=(t<=h)&(e==1); co=t>h; gh=float(step(u,v,np.array([h]))[0]); assert gh>1e-8 and (gt[ca]>1e-8).all(); w=np.zeros(len(t)); w[ca]=1/gt[ca]; w[co]=1/gh; W.append(w); Y.append(ca.astype(float)); sup.append((int(ca.sum()),int(co.sum()),gh))
 return np.array(W).T,np.array(Y).T,sup
W,Y,sup=weights_at(T,E); Wo,Co=ipcw(T,E); assert np.max(abs(W-Wo))<1e-12 and np.max(abs(Y-(1-Co))*(W>0))==0
pd.DataFrame([dict(year=h,cases=ca,controls=co,unknown=len(T)-ca-co,censor_survival=gh,calibration_eligible=ca>=20 and co>=20 and gh>=.20,observed_ipcw=np.average(Y[:,k],weights=W[:,k]),observed_km=1-float(step(*km(T,E),np.array([h]))[0])) for k,(h,(ca,co,gh)) in enumerate(zip(TAU[1:],sup))]).to_csv(OUT/'target_horizon_support.csv',index=False)
pd.DataFrame([dict(dataset='METABRIC screened',n=len(df),events=int(df.event_recorded.sum()),complete_four=int(df[common].notna().all(axis=1).sum()),age_mean=df[common[0]].mean(),post_fraction=df[common[1]].dropna().eq('Post').mean(),nodes_mean=df[common[3]].mean()),dict(dataset='Rotterdam',n=len(rot),events=int(rot.recur.sum()),complete_four=len(rot),age_mean=target.age.mean(),post_fraction=target.meno.mean(),nodes_mean=target.nodes.mean(),death_events=int(rot.death.sum()),recurrence_death_gaps=int(gap.sum()),gap_days_median=float((rot.dtime-rot.rtime)[gap].median()),year_min=int(target.year.min()),year_max=int(target.year.max()))]).to_csv(OUT/'dataset_audit.csv',index=False)
pd.concat([categorize(df['Tumor Size']).value_counts(dropna=False).rename('metabric'),target['size'].value_counts().rename('rotterdam')],axis=1).to_csv(OUT/'size_category_counts.csv')
sm=[]; tm=[]
for (g,model,scenario),p in SP.groupby(['cohort','model','scenario']):
 for subset,pp in [('all',p),('complete_four',p[p.complete_four])]:
  if len(pp)==0: continue
  t=pp.time_months.to_numpy()/12; e=pp.event_recorded.to_numpy(); S=pp[cols].to_numpy(); met,ci=evaluate(t,e,S)
  for row in met: sm.append(dict(cohort=g,model=model,scenario=scenario,subset=subset,n=len(pp),cindex=ci,**row))
SM=pd.DataFrame(sm); SM.to_csv(OUT/'source_masking_horizon_metrics.csv',index=False)
SS=SM.groupby(['model','scenario','subset']).agg(mean_auc=('auc','mean'),mean_brier=('brier','mean'),mean_cindex=('cindex','mean'),auc_horizons_supported=('auc','count'),brier_horizons_supported=('brier','count')).reset_index(); SS.to_csv(OUT/'source_masking_summary.csv',index=False)
for (model,scenario),p in ensemble.groupby(['model','scenario']):
 S=p.set_index('pid').loc[rot.pid,cols].to_numpy()
 for analysis,tt,ee,mask in [('primary',T,E,np.ones(len(T),bool)),('exclude_43_gaps',T,E,~gap.to_numpy()),('364.8_days',rot.rtime.to_numpy()/364.8,E,np.ones(len(T),bool))]:
  if analysis!='primary' and scenario not in ['proxy_mean','category']: continue
  met,ci=evaluate(tt[mask],ee[mask],S[mask]);
  for row in met: tm.append(dict(model=model,scenario=scenario,analysis=analysis,n=int(mask.sum()),cindex=ci,**row))
TM=pd.DataFrame(tm); TM.to_csv(OUT/'target_horizon_metrics.csv',index=False)
TS=TM.groupby(['model','scenario','analysis']).agg(mean_auc=('auc','mean'),mean_brier=('brier','mean'),cindex=('cindex','first')).reset_index().merge(TM[TM.year==5][['model','scenario','analysis','auc','brier']].rename(columns={'auc':'auc5','brier':'brier5'}),on=['model','scenario','analysis']); TS.to_csv(OUT/'target_summary.csv',index=False)
main=ensemble[ensemble.scenario.isin(['proxy_mean','category'])]; pred={m:p.set_index('pid').loc[rot.pid,cols].to_numpy() for m,p in main.groupby('model')}; cal=[]; bins=[]
for m,S in pred.items():
 for k,h in enumerate(TAU[1:]):
  r=1-S[:,k]; z=logit(np.clip(r,1e-8,1-1e-8)); w=W[:,k]; y=Y[:,k]; ca,co,gh=sup[k]; assert ca>=20 and co>=20 and gh>=.20
  wnorm=w/w.sum(); offset=brentq(lambda a:np.sum(wnorm*(expit(a+z)-y)),-40,40)
  A=np.c_[np.ones(len(z)),z]
  def fn(b):
   eta=A@b; return np.sum(wnorm*(np.logaddexp(0,eta)-y*eta)),A.T@(wnorm*(expit(eta)-y))
  f=minimize(fn,[offset,1.],jac=True,method='BFGS',options={'gtol':1e-10}); assert np.max(abs(f.jac))<1e-7
  cal.append(dict(model=m,year=h,mean_predicted_unweighted=r.mean(),mean_predicted_ipcw=np.average(r,weights=w),observed_ipcw=np.average(y,weights=w),intercept_offset=offset,joint_intercept=f.x[0],slope=f.x[1],events=ca,controls=co,G=gh))
  groups=pd.qcut(r,5,labels=False,duplicates='drop')
  for b in np.unique(groups):
   sel=groups==b; events=int((sel&(y==1)).sum()); controls=int((sel&(w>0)&(y==0)).sum()); eligible=events>=5 and controls>=5
   bins.append(dict(model=m,year=h,bin=int(b)+1,n=int(sel.sum()),events=events,controls=controls,eligible=eligible,predicted=np.average(r[sel],weights=w[sel]),observed=np.average(y[sel],weights=w[sel])))
CA=pd.DataFrame(cal); CA.to_csv(OUT/'target_calibration_parameters.csv',index=False); BI=pd.DataFrame(bins); BI.to_csv(OUT/'target_calibration_bins.csv',index=False)
for m in pred:
 fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for ax,h in zip(axs,TAU[1:]):
  b=BI[(BI.model==m)&(BI.year==h)&BI.eligible]; ax.plot([0,1],[0,1],'--',color='0.5',label='Ideal'); ax.plot(b.predicted,b.observed,'o-',label='IPCW quintiles'); ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted net event risk',ylabel='Observed IPCW event risk',title=f'{h:g} years'); ax.set_aspect('equal'); ax.grid(alpha=.2)
 fig.suptitle(f'Rotterdam — {m} (cross-definition transfer sensitivity)'); axs[0].legend(fontsize=8); fig.savefig(OUT/f'calibration_{m}.png',dpi=160);plt.close(fig)
# Paired target-patient sampling, no fit or recalibration.
rng=np.random.default_rng(20261201); names=sorted(pred); draws=[]
for b in range(1000):
 ix=rng.integers(len(T),size=len(T)); w,y,_=weights_at(T[ix],E[ix]); valid=w[:,2]>0
 row={'draw':b}
 for m in names:
  s=pred[m][ix]; r=1-s; row[m+'_auc5']=roc_auc_score(y[valid,2],r[valid,2],sample_weight=w[valid,2]);row[m+'_mean_brier']=np.mean(w*(y-r)**2)
 draws.append(row)
BD=pd.DataFrame(draws); BD.to_csv(OUT/'bootstrap_draws.csv',index=False); bs=[]
for m in names:
 for metric in ['auc5','mean_brier']:
  v=BD[m+'_'+metric]; point=TS[(TS.model==m)&TS.scenario.isin(['proxy_mean','category'])&(TS.analysis=='primary')][metric].iloc[0]; bs.append(dict(contrast=m,metric=metric,point=point,lower=v.quantile(.025),upper=v.quantile(.975)))
for comp in ['uniform','reference4']:
 for metric in ['auc5','mean_brier']:
  v=BD['smooth_'+metric]-BD[comp+'_'+metric]; point=next(r['point'] for r in bs if r['contrast']=='smooth' and r['metric']==metric)-next(r['point'] for r in bs if r['contrast']==comp and r['metric']==metric); bs.append(dict(contrast='smooth-minus-'+comp,metric=metric,point=point,lower=v.quantile(.025),upper=v.quantile(.975)))
BS=pd.DataFrame(bs); BS.to_csv(OUT/'bootstrap_intervals.csv',index=False)
assert sha((OUT/'target_locked_predictions.csv').read_bytes())==lock_hash
changed=[p for p,h in protected.items() if not Path(p).exists() or sha(Path(p).read_bytes())!=h]; assert not changed,changed
verification=dict(protected_files=len(protected),changed_files=changed,source_frozen_sha256=sha(raw),phase6_reconstructed_fits=35,reference_fits=7,maximum_archived_prediction_error=float(pd.DataFrame(checks).archived_max_abs_difference.max()),target_n=len(T),events=int(E.sum()),target_fold_predictions=len(TP),target_ensemble_predictions=len(ensemble),target_prediction_sha256=lock_hash,bootstrap_draws=len(BD),calibration_fits=len(CA),source_model_tuning_rounds=0,target_outcome_model_fits=0,original_protocol_sha256=sha(original_protocol.encode()),wp4_protocol_sha256=sha(PROTOCOL.read_bytes()),target_file_sha256=sha(rotpath.read_bytes()))
(OUT/'verification.json').write_text(json.dumps(verification,indent=2)); print('TARGET PRIMARY RESULTS\n',TS.query("analysis=='primary' and scenario in ['proxy_mean','category']").to_string(index=False), '\nCALIBRATION\n',CA.to_string(index=False),'\nBOOTSTRAP\n',BS.to_string(index=False),'\n',json.dumps(verification,indent=2),flush=True)
