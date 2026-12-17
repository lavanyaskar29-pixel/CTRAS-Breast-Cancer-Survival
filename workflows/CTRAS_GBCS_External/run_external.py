from model_core import *
import model_core as core
import joblib
from scipy.special import expit, logit
parser=argparse.ArgumentParser();parser.add_argument('--skip-rsf',action='store_true');args=parser.parse_args()
root=Path(__file__).resolve().parent; out=root/('GBCS_External_Local' if args.skip_rsf else 'GBCS_External_Results');out.mkdir(exist_ok=True)
proto=json.loads((root/'protocol.json').read_text()); ext=json.loads((root/'extension_protocol.json').read_text())
for f,h in proto['sha256'].items(): assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
src=pd.read_csv(root/'frozen_cohort.csv'); assert len(src)==2330 and src.event_recorded.sum()==944 and src['Patient ID'].is_unique
bundle=joblib.load(root/'frozen_ctras_models.joblib'); fs=bundle['features']; mol=bundle['molecular']; nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count'];core.fs=fs;core.nums=nums
seeds=ext['seeds'];enc=bundle['encoder'];p=Prep().fit(src);t,e=trunc(src); models={}; audit=[]
if not args.skip_rsf:
 from sksurv.ensemble import RandomSurvivalForest
 from sksurv.util import Surv
four=list(proto['mapping_candidate'].values()); enc4=Encoder().fit(src,four,four); D,Y,*_=outcomes(src);a4,b4,di=fit(enc4.transform(src)[0],D,Y,enc4,np.ones((4,3)),lam=.01,gam=.01,mask=False);audit.append(dict(model='four_feature_reference',seed=-1,**di))
# Source only training, before accessing target individual rows.
for seed in seeds:
 rng=np.random.default_rng(seed);n=len(src);typ=rng.choice(4,size=n,p=PI);keep=np.ones((n,len(fs)),bool);ix=[fs.index(f) for f in mol];keep[np.ix_(typ==1,ix)]=False;partial=rng.random((n,len(ix)))>=.5;keep[np.ix_(typ==2,ix)]=partial[typ==2];one=rng.integers(len(fs),size=n);keep[np.flatnonzero(typ==3),one[typ==3]]=False
 z=src.copy()
 for j,f in enumerate(fs):z.loc[~keep[:,j],f]=np.nan
 X=p.transform(z);x=xgb.train(dict(objective='survival:cox',eta=.05,max_depth=2,seed=42,nthread=1,tree_method='hist',verbosity=0),xgb.DMatrix(X,label=np.where(e==1,t,-t)),num_boost_round=160);rx=x.predict(xgb.DMatrix(X),output_margin=True);models[('xgb',seed)]=(x,rx)
 beta,kkt=coxfit(X,t,e,.01,.5);models[('elastic',seed)]=(beta,X@beta);audit.append(dict(model='elastic',seed=seed,kkt=kkt));audit.append(dict(model='xgb',seed=seed,rounds=160))
 if not args.skip_rsf:
  forest=RandomSurvivalForest(n_estimators=300,min_samples_leaf=20,max_features=.5,random_state=42,n_jobs=1).fit(X,Surv.from_arrays(e.astype(bool),t));models[('rsf',seed)]=forest;audit.append(dict(model='rsf',seed=seed,trees=300))
 print('Source comparator fits complete',seed,flush=True)
# save source fits locally before target scoring; RSF serialized objects can be large, not needed in output zip.
joblib.dump(dict(models=models,preprocessor=p,four_encoder=enc4,four_model=(a4,b4)),root/('local_comparators.joblib' if args.skip_rsf else 'all_comparators.joblib'),compress=3)
pd.DataFrame(audit).to_csv(out/'source_fit_audit.csv',index=False)
# target read and verify upload manifest
ap=root/'target';r=json.loads((ap/'Audit_Report.json').read_text());assert hashlib.sha256((ap/'gbcsCS.rda').read_bytes()).hexdigest()==r['source_sha256'];g=pd.read_csv(ap/'GBCS_Clinical_Data.csv');assert len(g)==686 and g.id.is_unique and g.censrec.sum()==299 and g.censdead.sum()==171 and not g.isna().any().any();assert (g.rectime>0).all() and set(g.censrec)=={0,1} and set(g.grade)<={1,2,3};assert not ((g.censrec==1)&(g.censdead==1)&(g.rectime>g.survtime)).any();assert not ((g.censrec==0)&(g.censdead==1)&(g.survtime<g.rectime)).any()
tg=pd.DataFrame({f:np.full(len(g),np.nan) for f in fs});
for key,value in proto['mapping_candidate'].items():tg[value]=g[key]
T=g.rectime.to_numpy()/365.25; E=g.censrec.to_numpy(int); Z=enc.transform(tg)[0];Zp=p.transform(tg);pred={}
for key,(a,B) in bundle['models'].items():pred[key]=predict(Z,a,B)
for (m,seed),v in models.items():
 if m=='xgb':x,rx=v;pred[m,seed]=breslow(t,e,rx,x.predict(xgb.DMatrix(Zp),output_margin=True))
 elif m=='elastic':beta,rc=v;pred[m,seed]=breslow(t,e,rc,Zp@beta)
 else:pred[m,seed]=np.array([fn(TAU[1:]) for fn in v.predict_survival_function(Zp)])
for seed in seeds:pred['four_feature_reference',seed]=predict(enc4.transform(tg)[0],a4,b4)
# Calibration: IPCW offset and joint fit, descriptive not recalibration.
def cache(t,e):
 u,v=km(t,1-e);gt=step(u,v,t,True);res=[]
 for h in TAU[1:]:
  ca=(t<=h)&(e==1);co=t>h;gh=float(step(u,v,np.array([h]))[0]);w=np.zeros(len(t));w[ca]=1/gt[ca];w[co]=1/gh;res.append((ca,co,w,gh))
 return res
C=cache(T,E);support=[dict(year=h,events=int(ca.sum()),controls=int(co.sum()),unknown=int((~(ca|co)).sum()),G=gh,supported=bool(ca.sum()>=20 and co.sum()>=20 and gh>=.2)) for h,(ca,co,w,gh) in zip(TAU[1:],C)];pd.DataFrame(support).to_csv(out/'horizon_support.csv',index=False);print('Support',support,flush=True)
rows=[];pr=[]
for (m,seed),S in pred.items():
 assert np.isfinite(S).all() and (np.diff(S,axis=1)<=1e-10).all() and ((S>=0)&(S<=1)).all()
 vals,ci=evaluate(T,E,S)
 for k,v in enumerate(vals):
  ca,co,w,gh=C[k];l=logit(np.clip(1-S[:,k],1e-8,1-1e-8));y=ca.astype(float)
  def cal(b,offset=False):
   eta=b[0]+(l if offset else b[1]*l);ll=np.sum(w*(np.logaddexp(0,eta)-y*eta))/len(y);r=w*(expit(eta)-y)/len(y);return ll,np.array([r.sum()] if offset else [r.sum(),r@l])
  off=minimize(cal,[0.],args=(True,),jac=True,method='BFGS');j=minimize(cal,[0.,1.],jac=True,method='BFGS');v.update(model=m,seed=seed,cindex=ci,calibration_in_large=float(off.x[0]),calibration_intercept=float(j.x[0]),calibration_slope=float(j.x[1]),observed_ipcw=float(np.mean(w*y)));rows.append(v)
 pr.append(pd.DataFrame(dict(id=g.id,model=m,seed=seed,time_days=g.rectime,event=E,s1=S[:,0],s3=S[:,1],s5=S[:,2])))
rr=pd.DataFrame(rows);rr.to_csv(out/'horizon_metrics.csv',index=False);pd.concat(pr).to_csv(out/'predictions.csv',index=False);summary=rr.groupby(['model','year']).mean(numeric_only=True).reset_index();summary.to_csv(out/'horizon_summary.csv',index=False);overall=rr.groupby('model')[['brier','auc','cindex']].mean().reset_index();overall.to_csv(out/'overall_summary.csv',index=False)
# seed-averaged squared error (not squared error of mean prediction)
ms=sorted(set(m for m,s in pred))
# use outcome-specific squared residual at each horizon; held-out censoring weights recomputed per resample
loss=np.array([np.mean([(np.array([co for ca,co,w,gh in C]).T.astype(float)-pred[m,s])**2 for s in seeds],axis=0) for m in ms]);rng=np.random.default_rng(20261208); boot=[]
if all(s['supported'] for s in support):
 for b in range(2000):
  ix=rng.integers(0,len(g),len(g)); c=cache(T[ix],E[ix]);ww=np.stack([w for ca,co,w,gh in c],axis=1);boot.append((loss[:,ix,:]*ww[None,:,:]).mean(axis=(1,2)))
 B=np.array(boot);cirows=[]
 for m in ms:
  if m=='mean':continue
  d=B[:,ms.index('mean')]-B[:,ms.index(m)];lo,hi=np.quantile(d,[.025,.975]);diff=float(overall.set_index('model').loc['mean','brier']-overall.set_index('model').loc[m,'brier']);cirows.append(dict(candidate='mean',reference=m,difference=diff,lo=lo,hi=hi,draws=len(d)))
 pd.DataFrame(cirows).to_csv(out/'paired_patient_bootstrap.csv',index=False)
(out/'execution.json').write_text(json.dumps(dict(protocol=ext,source_freeze_sha256=proto['sha256']['frozen_ctras_models.joblib'],target_sha256=hashlib.sha256((ap/'GBCS_Clinical_Data.csv').read_bytes()).hexdigest(),versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,xgboost=xgb.__version__),rsf_executed=not args.skip_rsf,primary_supported=all(s['supported'] for s in support)),indent=2));print(overall.to_string(index=False));print(summary[['model','year','brier','auc','calibration_in_large','calibration_slope','mean_net_relapse','observed_ipcw']].to_string(index=False))
