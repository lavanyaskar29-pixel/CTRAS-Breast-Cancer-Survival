# Fixed-setting paired architecture diagnostic (WP1a).
# Source code extracted from Phase 6 notebook; original archive is read-only.
# Constant coefficients use lambda*K because the legacy constant fit averages W over K,
# while the unrestricted objective sums the K interval penalties.
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,scipy,sklearn,hashlib,zipfile,io,json,sys,time
from pathlib import Path
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
threadpool_limits(1)
NAME='Task2_Phase2_Survival_Baseline_Results.zip'
ROOT=next((p for p in [Path('/content'),Path('/mnt/data'),Path.cwd()] if (p/NAME).exists()),Path.cwd()); ARCH=ROOT/NAME
OUT=ROOT/'Task2_Final_Consolidation'; OUT.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
protected={str(p):sha(p.read_bytes()) for p in ROOT.glob('Task[12]*') if p.is_file() and 'Final_Consolidation' not in p.name}
with zipfile.ZipFile(ARCH) as z:
 assert z.testzip() is None
 pre='Task2_Phase2_Outputs/'; raw=z.read(pre+'frozen_cohort.csv'); df=pd.read_csv(io.BytesIO(raw)); manifest=pd.read_csv(z.open(pre+'feature_manifest.csv')); folds=pd.read_csv(z.open(pre+'fold_manifest.csv'))
assert sha(raw)=='3ff7e807c518655f3ed87d6bef03ccc6e7c2361d53f788db5c350935b9cd2f2b'
assert len(df)==2330 and df['Patient ID'].is_unique and df.event_recorded.sum()==944
assert df.Cohort.value_counts().sort_index().tolist()==folds.n_test.tolist()
assert (df.groupby('Cohort').event_recorded.sum().values==folds.events_test.values).all()
fs=manifest.feature.tolist(); mol=manifest.query("group=='molecular'").feature.tolist(); nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count']
assert df[fs].isna().sum().tolist()==manifest.missing.tolist()
TAU=np.array([0.,1.,3.,5.]); K=3; PI=np.array([.5,.2,.2,.1]); SEED=42; LAM=.01; GAM=.1; RHO=4.; EPS=1e-6
print('Frozen data verified',df.shape,'events',df.event_recorded.sum(),sha(raw)); print('Fixed pilot parameters',LAM,GAM,RHO)

for folder in ROOT.glob("Task[12]*"):
 if folder.is_dir() and "Final_Consolidation" not in folder.name:
  for p in folder.rglob("*"):
   if p.is_file(): protected[str(p)]=sha(p.read_bytes())

class Encoder:
 def fit(self,d,features,numeric):
  self.fs=list(features); self.spec=[]; self.blocks=[]; self.learn=[]; pos=0
  for f in features:
   v=d[f].dropna()
   if f in numeric:
    a=pd.to_numeric(v).to_numpy(float); mu=float(a.mean()) if len(a) else 0.; sd=float(a.std()) if len(a) else 0.; s=('num',mu,sd); w=1; learn=sd>1e-12
   else:
    lev=sorted(v.astype(str).unique()); w=max(1,len(lev)); probs=v.astype(str).value_counts(normalize=True).reindex(lev).to_numpy() if lev else np.zeros(1); scale=float(np.sqrt(max(0,1-(probs**2).sum()))) if lev else 0.; s=('cat',lev,probs,scale); learn=scale>1e-12
   self.spec.append(s); self.blocks.append(np.arange(pos,pos+w)); self.learn.append(learn); pos+=w
  self.width=pos; return self
 def transform(self,d):
  X=np.zeros((len(d),self.width)); M=np.zeros((len(d),len(self.fs)),bool)
  for j,(f,s,b) in enumerate(zip(self.fs,self.spec,self.blocks)):
   v=d[f]; ok=v.notna().to_numpy()
   if s[0]=='num':
    if s[2]>1e-12: X[ok,b[0]]=(pd.to_numeric(v[ok]).to_numpy()-s[1])/s[2]
   else:
    vals=v.astype(str).to_numpy(); ok &= np.isin(vals,s[1])
    if s[3]>1e-12: X[np.ix_(ok,b)]=((vals[ok,None]==np.array(s[1])[None,:])-s[2])/s[3]
   M[:,j]=ok
  return X,M

def outcomes(d):
 t=d.time_months.to_numpy()/12; e=d.event_recorded.to_numpy(int); D=np.maximum(0,np.minimum(t[:,None],TAU[1:])-TAU[:-1]); Y=((t[:,None]>TAU[:-1])&(t[:,None]<=TAU[1:])&(e[:,None]==1)).astype(float); return D,Y,t,e

def apply_mask(X,blocks,m):
 Z=X.copy()
 for j,b in enumerate(blocks): Z[:,b]*=m[:,j,None]
 return Z

def scenarios(X,enc,mol,seed=SEED):
 rng=np.random.default_rng(seed); n=len(X); p=len(enc.fs); idx=[enc.fs.index(f) for f in mol]; a=np.ones((n,p),bool); b=a.copy(); b[:,idx]=False; c=a.copy(); c[:,idx]=rng.random((n,len(idx)))>=.5; d=a.copy(); d[np.arange(n),rng.integers(p,size=n)]=False
 return np.concatenate([X,apply_mask(X,enc.blocks,b),apply_mask(X,enc.blocks,c),apply_mask(X,enc.blocks,d)]),np.repeat(PI,n)/n

def objective(theta,Z,D,Y,sw,W,lam,gam,constant=False):
 p=Z.shape[1]; a=theta[:K]; B=theta[K:].reshape(p,1 if constant else K); eta=Z@B+a
 with np.errstate(over='ignore',invalid='ignore'):
  H=D*np.exp(eta); r=sw[:,None]*(H-Y); loss=np.sum(sw[:,None]*(H-Y*eta))+.5*EPS*(a@a)
 if not np.isfinite(loss): return np.inf,np.full_like(theta,np.nan)
 ga=r.sum(0)+EPS*a
 if constant:
  w=W.mean(1,keepdims=True); gb=(Z.T@r).sum(1,keepdims=True)+lam*w*B; loss+=.5*lam*np.sum(w*B*B)
 else:
  gb=Z.T@r+lam*W*B; dif=np.diff(B,axis=1); loss+=.5*lam*np.sum(W*B*B)+.5*gam*np.sum(dif*dif); gb[:,:-1]-=gam*dif; gb[:,1:]+=gam*dif
 return float(loss),np.r_[ga,gb.ravel()]

def fit(X,D,Y,enc,W,lam=LAM,gam=GAM,mask=True,constant=False,mol=()):
 Z,sw=scenarios(X,enc,mol) if mask else (X,np.ones(len(X))/len(X)); reps=len(Z)//len(X); DD=np.tile(D,(reps,1)); YY=np.tile(Y,(reps,1)); w=np.concatenate([np.repeat(W[j:j+1],len(b),axis=0) for j,b in enumerate(enc.blocks)])
 init=np.r_[np.log((Y.sum(0)+.5)/(D.sum(0)+.5)),np.zeros(X.shape[1]*(1 if constant else K))]; args=(Z,DD,YY,sw,w,lam,gam,constant)
 f=minimize(objective,init,args=args,jac=True,method='L-BFGS-B',options={'maxiter':1000,'gtol':1e-6,'ftol':1e-12,'maxls':50}); assert f.success and np.isfinite(f.fun),f.message
 a=f.x[:K]; B=np.broadcast_to(f.x[K:].reshape(X.shape[1],1 if constant else K),(X.shape[1],K)).copy()
 return a,B,dict(iterations=int(f.nit),objective=float(f.fun),initial_objective=objective(init,*args)[0],max_abs_gradient=float(np.max(abs(f.jac))),converged=bool(f.success))

def predict(X,a,B):
 S=np.exp(-np.cumsum(np.exp(X@B+a)*np.diff(TAU),axis=1)); assert np.isfinite(S).all() and (np.diff(S,axis=1)<=1e-12).all() and ((S>=0)&(S<=1)).all(); return S

def reliability(d,features,numeric,mol):
 evidence=[]; cohorts=sorted(d.Cohort.unique()); p=len(features)
 for g in cohorts:
  tr=d[d.Cohort!=g]; te=d[d.Cohort==g]; enc=Encoder().fit(tr,features,numeric); X,_=enc.transform(tr); Z,M=enc.transform(te); D,Y,_,_=outcomes(tr); A,E,_,_=outcomes(te)
  a,B,di=fit(X,D,Y,enc,np.ones((p,K)),lam=.1,gam=.1,mol=mol); eta=Z@B+a; full=A*np.exp(eta)-E*eta
  for j,b in enumerate(enc.blocks):
   masked=eta-Z[:,b]@B[b,:]; delta=A*np.exp(masked)-E*masked-full
   for k in range(K):
    q=M[:,j]&(A[:,k]>0); n=int(q.sum()); ev=int(E[q,k].sum()); good=bool(n>=20 and ev>=3 and enc.learn[j]); u=float(delta[q,k].mean()) if good else np.nan
    evidence.append(dict(feature=features[j],pilot_holdout=int(g),interval=k+1,n=n,events=ev,learnable=bool(enc.learn[j]),valid=good,u=u))
 ev=pd.DataFrame(evidence); R=np.zeros((p,K)); detail=[]
 for k in range(K):
  v=ev.loc[(ev.interval==k+1)&ev.valid,'u'].to_numpy(); s=max(1e-4,float(np.median(abs(v))) if len(v) else 0.)
  for j,f in enumerate(features):
   u=ev.loc[(ev.feature==f)&(ev.interval==k+1)&ev.valid,'u'].to_numpy(); cov=len(u)/len(cohorts); mu=sd=np.nan
   if len(u)>=2:
    mu=u.mean(); sd=u.std(ddof=1); a=max(0,mu-sd); R[j,k]=cov*a/(a+s)
   detail.append(dict(feature=f,interval=k+1,R=R[j,k],coverage=cov,mean_benefit=mu,sd_benefit=sd,scale=s))
 assert ((R>=0)&(R<=1)).all(); return R,ev,pd.DataFrame(detail)

def weights(R,rho=RHO):
 v=1+rho*(1-R); return v/v.mean()

# Evaluation on original observation times, without artificial administrative censoring for IPCW.
def km(t,e):
 u=np.unique(t); risk=np.array([(t>=v).sum() for v in u]); d=np.array([((t==v)&(e==1)).sum() for v in u]); return u,np.cumprod(1-d/risk)
def step(u,v,h,left=False):
 ix=np.searchsorted(u,h,side='left' if left else 'right')-1; return np.where(ix>=0,v[np.maximum(ix,0)],1.)
def evaluate(t,e,S):
 u,v=km(t,1-e); result=[]
 for k,h in enumerate(TAU[1:]):
  case=(t<=h)&(e==1); ctrl=t>h; gt=step(u,v,t,True); gh=float(step(u,v,np.array([h]))[0]); valid=case|ctrl
  if not case.any() or not ctrl.any() or gh<=1e-8 or (gt[case]<=1e-8).any(): auc=bs=np.nan
  else:
   w=np.zeros(len(t)); w[case]=1/gt[case]; w[ctrl]=1/gh; auc=roc_auc_score(case[valid],1-S[valid,k],sample_weight=w[valid]); bs=np.sum(w*(ctrl.astype(float)-S[:,k])**2)/len(t)
  result.append(dict(year=h,auc=auc,brier=bs,cases=int(case.sum()),controls=int(ctrl.sum()),G=gh,mean_net_relapse=float((1-S[:,k]).mean())))
 t5=np.minimum(t,5); e5=e*(t<=5); comp=(t5[:,None]<t5[None,:])&(e5[:,None]==1); risk=1-S[:,-1]; dif=risk[:,None]-risk[None,:]; ci=((dif[comp]>0).sum()+.5*(dif[comp]==0).sum())/comp.sum() if comp.any() else np.nan
 return result,ci


# Protocol locked before fitting.
ARCH6=ROOT/'Task2_Phase6_CTRAS_S_Results.zip'
with zipfile.ZipFile(ARCH6) as z:
 pre6='Task2_Phase6_Outputs/'
 sel=pd.read_csv(z.open(pre6+'selected_parameters.csv')).query("model=='uniform'").set_index('outer')
 old=pd.read_csv(z.open(pre6+'predictions.csv')).query("model=='uniform'")
 oldmetrics=pd.read_csv(z.open(pre6+'horizon_metrics.csv')).query("model=='uniform'")
protocol={'purpose':'Fixed-setting paired uniform masked architecture ablation; exploratory conditional diagnostic, not independently tuned comparison', 'folds':'7 original outer LOCO; archive-selected uniform lambda/gamma fixed per fold; no new hyperparameter selection', 'constant_penalty':'lambda*K with legacy constant fit (mean interval weights); exact restricted equivalent to original sum-of-intervals ridge; temporal penalty zero', 'horizons':[1,3,5], 'evaluation':'same Phase 6 IPCW and five-year C-index functions; equal cohort and horizon means; patient-count weighted complementary', 'primary_contrast':'constant minus varying Brier; positive favors varying', 'preservation':'no CTRAS refit or modifications to prior archives'}
(OUT/'architecture_protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[]; preds=[]; checks=[]
for g in sorted(df.Cohort.unique()):
 tr=df[df.Cohort!=g]; te=df[df.Cohort==g]; enc=Encoder().fit(tr,fs,nums); X,_=enc.transform(tr); Z,_=enc.transform(te); D,Y,*_=outcomes(tr); _,_,t,e=outcomes(te); l,gg=sel.loc[g,['lam','gamma']]; W=np.ones((len(fs),K))
 for model,const in [('uniform_varying_reproduced',False),('uniform_constant_exact',True)]:
  a,B,di=fit(X,D,Y,enc,W,lam=float(l)*K if const else float(l),gam=float(gg),constant=const,mol=mol); S=predict(Z,a,B)
  mm,ci=evaluate(t,e,S); rows.extend(dict(cohort=int(g),model=model,cindex=ci,n=len(te),**m) for m in mm)
  for k,(_,r) in enumerate(te.iterrows()): preds.append(dict(patient_id=r['Patient ID'],cohort=int(g),model=model,S1=S[k,0],S3=S[k,1],S5=S[k,2]))
  chk=dict(cohort=int(g),model=model,archive_lambda=float(l),actual_lambda=float(l)*K if const else float(l),gamma=float(gg),max_temporal_coefficient_difference=float(abs(np.diff(B,axis=1)).max()),**di)
  if not const:
   aligned=old[old.cohort==g].set_index('patient_id').loc[te['Patient ID'],['S1','S3','S5']].to_numpy(); chk['max_archive_prediction_difference']=float(abs(S-aligned).max()); assert chk['max_archive_prediction_difference']<1e-5,chk
  else: assert chk['max_temporal_coefficient_difference']==0
  checks.append(chk)
 print('Completed cohort',g,flush=True)
H=pd.DataFrame(rows); P=pd.DataFrame(preds); V=pd.DataFrame(checks); H.to_csv(OUT/'architecture_horizon_metrics.csv',index=False); P.to_csv(OUT/'architecture_predictions.csv',index=False); V.to_csv(OUT/'architecture_checks.csv',index=False)
C=H.groupby(['cohort','model']).agg(brier=('brier','mean'),auc=('auc','mean'),cindex=('cindex','first'),n=('n','first')).reset_index(); C.to_csv(OUT/'architecture_cohort_metrics.csv',index=False)
S=C.groupby('model')[['brier','auc','cindex']].mean(); S.to_csv(OUT/'architecture_equal_cohort_summary.csv'); print(S.to_string())
SW=C.groupby('model').apply(lambda x:pd.Series({m:np.average(x[m],weights=x.n) for m in ['brier','auc','cindex']}),include_groups=False); SW.to_csv(OUT/'architecture_patient_weighted_summary.csv'); print(SW.to_string())
assert all(sha(Path(k).read_bytes())==v for k,v in protected.items()),'Protected file changed'
print('Protected input files unchanged:',len(protected)); print('Max archive prediction discrepancy:',V.max_archive_prediction_difference.max())
