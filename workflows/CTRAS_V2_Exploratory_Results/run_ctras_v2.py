# Reproduce the fixed-setting exploratory CTRAS V2 extension.
# Requires the original Phase 2 and Phase 6 ZIP files beside this script or in /mnt/data.
# Original encoder and solver definitions reproduced from the uploaded Final Verification core.py.
import os, time, sys, json, io, hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
p=next(q for q in [Path.cwd(),Path(__file__).resolve().parent,Path('/mnt/data')] if (q/'Task2_Phase2_Survival_Baseline_Results.zip').exists())
z2=zipfile.ZipFile(p/'Task2_Phase2_Survival_Baseline_Results.zip')
z6=zipfile.ZipFile(p/'Task2_Phase6_CTRAS_S_Results.zip')
assert z2.testzip() is None and z6.testzip() is None
raw=z2.read('Task2_Phase2_Outputs/frozen_cohort.csv')
assert hashlib.sha256(raw).hexdigest()=='3ff7e807c518655f3ed87d6bef03ccc6e7c2361d53f788db5c350935b9cd2f2b'
df=pd.read_csv(io.BytesIO(raw))
assert len(df)==2330 and df.event_recorded.sum()==944 and df['Patient ID'].is_unique
manifest=pd.read_csv(z2.open('Task2_Phase2_Outputs/feature_manifest.csv'))
fs=manifest.feature.tolist(); mol=manifest.query("group=='molecular'").feature.tolist()
nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count']
TAU=np.array([0.,1.,3.,5.]);K=3;PI=np.array([.5,.2,.2,.1]);SEED=42;LAM=.01;GAM=.1;RHO=4.;EPS=1e-6
rel=pd.read_csv(z6.open('Task2_Phase6_Outputs/reliability.csv'))
params=pd.read_csv(z6.open('Task2_Phase6_Outputs/selected_parameters.csv'))
arch=pd.read_csv(z6.open('Task2_Phase6_Outputs/predictions.csv'))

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



# fixed setting replay and factorial ablation, common masks
def candidate_matrices(det,features):
    d=det.set_index(['feature','interval']).reindex(pd.MultiIndex.from_product([features,range(1,4)]))
    mu=d.mean_benefit.to_numpy().reshape(-1,3); sd=d.sd_benefit.to_numpy().reshape(-1,3)
    q=d.coverage.to_numpy().reshape(-1,3); s=d.scale.to_numpy().reshape(-1,3)
    supported=np.isfinite(mu)&np.isfinite(sd)
    mu=np.nan_to_num(mu);sd=np.nan_to_num(sd)
    signed=(1+np.where(supported,q*(mu-sd)/(abs(mu)+sd+s),0))/2
    sm=d.smooth.to_numpy().reshape(-1,3)
    mean=d.mean_only.to_numpy().reshape(-1,3)
    assert np.all((signed>=0)&(signed<=1))
    def anchor(r):return (1+4*(1-r))/3
    return {'uniform_matched':np.ones_like(sm),'smooth':weights(sm),'mean_matched':weights(mean),
            'V2-A_signed':weights(signed),'V2-B_anchor':anchor(sm),'V2-C_combined':anchor(signed)}
def run_ablation():
    rows=[];pred=[];stress=[];diagnostics=[];wr=[];replays=[]
    for g in sorted(df.Cohort.unique()):
        tr=df[df.Cohort!=g];te=df[df.Cohort==g]
        enc=Encoder().fit(tr,fs,nums);X,_=enc.transform(tr);Z,_=enc.transform(te)
        D,Y,*_=outcomes(tr);_,_,t,e=outcomes(te)
        l,gg=params.query("outer==@g and model=='smooth'")[['lam','gamma']].iloc[0]
        matrices=candidate_matrices(rel[rel.outer==g],fs)
        # cached masks reused across all six models, nested removal per replicate.
        masks={}
        for rep in range(10):
            rnd=np.random.default_rng(12300+int(g)*10+rep).random((len(te),len(mol)))
            for rate in [0,.25,.5,.75,1]:
                if rate in (0,1) and rep>0: continue
                m=np.ones((len(te),len(fs)),bool);m[:,[fs.index(f) for f in mol]]=rnd>=rate
                masks[rate,rep]=apply_mask(Z,enc.blocks,m)
        for name,W in matrices.items():
            a,B,di=fit(X,D,Y,enc,W,lam=l,gam=gg,mol=mol)
            S=predict(Z,a,B); mm,ci=evaluate(t,e,S)
            rows.extend(dict(cohort=g,model=name,cindex=ci,**x) for x in mm)
            diagnostics.append(dict(cohort=g,model=name,lam=l,gamma=gg,**di))
            for j,f in enumerate(fs):
                for k in range(3):wr.append(dict(cohort=g,model=name,feature=f,interval=k+1,weight=W[j,k]))
            for i,(_,r) in enumerate(te.iterrows()):pred.append(dict(cohort=g,model=name,patient_id=r['Patient ID'],time_months=r.time_months,event_recorded=r.event_recorded,S1=S[i,0],S3=S[i,1],S5=S[i,2]))
            if name in ['smooth','uniform_matched','mean_matched']:
                old=arch.query("cohort==@g and model==@name").set_index('patient_id').loc[te['Patient ID'],['S1','S3','S5']].to_numpy()
                replays.append(dict(cohort=g,model=name,max_abs_difference=np.max(abs(old-S))))
            for (rate,rep),ZZ in masks.items():
                SS=predict(ZZ,a,B)
                # evaluate Brier/AUC, no expensive cindex for masks
                u,v=km(t,1-e);gt=step(u,v,t,True)
                bs=[];au=[]
                for k,h in enumerate(TAU[1:]):
                    ca=(t<=h)&(e==1);co=t>h;valid=ca|co;gh=float(step(u,v,np.array([h]))[0])
                    w=np.zeros(len(t));w[ca]=1/gt[ca];w[co]=1/gh
                    bs.append(np.mean(w*(co.astype(float)-SS[:,k])**2))
                    au.append(roc_auc_score(ca[valid],1-SS[valid,k],sample_weight=w[valid]))
                stress.append(dict(cohort=g,model=name,rate=rate,rep=rep,brier=np.mean(bs),auc=np.mean(au)))
        print('finished',g,flush=True)
    return [pd.DataFrame(x) for x in (rows,pred,stress,diagnostics,wr,replays)]
t0=time.time()
with threadpool_limits(1):
    results=run_ablation()
print('seconds',time.time()-t0)
H,P,S,D,W,RE=results
summary=H.groupby('model').agg(mean_brier=('brier','mean'),mean_auc=('auc','mean'),cindex=('cindex','mean')).sort_values('mean_brier')
print(summary)
print(RE.groupby('model').max_abs_difference.max())
print(S.groupby(['model','rate','cohort']).brier.mean().groupby(['model','rate']).mean().unstack())
# summarize equal-cohort mask results, paired cohort bootstrap
stress_summary=S.groupby(['model','rate','cohort'])[['brier','auc']].mean().groupby(['model','rate']).mean().reset_index()
stress_summary['brier_degradation']=stress_summary.brier-stress_summary.groupby('model').brier.transform('first')
stress_summary['auc_change']=stress_summary.auc-stress_summary.groupby('model').auc.transform('first')
coh=H.groupby(['cohort','model']).brier.mean().unstack()
rng=np.random.default_rng(20261208)
idx=rng.integers(0,len(coh),size=(20000,len(coh)))
cis=[]
for n in ['V2-A_signed','V2-B_anchor','V2-C_combined','mean_matched']:
    for ref in ['smooth','uniform_matched']:
        delta=(coh[n]-coh[ref]).to_numpy()
        lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
        cis.append(dict(model=n,reference=ref,brier_difference=delta.mean(),cohort_bootstrap_low=lo,cohort_bootstrap_high=hi,cohorts_favoring_candidate=int((delta<0).sum())))
CI=pd.DataFrame(cis)
print(CI.to_string(index=False))
print(stress_summary[stress_summary.rate.isin([0,1])].to_string(index=False))


out=p/'CTRAS_V2_Reproduced'
out.mkdir(exist_ok=True)
for nm,tab in [('overall_summary',summary.reset_index()),('cohort_horizon_metrics',H),('predictions',P),('mask_stress',S),('mask_stress_summary',stress_summary),('optimization',D),('penalty_weights',W),('original_replay_check',RE),('paired_cohort_bootstrap',CI)]:
    tab.to_csv(out/f'{nm}.csv',index=False)
