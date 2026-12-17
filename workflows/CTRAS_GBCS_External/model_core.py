import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,hashlib,sys,platform, argparse, time
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn,xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
TAU=np.array([0.,1.,3.,5.]);K=3;PI=np.array([.5,.2,.2,.1]);SEED=42;LAM=.01;GAM=.1;RHO=4.;EPS=1e-6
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





from sklearn.preprocessing import OneHotEncoder, StandardScaler
class Prep:
 def fit(self,d):
  self.med={f:float(pd.to_numeric(d[f]).median()) if d[f].notna().any() else 0. for f in nums};self.mode={f:str(d[f].dropna().astype(str).mode().iloc[0]) if d[f].notna().any() else '__ALL_MISSING__' for f in fs if f not in nums}; self.scaler=StandardScaler().fit(self.numeric(d));self.ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(self.cat(d));return self
 def numeric(self,d):return np.column_stack([pd.to_numeric(d[f]).fillna(self.med[f]) for f in nums])
 def cat(self,d):return np.column_stack([d[f].astype('string').fillna(self.mode[f]).astype(str) for f in self.mode])
 def transform(self,d):return np.column_stack([self.scaler.transform(self.numeric(d)),self.ohe.transform(self.cat(d)),d[fs].isna().to_numpy(float)])
def trunc(d):
 t=d.time_months.to_numpy()/12;e=d.event_recorded.to_numpy(int);return np.minimum(t,5),e*(t<=5)
def cox_factory(X,t,e):
 order=np.argsort(-t,kind='stable');x=X[order];ts=t[order];ev=e[order];ends=np.r_[np.flatnonzero(np.diff(ts)!=0),len(ts)-1];starts=np.r_[0,ends[:-1]+1];d=np.add.reduceat(ev,starts);end=ends[d>0];cnt=d[d>0];obs=x.T@ev;n=len(x)
 def fun(b):
  r=x@b;shift=r.max();w=np.exp(r-shift);risk=np.cumsum(w)[end];loss=(np.dot(cnt,np.log(risk)+shift)-np.dot(ev,r))/n;factors=np.zeros(len(x));factors[end]=cnt/risk;tail=np.cumsum(factors[::-1])[::-1];return loss,(x.T@(w*tail)-obs)/n
 return fun
def coxfit(X,t,e,l,a):
 f=cox_factory(X,t,e);p=X.shape[1];l1=l*a;l2=l*(1-a)
 def obj(z):
  b=z[:p]-z[p:];v,g=f(b);g=g+l2*b;return v+.5*l2*(b@b)+l1*z.sum(),np.r_[g+l1,-g+l1]
 r=minimize(obj,np.zeros(2*p),jac=True,bounds=[(0,None)]*(2*p),method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-8,'maxls':50});b=r.x[:p]-r.x[p:];g=f(b)[1]+l2*b;kkt=np.max(np.where(abs(b)>1e-7,abs(g+l1*np.sign(b)),np.maximum(0,abs(g)-l1)));assert r.success and kkt<1e-4,(r.message,kkt);return b,float(kkt)
def breslow(t,e,r,rz):
 shift=max(r.max(),rz.max());rr=np.exp(r-shift);zz=np.exp(rz-shift);u=np.unique(t[e==1]);inc=np.array([((t==v)&(e==1)).sum()/rr[t>=v].sum() for v in u]);H=np.array([inc[u<=h].sum() for h in TAU[1:]]);return np.exp(-zz[:,None]*H)
