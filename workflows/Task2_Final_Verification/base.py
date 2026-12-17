from core import *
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
