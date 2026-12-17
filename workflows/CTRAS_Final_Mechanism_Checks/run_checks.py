from model_core import *
from functools import lru_cache
from itertools import product
root=Path(__file__).resolve().parent;out=root/'outputs';out.mkdir(exist_ok=True)
def Rmean(d,f,n,m):
 _,_,de=reliability(d,f,n,m);de=de.set_index(['feature','interval']).reindex(pd.MultiIndex.from_product([f,range(1,4)])); b=np.maximum(np.nan_to_num(de.mean_benefit.to_numpy(),nan=0),0);return (de.coverage.to_numpy()*b/(b+de.scale.to_numpy())).reshape(len(f),3)
def ipcw(d):
 t=d.time_months.to_numpy()/12;e=d.event_recorded.to_numpy(int);u,v=km(t,1-e);gt=step(u,v,t,True);W=[];C=[]
 for h in TAU[1:]:
  ca=(t<=h)&(e==1);co=t>h;gh=float(step(u,v,np.array([h]))[0]);assert ca.any() and co.any() and gh>1e-8 and (gt[ca]>1e-8).all();w=np.zeros(len(t));w[ca]=1/gt[ca];w[co]=1/gh;W.append(w);C.append(co.astype(float))
 return np.array(W).T,np.array(C).T
def masks(d,enc,mol,seed,rates,reps):
 X=enc.transform(d)[0];ix=[enc.fs.index(f) for f in mol];res=[]
 for r in rates:
  for rep in range(1 if r in (0,1) else reps):
   m=np.ones((len(d),len(enc.fs)),bool);m[:,ix]=np.random.default_rng(seed+rep).random((len(d),len(ix)))>=r;res.append((r,rep,apply_mask(X,enc.blocks,m)))
 return res
def boot(g):
 g=np.array(g);return np.quantile(g[np.random.default_rng(875).integers(0,len(g),(20000,len(g)))].mean(1),[.025,.975])
def sim():
 rows=[];rs=[];f=[f'x{i}' for i in range(12)];mol=f[3:6]+f[9:12]
 for sc in ['aligned','sign_conflict','cohort_missing','all_null']:
  for seed in range(200,220):
   rng=np.random.default_rng(seed);n=1500;c=np.repeat(np.arange(5),300);X=rng.normal(size=(n,12));beta=np.zeros((5,12,3));beta[:,:3,:]=[[.65,.45,.55],[-.55,-.45,-.35],[.35,.5,.4]]
   if sc=='aligned':beta[:,3:6,:]=[[.5,.5,.5],[-.45,-.45,-.45],[.35,.35,.35]]
   elif sc in ['sign_conflict','cohort_missing']:beta[:,3:6,:]=np.array([1,-1,1,-1,0])[:,None,None]*np.array([[.8]*3,[-.65]*3,[.5]*3])
   else:beta[:]=0
   haz=np.exp(np.einsum('np,npk->nk',X,beta[c])+[-2.2,-1.9,-2.1]);O=np.exp(-np.cumsum(haz*np.diff(TAU),axis=1))[c==4];rem=rng.exponential(size=n);T=np.full(n,8.);alive=np.ones(n,bool)
   for k in range(K):
    hit=alive&(rem<=haz[:,k]*np.diff(TAU)[k]);T[hit]=TAU[k]+rem[hit]/haz[hit,k];alive[hit]=False;rem[alive]-=haz[alive,k]*np.diff(TAU)[k]
   C=rng.uniform(.5,7,n);d=pd.DataFrame(X,columns=f);d['Cohort']=c;d['time_months']=np.minimum(T,C)*12;d['event_recorded']=(T<=C).astype(int)
   if sc=='cohort_missing':
    for j in mol:d.loc[(c==3)|(rng.random(n)<.25),j]=np.nan
   tr=d[d.Cohort!=4];te=d[d.Cohort==4];enc=Encoder().fit(tr,f,f);A=enc.transform(tr)[0];D,Y,*_=outcomes(tr);R=Rmean(tr,f,f,mol);W,Cc=ipcw(te);tests=masks(te,enc,mol,7100+seed,[0,.5,1],3)
   for j in range(12):
    for k in range(3):rs.append(dict(scenario=sc,seed=seed,feature=f[j],group='stable' if j<3 else 'variable' if j<6 else 'noise',interval=k+1,R=R[j,k]))
   for name,w in [('uniform',np.ones_like(R)),('mean',weights(R)),('shuffle',weights(R)[np.random.default_rng(9000+seed).permutation(12)])]:
    a,B,di=fit(A,D,Y,enc,w,lam=.1,gam=.01,mol=mol)
    for rate,rep,Z in tests:
     S=predict(Z,a,B);rows.append(dict(scenario=sc,seed=seed,model=name,rate=rate,rep=rep,expected_brier=np.mean(O*(1-S)**2+(1-O)*S**2),ipcw_brier=np.mean(W*(Cc-S)**2),converged=di['converged']))
  print('simulation done',sc,flush=True);pd.DataFrame(rows).to_csv(out/'simulation_scores.csv',index=False);pd.DataFrame(rs).to_csv(out/'simulation_reliability.csv',index=False)
 r=pd.DataFrame(rows);agg=r.groupby(['scenario','seed','model','rate'])[['expected_brier','ipcw_brier']].mean().groupby(['scenario','seed','model']).mean();agg.groupby(['scenario','model']).mean().to_csv(out/'simulation_summary.csv');cs=[]
 for sc in r.scenario.unique():
  for met in ['expected_brier','ipcw_brier']:
   a=agg.loc[sc][met].unstack();g=a.uniform-a['mean'];lo,hi=boot(g);cs.append(dict(scenario=sc,metric=met,gain=g.mean(),ci_low=lo,ci_high=hi,wins=int((g>0).sum()),seeds=len(g)))
 pd.DataFrame(cs).to_csv(out/'simulation_paired.csv',index=False);pd.DataFrame(rs).groupby(['scenario','group']).R.mean().unstack().to_csv(out/'simulation_reliability_summary.csv');print(pd.DataFrame(cs).to_string(index=False),flush=True)
def tune():
 raw=root/'frozen_cohort.csv';assert hashlib.sha256(raw.read_bytes()).hexdigest()=='3ff7e807c518655f3ed87d6bef03ccc6e7c2361d53f788db5c350935b9cd2f2b';df=pd.read_csv(raw);assert len(df)==2330 and df.event_recorded.sum()==944
 mf=pd.read_csv(root/'feature_manifest.csv');f=mf.feature.tolist();mol=mf.query("group=='molecular'").feature.tolist();num=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count'];groups=tuple(sorted(df.Cohort.unique()));grid=list(product([.01,.1,.5],[.01,.1]));rows=[];outer=[];selected=[];diag=[]
 def trainmask(d,seed):
  rng=np.random.default_rng(seed);n=len(d);typ=rng.choice(4,size=n,p=PI);keep=np.ones((n,len(f)),bool);ix=[f.index(j) for j in mol];keep[np.ix_(typ==1,ix)]=False;partial=rng.random((n,len(ix)))>=.5;keep[np.ix_(typ==2,ix)]=partial[typ==2];one=rng.integers(len(f),size=n);keep[np.flatnonzero(typ==3),one[typ==3]]=False;z=d.copy()
  for j,ff in enumerate(f):z.loc[~keep[:,j],ff]=np.nan
  return z
 @lru_cache(None)
 def setup(gs):
  d=df[df.Cohort.isin(gs)];enc=Encoder().fit(d,f,num);D,Y,*_=outcomes(d);R=Rmean(d,f,num,mol);return d,enc,D,Y,{'uniform':np.ones_like(R),'mean':weights(R)}
 @lru_cache(None)
 def fitted(gs,name,l,g,seed):
  d,enc,D,Y,mat=setup(gs);A=enc.transform(trainmask(d,seed))[0];a,B,di=fit(A,D,Y,enc,mat[name],lam=l,gam=g,mask=False,mol=mol);diag.append(dict(train_cohorts=','.join(map(str,gs)),model=name,lam=l,gamma=g,seed=seed,**di));return a,B
 def bs(W,C,S):return float(np.mean(W*(C-S)**2))
 for g in groups:
  gs=tuple(i for i in groups if i!=g)
  for v in gs:
   sub=tuple(i for i in gs if i!=v);assert g not in sub and v not in sub;val=df[df.Cohort==v];enc=setup(sub)[1];W,C=ipcw(val);test=masks(val,enc,mol,12300+int(v)*10,[.25,.5,.75,1],3)
   for name in ['uniform','mean']:
    for l,gg in grid:
     a,B=fitted(sub,name,l,gg,42);s=pd.DataFrame([(r,bs(W,C,predict(Z,a,B))) for r,rep,Z in test],columns=['rate','brier']).groupby('rate').brier.mean().mean();rows.append(dict(outer=g,inner=v,train_cohorts=','.join(map(str,sub)),model=name,lam=l,gamma=gg,brier=s))
  rank=pd.DataFrame(rows).query('outer==@g').groupby(['model','lam','gamma']).brier.mean();te=df[df.Cohort==g];enc=setup(gs)[1];W,C=ipcw(te);test=masks(te,enc,mol,12300+int(g)*10,[0,.25,.5,.75,1],10)
  for name in ['uniform','mean']:
   l,gg=rank.loc[name].idxmin();selected.append(dict(cohort=g,model=name,lam=l,gamma=gg,inner_brier=rank.loc[name,l,gg]))
   for seed in [42,43,44]:
    a,B=fitted(gs,name,l,gg,seed)
    for r,rep,Z in test:outer.append(dict(cohort=g,model=name,seed=seed,rate=r,rep=rep,brier=bs(W,C,predict(Z,a,B))))
  print('tuning done',g,flush=True)
  for nm,val in [('inner_tuning',rows),('outer_stress',outer),('selected_parameters',selected),('tuning_optimization',diag)]:pd.DataFrame(val).to_csv(out/f'{nm}.csv',index=False)
 a=pd.DataFrame(outer).groupby(['cohort','model','rate']).brier.mean();a.groupby(['model','rate']).mean().to_csv(out/'tuning_summary.csv');g=a.unstack('model');g['gain']=g.uniform-g['mean'];g.to_csv(out/'tuning_cohort_rate.csv');z=g.reset_index().query('rate>0').groupby('cohort')[['uniform','mean','gain']].mean();z.to_csv(out/'tuning_cohort_primary.csv');lo,hi=boot(z.gain);res=dict(gain=z.gain.mean(),ci_low=lo,ci_high=hi,uniform=z.uniform.mean(),mean=z['mean'].mean(),positive_cohorts=int((z.gain>0).sum()),threshold=.001,inner_records=len(rows),outer_records=len(outer),unique_final_and_grid_fits=len(diag));(out/'tuning_primary.json').write_text(json.dumps(res,indent=2));print(res,flush=True)
if __name__=='__main__':
 with threadpool_limits(1):
  if 'sim' in sys.argv:sim()
  if 'tune' in sys.argv:tune()
