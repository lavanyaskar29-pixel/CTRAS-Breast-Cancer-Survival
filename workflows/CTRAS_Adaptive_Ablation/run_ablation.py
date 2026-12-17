from model_core import *
import model_core as core
parser=argparse.ArgumentParser();parser.add_argument('--models',default='uniform,mean,smooth,xgb,elastic,rsf');parser.add_argument('--output',default='CTRAS_Matched_Masking_Results');args=parser.parse_args()
root=Path(__file__).resolve().parent;out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
for f,h in json.loads((root/'input_hashes.json').read_text()).items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
df=pd.read_csv(root/'frozen_cohort.csv');assert len(df)==2330 and df.event_recorded.sum()==944 and df['Patient ID'].is_unique
manifest=pd.read_csv(root/'feature_manifest.csv');fs=manifest.feature.tolist();mol=manifest.query("group=='molecular'").feature.tolist();nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count'];core.fs=fs;core.nums=nums
rel=pd.read_csv(root/'reliability.csv');params=pd.read_csv(root/'ctras_parameters.csv');bp=pd.read_csv(root/'baseline_parameters.csv').set_index('cohort');rp=pd.read_csv(root/'rsf_parameters.csv').set_index('outer');ma=pd.read_csv(root/'test_mask_audit.csv');groups=sorted(df.Cohort.unique());assert groups==[1,2,3,4,5,8,9] and len(fs)==17 and len(mol)==5
perms={f'shuffle_{i:02}':np.random.default_rng(60000+i).permutation(len(fs)) for i in range(1,20)}; models=['uniform','mean']+list(perms);seeds=[42,43,44];pd.DataFrame([dict(model=m,feature=fs[j],assigned_from=fs[k]) for m,perm in perms.items() for j,k in enumerate(perm)]).to_csv(out/'permutations.csv',index=False)
if 'rsf' in models:
 from sksurv.ensemble import RandomSurvivalForest
 from sksurv.util import Surv
 import sksurv

def train_mask(d,seed):
 rng=np.random.default_rng(seed);n=len(d);typ=rng.choice(4,size=n,p=PI);keep=np.ones((n,len(fs)),bool);ix=[fs.index(f) for f in mol];keep[np.ix_(typ==1,ix)]=False;partial=rng.random((n,len(ix)))>=.5;keep[np.ix_(typ==2,ix)]=partial[typ==2];one=rng.integers(len(fs),size=n);keep[np.flatnonzero(typ==3),one[typ==3]]=False
 z=d.copy()
 for j,f in enumerate(fs):z.loc[~keep[:,j],f]=np.nan
 return z,typ,keep

def score_cache(d):
 t=d.time_months.to_numpy()/12;e=d.event_recorded.to_numpy(int);u,v=km(t,1-e);gt=step(u,v,t,True);results=[]
 for h in TAU[1:]:
  ca=(t<=h)&(e==1);co=t>h;valid=ca|co;gh=float(step(u,v,np.array([h]))[0]);assert ca.any() and co.any() and gh>1e-8 and (gt[ca]>1e-8).all();w=np.zeros(len(t));w[ca]=1/gt[ca];w[co]=1/gh;results.append((ca,co,valid,w))
 return results

def scores(cache,S):
 assert np.isfinite(S).all() and (np.diff(S,axis=1)<=1e-10).all() and ((S>=0)&(S<=1)).all()
 return np.mean([(np.mean(w*(co.astype(float)-S[:,k])**2),0.0) for k,(ca,co,valid,w) in enumerate(cache)],axis=0)
rows=[];train_audit=[];test_audit=[];diagnostics=[]
with threadpool_limits(1):
 for g in groups:
  tr=df[df.Cohort!=g];te=df[df.Cohort==g];assert set(tr['Patient ID']).isdisjoint(te['Patient ID']);p=Prep().fit(tr);enc=Encoder().fit(tr,fs,nums);t,e=trunc(tr);D,Y,*_=outcomes(tr);l,gg=params.query("outer==@g and model=='smooth'")[['lam','gamma']].iloc[0];d=rel[rel.outer==g].set_index(['feature','interval']).reindex(pd.MultiIndex.from_product([fs,range(1,4)]));assert not d[['smooth','mean_only']].isna().any().any();W={'uniform':np.ones((len(fs),3)),'mean':weights(d.mean_only.to_numpy().reshape(-1,3)),'smooth':weights(d.smooth.to_numpy().reshape(-1,3))};W.update({m:W['mean'][perm,:] for m,perm in perms.items()});cache=score_cache(te)
  test=[]
  for rep in range(10):
   rnd=np.random.default_rng(12300+int(g)*10+rep).random((len(te),len(mol)))
   for rate in [0,.25,.5,.75,1]:
    if rate in (0,1) and rep>0:continue
    z=te.copy();drop=rnd<rate;natural=te[mol].notna().to_numpy();obs=int(natural.sum());rem=int((natural&drop).sum());a=ma.query('cohort==@g and rate==@rate and rep==@rep');assert len(a)==1 and obs==a.iloc[0].observed_blocks and rem==a.iloc[0].removed_observed_blocks
    for j,f in enumerate(mol):z.loc[drop[:,j],f]=np.nan
    test.append((rate,rep,None,enc.transform(z)[0]));test_audit.append(dict(cohort=g,rate=rate,rep=rep,observed=obs,removed=rem))
  for seed in seeds:
   z,typ,keep=train_mask(tr,seed);X=None;A=enc.transform(z)[0];counts=np.bincount(typ,minlength=4);train_audit.append(dict(cohort=g,seed=seed,n=len(tr),natural=counts[0],all_molecular=counts[1],partial_molecular=counts[2],single_block=counts[3],removed_observed=int((~keep&tr[fs].notna().to_numpy()).sum())))
   for model in models:
    if model in W:
     aa,bb,di=fit(A,D,Y,enc,W[model],lam=l,gam=gg,mask=False,mol=mol);f=lambda Z,B:predict(B,aa,bb);diagnostics.append(dict(cohort=g,seed=seed,model=model,**di))
    elif model=='xgb':
     depth,n=map(int,bp.loc[g,['depth','rounds']]);m=xgb.train(dict(objective='survival:cox',eta=.05,max_depth=depth,seed=42,nthread=1,tree_method='hist',verbosity=0),xgb.DMatrix(X,label=np.where(e==1,t,-t)),num_boost_round=n);rx=m.predict(xgb.DMatrix(X),output_margin=True);f=lambda Z,B:breslow(t,e,rx,m.predict(xgb.DMatrix(Z),output_margin=True))
    elif model=='elastic':
     ll,alpha=bp.loc[g,['elastic_lambda','elastic_l1_ratio']];beta,kkt=coxfit(X,t,e,ll,alpha);rc=X@beta;f=lambda Z,B:breslow(t,e,rc,Z@beta);diagnostics.append(dict(cohort=g,seed=seed,model=model,kkt=kkt))
    else:
     leaf,mf=json.loads(rp.loc[g,'params']);forest=RandomSurvivalForest(n_estimators=300,min_samples_leaf=leaf,max_features=mf,random_state=42,n_jobs=1).fit(X,Surv.from_arrays(e.astype(bool),t));f=lambda Z,B:np.array([fn(TAU[1:]) for fn in forest.predict_survival_function(Z)])
    for rate,rep,Z,B in test:
     bs,au=scores(cache,f(Z,B));rows.append(dict(cohort=g,train_seed=seed,model=model+'_oneview',rate=rate,rep=rep,brier=bs))
   print('Completed cohort',g,'seed',seed,flush=True)
   for n,v in [('stress',rows),('train_mask_audit',train_audit),('test_mask_audit',test_audit),('optimization',diagnostics)]:pd.DataFrame(v).to_csv(out/f'{n}.csv',index=False)
r=pd.DataFrame(rows);assert len(r)==7*3*len(models)*32 and not r.duplicated(['cohort','train_seed','model','rate','rep']).any();co=r.groupby(['model','cohort','rate'])[['brier']].mean().reset_index();co.to_csv(out/'cohort_means.csv',index=False);s=co.groupby(['model','rate'])[['brier']].mean().reset_index();s['brier_degradation']=s.brier-s.groupby('model').brier.transform('first');s.to_csv(out/'summary.csv',index=False)

import zipfile
with zipfile.ZipFile(root/'archived_matched.zip') as z:old=pd.read_csv(z.open('CTRAS_Matched_Masking_Results/stress.csv'))
keys=['cohort','train_seed','model','rate','rep'];a=r[r.model.isin(['uniform_oneview','mean_oneview'])];check=a.merge(old[keys+['brier']],on=keys,validate='one_to_one',suffixes=('_new','_old'));assert len(check)==1344;check['abs_difference']=abs(check.brier_new-check.brier_old);check.to_csv(out/'replay.csv',index=False);assert check.abs_difference.max()<1e-6,check.abs_difference.max()
wide=co[co.rate>0].groupby(['model','cohort']).brier.mean().unstack('model');gain=wide.rsub(wide.uniform_oneview,axis=0);gain.to_csv(out/'cohort_gains.csv');summary=pd.DataFrame({'mean_brier':wide.mean(),'gain_vs_uniform':gain.mean(),'positive_cohorts':(gain>0).sum()}).sort_values('mean_brier');summary.to_csv(out/'placebo_summary.csv');rng=np.random.default_rng(20261208);idx=rng.integers(0,7,(20000,7));g=gain['mean_oneview'].to_numpy();b=g[idx].mean(1);print('REPLAY',check.abs_difference.max(),'BOOTSTRAP',np.quantile(b,[.025,.975]),'GAIN',g.mean());print(summary.to_string());print('mean better than shuffled',int((summary.loc[[m+'_oneview' for m in perms],'mean_brier']>summary.loc['mean_oneview','mean_brier']).sum()))
