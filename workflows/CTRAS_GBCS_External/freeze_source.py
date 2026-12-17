from model_core import *
import model_core as core
import joblib
root=Path(__file__).resolve().parent
src=root/'frozen_cohort.csv'
df=pd.read_csv(src); assert len(df)==2330 and df.event_recorded.sum()==944 and df['Patient ID'].is_unique
manifest=pd.read_csv(root/'feature_manifest.csv'); fs=manifest.feature.tolist(); mol=manifest.query("group=='molecular'").feature.tolist(); nums=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count']; core.fs=fs; core.nums=nums
assert sorted(df.Cohort.unique())==[1,2,3,4,5,8,9]
# Predeclared rule: most frequent archived outer-fold matched CTRAS settings (4/7).
lam,gam=.01,.01
# Original four-view pilot on source only, as in matched masking experiment.
_,evidence,detail=reliability(df,fs,nums,mol)
detail=detail.set_index(['feature','interval']).reindex(pd.MultiIndex.from_product([fs,range(1,4)],names=['feature','interval'])).reset_index()
mu=detail.mean_benefit.to_numpy(); sd=detail.sd_benefit.to_numpy(); s=detail.scale.to_numpy(); q=detail.coverage.to_numpy(); b=np.maximum(np.nan_to_num(mu,nan=0),0); Rm=q*b/(b+s); Rs=q*b/(b+s+np.nan_to_num(sd,nan=0)); Rm[~np.isfinite(mu)]=0; Rs[~np.isfinite(mu)]=0
W={'uniform':np.ones((len(fs),3)),'mean':weights(Rm.reshape(-1,3)),'smooth':weights(Rs.reshape(-1,3))}; detail['mean_only']=Rm;detail['smooth']=Rs;detail.to_csv(root/'full_source_reliability.csv',index=False); evidence.to_csv(root/'full_source_pilot_evidence.csv',index=False)
enc=Encoder().fit(df,fs,nums); D,Y,*_=outcomes(df)
models={}; audit=[]
for seed in [42,43,44]:
 rng=np.random.default_rng(seed); n=len(df);typ=rng.choice(4,size=n,p=PI);keep=np.ones((n,len(fs)),bool);ix=[fs.index(f) for f in mol];keep[np.ix_(typ==1,ix)]=False;partial=rng.random((n,len(ix)))>=.5;keep[np.ix_(typ==2,ix)]=partial[typ==2];one=rng.integers(len(fs),size=n);keep[np.flatnonzero(typ==3),one[typ==3]]=False
 z=df.copy()
 for j,f in enumerate(fs):z.loc[~keep[:,j],f]=np.nan
 X=enc.transform(z)[0]
 for m,w in W.items():
  a,B,di=fit(X,D,Y,enc,w,lam=lam,gam=gam,mask=False,mol=mol)
  models[(m,seed)]=(a,B); audit.append(dict(model=m,seed=seed,**di))
 print('Source training seed complete',seed,flush=True)
joblib.dump(dict(encoder=enc,models=models,features=fs,molecular=mol),root/'frozen_ctras_models.joblib');pd.DataFrame(audit).to_csv(root/'source_fit_audit.csv',index=False)
print('Source-only model fits:',len(models))
