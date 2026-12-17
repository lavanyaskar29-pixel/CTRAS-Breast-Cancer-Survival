import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,scipy,sklearn,hashlib,zipfile,json
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
threadpool_limits(1)
OUT=Path(__file__).resolve().parent; NAME='Task2_Phase6_CTRAS_S_Results.zip'; ROOT=next(p for p in [OUT.parent,Path('/content'),Path('/mnt/data'),Path.cwd()] if (p/NAME).exists()); P=json.loads((OUT/'protocol.json').read_text()); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protected={str(p):sha(p) for p in ROOT.glob('Task[12]*') if p.is_file() and 'WP3' not in p.name}
for folder in ROOT.glob('Task[12]*'):
 if folder.is_dir() and folder.resolve()!=OUT:
  for p in folder.rglob('*'):
   if p.is_file(): protected[str(p)]=sha(p)
with zipfile.ZipFile(ROOT/NAME) as z:
 assert z.testzip() is None
 nb=json.loads(z.read('Task2_Phase6_CTRAS_S_Controlled_Refinement.ipynb')); c1=''.join(nb['cells'][1]['source']); c2=''.join(nb['cells'][2]['source']); pre='Task2_Phase6_Outputs/'
 old=pd.read_csv(z.open(pre+'simulation.csv')); oldrel=pd.read_csv(z.open(pre+'simulation_reliability.csv'))
exec(c1[c1.index('TAU='):c1.index("print('Frozen data verified'")]); exec(c1[c1.index('class Encoder:'):c1.index('(OUT / "protocol.json")')]); exec(c2[c2.index('def matrices'):c2.index('@lru_cache(None)')])
F=['stable','variable','noise']; MOL=['variable','noise']; MAIN=['smooth','uniform','hard','mean']; BASE=np.array([-1.4,-1.1,-1.3]); BETA=np.array([[.8,.35,.65],[0.,0.,0.],[0.,0.,0.]])
def generate(rng,c,coeff):
 n=len(c); X=rng.normal(size=(n,3)); rates=np.exp(X@BETA+BASE+X[:,1,None]*np.asarray(coeff)[c,None]); rem=rng.exponential(size=n); T=np.full(n,8.); alive=np.ones(n,bool)
 for k in range(K):
  hit=alive&(rem<=rates[:,k]*np.diff(TAU)[k]); T[hit]=TAU[k]+rem[hit]/rates[hit,k]; alive[hit]=False; rem[alive]-=rates[alive,k]*np.diff(TAU)[k]
 C=rng.uniform(.5,7,n); d=pd.DataFrame(X,columns=F); d['Cohort']=c; d['time_months']=np.minimum(T,C)*12; d['event_recorded']=(T<=C).astype(int)
 return d,np.exp(-np.cumsum(rates*np.diff(TAU),axis=1))
basefit=fit
def audit_reliability(tr):
 global fit
 captured=[]
 def traced(*args,**kwargs):
  ans=basefit(*args,**kwargs); captured.append(ans); return ans
 fit=traced
 try: R,ev,det=reliability(tr,F,F,MOL)
 finally: fit=basefit
 assert len(captured)==tr.Cohort.nunique(); pilots=[]
 for g,(a,B,diag) in zip(sorted(tr.Cohort.unique()),captured):
  enc=Encoder().fit(tr[tr.Cohort!=g],F,F)
  for j,f in enumerate(F):
   for k in range(K): pilots.append(dict(pilot_holdout=g,feature=f,interval=k+1,pilot_beta_standardized=B[j,k],pilot_beta_original=B[j,k]/enc.spec[j][2],pilot_max_grad=diag['max_abs_gradient']))
 return R,ev,det,pd.DataFrame(pilots)
def detail_rows(det,mat,meta):
 rows=[]
 for m in MAIN:
  W=weights(mat[m],4)
  for j,f in enumerate(F):
   for k in range(K):
    r=det[(det.feature==f)&(det.interval==k+1)].iloc[0].to_dict(); r.update(meta,model=m,R=mat[m][j,k],raw_penalty=1+4*(1-mat[m][j,k]),normalized_penalty=W[j,k]); rows.append(r)
 return rows
def eval_models(tr,targets,mat):
 enc=Encoder().fit(tr,F,F); A,_=enc.transform(tr); D,Y,*_=outcomes(tr); out=[]
 for m in MAIN:
  a,B,diag=fit(A,D,Y,enc,weights(mat[m],4),lam=.1,gam=.01,mol=MOL); scores=[]
  for te,truth,prob in targets:
   Z,_=enc.transform(te); DT,YT,t,e=outcomes(te); eta=Z@B+a; S=predict(Z,a,B)
   scores.append([prob*(DT*np.exp(eta)-YT*eta).sum()/len(te),prob*bscore(S,ipcw(t,e)).mean(),prob*np.mean((S-truth)**2) if truth is not None else np.nan])
  nll,bs,oracle=np.sum(scores,axis=0); out.append(dict(model=m,nll=nll,brier=bs,oracle_survival_mse=oracle,max_abs_gradient=diag['max_abs_gradient']))
 return out
def save(name,table): pd.DataFrame(table).to_csv(OUT/(name+'.csv'),index=False)
ar=[]; ae=[]; ap=[]; am=[]
for seed in range(100,110):
 data,truth=generate(np.random.default_rng(seed),np.repeat(np.arange(5),300),[.9,-.9,.9,-.9,0]); tr=data[data.Cohort!=4]; te=data[data.Cohort==4]; R,ev,det,pil=audit_reliability(tr); mat=matrices(R,det,3)
 ar+=detail_rows(det,mat,dict(seed=seed)); ae.append(ev.assign(seed=seed)); ap.append(pil.assign(seed=seed)); am += [dict(seed=seed,**r) for r in eval_models(tr,[(te,truth[-300:],1.)],mat)]
AR=pd.DataFrame(ar); AE=pd.concat(ae); AP=pd.concat(ap); AM=pd.DataFrame(am)
check=AR.merge(oldrel.query("scenario=='conflict'"),on=['seed','model','feature','interval'],suffixes=('_replay','_archive'),validate='one_to_one'); mcheck=AM.merge(old.query("scenario=='conflict'"),on=['seed','model'],suffixes=('_replay','_archive'),validate='one_to_one'); assert len(check)==360 and len(mcheck)==40
errors={v:float(np.max(np.abs(mcheck[v+'_replay']-mcheck[v+'_archive']))) for v in ['nll','brier']}; errors['R']=float(np.max(np.abs(check.R_replay-check.R_archive))); assert max(errors.values())<1e-8,errors
for name,table in [('old_conflict_reliability_penalties',AR),('old_conflict_pilot_evidence',AE),('old_conflict_pilot_coefficients',AP),('old_conflict_metrics',AM),('old_conflict_archive_check',check)]: save(name,table)
print('OLD REPLAY',errors,flush=True); print(AR.query("model=='mean'").groupby('feature')[['mean_benefit','sd_benefit','coverage']].agg(['min','mean','max']),flush=True)
grows=[]; lrows=[]; rng=np.random.default_rng(91321); N=100000; m=.5; v=.1
for G in P['G']:
 for tau in [0.,1.5]:
  V=(tau*tau+v)/G; ast=m*m/(m*m+V); pooled=rng.normal(m,np.sqrt(V),N); target=rng.normal(m,tau,N)
  for label,a in [('weak_shrink',.85),('strong_shrink',.65),('oracle',ast)]:
   err=(a*pooled-target)**2; risk=(a-1)**2*m*m+a*a*V+tau*tau; grows.append(dict(G=G,tau=tau,V=V,method=label,a=a,analytic_risk=risk,mc_risk=err.mean(),mc_se=err.std(ddof=1)/np.sqrt(N)))
  Vp=(tau*tau+v)/(G-1); c=rng.normal(m,np.sqrt(Vp),N); bg=rng.normal(m,tau,N); u=2*c*bg-c*c
  lrows.append(dict(G=G,tau=tau,analytic_mu=m*m-Vp,mc_mu=u.mean(),analytic_variance=4*tau*tau*(m*m+Vp)+2*Vp*Vp,mc_variance=u.var(ddof=1)))
save('gaussian_oracle',grows); save('gaussian_loss_moments',lrows)
rows=[]; rel=[]; sources=[]; evid=[]
for si,(scenario,dist) in enumerate(P['scenarios'].items()):
 for G in P['G']:
  for seed in P['seeds']:
   rng=np.random.default_rng(np.random.SeedSequence([20261201,si,G,seed])); beta=np.array(dist[0]); prob=np.array(dist[1]); coef=rng.choice(beta,size=G,p=prob); n=P['source_n']; tr,_=generate(rng,np.repeat(np.arange(G),n),coef)
   if scenario=='asymmetric_missing': tr.loc[(tr.Cohort==0)|(rng.random(len(tr))<.25),'variable']=np.nan
   R,ev,det=reliability(tr,F,F,MOL); mat=matrices(R,det,3); meta=dict(scenario=scenario,G=G,seed=seed); rel+=detail_rows(det,mat,meta); evid.append(ev.assign(**meta)); var=det.query("feature=='variable'"); gate=bool((coef<0).any() and (coef>0).any() and ((var.coverage>=.5)&(var.mean_benefit>0)&(var.sd_benefit>=.5*var.mean_benefit)).any()); sources.append(dict(**meta,source_beta_mean=coef.mean(),source_beta_sd=coef.std(ddof=1),source_positive=int((coef>0).sum()),source_negative=int((coef<0).sum()),opportunity_gate=gate,positive_variable_intervals=int((var.mean_benefit>0).sum())))
   targets=[]
   for j,b in enumerate(beta):
    te,truth=generate(rng,np.zeros(P['target_n'],int),[b]); te['Cohort']=G+j
    if scenario=='asymmetric_missing': te[MOL]=np.nan; truth=None
    targets.append((te,truth,prob[j]))
   rows += [dict(**meta,**r) for r in eval_models(tr,targets,mat)]
  print('DONE',scenario,G,flush=True); save('survival_runs',rows); save('survival_reliability_penalties',rel); save('survival_source_diagnostics',sources)
SR=pd.DataFrame(rows); SD=pd.DataFrame(sources); save('survival_pilot_evidence',pd.concat(evid)); save('survival_summary',SR.groupby(['scenario','G','model'])[['nll','brier','oracle_survival_mse']].mean().reset_index())
contr=[]
for (sc,G),df in SR.groupby(['scenario','G']):
 for metric in ['nll','brier','oracle_survival_mse']:
  wide=df.pivot(index='seed',columns='model',values=metric)
  for comp in ['mean','uniform','hard']:
   d=(wide.smooth-wide[comp]).dropna(); n=len(d)
   if not n: continue
   sem=d.std(ddof=1)/np.sqrt(n); margin=student_t.ppf(.975,n-1)*sem; contr.append(dict(scenario=sc,G=G,metric=metric,contrast='smooth_minus_'+comp,n=n,delta=d.mean(),lower=d.mean()-margin,upper=d.mean()+margin,smooth_wins=int((d<0).sum())))
CT=pd.DataFrame(contr); save('paired_mc_intervals',CT); assert len(SR)==5*4*12*4 and len(SD)==5*4*12 and SR[['nll','brier']].notna().all().all(); assert np.max(SR.max_abs_gradient)<1e-3
changed=[p for p,h in protected.items() if not Path(p).is_file() or sha(Path(p))!=h]; assert not changed,changed
(OUT/'verification.json').write_text(json.dumps(dict(archive_sha256=sha(ROOT/NAME),old_max_errors=errors,prior_files_checked=len(protected),changed=changed,simulation_runs=len(SD),model_fits=len(SR),max_final_gradient=float(SR.max_abs_gradient.max()),versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)),indent=2))
print('PRIMARY',CT.query("scenario=='asymmetric_flip' and G==6 and metric=='nll' and contrast=='smooth_minus_mean'").to_string(index=False),'gate',SD.query("scenario=='asymmetric_flip' and G==6").opportunity_gate.sum(),flush=True)
print('VERIFIED',flush=True)
