from model_core import *
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split, StratifiedKFold
from zipfile import ZipFile
ROOT=Path(__file__).parent;BASE=ROOT.parent
with ZipFile(BASE/'CTRAS_GBCS_External_Results.zip') as z:p=pd.read_csv(z.open('GBCS_External_Results/predictions.csv'))
info=p[['id','time_days','event']].drop_duplicates().sort_values('id').reset_index(drop=True);assert len(info)==686 and len(p)==14406;ids=info.id.to_numpy();t=info.time_days.to_numpy()/365.25;e=info.event.to_numpy();models=list(p.model.unique());seeds=sorted(p.seed.unique());S=np.array([[p.query('model==@m and seed==@s').set_index('id').loc[ids,['s1','s3','s5']].to_numpy() for s in seeds] for m in models]);assert S.shape==(7,3,686,3) and (np.diff(S,axis=-1)<=1e-10).all();S=np.clip(S,1e-12,1)
def ipcw(ix):
 tt=t[ix];ee=e[ix];u,v=km(tt,1-ee);gt=step(u,v,tt,True);W=[];C=[];support=[]
 for h in TAU[1:]:
  ca=(tt<=h)&(ee==1);co=tt>h;gh=float(step(u,v,np.array([h]))[0]);assert ca.any() and co.any() and gh>0 and (gt[ca]>0).all();w=np.zeros(len(tt));w[ca]=1/gt[ca];w[co]=1/gh;W.append(w);C.append(co.astype(float));support.append((ca.sum(),co.sum(),gh))
 return np.array(W).T,np.array(C).T,support
def calibrate(tr,te):
 W,C,_=ipcw(tr);A=S[:,:,tr,:];Z=S[:,:,te,:].copy();alphas=[]
 for i,m in enumerate(models):
  for j,s in enumerate(seeds):
   fun=lambda loga:np.mean(W*(C-A[i,j]**np.exp(loga))**2);r=minimize_scalar(fun,bounds=(-3,3),method='bounded',options={'xatol':1e-10});assert r.success;alpha=np.exp(r.x);Z[i,j]=Z[i,j]**alpha;alphas.append(dict(model=m,seed=s,alpha=alpha,calibration_brier=r.fun))
 return Z,alphas
def metrics(ix,z,design,stage):
 W,C,supp=ipcw(ix);rows=[]
 for i,m in enumerate(models):
  for j,s in enumerate(seeds):
   for k,h in enumerate(TAU[1:]):
    valid=W[:,k]>0;auc=roc_auc_score(1-C[valid,k],1-z[i,j,valid,k],sample_weight=W[valid,k]);bs=np.mean(W[:,k]*(C[:,k]-z[i,j,:,k])**2);rows.append(dict(design=design,stage=stage,model=m,seed=s,year=h,brier=bs,auc=auc,predicted_risk=(1-z[i,j,:,k]).mean(),observed_ipcw_risk=np.mean(W[:,k]*(1-C[:,k])),cases=supp[k][0],controls=supp[k][1],G=supp[k][2]))
 return rows
tr,te=train_test_split(np.arange(len(t)),test_size=.5,random_state=20261208,stratify=e);tr=np.sort(tr);te=np.sort(te);Z,alpha=calibrate(tr,te);rows=metrics(te,S[:,:,te,:],'half_split','frozen')+metrics(te,Z,'half_split','updated');assign=[dict(id=ids[i],design='half_split',fold='calibration' if i in set(tr) else 'evaluation') for i in range(len(t))];al=[dict(design='half_split',fold=0,**a) for a in alpha];oo=np.zeros_like(S)
for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261208).split(ids,e)):
 z,aa=calibrate(a,b);oo[:,:,b,:]=z;al.extend(dict(design='fivefold',fold=k,**v) for v in aa);assign.extend(dict(id=ids[i],design='fivefold',fold=k) for i in b)
rows+=metrics(np.arange(len(t)),S,'fivefold','frozen')+metrics(np.arange(len(t)),oo,'fivefold','updated');pd.DataFrame(rows).to_csv(ROOT/'B_horizon_metrics.csv',index=False);pd.DataFrame(al).to_csv(ROOT/'B_multipliers.csv',index=False);pd.DataFrame(assign).to_csv(ROOT/'B_split_manifest.csv',index=False)
summ=pd.DataFrame(rows).groupby(['design','stage','model'])[['brier','auc','predicted_risk','observed_ipcw_risk']].mean();summ.to_csv(ROOT/'B_summary.csv')
rng=np.random.default_rng(20261209);bs=[]
for _ in range(2000):
 j=rng.integers(0,len(te),len(te));W,C,_=ipcw(te[j]);b0=np.mean(W[None,None,:,:]*(C[None,None,:,:]-S[:,:,te[j],:])**2,axis=(1,2,3));b1=np.mean(W[None,None,:,:]*(C[None,None,:,:]-Z[:,:,j,:])**2,axis=(1,2,3));bs.append(np.stack([b0,b1]))
bs=np.array(bs);base=summ.loc[('half_split','frozen')].reindex(models).brier.to_numpy();upd=summ.loc[('half_split','updated')].reindex(models).brier.to_numpy();print(models);mi=models.index('mean');out=[]
for i,m in enumerate(models):
 for label,point,v in [('within_model_gain',base[i]-upd[i],bs[:,0,i]-bs[:,1,i]),('updated_mean_minus_comparator',upd[mi]-upd[i],bs[:,1,mi]-bs[:,1,i])]:
  lo,hi=np.quantile(v,[.025,.975]);out.append(dict(model=m,contrast=label,estimate=point,ci_low=lo,ci_high=hi))
pd.DataFrame(out).to_csv(ROOT/'B_bootstrap.csv',index=False);print(summ,pd.DataFrame(out),sep='\n')
