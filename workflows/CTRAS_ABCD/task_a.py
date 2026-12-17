from model_core import *
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score
from zipfile import ZipFile
ROOT=Path(__file__).parent;BASE=ROOT.parent
with ZipFile(BASE/'Task2_Phase6_CTRAS_S_Results.zip') as z:
 p=pd.read_csv(z.open('Task2_Phase6_Outputs/pilot_evidence.csv'))
archived=pd.read_csv(BASE/'CTRAS_Adaptive_Ablation/reliability.csv');df=pd.read_csv(BASE/'CTRAS_Final_Mechanism_Checks/frozen_cohort.csv');mf=pd.read_csv(BASE/'CTRAS_Final_Mechanism_Checks/feature_manifest.csv');fs=mf.feature.tolist();mol=mf.query("group=='molecular'").feature.tolist();num=['Age at Diagnosis','Tumor Size','Neoplasm Histologic Grade','Tumor Stage','Lymph nodes examined positive','Mutation Count'];idx=pd.MultiIndex.from_product([fs,[1,2,3]],names=['feature','interval'])
def agg(x,ng):
 a=x[x.valid].groupby(['feature','interval']).u.agg(['count','mean','std']).reindex(idx);s=x[x.valid].groupby('interval').u.apply(lambda v:max(.0001,np.median(abs(v))));a['scale']=[s.get(k,.0001) for f,k in idx];b=a['mean'].clip(lower=0).fillna(0);a['R']=np.where(a['count']>=2,a['count']/ng*b/(b+a.scale),0.);return a
rows=[];blocks=[];stability=[]
for g,x in p.groupby('outer'):
 orig=agg(x,6);ref=archived.query('outer==@g').set_index(['feature','interval']).reindex(idx).mean_only;assert np.max(abs(orig.R-ref))<1e-10
 for f,k in idx:
  y=x[(x.feature==f)&(x.interval==k)&x.valid].u;blocks.append(dict(outer=g,feature=f,interval=k,n=len(y),positive=int((y>0).sum()),negative=int((y<0).sum()),R=orig.loc[(f,k),'R'],mean=orig.loc[(f,k),'mean'],sd=orig.loc[(f,k),'std']))
 for h in sorted(x.pilot_holdout.unique()):
  a=agg(x[x.pilot_holdout!=h],5);top=set(orig.R.sort_values(ascending=False,kind='stable').index[:5]);new=set(a.R.sort_values(ascending=False,kind='stable').index[:5]);rows.append(dict(outer=g,omitted_pilot=h,spearman=spearmanr(orig.R,a.R).statistic,mean_abs_change=abs(orig.R-a.R).mean(),max_abs_change=abs(orig.R-a.R).max(),top5_jaccard=len(top&new)/len(top|new)))
  for (f,k),v in a.R.items():stability.append(dict(outer=g,omitted_pilot=h,feature=f,interval=k,R=v,R_full=orig.loc[(f,k),'R']))
pd.DataFrame(rows).to_csv(ROOT/'A_jackknife.csv',index=False);pd.DataFrame(blocks).to_csv(ROOT/'A_pilot_support.csv',index=False);pd.DataFrame(stability).to_csv(ROOT/'A_block_stability.csv',index=False)
pairs=[('Age at Diagnosis','Inferred Menopausal State'),('Tumor Size','Tumor Stage'),('Lymph nodes examined positive','Tumor Stage'),('ER Status','PR Status'),('HER2 Status','HER2 status measured by SNP6'),('Pam50 + Claudin-low subtype','3-Gene classifier subtype'),('Pam50 + Claudin-low subtype','Integrative Cluster')]
assoc=[]
for f,h in pairs:
 d=df[[f,h]].dropna();a=[]
 for c in [f,h]:
  v=d[c];a.append(pd.qcut(v,4,duplicates='drop').astype(str) if c in ['Age at Diagnosis','Tumor Size','Lymph nodes examined positive'] else v.astype(str))
 assoc.append(dict(feature1=f,feature2=h,n=len(d),NMI=normalized_mutual_info_score(*a)))
pd.DataFrame(assoc).to_csv(ROOT/'A_association.csv',index=False)
joint=[]
for g in sorted(df.Cohort.unique()):
 tr=df[df.Cohort!=g];te=df[df.Cohort==g];enc=Encoder().fit(tr,fs,num);X=enc.transform(tr)[0];Z,M=enc.transform(te);D,Y,*_=outcomes(tr);A,E,*_=outcomes(te);a,B,_=fit(X,D,Y,enc,np.ones((len(fs),3)),lam=.1,gam=.1,mol=mol);eta=Z@B+a;full=A*np.exp(eta)-E*eta
 for f,h in pairs:
  i,j=fs.index(f),fs.index(h);b,c=enc.blocks[i],enc.blocks[j];d1=Z[:,b]@B[b];d2=Z[:,c]@B[c];loss=lambda x:A*np.exp(x)-E*x-full
  L1,L2,L12=loss(eta-d1),loss(eta-d2),loss(eta-d1-d2)
  for k in range(3):
   m=M[:,i]&M[:,j]&(A[:,k]>0);n=int(m.sum());e=int(E[m,k].sum());valid=n>=20 and e>=3 and enc.learn[i] and enc.learn[j];v=[float(L[m,k].mean()) if valid else np.nan for L in [L1,L2,L12]];joint.append(dict(cohort=g,feature1=f,feature2=h,interval=k+1,n=n,events=e,valid=valid,u1=v[0],u2=v[1],u12=v[2],nonadditivity=v[2]-v[0]-v[1]))
pd.DataFrame(joint).to_csv(ROOT/'A_joint_ablation.csv',index=False);jj=pd.DataFrame(joint).query('valid').groupby(['feature1','feature2']).agg(n_cells=('u12','size'),u1=('u1','mean'),u2=('u2','mean'),u12=('u12','mean'),nonadditivity=('nonadditivity','mean'));jj.to_csv(ROOT/'A_joint_summary.csv');print(pd.DataFrame(rows).describe(),pd.DataFrame(blocks).describe(),jj,sep='\n')
