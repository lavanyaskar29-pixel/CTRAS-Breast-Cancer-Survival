from base import *
from statsmodels.duration.hazard_regression import PHReg
import statsmodels
protocol={'architecture':'Fixed-setting, common centered encoder, natural availability, no artificial masking, constant coefficients, same L2 penalty 3 times archive uniform lambda, same five-year truncation and evaluation; no tuning','parity':'PHReg Breslow -loglike/n plus identical elastic net; zero-start library fit; thresholds coefficient and survival 1e-4, objective 1e-8, KKT 1e-5, archived prediction 1e-5'}
# protocol already supplied
with zipfile.ZipFile(ROOT/'Task2_Phase6_CTRAS_S_Results.zip') as z: sel=pd.read_csv(z.open('Task2_Phase6_Outputs/selected_parameters.csv')).query("model=='uniform'").set_index('outer')
with zipfile.ZipFile(ROOT/'Task2_WP1b_Stronger_Baseline_Results.zip') as z:
 cs=pd.read_csv(z.open('Task2_WP1_Baselines/selected_parameters.csv')).query("model=='elastic_net_cox'").set_index('outer'); old=pd.read_csv(z.open('Task2_WP1_Baselines/predictions.csv')).query("model=='elastic_net_cox'")
rows=[];pred=[];checks=[]
for g in sorted(df.Cohort.unique()):
 tr=df[df.Cohort!=g];te=df[df.Cohort==g];enc=Encoder().fit(tr,fs,nums);X,_=enc.transform(tr);Z,_=enc.transform(te);D,Y,*_=outcomes(tr);_,_,tt,ee=outcomes(te);t,e=trunc(tr);l=float(sel.loc[g,'lam'])*K
 b,kkt=coxfit(X,t,e,l,0.);a,B,di=fit(X,D,Y,enc,np.ones((len(fs),K)),lam=l,constant=True,mask=False,mol=mol)
 for model,S in [('cox_ridge_constant',breslow(t,e,X@b,Z@b)),('piecewise_constant',predict(Z,a,B))]:
  mm,ci=evaluate(tt,ee,S);rows.extend(dict(cohort=g,model=model,n=len(te),cindex=ci,penalty=l,**m) for m in mm);pred.extend(dict(patient_id=pid,cohort=g,model=model,S1=s[0],S3=s[1],S5=s[2]) for pid,s in zip(te['Patient ID'],S))
 print('Architecture',g,'done',flush=True)
H=pd.DataFrame(rows);H.to_csv(OUT/'architecture_horizons.csv',index=False);pd.DataFrame(pred).to_csv(OUT/'architecture_predictions.csv',index=False)
C=H.groupby(['cohort','model']).agg(brier=('brier','mean'),auc=('auc','mean'),cindex=('cindex','first'),n=('n','first')).reset_index();C.to_csv(OUT/'architecture_cohorts.csv',index=False);print(C.groupby('model')[['brier','auc','cindex']].mean(),flush=True)
