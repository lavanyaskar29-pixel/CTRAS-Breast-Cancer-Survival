from base import *
from statsmodels.duration.hazard_regression import PHReg
import statsmodels
protocol={'architecture':'Fixed-setting, common centered encoder, natural availability, no artificial masking, constant coefficients, same L2 penalty 3 times archive uniform lambda, same five-year truncation and evaluation; no tuning','parity':'PHReg Breslow -loglike/n plus identical elastic net; zero-start library fit; thresholds coefficient and survival 1e-4, objective 1e-8, KKT 1e-5, archived prediction 1e-5'}
# original protocol preserved; supplementary likelihood implementation check
with zipfile.ZipFile(ROOT/'Task2_Phase6_CTRAS_S_Results.zip') as z: sel=pd.read_csv(z.open('Task2_Phase6_Outputs/selected_parameters.csv')).query("model=='uniform'").set_index('outer')
with zipfile.ZipFile(ROOT/'Task2_WP1b_Stronger_Baseline_Results.zip') as z:
 cs=pd.read_csv(z.open('Task2_WP1_Baselines/selected_parameters.csv')).query("model=='elastic_net_cox'").set_index('outer'); old=pd.read_csv(z.open('Task2_WP1_Baselines/predictions.csv')).query("model=='elastic_net_cox'")
checks=[]
for g in sorted(df.Cohort.unique()):
 tr=df[df.Cohort!=g];te=df[df.Cohort==g];p=Prep().fit(tr);X=p.transform(tr);Z=p.transform(te);t,e=trunc(tr);l,alpha=json.loads(cs.loc[g,'params']);b,kkt=coxfit(X,t,e,l,alpha);f=cox_factory(X,t,e)
 obj=lambda x:f(x)[0]+l*(alpha*np.abs(x).sum()+.5*(1-alpha)*(x@x))
 kk=lambda x:np.max(np.where(abs(x)>1e-7,abs(f(x)[1]+l*(1-alpha)*x+l*alpha*np.sign(x)),np.maximum(0,abs(f(x)[1]+l*(1-alpha)*x)-l*alpha)))
 S=breslow(t,e,X@b,Z@b);arch=old[old.cohort==g].set_index('patient_id').loc[te['Patient ID'],['S1','S3','S5']].to_numpy();sm=PHReg(t,X,status=e,ties='breslow');ld=abs(f(b)[0]+sm.loglike(b)/len(t));gd=np.max(abs(f(b)[1]+sm.score(b)/len(t)))
 # Independently evaluate statsmodels likelihood and score with a zero-start split-variable optimizer.
 pcols=X.shape[1];l1=l*alpha;l2=l*(1-alpha)
 def sm_obj(z):
  beta=z[:pcols]-z[pcols:];grad=-sm.score(beta)/len(t)+l2*beta
  return -sm.loglike(beta)/len(t)+.5*l2*(beta@beta)+l1*z.sum(),np.r_[grad+l1,-grad+l1]
 r=minimize(sm_obj,np.zeros(2*pcols),jac=True,bounds=[(0,None)]*(2*pcols),method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-8,'maxls':50});b2=r.x[:pcols]-r.x[pcols:];S2=breslow(t,e,X@b2,Z@b2)
 rec=dict(cohort=g,lambda_=l,l1_ratio=alpha,statsmodels=statsmodels.__version__,custom_kkt=kkt,reference_kkt=kk(b2),loglik_diff=ld,gradient_diff=gd,max_beta_diff=np.max(abs(b-b2)),objective_diff=abs(obj(b)-obj(b2)),max_survival_diff=np.max(abs(S-S2)),max_archive_diff=np.max(abs(S-arch)))
 rec['pass']=bool(rec['max_beta_diff']<1e-4 and rec['objective_diff']<1e-8 and rec['max_survival_diff']<1e-4 and rec['reference_kkt']<1e-5 and rec['max_archive_diff']<1e-5 and ld<1e-9 and gd<1e-9);checks.append(rec);pd.DataFrame(checks).to_csv(OUT/'elastic_net_likelihood_parity.csv',index=False);print('Parity',rec,flush=True)
assert all(sha(Path(k).read_bytes())==v for k,v in protected.items());print('Prior files unchanged',len(protected),flush=True)
