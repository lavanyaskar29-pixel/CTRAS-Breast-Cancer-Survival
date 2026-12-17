# Task D — Mathematical properties of frozen CTRAS-M

These derivations describe the implemented mean-only variant, not a new algorithm, not an assertion of mathematical novelty for generic ridge/convexity, and not a proof of better clinical prediction. For block j and interval k, the eligible held-cohort ablation loss is u_cjk, the mean is mu_jk, coverage q_jk = eligible cohort count / available pilot cohort count, b_jk=max(0,mu_jk), s_k=max(10^-4, median absolute eligible utility within interval). With fewer than two eligible cohorts set R=0. Otherwise R=q b/(b+s). Let N=pK, v_i=1+rho(1-R_i), w_i=N v_i/sum_l v_l; rho>=0. The implemented normalization is across feature-block/time cells, not one-hot columns. The block weight is then expanded to each encoded coefficient in that block. Fixed weights, masks and encoding are assumed during final optimization.

## Proposition 1: boundedness and monotonicity of reliability
With 0<=q<=1, b>=0 and s>0, 0<=b/(b+s)<1, hence 0<=R<=q<=1. For supported cells with b>0 and q,s held fixed, dR/db=q s/(b+s)^2>=0; for mu<0 the derivative is zero. At mu=0 the mapping is continuous but generally not differentiable. At fixed support and scale, |R(mu)-R(mu')| <= q/s |mu-mu'| because positive-part is 1-Lipschitz and the rational mapping has derivative bounded by q/s. This bound does not cover jumps when coverage or eligibility changes. The mean-only map does not explicitly discount variance.

## Proposition 2: bounded normalized penalty weights
Since 1<=v_i<=1+rho, the mean of v is in the same interval. Thus 1/(1+rho)<=w_i<=1+rho, w_i>0, sum_i w_i=N. For rho=4 these conservative bounds are 0.2 to 5. They do not imply equal total expanded coefficient penalty when blocks have different dimensions. The ratio w_i/w_l=v_i/v_l, so R_i>R_l implies w_i<w_l for rho>0. At fixed other reliabilities, d w_i/d R_i= -N rho (sum_l v_l-v_i)/(sum_l v_l)^2 <=0, strictly negative when rho>0 and N>1. Other weights increase with R_i through the normalization; the normalized penalties are coupled. Smaller penalty does not guarantee a larger fitted coefficient under dependence.

## Proposition 3: uniform model as a special case
When rho=0, all v_i=1 and w_i=1. Also if all reliabilities equal, all v_i are equal and w_i=1. Under identical masks, encodings, likelihood and lambda/gamma, this is exactly the uniform masked objective. This is a nesting property, not a guarantee of improved generalization.

## Proposition 4: strict convexity and unique global minimizer of the final fit
For mask-expanded observation r and interval k, let eta_rk=a_k+z_r^T beta_k, exposure D_rk>=0, event indicator Y_rk, and nonnegative mask/sample weight omega_r. The implemented objective is

J = sum_rk omega_r [D_rk exp(eta_rk)-Y_rk eta_rk]
  + (lambda/2) sum_jk w_jk ||beta_jk||^2
  + (gamma/2) sum_j,k<K ||beta_j,k+1-beta_jk||^2
  + (epsilon/2) sum_k a_k^2.

The likelihood Hessian is a sum of omega_r D_rk exp(eta_rk) h_rk h_rk^T, positive semidefinite, where h_rk is the augmented design vector in parameter coordinates. Temporal difference penalty Hessian is gamma L^T L, positive semidefinite for gamma>=0. The remaining quadratic Hessian is diagonal with intercept entries epsilon>0 and coefficient entries lambda*w_jk>0 when lambda>0. Therefore for any nonzero vector d, d^T Hess(J) d >= m ||d||^2>0 where m=min(epsilon,lambda min_i w_i). Strong convexity plus the resulting quadratic lower bound implies coercivity and a unique global minimizer for the finite encoded data. In the code epsilon=10^-6. This statement is conditional on fixed reliability, masks and hyperparameters; it is not a proof that hyperparameter selection or the full two-stage pipeline is convex. Numerical optimizer success is separate from the theorem.

## Proposition 5: valid survival curves and recalibration
For interval-specific hazard exp(eta_k)>0 and interval width Delta_k>0, H(t_k)=sum_{l<=k} Delta_l exp(eta_l) is nondecreasing and nonnegative. S(t_k)=exp(-H(t_k)) is in (0,1] and nonincreasing (up to floating-point underflow). For alpha>0, S_new=S^alpha=exp(-alpha H) preserves these properties and each horizon's risk ranking when the same alpha is applied to every patient. Across different cross-fitting folds, different alpha values can change pooled rankings. This adjustment changes calibration, not within-fold discrimination. It is conventional model updating, not CTRAS novelty.

## Proposition 6: exact joint-ablation nonadditivity identity
For two encoded feature blocks contributing d1,d2 to eta, define ell(eta)=D exp(eta)-Y eta. Let u1=ell(eta-d1)-ell(eta), u2=ell(eta-d2)-ell(eta), and u12=ell(eta-d1-d2)-ell(eta). Direct expansion gives
u12-u1-u2 = D exp(eta) (exp(-d1)-1)(exp(-d2)-1).
The event-linear terms cancel. The sign can be positive or negative; same-sign contributions imply nonnegative difference for an individual row, opposite signs nonpositive. Thus empirical joint ablation nonadditivity need not establish statistical interaction, redundancy, or correlation. The identity motivates caution when interpreting single-block utility as intrinsic reliability.

## Proposition 7: conditional risk rationale, not a survival superiority theorem
Consider a local illustrative orthogonal Gaussian surrogate z_j=theta_j+e_j, E e_j=0, Var(e_j)=sigma^2. Minimize (z_j-beta_j)^2/2+a_j beta_j^2/2; beta_hat=z_j/(1+a_j). Its mean-squared parameter error is r(a)=(a^2 theta_j^2+sigma^2)/(1+a)^2; derivative r'(a)=2(a theta_j^2-sigma^2)/(1+a)^3. For nonzero theta_j the minimum is a*=sigma^2/theta_j^2. For null theta_j, r is decreasing for finite a. A suitable adaptive allocation can reduce risk relative to common a if the sum of component risks is smaller. A misestimated reliability allocation can increase risk; for example, an overly small penalty for noise increases variance. This illustrates why better signal-specific weighting can help but does not prove that CTRAS R estimates recover a*, nor does it transfer directly to censored, correlated, nonorthogonal survival data or IPCW Brier risk. No claim of unconditional predictive dominance is made.
