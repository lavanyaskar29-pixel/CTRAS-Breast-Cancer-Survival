# WP3: Mathematical analysis (synthetic only)

## Gaussian oracle and exact pairwise shrinkage threshold
Let the latent cohort coefficient be B_g=m+u_g, with iid u_g~N(0,tau^2). Independent unbiased cohort estimates are Bhat_g=B_g+e_g, e_g~N(0,v). The G source cohorts have equal precision and independent errors; the target coefficient B_* is an independent draw from the same population. For a centered unit-variance scalar predictor, coefficient squared error equals excess expected squared prediction loss (irreducible outcome noise cancels). Set Bhat=mean(Bhat_g), V=(tau^2+v)/G and Btilde=a Bhat for deterministic a. Then E(Bhat)=m, Var(Bhat)=V and Cov(Bhat,B_*)=0. Thus

R(a)=E[(a Bhat-B_*)^2]=(a-1)^2 m^2+a^2 V+tau^2.

Differentiating gives R'(a)=2(a-1)m^2+2aV and R''(a)=2(m^2+V)>0 except the trivial zero case. Hence a*=m^2/(m^2+V), in [0,1], and R(a)-R(a*)=(m^2+V)(a-a*)^2. When m=V=0 every a has equal risk. Target heterogeneity tau^2 is irreducible here. More heterogeneity increases estimation variance for fixed G and v, hence lowers the oracle retention factor for nonzero m; as G increases a* approaches 1 for nonzero m. This is classical quadratic-risk shrinkage, not a new survival theorem.

For fixed 0<=a_S<a_M<=1,

R(a_S)-R(a_M)=(a_S-a_M)[(a_S+a_M)(m^2+V)-2m^2].

Stronger shrinkage strictly wins iff V>m^2[2/(a_S+a_M)-1] (provided a_S+a_M>0); equality is a tie. With a_M=.85, a_S=.65, m=.5, v=.1, the threshold is V>1/12. The homogeneous and high-heterogeneity Gaussian simulations give known negative and positive controls. These are fixed coefficient retention factors, not the CTRAS weight formulas. A data-dependent retention factor generally requires a different expectation calculation; this result cannot establish dominance of CTRAS-S over CTRAS-M. Target population shift, correlated features, unequal information and model misspecification are outside these assumptions.

## Exact loss-based cross-fitting bridge in a linear surrogate
Use a unit-variance centered predictor X, independent centered outcome error, and held-out response Y=B_g X+epsilon. A common pilot coefficient c (fit on other cohorts) predicts cX, and ablation predicts 0. Define population removal loss utility U=E[Y^2-(Y-cX)^2|B_g,c]=2c B_g-c^2. This is NOT B_g^2, except if c=B_g. Given c, E(U|c)=2cm-c^2 and Var(U|c)=4c^2 tau^2. If c is the mean of G-1 independent cohort estimates then c~N(m,V_p), V_p=(tau^2+v)/(G-1), independent of the held-out coefficient. Consequently

E(U)=m^2-V_p;
Var(U)=4 tau^2 (m^2+V_p)+2 V_p^2.

Proof: apply total variance. E[Var(U|c)]=4 tau^2 E(c^2). The conditional mean 2cm-c^2=m^2-(c-m)^2 has variance 2V_p^2 by the centered Gaussian fourth moment. Thus small G or high tau can make expected held-out utility nonpositive even if individual cohorts have large coefficient magnitudes. In that regime both M and S clip expected utility at zero; in actual samples the clipped empirical mean may differ. If c=m (known common coefficient), E(U)=m^2 and SD(U)=2|m|tau exactly; for m!=0 the ratio SD/mean=2tau/|m|. This differs from the separate cohort-specific oracle-utility approximation U=B_g^2, for which E(U)=m^2+tau^2 and Var(U)=4m^2 tau^2+2tau^4. Both coincide approximately only in the small-relative-heterogeneity/precise-pilot limit. At m=0 the ratio approximation is undefined. The simulation of Gaussian loss moments uses independent pilot/holdout draws and verifies marginal moments, not the sampling distribution of the empirical cross-fitted mean or SD (LOCO pilot estimates overlap). Finite held-out samples and correlated predictors add further variation. In the survival model risk-set exposure and nonlinear log-hazard loss also change utility.

## Why this does not derive CTRAS-S
With q evidence coverage, b=max(0,mu), scale s>0, R_M=qb/(b+s), R_S=qb/(b+s+sigma), R_H=q max(0,mu-sigma)/(max(0,mu-sigma)+s). For b>0 and q>0, R_S/R_M=(b+s)/(b+s+sigma); R_S<=R_M pointwise. But normalized penalty w=(1+4(1-R))/mean(1+4(1-R)) depends on all feature-interval entries, so a lower score does not necessarily imply a higher normalized weight relative to another variant. When b=0, raw penalty is 5 for both, and the normalization denominator alone determines their relative weights. Since raw weights for S are elementwise >= M, normalized S weights at zero-b entries are <= M. There is no general coefficient retention ordering: multivariate coupling, time smoothing, mask augmentation and nonlinear fitting intervene.

The Gaussian oracle depends on (tau^2+v)/G. In the known-pilot scalar setting with m!=0, tau^2=SD(U)^2/(4m^2), so a*=m^2/[m^2+(SD(U)^2/(4m^2)+v)/G]. This uses squared loss SD scaled by signal and G, not linear sigma. CTRAS-S does not explicitly account for G in its heterogeneity term, and loss SD can increase with the magnitude of a stable-direction signal. Coverage and data-estimated scales are not a substitute for that oracle relationship. The exact bridge and counterexample explain why the frozen form is a plausible heuristic but not an oracle-optimal rule. No formula changes are proposed.

## Literature context and scope
Guan, Parmigiani & Patil, Merging versus Ensembling in Multi-Study Prediction: Theoretical Insight from Random Effects, arXiv:1905.07382 (https://arxiv.org/abs/1905.07382), examines heterogeneity-dependent transition points for merging versus ensembling in multi-study prediction; the scalar calculation here is not a claim to supersede it. Improving prediction of linear regression models by integrating external information from heterogeneous populations: James–Stein estimators (https://pmc.ncbi.nlm.nih.gov/articles/PMC11299067/) is relevant prior shrinkage theory in a different information-integration setting. Abstract-level comparison only in WP3; full-text novelty review remains pending. These derivations are self-contained under stated assumptions and are not claimed to be new theorems.
