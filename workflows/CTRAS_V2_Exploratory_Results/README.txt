CTRAS V2 fixed-setting exploratory extension
============================================
The archived original smooth, matched mean-only and uniform models were reproduced.
Three revised variants were fitted under the same archived hyperparameters in each of seven outer cohorts (42 fits total).
No new hyperparameter tuning or Rotterdam fitting was performed. The previous stopping rule remains binding for the original study. Do not interpret these post-lock experiments as independent evidence.
Main finding: no V2 variant improves upon original smooth CTRAS on mean Brier. Combined V2-C marginally improves AUC/C-index, but those are secondary. Mean-only matched has lowest Brier among the six evaluated models. Missingness comparisons are limited to six masked survival model variants; no XGBoost, RSF or Elastic Net stress run. Fresh external validation and independent baseline comparison remain outstanding.
Use run_ctras_v2.py with the original Phase 2 and Phase 6 ZIPs (numpy, pandas, scipy, sklearn, threadpoolctl). Results are written to CTRAS_V2_Reproduced. Original archives are never modified. The packaged script is compiled; the underlying code was executed interactively, not rerun from the packaged script.
Cohort bootstrap is conditional on fixed predictions, based on only seven cohorts and does not represent full model-development uncertainty.
