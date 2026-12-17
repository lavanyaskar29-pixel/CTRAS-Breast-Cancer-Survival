# Task 2 — WP1a: fixed-setting paired architecture ablation

Executed using the original Phase 6 encoder, masks, event/exposure likelihood and evaluation functions on the frozen Phase 2 cohort. The original uniform-selected lambda and gamma are held fixed by outer fold; no new selection or CTRAS refit. The constant model uses an exact shared-coefficient constraint. Because the original constant branch averages interval penalties, lambda is multiplied by three to preserve the sum-of-intervals penalty of the varying model under equality.

## Equal-cohort means
                               brier       auc    cindex
model                                                   
uniform_constant_exact      0.111249  0.725421  0.714749
uniform_varying_reproduced  0.110982  0.718234  0.715254

## Patient-count weighted cohort means
                               brier       auc    cindex
model                                                   
uniform_constant_exact      0.117891  0.713648  0.691347
uniform_varying_reproduced  0.117650  0.713529  0.690378

Constant minus varying Brier: 0.000266987; varying lower in 6/7 cohorts. AUC favors constant on the equal-cohort summary; differences are descriptive, and the constant branch has not been independently tuned. No inference about the full Phase 2 versus Phase 6 gap or overall architecture superiority is justified.

Verification: 14 fits, all converged; maximum reproduced archived uniform prediction discrepancy 1.11e-16. Exact constant coefficients in all seven folds. The executed script verified 123 protected existing research files unchanged.

## Reproduce
Put Task2_Phase2_Survival_Baseline_Results.zip and Task2_Phase6_CTRAS_S_Results.zip in /mnt/data, /content or the working directory. Run architecture_ablation.py with Python, NumPy, pandas, SciPy, scikit-learn and threadpoolctl. The script writes only Task2_Final_Consolidation outputs. The two original archives are required, not duplicated here.

## Pending
The Elastic-net Cox and RSF dependency scikit-survival is unavailable in the current runtime (lifelines also absent). No substitutions or new baseline results are claimed. Full WP1 baseline comparison (including source-only ensemble and matched Cox architecture), WP2 calibration and uncertainty, WP3 positive-control theory/simulation, and WP4 external evaluation remain pending.
