# Task C — Structured public-literature novelty assessment (8 December 2026)

## Scope and status
This extends the earlier focused review. It is a reproducibly documented public web search, not a systematic review, a patent clearance opinion, or proof of priority. Public publisher/PubMed/IEEE Xplore/arXiv indexed results were sought; direct Scopus, Web of Science, Google Scholar and subscription database result exports were not available. Google Patents domain search was attempted but no relevant patent result was verified; this is not a patent clearance. Search engines truncate results and their ranking changes; no exhaustive counts, deduplication flow or dual-reviewer screening are claimed. Screening was based on visible titles/abstracts and accessible descriptions, not a full-text comparison of all papers. Search reporting follows relevant PRISMA-S ideas but is not PRISMA-S compliant as a complete review.

## Queries actually submitted (public web search, 2026-12-08)
1. survival prediction adaptive ridge regularization feature importance cross validation feature ablation penalty multi cohort survival prediction missing predictors
2. survival model recalibration baseline cumulative hazard external validation calibration slope IPCW Brier model updating
3. feature importance based regularization ridge ablation loss adaptive penalties cross domain generalization missing feature survival model
4. adaptive group ridge regression co-data van de Wiel 2016 adaptive lasso Cox Zhang Lu 2007
5. cross study validation Bernau breast cancer survival 2014 cross study prediction
6. feature importance guided regularization ridge feature importance penalty permutation importance feature weighted regularization
7. missing modality survival prediction modality dropout structured missingness breast cancer survival
8. PRISMA-S reporting literature searches systematic reviews Rethlefsen 2021
9. ("feature importance" OR "permutation importance" OR "ablation") ("adaptive ridge" OR "weighted ridge" OR "regularization weights") prediction penalty
10. survival regression "co-data" adaptive ridge Cox van Nee ecpc regularization
11. multi study survival prediction adaptive regularization study heterogeneity hierarchical integration survival data multiple studies
12. site:patents.google.com survival prediction adaptive regularization missing features feature importance penalty
13. site:pubmed.ncbi.nlm.nih.gov survival prediction adaptive penalty cross cohort ablation reliability regularization
14. site:arxiv.org survival prediction feature reliability adaptive regularization cross cohort missing features
15. site:patents.google.com "survival prediction" "regularization" missing modality
16. site:ieeexplore.ieee.org survival prediction feature reliability adaptive regularization missing modality
17. site:pubmed.ncbi.nlm.nih.gov survival model feature importance weighted penalty cross-validation ridge

Include methodological work concerning survival prediction, adaptive penalties, cross-study generalization, feature-level predictive utility or missing inputs; include foundational work outside survival when methodologically relevant. Exclude application-only risk predictors without relevant methodological details, and clinical tumour ablation papers that do not concern feature masking. Search results were selectively screened; no fabricated retrieval counts.

## Closest identified work (not an exhaustive corpus)
| Work / stable URL | Relevant overlap | Distinction to be tested with full text and head-to-head comparisons |
|---|---|---|
| Zhang & Lu, Adaptive Lasso for Cox's proportional hazards model (2007), https://doi.org/10.1093/biomet/asm037 | Weighted penalties for survival regression | L1 adaptive coefficient selection vs CTRAS fixed feature-time L2 weights from cohort ablation utility |
| Van de Wiel et al., Better prediction by use of co-data (2016), https://doi.org/10.1002/sim.6732 | Adaptive group-specific ridge penalties | Empirical-Bayes co-data penalties vs held-cohort predictive loss and coverage mapping |
| Van Nee et al., ecpc (2023), https://pmc.ncbi.nlm.nih.gov/articles/PMC10134536/ | Adaptive variable-specific ridge penalties in Cox regression, continuous co-data | Particularly close; compare loss-derived co-data and interval-specific masking, not adaptive ridge itself |
| Cox models with dynamic ridge penalties on time-varying effects (2013), https://doi.org/10.1002/sim.5921 | Time-varying survival effects and ridge | CTRAS uses feature-by-time held-cohort ablation-derived shrinkage |
| Regularized parametric survival modeling (2023), https://doi.org/10.1002/bimj.202200319 | Flexible hazard models, parameter-specific penalties, convexity | CTRAS-specific mapping from cross-fitted loss to penalties; convexity is established mathematics |
| Bernau et al., Cross-study validation (2014), https://pubmed.ncbi.nlm.nih.gov/24931973/ | Cross-study evaluation including breast cancer survival | CTRAS uses cross-fitting to construct weights, not merely evaluate models |
| Integration of Survival Data from Multiple Studies, https://academic.oup.com/biometrics/article/78/4/1365/7460089 | Hierarchical shrinkage and cross-study heterogeneity | Study-specific coefficients versus a shared model with feature-time reliability weights |
| Assessing variable importance in survival analysis using machine learning, https://pubmed.ncbi.nlm.nih.gov/40103753/ | Survival-specific model-agnostic subset importance | Importance used as input to fixed regularizer rather than just a reported estimand |
| MultiSurv (2021), https://www.nature.com/articles/s41598-021-92799-4 | Modality dropout for cancer survival prediction | Structured block masking is not novel; CTRAS combines it with a loss-derived ridge penalty |
| A cancer-type-aware framework for robust multimodal survival prediction under missing modalities (2026), https://pmc.ncbi.nlm.nih.gov/articles/PMC13006980/ | Structured modality dropout and adaptive fusion | CTRAS uses shared piecewise exponential hazards and explicit feature-time penalty mapping |
| SHIFT (2026 preprint), https://arxiv.org/abs/2607.07725 | Structural cross-cohort missing genomic predictors, survival transport | Transformer-based missing-aware prediction vs fixed weighted regularized parametric survival objective; recent relevant comparator, preprint status |
| EsurvFusion, https://ieeexplore.ieee.org/abstract/document/11214415 | Modality reliability and survival fusion | Evidence fusion vs held-cohort feature-time utility penalty |

## Defensible contribution statement
We propose and evaluate a particular coverage-adjusted mapping of cross-fitted, held-cohort feature-block ablation likelihood losses to normalized feature-by-interval ridge weights, in a temporally regularized piecewise exponential model trained under structured predictor masking. The exact combined mapping was not identified in the inspected public search results. This is a provisional methodological distinction, not proof of first publication, independent superiority, or patentability. Closest competitors (especially ecpc, dynamic ridge and SHIFT) have not been directly benchmarked. Individual concepts are established. The all-null simulation and real-data comparisons show that the mapping is not universally advantageous.

## Further reproducible database searches (not executed)
Export all results from Scopus, Web of Science, IEEE Xplore, PubMed and arXiv; adapt search syntax to each database, for example (survival OR time-to-event OR hazard) AND (adaptive ridge OR weighted regularization OR feature importance OR co-data) AND (cross-cohort OR cross-study OR missing modality OR ablation). Also search individual components without the last conjunct; citation-chain the closest studies; deduplicate DOI/title; independently screen and document exclusions. Record actual query dates, counts, reviewer decisions, exact formulas and code. PRISMA-S guidance: https://doi.org/10.1186/s13643-020-01542-z. No exhaustive originality certification is possible from current searches.
