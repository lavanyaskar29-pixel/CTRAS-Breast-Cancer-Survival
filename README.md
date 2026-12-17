# CTRAS: Cohort and Temporal Reliability-Adaptive Survival Learning

Research code and aggregate numerical material for the manuscript **Reliability-adaptive survival learning for breast cancer recurrence: a multi-cohort study of predictive utility and transportability**, S. Lavanya and S. Manoj Kumar.

**Status: private verification candidate.** This collection preserves the archived analysis code for the reported studies. It is not a clinically validated tool or a claim of consistent superiority. The original primary analysis and subsequent exploratory analyses are intentionally distinguished. The primary prespecified improvement threshold was not met; later gains and external transportability were mixed.

## Contents

- `notebooks/`: original Colab analysis notebooks, without cell outputs.
- `workflows/`: archived Python scripts, configurations and stage-specific model implementations (kept separate because the protocols differ).
- `results/aggregate/`: numerical annex, aggregate metrics and mathematical/novelty notes, organized by original supplementary section.
- `environments/`: recorded dependency configuration and installation guidance.
- `DATA_ACCESS.md`: dataset and restricted-input information.
- `REPRODUCIBILITY.md`: workflow sequence, input dependencies and limits.
- `SOURCE_MANIFEST.csv`: provenance and SHA-256 hashes for copied source material.
- `MANIFEST.sha256`: integrity hashes for all files other than itself.

## Quick start

Review the data access and reproduction instructions first. Use a separate, local working copy of the code and stage-specific environments. Original notebooks were designed for Colab; the Python runners often expect inputs alongside the script or in the original archive layout. Do not change data, endpoints, folds, or tuning settings merely to make a runner execute.

No participant-level data, predictions, patient-level split manifest, model binary, or nested input archive is included in this package. All clinical reruns require the legitimate original datasets and/or archived intermediate outputs obtained separately through the authors' approved access arrangements. The package has undergone static syntax, structure and integrity checks, not a fresh end-to-end clinical rerun.

## Citation and intended use

Manuscript in preparation; no publication DOI or release DOI is assigned here. Use for research verification only; not intended to support clinical decisions. Keep this repository private until the authors confirm data-sharing, code-sharing, third-party terms, and manuscript/repository consistency. No license is assigned by this candidate.
