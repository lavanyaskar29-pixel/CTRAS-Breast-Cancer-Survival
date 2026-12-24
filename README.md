# CTRAS: Cohort and Temporal Reliability-Adaptive Survival Learning

Research code and aggregate numerical material for the manuscript **Reliability-adaptive survival learning for breast cancer recurrence: a multi-cohort study of predictive utility and transportability**, S. Lavanya and S. Manoj Kumar.

**Version 1.0.0 — research reproducibility archive.** This collection preserves the archived analysis code for the reported studies. It is not a clinically validated tool or a claim of consistent superiority. The original primary analysis and subsequent exploratory analyses are intentionally distinguished. The primary prespecified improvement threshold was not met; later gains and external transportability were mixed.

## Contents

- `notebooks/`: original Colab analysis notebooks, without cell outputs.
- `workflows/`: archived Python scripts, configurations and stage-specific model implementations (kept separate because the protocols differ).
- `results/aggregate/`: numerical annex, aggregate metrics and mathematical/novelty notes, organized by original supplementary section.
- `environments/`: recorded dependency configuration and installation guidance.
- `DATA_ACCESS.md`: dataset and restricted-input information.
- `REPRODUCIBILITY.md`: workflow sequence, input dependencies and limits.
- `SOURCE_MANIFEST.csv`: provenance and SHA-256 hashes for copied source material.
- `MANIFEST.sha256`: integrity hashes for all files other than itself.
- `LICENSE` and `LICENSING.md`: reuse terms and scope.

## Quick start

Review the data access and reproduction instructions first. Use a separate, local working copy of the code and stage-specific environments. Original notebooks were designed for Colab; the Python runners often expect inputs alongside the script or in the original archive layout. Do not change data, endpoints, folds, or tuning settings merely to make a runner execute.

No participant-level data, predictions, patient-level split manifest, model binary, or nested input archive is included in this package. All clinical reruns require the legitimate original datasets and/or archived intermediate outputs obtained separately through the authors' approved access arrangements. The package has undergone static syntax, structure and integrity checks, not a fresh end-to-end clinical rerun.

## Citation and intended use

Manuscript in preparation. Cite the versioned software archive separately from the manuscript:

S. Lavanya and S. Manoj Kumar (2026). *CTRAS: Cohort and Temporal Reliability-Adaptive Survival Learning for Breast Cancer Recurrence*, version 1.0.0. Zenodo. DOI: [10.5281/zenodo.25557422](https://doi.org/10.5281/zenodo.25557422). The DOI is registered upon publication of the deposit.

This is research software and is not intended to support clinical decisions. The authors' software is provided under the MIT License; author-owned aggregate numerical results and standalone documentation are provided under CC BY 4.0. See [LICENSING.md](LICENSING.md) for the specific scope and exclusions. The license does not grant access to or redistribution permission for the underlying patient datasets.
