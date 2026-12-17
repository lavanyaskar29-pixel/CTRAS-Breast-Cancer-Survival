# Reproduction sequence

The code is an archive of the original, stage-specific implementations, with a provenance inventory. Do not conflate original locked analysis, post-lock exploratory work, and target-specific updating.

| Stage | Entry point | Required local material / notes |
|---|---|---|
| METABRIC data audit and baseline | `notebooks/Task2_Phase1_METABRIC_Audit.ipynb`, `Task2_Phase2_Survival_Baselines.ipynb` | Original METABRIC export and harmonized inputs; preserve the archived field names, endpoint and eligibility rules. |
| Original CTRAS-S | `notebooks/Task2_Phase6_CTRAS_S_Controlled_Refinement.ipynb` | Original Phase 2 results archive; preserves nested cohort evaluation. |
| Endpoint audits | `notebooks/Task2_Phase7_Endpoint_Ambiguity_Audit.ipynb`, `Task2_Phase8B_Endpoint_and_Novelty_Audit.ipynb` | Phase 2 and Phase 6 results, relevant original candidate dataset files. |
| Baselines, architecture, calibration | `notebooks/Task2_WP1b_Stronger_Baselines.ipynb`, `Task2_WP2_Statistical_and_Calibration_Assessment.ipynb`; `workflows/Task2_Final_Consolidation/architecture_ablation.py`; `workflows/Task2_Final_Verification/` | Phase 2, Phase 6, stronger baseline results archives. |
| Theory and simulation | `notebooks/Task2_WP3_Mathematical_Theory_and_Simulation.ipynb`; `workflows/Task2_WP3_Theory_Simulation/run_wp3.py` | Archived Phase 6 results required for reproduction/parity checks; consult protocol. |
| Frozen Rotterdam | `notebooks/Task2_WP4_Frozen_Rotterdam_External_Evaluation.ipynb`; `workflows/Task2_WP4_Rotterdam/run_wp4.py` | Phase 2 and Phase 6 archives; original Rotterdam file. |
| Delayed RSF comparator | `notebooks/Task2_RSF_Colab_Ready.ipynb` | Original RSF input archive/predecessor results; see archived locked addendum. |
| Exploratory signed-anchor and initial stress | `workflows/CTRAS_V2_Exploratory_Results/run_ctras_v2.py`; `workflows/CTRAS_Mod3_Results/run_mod3.py`; `CTRAS_RSF_Mod3/run_rsf_mod3.py` and RSF notebook | Stage-specific archives and frozen data; inspect script arguments and fixed input locations. |
| Matched predictor masking | `workflows/CTRAS_Matched_Masking/run_matched.py` | Place matching original frozen cohort and any missing stage inputs alongside script. |
| Reliability ablation and shuffled profiles | `workflows/CTRAS_Adaptive_Ablation/run_ablation.py` | Place original frozen cohort and `archived_matched.zip` alongside script. |
| Final mechanism checks | `workflows/CTRAS_Final_Mechanism_Checks/run_checks.py` | Original frozen cohort alongside script; protocol controls tuning and simulations. |
| Frozen GBCS | `workflows/CTRAS_GBCS_External/freeze_source.py`, `run_external.py` | Original frozen source cohort; fit frozen source model locally; original target input files under `target/` and audited source/target configuration. |
| Tasks A–D | `workflows/CTRAS_ABCD/task_a.py`, `task_b.py`, mathematical and literature notes | Original `Task2_Phase6_CTRAS_S_Results.zip`, frozen cohort in sibling `CTRAS_Final_Mechanism_Checks/`, original `CTRAS_GBCS_External_Results.zip` in `workflows/`; aggregate reliability config already included. |

## Execution

1. Work locally (or in an approved private Colab session). Create separate environments for original local and RSF Colab stages. See `environments/README.md` and archived environment/protocol records.
2. Place the appropriately authorized inputs using each notebook's expected file names and paths. Some notebooks prompt for uploads; scripts may reference `/content`, current working directory, sibling stages, or original archived file names.
3. Execute the stages in their recorded order; save outputs in a local, non-public working copy. An input filename alone does not establish identity. Compare hashes where archived hashes are supplied.
4. Check aggregate results against `results/aggregate/`. Preserve the original comparison and sensitivity analysis definitions. Differences may result from dependency versions, input versions or method settings and should be investigated before reporting.
5. Never upload participant-level outputs or intermediate archives.

### Verification limitations

Original files were recovered from archived experiment material; scripts and notebook cell sources are retained, not refactored into an end-to-end command. Archive reconstruction, exact upstream data access, runtime compatibility and full numerical replication still need author verification. This package does not include every original intermediate artifact. Recorded environment versions are not a guarantee that one environment can execute all stages. No fresh patient-level performance claims are made.
