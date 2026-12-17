# Data access and boundaries

The study uses METABRIC (development/internal-external assessment), Rotterdam (external evaluation) and the German Breast Cancer Study (GBCS; external evaluation and separate model updating). Obtain data from their legitimate original providers and follow applicable access terms. The original exports, endpoint harmonization and selection criteria must match those documented in the manuscript and archival protocols.

- METABRIC: cBioPortal study data; reproduce the exact source export and the seven cohort groups used in the archived analysis.
- Rotterdam and GBCS: use the study-specific source files and data dictionaries described in the archived protocol and manuscript. Verify the required variable units, endpoint definition, censoring conventions and matching to the original audit.
- The frozen METABRIC cohort, individual predicted risks, split manifests, patient-level inputs/outputs, serialized fitted models and nested input archives are intentionally excluded. Do not upload them to GitHub.
- Original intermediate archives used by later scripts contain participant-level materials; regenerate them locally or request them through the authors' approved arrangements. They are not repository dependencies available for public download.
- The aggregate numerical annex is preserved as a review candidate. Check whether its small-cell counts and cohort-level information are permissible before making the repository public.
- For the Rotterdam and GBCS analyses, target cohort outcomes must not be used to fit frozen source predictions. Target adaptation is separate and explicitly identified in the manuscript.

The repository does not itself grant access to data, certify consent, or override dataset-specific redistribution restrictions.
