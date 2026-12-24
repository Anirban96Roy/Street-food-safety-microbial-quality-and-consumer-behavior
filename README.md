# Street Food Safety in Kushtia, Bangladesh

## Status and scope

**Repository release candidate (v0.1.0, not yet published).** This repository organizes the original study's paper-level data and the subsequent exploratory consumer-behaviour/food-monitoring analysis. It is intended to support reproducibility of the manuscript, not to publish unapproved participant records or claim validated prediction of food-related illness.

The original field and laboratory study was conducted by Shaown Ahmed and Rinky Rani Saha, with Anirban Roy contributing to computational analysis, statistical validation, data visualization, and reproducibility. Final authorship, contributor roles, data ownership, sharing permissions, and citation or DOI details must be confirmed by the research team before public release.

Primary cohort: 136 consumers. All 144 responses were used only as an overlapping sensitivity cohort. Six food samples (one per food type), four vendors, eight selected bacterial isolates. See the limitations in docs/DATA_DICTIONARY.md.

## Repository order

| Folder | Contents |
|---|---|
| data/01_laboratory | Main manuscript Tables 1–3: reported TVC, isolate observations, antimicrobial disc results; numeric/long-format derivatives |
| data/02_vendor_hygiene | Main manuscript Table 4: coded vendors, hygiene checklist, selected interview responses |
| data/03_consumer_survey | Table 5 aggregate responses and Table S2 paired cross-tabulations; no individual response rows |
| results/01_clustering | Existing clustering publication and audit tables, including corrected multiplicity adjustment |
| results/02_computational_analysis | Actual executed awareness–practice, association, rules, ML diagnostics and food-priority tables for 136 and 144 cohorts; analysis metadata and run log |
| figures/01_original_study | Manuscript figure 1 and figure 3 (PNG and PDF) |
| figures/02_clustering | Original clustering publication plots |
| figures/03_computational_analysis | Added figure 4, model diagnostics, association and ranking plots |
| code/01_clustering | Original clustering validation scripts and publication reconstruction/adjustment code |
| code/02_computational_analysis | Secondary analysis, plotting code and Kaggle-ready notebook |
| docs | Data dictionary, provenance, release/citation guidance and file manifest |
| private_inputs | Empty placeholder; actual restricted data are distributed separately, never uploaded as part of this repository |

## Findings from the secondary analysis

65 of 102 respondents (63.7%) rating hygiene very important did not always check cleanliness. No behavioural association or rule survived multiple-testing adjustment. Nested cross-validation yielded AUROC 0.424 for logistic regression, 0.479 for random forest and 0.500 for a dummy baseline. Fuchka ranked first in the reference equal-weight food-monitoring scenario and 81.4% of conditional respondent-bootstrap resamples. The ranking is exploratory and depends on recorded sample counts and selected weights, not on disease risk or measured consumption.

## Reproduce the new computational analysis

Use Python 3.12 and the dependencies in requirements.txt. Request the authorized 144-record consumer response CSV from the original researchers. Place it in private_inputs/consumer_responses.csv. Do not commit it.

    python -m pip install -r requirements.txt
    python code/02_computational_analysis/analysis.py --data private_inputs/consumer_responses.csv --out local_outputs/computational
    python code/02_computational_analysis/plots.py local_outputs/computational

The included Kaggle notebook uses the prior Kaggle input path; adjust DATA_FILE if required. All results already included were generated using the exact recorded input, with the original cohort filtered by the cohort column. ML performance was poor; the code intentionally retains negative results.

See code/01_clustering/README.md for the earlier clustering workflow. It uses a separate private input and writes respondent-level assignments locally; those outputs must remain restricted. The earlier computational work is not presented as a new result.

## Release checklist (must complete before making public)

- Confirm permission from the original investigators and supervisor(s), institutional ethics/consent documentation, and authority to share the selected data.
- Review disclosure risk of the small four-vendor coded tables and small subgroup counts. Even coded or aggregate data can be identifying in context. Remove or suppress any output the team's ethics/data steward does not approve.
- Do not add participant-level CSVs, vendor demographic interview records, raw notebook outputs, original photographs, manuscripts under review, or credentials to a public repository.
- Confirm final citation authors, affiliations, approved license, and release tag. The citation template is not a final author list.
- If approved, create a release with tag v1.0.0 and cite its immutable release URL; if you subsequently archive the release in a DOI-minting archive, cite that DOI. Do not claim a DOI or public access before deposit.

No license is assigned here: the study team must approve terms for data and code. The repository has not been connected to or uploaded to GitHub.

