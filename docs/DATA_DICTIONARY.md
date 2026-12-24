# Data dictionary and interpretation

## Original paper-level data

**Unit of observation:** six individual sampled food items, one per category. Vendor codes V1–V4 link food samples to the four source outlets; this does not imply simultaneous observation or consumer exposure.

- Table_1_food_counts.csv: food, coded vendor, reported hygiene percentage, recorded TVC (CFU/g), rounded log10 TVC and number of selected isolates. food_sample_counts_numeric.csv parses the TVC into numeric units; log10_tvc_calculated is the recomputed numerical logarithm, not a new lab measurement.
- Table_2_isolate_characterization.csv: isolate label, recorded Gram reaction/cell shape, catalase, oxidase, TSI slant/butt colours, differential-medium observations. These are phenotypic observations; no species confirmation is established. NG denotes no visible growth.
- Table_3_antimicrobial_disc_results.csv: original disc test records. S/I/R are original observed categories, not validated clinical classifications. A numeric zone is in millimetres; “R only” or “S only” indicates category but no diameter. A dash indicates missing observation. F-300 is a second nitrofurantoin record; six isolates have paired initial and repeat tests. It is not a distinct sixth antimicrobial. antimicrobial_disc_long.csv preserves missing numeric zones instead of converting them to zero; potency in micrograms.
- Table_4_vendor_hygiene.csv: 13 study checklist indicators scored 0–3; percentages out of 39 and study-defined category. The water entry is an observational judgment, not a microbiological water test. Selected interview responses are presented by coded vendor; review release risk because there are only four vendors.
- Table_5_consumer_survey.csv: original 136-response aggregate counts and percentage of respondents. Multiple-selection items (foods, contamination sources) need not sum to 100%. Table_S2_consumer_cross_tabulations.csv uses group-specific denominators.

## Clustering outputs

S3–S10 are manuscript-supporting tables. Audit S01–S10 preserve the previous model comparison, overlapping cohort sensitivity, LCA diagnostics, corrected BH tests, null maxima and comparison across model memberships; S08_cross_model_membership.csv is a 2 × 2 contingency summary, not an individual assignment. The two complementary cluster solutions are exploratory, not independently validated groups. Some tables duplicate a reported subset to preserve source provenance.

## Secondary computational outputs

Prefix original_136 denotes the primary cohort; all_144 denotes the overlapping sensitivity cohort. Tables report:
- awareness_gap: affirmative subgroup count, number not always checking, within-subgroup gap percent and Wilson 95% interval; Fisher exact odds ratio, raw p and within-family BH q.
- associations: bias-corrected Cramér's V against all four cleanliness-checking response categories; permutation p and BH q across 14 features.
- rules: one or two affirmative antecedents versus a binary outcome, n, support (joint proportion), confidence (conditional outcome proportion), baseline-relative lift, Fisher p and BH q across all tested rules. Threshold flag is descriptive only.
- ml_folds/ml_summary: held-out metrics by repeat/fold/model, then mean and SD. AUROC, AP, balanced accuracy, macro-F1, accuracy, MCC and Brier score. Training AUROC is a diagnostic. Near-chance results do not support predictive utility. Repeated cross-validation folds are not independent.
- ml_parameters: hyperparameters selected separately within each outer training fold.
- ml_importance_folds/ml_importance_summary: held-out AUROC decrease under feature permutation; diagnostic only because discrimination was poor.
- ml_curves_repeat1/ml_confusion_repeat1: aggregate ROC and PR traces and confusion counts for one complete outer repeat; no respondent IDs or probabilities by respondent.
- priority: selection count/percentage, observed CFU/g, calculated log10, min–max equal-weight score and rank, Wilson CI for selection proportion, and product/mean-rank alternatives.
- priority_bootstrap: conditional score percentiles, rank range, and frequency ranked first or among top two. Resample respondent selections keeping the six TVCs fixed. Does not estimate microbiological sampling uncertainty.
- weight_sensitivity: rank and score at 21 microbial-load weights (0–1).
- food_correlation: descriptive Spearman rho and exact permutation p across six matched foods.
- Table_6_manuscript_food_monitoring_priorities.csv: rounded manuscript display derived from primary priority/bootstraps.

All score weights and awareness cutoffs are study-defined analytical choices. Preference/selection is not measured consumption quantity. Neither single-sample TVC nor the priority index establishes food-category risk or illness probability. Low counts, missing replicates, incomplete laboratory documentation, small convenience sample, uncertain ethics/consent, self-reported behaviours and lack of independent validation limit inference.

For every CSV's exact column names and row count consult CSV_SCHEMA.csv; provenance and SHA-256 integrity checks appear in FILE_MANIFEST.csv.
