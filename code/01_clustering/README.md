# Previous clustering analysis: original, preserved code

The scripts profile_methods.py, final_validation.py and permutation_validation.py were extracted verbatim from the supplied executed notebook's SOURCES dictionary. The original notebook's embedded survey DATA and individual outputs are **not** included in the repository.

The paper-facing publication tables and audit tables were previously reconstructed from observed notebook outputs. The full search has not been newly rerun. Selected solutions were independently refitted and checked; differences in Python/scikit-learn versions may affect numerical precision. The original executed notebook used scikit-learn 1.6.1. Refer to the source notebook in the controlled archive for exact execution context.

## Rerun with authorized private data

From the repository root, copy the authorized CSV into a local working directory. Avoid writing sensitive outputs to the version-controlled repo:

    mkdir -p local_outputs/clustering/data
    cp code/01_clustering/profile_methods.py code/01_clustering/final_validation.py code/01_clustering/permutation_validation.py local_outputs/clustering/
    cp private_inputs/consumer_responses.csv local_outputs/clustering/data/
    python local_outputs/clustering/final_validation.py --stability-reps 60
    python local_outputs/clustering/permutation_validation.py --stability-reps 60 --null-permutations 99

This full search is expensive. Source outputs include individual assignments and posterior records; keep local_outputs private.

The previous publication reconstruction requires the controlled, original executed notebook:

    python code/01_clustering/build_publication.py private_inputs/executed_clustering_notebook.ipynb local_outputs/clustering_publication

The prior notebook's displayed BH-adjusted associations contained an ordering error; the publication reconstruction and corrected tables use properly adjusted values. Read the auxiliary patch script before using it on a local, private original Kaggle results directory. Do not use uncorrected q-values. See the audit table S05_BH_correction_audit.csv and paper tables S7/S8.
