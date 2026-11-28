# Model-training results and limitations — generated from actual run

**Run UTC:** 2026-11-28T19:27:35.321823+00:00  
**Dataset folder:** `/kaggle/input/datasets/labonysurinthecloud/bglc-kg-v2-updated-notebook-1-outputs`  
**Task:** Holdout prediction of Open Targets `HAS_REPORTED_MECHANISM_ON` source-reported associations.

## Methods summary

The graph was built from the updated Notebook 1 node and edge CSV files with deterministic node indexing. Drug nodes were represented by 1,024-bit radius-2 Morgan fingerprints derived from canonical SMILES, with an additional SMILES-availability indicator. Target nodes were represented by mean-pooled 480-dimensional ESM-2 embeddings, with an availability indicator. Remaining node types used trainable identity embeddings. The heterogeneous encoder used relation-specific mean message aggregation and a bilinear decoder.

The 172 unique source-reported drug–target mechanism pairs were divided into 120 training, 26 validation, and 26 test positives using a fixed split seed. The sampler requested up to three source-matched unobserved target pairs per positive. Because the available target universe can be constrained for high-degree drugs, candidate pairs were allocated jointly across train, validation, and test; the realised split ratios and per-drug candidate shortages are recorded in `table_fixed_split_counts.csv` and `table_negative_sampling_by_drug.csv`. All known positives were excluded, and no sampled-negative pair was reused across splits. Both directions of held-out target edges were removed from the message-passing graph. Model selection used validation average precision. Five model seeds (42, 43, 44, 45, 46) reused the same fixed data split and negative sets.

## Results — values from this run

For the full BGLC-GNN, test AUROC was 0.8787 ± 0.0208 and test average precision was 0.8110 ± 0.0286 across five model initialisations on the same held-out pairs. The test set contained 26 source-reported positive pairs and 78 sampled unobserved pairs; the corresponding AP prevalence reference was 0.2500. The stratified pair-level bootstrap interval for the five-seed averaged prediction is in `tables/table_full_model_test_bootstrap_ci.csv`.

These are internal held-out association-prediction results. They do not establish clinical efficacy, treatment suitability, or discovery of validated novel drug mechanisms.

## Essential limitations

1. The positive labels represent source-reported mechanism associations, not necessarily direct biochemical binding or clinical efficacy.
2. Sampled unobserved pairs are not verified negatives; absence from the integrated KG can reflect incomplete source coverage.
3. The test set contains a small number of positives (26); performance estimates may be unstable.
4. Five seeds are repeated model initialisations on one fixed split, not independent folds or independent cohorts.
5. The model is transductive and uses learned node identity embeddings; it is not a demonstrated cold-start model for unseen entities.
6. Preclinical GDSC2/PRISM graph edges encode measurement existence in this notebook; assay response values are not model targets and must not be interpreted as clinical response.
7. No patient-specific medicine ranking, clinical validation, primary Bangladeshi patient validation, or path-based XAI is performed here.
8. A full paper claiming explainable personalized drug repurposing requires additional independent validation and separate evidence for personalization and explanations.

## Reproducibility files

See `provenance_manifest.json`, the tables under `tables/`, figures under `figures/`, and model checkpoints under `checkpoints/`. Do not replace these new results with values from an earlier notebook run.
