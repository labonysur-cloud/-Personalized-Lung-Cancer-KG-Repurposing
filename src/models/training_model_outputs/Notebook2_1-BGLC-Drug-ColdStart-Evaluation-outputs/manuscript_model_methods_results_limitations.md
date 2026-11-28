# Drug cold-start model evaluation — generated from actual run

**Run UTC:** 2026-11-28T20:19:42.742482+00:00  
**Dataset folder:** `/kaggle/input/datasets/labonysurinthecloud/bglc-kg-v2-updated-notebook-1-outputs`  
**Task:** Drug-grouped holdout prediction of Open Targets `HAS_REPORTED_MECHANISM_ON` source-reported associations.

## Methods summary

The graph was built from the updated Notebook 1 node and edge CSV files. Drug nodes were represented only by 1,024-bit radius-2 Morgan fingerprints derived from canonical SMILES and an SMILES-availability indicator; no trainable Drug identity embedding was used. Target nodes used mean-pooled ESM-2 embeddings plus an availability indicator and retained learned target identity embeddings. Other node types retained learned identity embeddings. The heterogeneous encoder used relation-specific mean message aggregation and a bilinear decoder.

The 172 unique source-reported drug–target pairs were split by positive-associated Drug node into 90 training, 19 validation, and 20 test drug groups. All positive target pairs for a drug were assigned to the same split. Validation/test drug nodes were isolated from the training message-passing graph by removing every incident relation edge, not only target-mechanism edges. The target nodes were not cold-start entities; this is a drug cold-start / target warm-start experiment.

For each positive-associated drug, up to 3 sampled unobserved target pairs per positive were selected without replacement, excluding all source-reported positive targets for that drug. Candidate shortages are recorded in `table_negative_sampling_by_drug.csv`. These sampled unobserved pairs are not verified biological negatives. Model selection used validation average precision. Five model seeds (42, 43, 44, 45, 46) reused the same grouped split and sampled pairs; they are repeated initialisations, not independent folds.

## Results — values from this run

Across five initialisations on the same grouped holdout, BGLC-GNN test AUROC was 0.8979 ± 0.0145 and average precision was 0.8368 ± 0.0241. The five-seed probability ensemble had AUROC 0.9126 and AP 0.8669. Drug-cluster bootstrap 95% intervals for the ensemble are AUROC 0.8063–0.9970 and AP 0.7079–0.9923.

All baseline ensemble metrics are reported in `table_ensemble_model_comparison.csv`; paired drug-cluster bootstrap differences are reported in `table_paired_group_bootstrap_comparisons.csv`. These are internal drug-grouped association-prediction results, not external validation or clinical evidence.

## Essential limitations

1. Labels represent source-reported mechanism associations, not necessarily direct biochemical binding or clinical efficacy.
2. Sampled unobserved pairs are not verified negatives; absence from the integrated graph may reflect incomplete source coverage.
3. The test set contains only 30 positive pairs across 20 held-out drug groups; uncertainty may remain substantial.
4. Five seeds are repeated initialisations on one fixed grouped split, not five independent folds or cohorts.
5. Drug representations are molecular-feature based, but targets remain warm-start and use learned target identity embeddings.
6. Drugs without valid SMILES rely on the missing-feature indicator and zero-filled fingerprint representation; performance for this subset needs separate reporting.
7. GDSC2/PRISM graph edges encode measurement existence; assay values are not prediction targets and are not patient clinical response.
8. No patient-specific medicine ranking, clinical validation, primary Bangladeshi patient validation, or path-based explainable AI is performed here.
9. This is not a scaffold split or an independent external validation. A subsequent study should add grouped cross-validation/repeated grouped splits, scaffold sensitivity analysis, and an independently sourced compatible benchmark.

## Reproducibility files

See `provenance_manifest.json`, the tables under `tables/`, figures under `figures/`, and checkpoints under `checkpoints/`. This run uses a separate output directory so the previous random-edge-split results remain unchanged.
