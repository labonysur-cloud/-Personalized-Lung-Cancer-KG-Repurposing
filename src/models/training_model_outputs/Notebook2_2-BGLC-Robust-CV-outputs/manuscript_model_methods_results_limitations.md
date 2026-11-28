# BGLC robust cross-validation — generated from actual execution

**Run UTC:** 2026-11-28T20:45:11.177214+00:00
**Dataset:** `/kaggle/input/datasets/labonysurinthecloud/bglc-kg-v2-updated-notebook-1-outputs`
**Primary task:** Five-fold drug-grouped cold-start / target warm-start prediction of Open Targets HAS_REPORTED_MECHANISM_ON source-reported associations.

## Primary drug-grouped five-fold CV
- BGLC_GNN: pooled OOF AUROC=0.8919 (cluster bootstrap 95% CI 0.8523–0.9288); AP=0.8027 (95% CI 0.7413–0.8612).
- Logistic_Regression: pooled OOF AUROC=0.8273 (cluster bootstrap 95% CI 0.7803–0.8747); AP=0.5270 (95% CI 0.4611–0.6207).
- Random_Forest: pooled OOF AUROC=0.8821 (cluster bootstrap 95% CI 0.8417–0.9211); AP=0.7336 (95% CI 0.6642–0.8146).
- XGBoost: pooled OOF AUROC=0.8917 (cluster bootstrap 95% CI 0.8524–0.9270); AP=0.7352 (95% CI 0.6621–0.8128).
- Training_Degree_Prior: pooled OOF AUROC=0.8136 (cluster bootstrap 95% CI 0.7672–0.8631); AP=0.5983 (95% CI 0.5202–0.6938).

## Fold variability

- BGLC_GNN: fold AUROC 0.8931 ± 0.0443; fold AP 0.8094 ± 0.0777.
- Logistic_Regression: fold AUROC 0.8294 ± 0.0378; fold AP 0.5508 ± 0.0839.
- Random_Forest: fold AUROC 0.8873 ± 0.0356; fold AP 0.7549 ± 0.0719.
- XGBoost: fold AUROC 0.8943 ± 0.0398; fold AP 0.7515 ± 0.0834.
- Training_Degree_Prior: fold AUROC 0.8225 ± 0.0355; fold AP 0.5822 ± 0.0638.

## Paired comparisons

- BGLC_GNN_minus_Logistic_Regression (AUROC): delta=0.0646; cluster-bootstrap 95% CI 0.0387–0.0918; Holm-adjusted permutation p=0.003998.
- BGLC_GNN_minus_Logistic_Regression (AP): delta=0.2758; cluster-bootstrap 95% CI 0.2050–0.3293; Holm-adjusted permutation p=0.003998.
- BGLC_GNN_minus_Random_Forest (AUROC): delta=0.0098; cluster-bootstrap 95% CI -0.0076–0.0280; Holm-adjusted permutation p=0.9315.
- BGLC_GNN_minus_Random_Forest (AP): delta=0.0691; cluster-bootstrap 95% CI 0.0291–0.1072; Holm-adjusted permutation p=0.02999.
- BGLC_GNN_minus_XGBoost (AUROC): delta=0.0002; cluster-bootstrap 95% CI -0.0169–0.0168; Holm-adjusted permutation p=0.9855.
- BGLC_GNN_minus_XGBoost (AP): delta=0.0676; cluster-bootstrap 95% CI 0.0235–0.1113; Holm-adjusted permutation p=0.02999.
- BGLC_GNN_minus_Training_Degree_Prior (AUROC): delta=0.0783; cluster-bootstrap 95% CI 0.0519–0.1057; Holm-adjusted permutation p=0.003998.
- BGLC_GNN_minus_Training_Degree_Prior (AP): delta=0.2045; cluster-bootstrap 95% CI 0.1344–0.2701; Holm-adjusted permutation p=0.003998.

## Scaffold sensitivity

- BGLC_GNN: pooled OOF AUROC=0.8554; AP=0.7501.
- Logistic_Regression: pooled OOF AUROC=0.7810; AP=0.4776.
- Random_Forest: pooled OOF AUROC=0.8454; AP=0.7085.
- XGBoost: pooled OOF AUROC=0.8662; AP=0.7458.
- Training_Degree_Prior: pooled OOF AUROC=0.7691; AP=0.5067.

## Required interpretation and limitations

1. Positive labels are source-reported mechanism associations; they are not necessarily direct binding or clinical efficacy.
2. Sampled unobserved pairs are not confirmed biological negatives. AUROC/AP describe discrimination on this specific sampling design.
3. This is drug cold-start / target warm-start. Targets and other non-drug node identities remain warm-start.
4. Seeds are repeated initialisations within folds, not independent samples. The five outer folds are the primary resampling units.
5. Scaffold CV excludes drugs without valid SMILES. Acyclic molecules share one empty-Murcko group; fold-size imbalance must be inspected.
6. Missing-SMILES drugs use a zero fingerprint plus an explicit availability indicator; subgroup metrics are descriptive and may be unstable.
7. Brier scores, where reported, apply to the sampled class prevalence and are not clinical probability calibration.
8. No independent external benchmark, primary Bangladeshi patient validation, patient-specific treatment ranking, or path-based XAI is performed.
9. No drug efficacy, safety, regulatory approval, or clinical utility claim follows from this experiment.

## External validation requirement
A separate benchmark must be obtained and documented before external validation can be run. Required fields: stable drug identifier (preferably ChEMBL ID or resolvable canonical SMILES), target identifier (gene symbol/UniProt accession), binary association label with explicit semantics, source database/version, evidence/provenance, and a predeclared duplicate/conflict resolution policy. External positives/negatives must not be silently merged with the training graph. The supplied files did not include such an independent benchmark, so no external result is reported.