# BGLC final model validation and freeze report

Run UTC: 2026-11-28T21:26:13.482890+00:00
Notebook 1 dataset: /kaggle/input/datasets/labonysurinthecloud/bglc-kg-v2-updated-notebook-1-outputs
Notebook 2.2 archive SHA256: d9ca4fdc13e77994efecf9a80aa6cf2f9cc4057f04258af157d19282b8622768

## Frozen internal evaluation evidence
Primary protocol: five-fold drug-grouped OOF CV, drug cold-start / target warm-start.
OOF drug groups: 129; OOF candidate pairs: 685; positive pairs: 172; sampled-unobserved pairs: 513.
The archived metrics were recomputed from OOF predictions and matched within 1e-8.

Primary model results (pooled OOF):
- BGLC_GNN: AUROC=0.8919; AP=0.8027; n=685 sampled pairs.
- Logistic_Regression: AUROC=0.8273; AP=0.5270; n=685 sampled pairs.
- Random_Forest: AUROC=0.8821; AP=0.7336; n=685 sampled pairs.
- XGBoost: AUROC=0.8917; AP=0.7352; n=685 sampled pairs.
- Training_Degree_Prior: AUROC=0.8136; AP=0.5983; n=685 sampled pairs.

## BindingDB corroboration
Archive status: NOT_RUN_NO_ARCHIVE; analysis status: NOT_RUN_NO_ARCHIVE.
BindingDB article-curated archive was not loaded; external affinity corroboration was not run.
BindingDB article-curated data are treated as separate measured-affinity evidence (Ki, Kd, IC50), not as Open Targets mechanism labels.
Exact drug-target overlaps with the Open Targets positive set were excluded. Article-level PMID/DOI independence is not verifiable because those references were not retained for the Open Targets mechanism rows in Notebook 1.
Strong affinity: <= 1,000 nM. Weak affinity: >= 10,000 nM. Intermediate/censored/conflicting records were excluded; missing BindingDB records were never labelled negative.

## Final refit for Notebook 3
Trained 3 final seeds for 31 fixed epochs (median primary CV best epoch).
Final refit losses are training diagnostics, not generalisation metrics.
The model bundle contains weights, code, features, mappings, graph edges, config, and this handoff contract.

## Claims not supported
Do not claim clinical efficacy, safety, patient-specific treatment recommendations, primary Bangladeshi patient validation, or clinical utility.
Do not call sampled unobserved pairs confirmed negatives.
Do not call BindingDB affinity corroboration proof of clinical mechanism/effectiveness.
