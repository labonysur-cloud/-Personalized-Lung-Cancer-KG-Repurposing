# Notebook 3 handoff — frozen BGLC model

## Frozen model
- Checkpoints: `final_models/bglc_final_full_graph_seed_42.pt`, `_43.pt`, `_44.pt`
- Model source: `bglc_model.py`
- Config: `model_config.json`
- Node IDs and exact index order: `node_mappings.json`
- Full graph edge indices: `full_graph_edge_index_dict.pt`
- Feature matrices: `features/morgan_drug_features.npy`, `features/esm2_target_features.npy`
- Final refit epochs: 31 (median of primary five-fold CV best epochs)

## Intended use in Notebook 3
1. Load `model_config.json`, import `BGLCRelationalGraphSAGE` from `bglc_model.py`, instantiate with `node_counts`, `feature_dims`, `relation_specs`, and the saved architecture hyperparameters.
2. Load one or more final checkpoints and compute an ensemble of sigmoid-transformed logits for candidate drug-target pairs.
3. Use the exact node ordering in `node_mappings.json` and the feature order from the saved arrays.
4. Filter out already source-reported positive pairs before candidate discovery; do not rediscover known edges as novel hypotheses.
5. For a known drug being queried, remove its incident `HAS_REPORTED_MECHANISM_ON` edges in both directions from the inference graph before encoding; for a genuinely new drug, add its Morgan feature row and do not create unobserved target edges. Keep node-index alignment exact.
6. Keep candidate scores as association hypotheses. They are not clinical probabilities, treatment recommendations, drug efficacy or safety estimates.

## Limitations that must carry into Notebook 3
- Drug cold-start / target warm-start only. Target and other non-drug node identities remain learned warm-start embeddings; no unseen-target generalization has been demonstrated.
- Molecular input is 1024-bit radius-2 Morgan plus SMILES availability; missing SMILES remain unavailable, not imputed.
- Target input is 480-dimensional mean-pooled ESM-2 plus availability; sequence truncation metadata is in Notebook 2.2 outputs.
- The model predicts Open Targets source-reported mechanism association, not clinical response.
- Bundle privacy: full graph edges/node maps contain GENIE-derived patient/sample/variant structure and identifiers. Keep private; do not publish without checking access terms and approvals.
- GENIE is not a Bangladeshi primary cohort. Do not infer ancestry or patient-specific clinical suitability.
- GDSC2/PRISM edges are evidence of preclinical assay measurement; this model does not predict patient outcomes from those assays.
