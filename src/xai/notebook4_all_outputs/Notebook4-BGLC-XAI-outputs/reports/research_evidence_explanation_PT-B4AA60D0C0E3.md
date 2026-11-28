# BGLC Notebook 4 — Research Evidence Explanation Report

- Run UTC: 2026-11-28T22:15:41.537513+00:00
- Patient reference: `PT-B4AA60D0C0E3` (pseudonym; not anonymized)
- Notebook 3 run UTC: 2026-11-28T21:48:38.707252+00:00
- Frozen model run UTC: 2026-11-28T21:26:13.482890+00:00
- Candidates explained: 10

## Selected-patient observed molecular context
- **BRAF**: 1 unique observed variant node(s); 1 sample(s) with observed variant evidence. Only recorded variants in the selected 17-gene panel are represented.
- **KRAS**: 1 unique observed variant node(s); 1 sample(s) with observed variant evidence. Only recorded variants in the selected 17-gene panel are represented.
- **STK11**: 1 unique observed variant node(s); 1 sample(s) with observed variant evidence. Only recorded variants in the selected 17-gene panel are represented.

## Top research hypotheses

| Rank | Drug | ChEMBL ID | Best observed mutated target | Ensemble association score | Across-seed SD |
|---:|---|---|---|---:|---:|
| 1 | CM-4307 | `CHEMBL4297490` | BRAF | 0.9796 | 0.0160 |
| 2 | SURAMIN HEXASODIUM | `CHEMBL413376` | BRAF | 0.9157 | 0.0441 |
| 3 | P-TOLUENESULFONAMIDE | `CHEMBL574` | BRAF | 0.9134 | 0.1170 |
| 4 | SURAMIN | `CHEMBL265502` | BRAF | 0.8141 | 0.2636 |
| 5 | CELECOXIB | `CHEMBL118` | BRAF | 0.7333 | 0.4122 |

## Evidence trace interpretation

The observed evidence segment and predicted segment are kept separate:

- **Observed:** pseudonymized patient → observed GENIE sample support → observed variant-node support → mutated target.
- **Predicted:** candidate drug → model-predicted unreported Drug–Target association → that target.
- Reactome and STRING provide annotation context only. They do not establish pathway activation or physical binding.

### Rank 1: CM-4307 (CHEMBL4297490)
- Best matched observed mutated target: **BRAF**
- Ensemble association score: 0.9796 (uncalibrated)
- Across-seed score SD: 0.0160
- Observed evidence: PT-B4AA60D0C0E3 -> observed GENIE sample(s) -> variant(s) -> BRAF
- Predicted link: CHEMBL4297490 -[model-predicted unreported association]-> BRAF
- Observed variant support: 1 unique variant node(s) across 1 sample(s)
- Reactome annotations: Spry regulation of FGF signaling; Frs2-mediated activation; ARMS-mediated activation; Signalling to p38 via RIT and RIN; RAF activation; MAP2K and MAPK activation; Negative feedback regulation of MAPK pathway; Negative regulation of MAPK pathway
- STRING functional neighbours: KEAP1; KRAS; NF1; PIK3CA; TP53
- Maximum clinical phase metadata: Phase III stage recorded (database metadata, not a current regulatory-status determination)

### Rank 2: SURAMIN HEXASODIUM (CHEMBL413376)
- Best matched observed mutated target: **BRAF**
- Ensemble association score: 0.9157 (uncalibrated)
- Across-seed score SD: 0.0441
- Observed evidence: PT-B4AA60D0C0E3 -> observed GENIE sample(s) -> variant(s) -> BRAF
- Predicted link: CHEMBL413376 -[model-predicted unreported association]-> BRAF
- Observed variant support: 1 unique variant node(s) across 1 sample(s)
- Reactome annotations: Spry regulation of FGF signaling; Frs2-mediated activation; ARMS-mediated activation; Signalling to p38 via RIT and RIN; RAF activation; MAP2K and MAPK activation; Negative feedback regulation of MAPK pathway; Negative regulation of MAPK pathway
- STRING functional neighbours: KEAP1; KRAS; NF1; PIK3CA; TP53
- Maximum clinical phase metadata: Phase III stage recorded (database metadata, not a current regulatory-status determination)

### Rank 3: P-TOLUENESULFONAMIDE (CHEMBL574)
- Best matched observed mutated target: **BRAF**
- Ensemble association score: 0.9134 (uncalibrated)
- Across-seed score SD: 0.1170
- Observed evidence: PT-B4AA60D0C0E3 -> observed GENIE sample(s) -> variant(s) -> BRAF
- Predicted link: CHEMBL574 -[model-predicted unreported association]-> BRAF
- Observed variant support: 1 unique variant node(s) across 1 sample(s)
- Reactome annotations: Spry regulation of FGF signaling; Frs2-mediated activation; ARMS-mediated activation; Signalling to p38 via RIT and RIN; RAF activation; MAP2K and MAPK activation; Negative feedback regulation of MAPK pathway; Negative regulation of MAPK pathway
- STRING functional neighbours: KEAP1; KRAS; NF1; PIK3CA; TP53
- Maximum clinical phase metadata: Phase III stage recorded (database metadata, not a current regulatory-status determination)

### Rank 4: SURAMIN (CHEMBL265502)
- Best matched observed mutated target: **BRAF**
- Ensemble association score: 0.8141 (uncalibrated)
- Across-seed score SD: 0.2636
- Observed evidence: PT-B4AA60D0C0E3 -> observed GENIE sample(s) -> variant(s) -> BRAF
- Predicted link: CHEMBL265502 -[model-predicted unreported association]-> BRAF
- Observed variant support: 1 unique variant node(s) across 1 sample(s)
- Reactome annotations: Spry regulation of FGF signaling; Frs2-mediated activation; ARMS-mediated activation; Signalling to p38 via RIT and RIN; RAF activation; MAP2K and MAPK activation; Negative feedback regulation of MAPK pathway; Negative regulation of MAPK pathway
- STRING functional neighbours: KEAP1; KRAS; NF1; PIK3CA; TP53
- Maximum clinical phase metadata: Phase III stage recorded (database metadata, not a current regulatory-status determination)

### Rank 5: CELECOXIB (CHEMBL118)
- Best matched observed mutated target: **BRAF**
- Ensemble association score: 0.7333 (uncalibrated)
- Across-seed score SD: 0.4122
- Observed evidence: PT-B4AA60D0C0E3 -> observed GENIE sample(s) -> variant(s) -> BRAF
- Predicted link: CHEMBL118 -[model-predicted unreported association]-> BRAF
- Observed variant support: 1 unique variant node(s) across 1 sample(s)
- Reactome annotations: Spry regulation of FGF signaling; Frs2-mediated activation; ARMS-mediated activation; Signalling to p38 via RIT and RIN; RAF activation; MAP2K and MAPK activation; Negative feedback regulation of MAPK pathway; Negative regulation of MAPK pathway
- STRING functional neighbours: KEAP1; KRAS; NF1; PIK3CA; TP53
- Maximum clinical phase metadata: Phase IV stage recorded (database metadata, not a current regulatory-status determination)

## Notebook 2.2 model-evaluation context

These metrics describe the source-reported association link-prediction task under five-fold drug-grouped out-of-fold evaluation. They are **not** patient-response metrics.

| Model | AUROC | Average Precision | OOF drug groups |
|---|---:|---:|---:|
| BGLC_GNN | 0.8919 | 0.8027 | 129 |
| Logistic_Regression | 0.8273 | 0.5270 | 129 |
| Random_Forest | 0.8821 | 0.7336 | 129 |
| XGBoost | 0.8917 | 0.7352 | 129 |
| Training_Degree_Prior | 0.8136 | 0.5983 | 129 |

## Morgan Integrated Gradients
Full-model Integrated Gradients were computed for 2 candidate pair(s), using 32 trapezoidal steps and an all-zero molecular-feature baseline.
- `CHEMBL4297490` / BRAF: original ensemble score 0.9796, baseline score 0.0004, completeness residual -0.0001, exact Morgan fingerprint reconstruction True.
- `CHEMBL413376` / BRAF: original ensemble score 0.9157, baseline score 0.0004, completeness residual -0.0001, exact Morgan fingerprint reconstruction True.

## Known source-reported mechanisms and assay coverage

- Existing mechanism-overlap rows for this patient are reported separately: 12.
- GDSC2/PRISM counts indicate assay-measurement coverage only. Assay values are not used as patient outcomes.
- A drug's existence in a clinical-candidate or trial metadata table is not a recommendation or proof of benefit.

## Limitations and non-claims

- The GNN predicts Open Targets source-reported mechanism association, not clinical response.
- Patient context is post-hoc evidence integration, not a patient-outcome-trained model.
- The cohort is AACR GENIE, not a primary Bangladeshi/Bengali patient cohort.
- Missing panel observations are not wild-type calls.
- Pathway annotations do not demonstrate pathway activation.
- STRING functional associations are not necessarily physical interactions.
- Integrated Gradients is input sensitivity, not causal or biochemical evidence.
- External validation, wet-lab validation, efficacy, safety, and clinical utility have not been established.
- No treatment recommendation should be made from these outputs.

## Privacy

Patient references are pseudonyms. Patient-level derived GENIE data remain sensitive. Keep this report, tables, figures, and archives private and follow applicable data-access terms.