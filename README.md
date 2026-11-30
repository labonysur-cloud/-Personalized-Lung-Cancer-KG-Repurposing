# An Explainable Knowledge Graph-Based Framework for Personalized Drug Repurposing for Bangladeshi Lung Cancer Patients

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-HeteroData-orange.svg)](https://pyg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Flask](https://img.shields.io/badge/Flask-Webapp-black.svg)](https://palletsprojects.com/p/flask/)

An end-to-end computational drug repurposing platform for **Non-Small Cell Lung Cancer (NSCLC)** using a heterogeneous Knowledge Graph (KG) and a multimodal Graph Neural Network (GNN). The pipeline integrates publicly available genomic, pharmacological, protein interaction, and pathway databases to generate and explain personalized drug repurposing hypotheses — with a focus on AACR GENIE patient profiles.

> ⚠️ **Research prototype only.** All outputs are computational hypotheses, not clinical recommendations. See [Limitations](#limitations--ethical-notes).

---

## 📬 Scientific Highlights & Verified Results

The numbers below come directly from pipeline output files in this repository.

| Stage | Metric | Value |
|:---|:---|:---:|
| **KG (Notebook 1)** | Total nodes | **8,175** |
| **KG (Notebook 1)** | Total edges | **39,535** |
| **KG (Notebook 1)** | Drug nodes | 1,066 |
| **KG (Notebook 1)** | Target (gene) nodes | 17 (seed panel) |
| **KG (Notebook 1)** | Known Drug-Target mechanism pairs | 172 |
| **GNN CV (Notebook 2-2)** | OOF AUROC — BGLC_GNN | **0.8919** |
| **GNN CV (Notebook 2-2)** | OOF AP — BGLC_GNN | **0.8027** |
| **GNN CV (Notebook 2-2)** | OOF AUROC — Random Forest | 0.8821 |
| **GNN CV (Notebook 2-2)** | OOF AUROC — XGBoost | 0.8917 |
| **Final Refit (Notebook 2-3)** | Seeds trained | 3 (seeds 42, 43, 44) |
| **Final Refit (Notebook 2-3)** | Epochs | 31 (median CV best) |
| **Inference (Notebook 3)** | Patients processed | 1,689 |
| **Inference (Notebook 3)** | Global drug-target pairs scored | 18,122 |
| **Inference (Notebook 3)** | Novel (unreported) pairs scored | 17,950 |
| **XAI (Notebook 4)** | Explainability method | Multi-hop BFS path extraction + Morgan Integrated Gradients |

---

## 📂 Repository Structure

```
Localized_KG_Drug_Repurposing/
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore
│
├── raw data/                          # Source datasets (publicly available)
│   ├── BGLC Validation Files/
│   │   ├── GDSC2_fitted_dose_response_24Jul22.csv
│   │   ├── Model.csv
│   │   └── Repurposing_Public_23Q2_Extended_Primary_Compound_List.csv
│   │   # OmicsSomaticMutations.csv (612 MB) & Primary_Data_Matrix.csv (70 MB)
│   │   # are excluded from GitHub due to size — available from DepMap/PRISM portals
│   └── GENIE BPC NSCLC v2.0/
│       └── [8 AACR GENIE BPC NSCLC cohort files]
│
├── report tamplate/                   # Phase-I FYDP report and proposal documents
│   ├── FYDP_Phase_I_Progress_Report.docx
│   ├── Lung Cancer Case Report Form - Google Forms.pdf
│   ├── Phase-I Progress Report Tamplate..docx.pdf
│   └── Proposal Approval Form.pdf
│
├── src/
│   ├── data_processing/
│   │   ├── notebook1-data-pipeline.ipynb          ← Notebook 1: KG construction
│   │   └── dataset_pipeline_outputs/
│   │       └── BGLC_Research_Dataset_Outputs/     ← All pipeline output CSVs/JSONs/figures
│   │
│   ├── models/
│   │   ├── notebook2-0-before-model.ipynb         ← Notebook 2-0: Pre-training EDA
│   │   ├── notebook2-bglc-model-training.ipynb    ← Notebook 2:   Full GNN training
│   │   ├── notebook-2-1-model-evaluation.ipynb    ← Notebook 2-1: Drug cold-start eval
│   │   ├── notebook-2-2-after-model-evaluation.ipynb ← Notebook 2-2: Robust CV
│   │   ├── notebook-2-3-independent-external-validation.ipynb ← Notebook 2-3: Final validation & freeze
│   │   └── training_model_outputs/
│   │       ├── Notebook2-BGLC-Model-Training-outputs/
│   │       ├── Notebook2_1-BGLC-Drug-ColdStart-Evaluation-outputs/
│   │       ├── Notebook2_2-BGLC-Robust-CV-outputs/
│   │       └── Notebook2_3-BGLC-Final-Validation-outputs/
│   │           ├── model_bundle/                  ← Frozen model weights, config, features
│   │           │   ├── bglc_model.py
│   │           │   ├── model_config.json
│   │           │   ├── node_mappings.json
│   │           │   ├── final_model_manifest.json
│   │           │   ├── NOTEBOOK3_HANDOFF.md
│   │           │   └── features/
│   │           │       ├── esm2_target_features.npy
│   │           │       └── morgan_drug_features.npy
│   │           ├── reports/
│   │           │   └── FINAL_VALIDATION_REPORT.md
│   │           └── tables/                        ← Validation audit CSVs
│   │
│   ├── inference/
│   │   ├── notebook-3-bglc-patient-aware-drug-hypothesis-pr.ipynb ← Notebook 3: Personalized inference
│   │   └── notebook3_all_outputs/
│   │       └── Notebook3-BGLC-outputs/
│   │           ├── notebook3_manifest.json
│   │           ├── notebook3_audit.json
│   │           ├── reports/NOTEBOOK3_REPORT.md
│   │           └── tables/                        ← Drug rankings, evidence CSVs
│   │
│   └── xai/
│       ├── notebook-4-model-consistent-explainability.ipynb ← Notebook 4: XAI
│       └── notebook4_all_outputs/
│           └── Notebook4-BGLC-XAI-outputs/
│               ├── figures/                       ← 5 XAI figures (PNG)
│               ├── molecule_attributions/         ← Per-molecule integrated gradient PNGs
│               ├── tables/                        ← Explanation CSVs
│               └── reports/                       ← Per-patient XAI markdown/JSON
│
└── webapp/
    ├── app.py                                     ← Flask backend
    ├── templates/index.html                       ← Clinical dashboard UI
    ├── static/style.css
    ├── static/script.js
    └── static/figures/                            ← 16 publication-quality figures (PNG)
```

---

## 🔬 Pipeline Overview

```
Stage 1 — Knowledge Graph Construction  (Notebook 1)
  Sources: AACR GENIE BPC NSCLC v2.0 · Open Targets · ChEMBL · STRING PPI
           Reactome · Sanger GDSC2 · Broad PRISM DepMap
  Output:  8,175 nodes  ·  39,535 edges  ·  9 node types  ·  9 relation types
                              ↓
Stage 2 — GNN Model Training             (Notebooks 2-0 → 2-3)
  Model:   BGLCRelationalGraphSAGE
           - Drug features:   1024-bit Morgan circular fingerprints
           - Target features: 480-dim ESM-2 protein language model embeddings
           - Architecture:    HeteroConv + SAGEConv, bilinear BPR decoder
  Split:   Drug-grouped 5-fold OOF cross-validation (cold-start drug, warm-start target)
  OOF CV:  AUROC 0.8919  ·  Average Precision 0.8027  (n=685 sampled pairs)
  Refit:   3 ensemble seeds × 31 epochs → frozen model bundle
                              ↓
Stage 3 — Personalized Patient Inference (Notebook 3)
  Input:   Frozen model bundle + 1,689 GENIE NSCLC patients
  Process: Patient → Sample → Variant → Target paths from KG
           Global GNN drug-target scores filtered to patient-mutated targets
  Output:  Per-patient ranked drug hypothesis lists (novel unreported pairs only)
           18,122 global pairs scored  ·  17,950 unreported  ·  1,689 patients
                              ↓
Stage 4 — Explainability (XAI)           (Notebook 4)
  Methods: Multi-hop BFS path extraction (≤4 hops) through KG
           Morgan fingerprint Integrated Gradients (atom-level saliency)
  Output:  Per-candidate evidence paths + molecular attribution heatmaps
                              ↓
Stage 5 — Interactive Web Dashboard      (webapp/)
  Flask backend serving KG, drug library, inference results, and XAI figures
```

---

## 🚀 Quickstart

### Prerequisites
```bash
git clone https://github.com/labonysur-cloud/-Personalized-Lung-Cancer-KG-Repurposing.git
cd Localized_KG_Drug_Repurposing

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Run the Web Application
```bash
cd webapp
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

> **Note:** The webapp reads pipeline output CSVs from `src/data_processing/dataset_pipeline_outputs/`. Ensure notebook 1 outputs are present before running.

### Run Notebooks
Open any notebook under `src/` using Jupyter Lab or Jupyter Notebook. Run them in order:

1. `src/data_processing/notebook1-data-pipeline.ipynb`
2. `src/models/notebook2-0-before-model.ipynb`
3. `src/models/notebook2-bglc-model-training.ipynb`
4. `src/models/notebook-2-1-model-evaluation.ipynb`
5. `src/models/notebook-2-2-after-model-evaluation.ipynb`
6. `src/models/notebook-2-3-independent-external-validation.ipynb`
7. `src/inference/notebook-3-bglc-patient-aware-drug-hypothesis-pr.ipynb`
8. `src/xai/notebook-4-model-consistent-explainability.ipynb`

---

## 🧰 Dependencies

| Package | Purpose |
|---------|---------|
| `torch ≥ 2.0.0` | Deep learning framework |
| `torch-geometric ≥ 2.4.0` | Heterogeneous GNN (HeteroConv, SAGEConv) |
| `numpy`, `pandas`, `scipy` | Scientific computing |
| `scikit-learn`, `xgboost` | Baseline classifiers |
| `rdkit ≥ 2023.3.1` | Cheminformatics, Morgan fingerprints |
| `networkx` | Graph utilities |
| `flask ≥ 3.0.0` | Web dashboard backend |
| `matplotlib`, `seaborn` | Visualization |
| `requests`, `tqdm` | HTTP + progress |

---

## 📊 Key Output Files

| File | Description |
|------|-------------|
| `src/data_processing/dataset_pipeline_outputs/BGLC_Research_Dataset_Outputs/8_kg_summary.json` | Full KG statistics |
| `src/data_processing/.../8_kg_nodes.csv` | All KG nodes with types |
| `src/data_processing/.../8_kg_edges.csv` | All KG edges with relation types |
| `src/models/training_model_outputs/Notebook2_2-BGLC-Robust-CV-outputs/` | 5-fold CV metrics, figures |
| `src/models/training_model_outputs/Notebook2_3-BGLC-Final-Validation-outputs/model_bundle/` | Frozen model weights + config |
| `src/models/.../reports/FINAL_VALIDATION_REPORT.md` | Validation audit report |
| `src/inference/notebook3_all_outputs/.../tables/patient_drug_hypothesis_rankings_top20.csv` | Patient drug rankings |
| `src/inference/notebook3_all_outputs/.../reports/NOTEBOOK3_REPORT.md` | Inference execution summary |
| `src/xai/notebook4_all_outputs/.../tables/morgan_integrated_gradients.csv` | Atom-level saliency scores |
| `src/xai/notebook4_all_outputs/.../figures/` | XAI figures (5 PNG) |

---

## ⚠️ Limitations & Ethical Notes

- **Not for clinical use.** All outputs are computational hypotheses; none are treatment recommendations or clinical predictions.
- **Patient data privacy.** Outputs derived from AACR GENIE patient profiles are pseudonymized but still sensitive. Patient-level files in `notebook3_all_outputs/` should be treated as restricted data per GENIE access terms.
- **GENIE cohort.** AACR GENIE BPC NSCLC v2.0 is a multi-institutional North American/international cohort; it is **not** a primary Bangladeshi patient cohort.
- **Missing data.** Missing gene-panel observations in GENIE are not wild-type calls. Drugs with missing SMILES are excluded from primary rankings.
- **Model scope.** The GNN predicts Open Targets source-reported drug-target mechanism association. It does **not** predict clinical response, drug efficacy, or patient outcomes.
- **No secrets.** No API keys, credentials, or private tokens are stored in this repository.

---

## 📚 Data Sources

| Database | Usage | License |
|----------|-------|---------|
| [AACR Project GENIE BPC NSCLC v2.0](https://www.aacr.org/professionals/research/aacr-project-genie/) | Patient somatic mutation profiles | Research access |
| [Open Targets Platform](https://www.opentargets.org/) | Drug-target mechanism associations | CC-BY-SA 3.0 |
| [ChEMBL](https://www.ebi.ac.uk/chembl/) | Drug properties, SMILES | CC-BY-SA 3.0 |
| [STRING v12](https://string-db.org/) | Protein-protein interaction network | CC-BY 4.0 |
| [Reactome](https://reactome.org/) | Biological pathway annotations | CC0 |
| [Sanger GDSC2](https://www.cancerrxgene.org/) | Preclinical drug response (IC50) | Academic use |
| [Broad PRISM DepMap](https://depmap.org/portal/) | Preclinical drug response (viability) | Academic use |

---

## 📝 Citation

If you use this codebase or results in your work, please cite this repository and the underlying data sources listed above.

```
BGLC-KG: Localized Knowledge Graph & Explainable GNN Platform for Lung Cancer Drug Repurposing
GitHub: https://github.com/labonysur-cloud/-Personalized-Lung-Cancer-KG-Repurposing
```
