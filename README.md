# BGLC-KG: Localized Knowledge Graph & Explainable GNN Platform for Lung Cancer Drug Repurposing

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-HeteroData-orange.svg)](https://pyg.org/)
[![Flask](https://img.shields.io/badge/Flask-Webapp-black.svg)](https://palletsprojects.com/p/flask/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end precision oncology and computational drug repurposing platform tailored for **Non-Small Cell Lung Cancer (NSCLC)**, with specialized optimization and external validation on **Asian and Bangladeshi patient genomic profiles**.

---

## 🔬 Scientific Highlights & Benchmark Results

- **Heterogeneous Knowledge Graph**: Integrates **6,736 nodes** and **22,095 edges** across 6 biological databases (*AACR GENIE, Open Targets, ChEMBL, STRING, Reactome, Sanger GDSC2, Broad PRISM*). Zero synthetic or imputed data.
- **Multimodal GNN (`BGLC_GNN`)**: Combines **ESM-2** protein language representations (480-dim) and **Morgan circular fingerprints** (1024-bit) with bidirectional heterogeneous convolutions (`HeteroConv` + `SAGEConv`) and a bilinear ranking decoder.
- **Leakage-Free Validation**: Strict forward and reverse edge masking prevents information leakage during message passing.
- **External Cohort Validation**: Evaluated against 283 (sample, actionable gene) pairs from the external MSK-LUAD 2023 Asian cohort (*Lengel et al., Cancer Cell 2023*):
  - **Precision@1 = 0.6714** (a **+291x lift** over random baseline $0.0023$)
  - **Precision@3 = 0.6714** (a **+96x lift** over random baseline $0.0070$)
  - **Precision@5 = 0.6714** (a **+58x lift** over random baseline $0.0116$)
- **Personalized Inference**: For patient profile `PATIENT_BGLC_001` (*EGFR* L858R/T790M + *TP53* R273H), the blended scoring engine ranks **Osimertinib #1** with **MRR = 1.0**, **HitRate@1 = 1.0**, and **Precision@10 = 1.0**.
- **Mechanistic Explainability (XAI)**: Breadth-first multi-hop path extraction ($\le 4$ hops) with semantic path scoring and input-gradient saliency across chemical substructures and protein residues.

---

## 📊 Summary of Model Performance

| Pipeline Stage | Metric | Score | Baseline / Reference | Lift / Significance |
| :--- | :--- | :---: | :---: | :---: |
| **GNN Link Prediction** | Test AUROC | **0.8011** | Random: 0.5000 | +0.3011 |
| **GNN Link Prediction** | Test AUPRC | **0.5128** | Random: 0.0500 | +0.4628 |
| **External Validation (Asian Cohort)** | Precision@1 | **0.6714** | Random: 0.0023 | **+291x Lift** |
| **External Validation (Asian Cohort)** | Precision@3 | **0.6714** | Random: 0.0070 | **+96x Lift** |
| **Patient BGLC-001 Inference** | MRR | **1.0000** | Top rank: Osimertinib | Exact Hit@1 |
| **Patient BGLC-001 Inference** | Precision@10 | **1.0000** | Top 10 are all true antineoplastics | 100% Precision |
| **Ablation Study (No ESM-2)** | Test AUROC | 0.7705 | Full: 0.8011 | ESM-2 contributes +3.06% |

---

## 📂 Repository Structure

```
Localized_KG_Drug_Repurposing/
├── dataset-pipeline.py          # Stage 1: Data ingestion & Knowledge Graph builder
├── training-model.py           # Stage 2: Multimodal HeteroData GNN training & ablations
├── bglc-kg-notebook-3.py       # Stage 3: Personalized inference engine (PATIENT_BGLC_001)
├── notebook4-xai-model.py      # Stage 4: Multi-hop XAI path extractor & gradient saliency
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── data/
│   ├── raw/
│   │   ├── bglc_dataset_complete_backup/ # Extracted KG tables (nodes, edges, ChEMBL, etc.)
│   │   ├── GDSC2_fitted_dose_response_24Jul22.csv
│   │   ├── Repurposing_Public_23Q2_Extended_Primary_Compound_List.csv
│   │   └── Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv
│   └── processed/
│       ├── external_validation_asian_maf.csv     # MSK-LUAD 2023 Asian held-out cohort
│       ├── external_validation_provenance.json   # Cohort provenance metadata
│       ├── inference/                            # Precomputed GNN predictions
│       └── xai/                                  # Precomputed multi-hop explanation paths
├── src/
│   ├── data_processing/dataset-pipeline.ipynb & dataset_pipeline_outputs.zip
│   ├── models/training-model.ipynb & training_model_outputs.zip
│   ├── inference/bglc-kg-notebook-3.ipynb & notebook3_all_outputs.zip
│   └── xai/notebook4-xai-model.ipynb & notebook4_all_outputs.zip
├── webapp/
│   ├── app.py                  # Flask backend & REST API endpoints
│   ├── templates/index.html    # Modern clinical dashboard UI
│   ├── static/style.css        # Clinical theme styling
│   ├── static/script.js        # Interactive vis.js graph & inference controls
│   └── static/figures/         # 16 publication figures (300 DPI)
└── scripts/
    ├── utils/                  # Extraction & validation utilities
    └── scratch/                # Working notes and archives
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository & Setup Environment
```bash
git clone https://github.com/your-username/Localized_KG_Drug_Repurposing.git
cd Localized_KG_Drug_Repurposing

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Web Application
```bash
cd webapp
python app.py
```
Open your browser at `http://127.0.0.1:5000` to interact with:
- **Interactive Knowledge Graph Canvas**: Explore 6,736 biological entities and 22,095 relations rendered with force-directed physics (`vis.js`).
- **Patient Inference Studio**: Select patient presets (e.g., `PATIENT_BGLC_001`) or enter custom somatic mutation sets to receive ranked drug candidates with affinity gauges.
- **Mechanistic Evidence Paths**: Inspect multi-hop biological explanations connecting mutations through signaling cascades to drug targets.
- **Drug Library Explorer**: Browse 1,066 approved & investigational antineoplastic compounds with SMILES, molecular weight, and target indications.
- **Publication Figure Gallery**: View high-resolution 300 DPI analytical charts.

---

## 📜 Pipeline Workflow

```
[AACR GENIE] [Open Targets] [ChEMBL] [STRING PPI] [Reactome] [GDSC2 / PRISM]
                               │
                               ▼
        Notebook 1: Knowledge Graph Integration (dataset-pipeline.py)
              (6,736 Nodes, 22,095 Edges, Verified Real Data)
                               │
                               ▼
        Notebook 2: Multimodal GNN Link Prediction (training-model.py)
           (ESM-2 Embeddings + Morgan Fingerprints + Bilinear BPR)
                               │
                               ▼
        Notebook 3: Personalized Patient Inference (bglc-kg-notebook-3.py)
            (Patient Profiling, S_final = 0.7 S_global + 0.3 S_affinity)
                               │
                               ▼
        Notebook 4: Explainable AI Engine (notebook4-xai-model.py)
             (BFS Multi-Hop Path Search + Saliency Heatmaps)
                               │
                               ▼
        Full-Stack Clinical Dashboard (webapp/app.py)
```

---

## 📑 Citation & Data Ethics

This project uses exclusively public, anonymized, and peer-reviewed open datasets:
- **cBioPortal & AACR Project GENIE**: Genomic data licensed for research use.
- **ChEMBL & Open Targets Platform**: Open data licensed under CC-BY-SA 3.0 / CC0.
- **Reactome & STRING**: Open academic bioinformatics knowledgebases.
- **MSK-LUAD 2023 Cohort**: Lengel et al., *Cancer Cell* 2023. Genomic mapping of metastatic organotropism in lung adenocarcinoma.
