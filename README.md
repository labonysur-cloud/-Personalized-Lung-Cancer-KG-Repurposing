# An Explainable Knowledge Graph-Based Framework for Personalized Drug Repurposing for Bangladeshi Lung Cancer Patients

## Abstract

Lung cancer remains one of the most prominent health challenges in Bangladesh, marked by high mortality rates and limited clinical access to targeted precision therapies. Traditional de novo drug discovery is an extraordinarily slow and expensive process. While computational drug repurposing offers a cost-effective alternative, current AI-driven models suffer from two major barriers: geographical and genomic bias (relying almost exclusively on Western cohorts) and the black-box problem (lacking transparent biological reasoning for clinicians).

This repository implements a localized, heterogeneous biomedical knowledge graph coupled with Graph Neural Networks (Heterogeneous GraphSAGE) and path-based Explainable AI (XAI) to perform personalized drug repurposing specifically for non-small cell lung cancer (NSCLC). The framework enforces a strict real-data-only policy across every stage of the pipeline — no synthetic records, no fabricated relationships, and no unsupported ancestral inferences.

---

## Research Objectives

1. **Construct a real-data NSCLC Knowledge Graph** — Aggregate clinically verified somatic mutation profiles from the AACR GENIE cohort and integrate them with global drug, target, and pathway repositories.
2. **Implement GNNs for link prediction** — Train a Heterogeneous GraphSAGE model to learn graph embeddings and predict high-confidence drug–disease associations.
3. **Extract explainable biological pathways via XAI** — Traverse the graph to extract human-readable molecular paths that provide mechanistic justification for each predicted drug candidate.
4. **Validate in silico against experimental drug-response data** — Cross-reference predictions against GDSC2 IC50/AUC sensitivity measurements.

---

## Pipeline Overview

```
[ AACR GENIE NSCLC Mutations ]     [ Open Targets Drug Indications ]     [ ChEMBL Molecule Properties ]
              |                                    |                                    |
              +------------------------------------+------------------------------------+
                                                   |
                                       [ STEP 1: dataset-pipeline.ipynb ]
                                  Real-data KG Construction & EDA
                                  (8_kg_nodes.csv, 8_kg_edges.csv)
                                                   |
                                       [ STEP 2: Model Training ]
                               Heterogeneous GraphSAGE link prediction
                                                   |
                                       [ STEP 3: Patient Inference ]
                               Personalized drug candidate scoring
                                                   |
                                       [ STEP 4: XAI Explanation ]
                               Mechanistic path extraction via NetworkX
                                                   |
                                       [ STEP 5: Web Application ]
                               Interactive KG visualization dashboard
```

---

## Dataset Architecture

This section documents every data source actually integrated in the current pipeline (`src/data_processing/dataset-pipeline.ipynb`). Records and statistics are taken directly from the pipeline's own audit output (`data/raw/bglc_dataset_complete_backup/final_audit.json` and `provenance.json`), run on **2026-09-16 UTC**.

> **Policy:** Only sources that are queried and whose records appear in the final knowledge graph files (`8_kg_nodes.csv`, `8_kg_edges.csv`) are listed here. No prospective or planned integrations are included.

---

### Primary Data Sources

#### 1. AACR Project GENIE — via cBioPortal REST API

| Property | Value |
| :--- | :--- |
| **Access URL** | `https://genie.cbioportal.org/api` |
| **Study Used** | `nsclc_public_genie_bpc` — GENIE BPC NSCLC v2.0-public |
| **Molecular Profile** | `nsclc_public_genie_bpc_mutations` (MUTATION_EXTENDED) |
| **Target Genes** | EGFR (Entrez 1956), ALK (238), TP53 (7157), KRAS (3845), MET (4233) |
| **Records extracted** | 2,591 mutation records |
| **Unique samples** | 1,700 |
| **Unique somatic variants** | 874 |
| **Fields captured** | Sample ID, Patient ID, Gene, Protein Change, Chromosome, Start/End Position, Ref/Alt Allele, Mutation Type, Functional Impact, VAF |
| **KG edge type produced** | `HAS_MUTATION` (Sample → Variant), `IN_GENE` (Variant → Target) |
| **Important limitation** | GENIE does not record Bangladeshi or Bengali ancestry. No ancestral inference is made from this dataset. Records are used solely as NSCLC somatic mutation evidence. |
| **Output file** | `data/raw/bglc_dataset_complete_backup/1_genie_nsclc_target_mutations.csv` |

---

#### 2. Open Targets Platform — GraphQL API v4

| Property | Value |
| :--- | :--- |
| **Access URL** | `https://api.platform.opentargets.org/api/v4/graphql` |
| **Data release** | 26.06 (API version 26.6.3) |
| **Disease resolved** | non-small cell lung carcinoma (`MONDO_0005233`) |
| **Drug-indication records** | 11,280 (all NSCLC clinical candidate rows) |
| **Seed drug-target rows** | 106 (drugs with confirmed mechanism on EGFR, ALK, TP53, KRAS, or MET) |
| **Verified drug-target pairs** | 96 (after deduplication) |
| **Mechanism-query warnings** | 429 drugs returned no mechanismsOfAction data (logged, not fabricated) |
| **KG edge types produced** | `INDICATED_FOR` (Drug → Disease), `TARGETS` (Drug → Target) |
| **Output files** | `2_open_targets_nsclc_drug_indications.csv`, `2_open_targets_drug_target_seed_edges.csv`, `2_open_targets_drug_mechanism_warnings.csv` |

---

#### 3. ChEMBL — REST API

| Property | Value |
| :--- | :--- |
| **Access URL** | `https://www.ebi.ac.uk/chembl/api/data` |
| **Endpoint used** | `/molecule.json` (batch query by `molecule_chembl_id__in`) |
| **Molecules requested** | 1,072 |
| **Molecules returned** | 1,072 (0 missing) |
| **Fields captured** | ChEMBL ID, Preferred Name, Canonical SMILES, Molecular Weight, ALogP, Molecule Type, Max Phase |
| **Role in KG** | Provides molecular metadata for all Drug nodes |
| **Output files** | `3_chembl_drug_properties.csv`, `3_nsclc_seed_drug_target_integrated.csv` |

---

#### 4. STRING Database — REST API

| Property | Value |
| :--- | :--- |
| **Access URL** | `https://string-db.org/api` |
| **Species** | Human (taxon ID 9606) |
| **Query** | Protein interaction network for the 5 target genes (EGFR, ALK, TP53, KRAS, MET) |
| **Minimum interaction score** | 0.7 (high confidence) |
| **Interactions returned** | 8 edges |
| **Score range observed** | 0.772 (TP53–ALK) to 0.997 (KRAS–EGFR) |
| **KG edge type produced** | `INTERACTS_WITH` (Target → Target) |
| **Note** | Only 8 edges were returned because the query is restricted to the 5 seed target genes. No all-against-all PPI expansion was performed. |
| **Output file** | `4_string_ppi_edges.csv`, `4_string_identifier_mapping.csv` |

---

#### 5. Reactome Content Service — REST API

| Property | Value |
| :--- | :--- |
| **Access URL** | `https://reactome.org/ContentService` |
| **Query method** | Pathway lookup per UniProt accession for each target gene |
| **Pathway-gene records** | 184 |
| **Unique pathways** | 167 |
| **Genes covered** | ALK, EGFR, KRAS, MET, TP53 |
| **Fields captured** | Target gene, UniProt ID, Reactome Pathway ID (R-HSA-*), Pathway Name |
| **KG edge type produced** | `PART_OF_PATHWAY` (Target → Pathway) |
| **Output file** | `5_reactome_pathways.csv` |

---

#### 6. GDSC2 — Genomics of Drug Sensitivity in Cancer (Bulk Download)

| Property | Value |
| :--- | :--- |
| **Source** | Wellcome Sanger Institute / GDSC2 |
| **Release used** | `GDSC2_fitted_dose_response_24Jul22.csv` (24 July 2022) |
| **Download** | [cancerrxgene.org bulk downloads](https://www.cancerrxgene.org/downloads/bulk_download) |
| **Records integrated** | 2,878 |
| **Drugs matched** | Osimertinib: 957 records, Erlotinib: 955 records, Crizotinib: 966 records |
| **Drugs not found** | Alectinib: 0 records, Sotorasib: 0 records (absent from this GDSC2 release — not substituted or fabricated) |
| **Fields used** | Drug name, COSMIC cell line ID, LN_IC50, AUC |
| **KG edge type produced** | `TESTED_IN_GDSC2` (Drug → Cell Line) |
| **Role** | In-silico validation of drug sensitivity across NSCLC-relevant cell lines |
| **Output file** | `6_gdsc2_ic50_auc_validation.csv` |

---

#### 7. PRISM Repurposing Dataset — Diagnostic Only

| Property | Value |
| :--- | :--- |
| **Source** | Broad Institute PRISM Repurposing Public 23Q2 |
| **File** | `Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv` |
| **Status** | Schema inspected; compound-name-to-drug mapping was **not performed** because verified BRD identifier annotation was unavailable |
| **Records integrated into KG** | 0 |
| **Output file** | `7_prism_matrix_diagnostic.csv` (schema only), `7_prism_matrix_schema.csv` |

> **Note:** The PRISM file is present in the repository for schema documentation purposes. No PRISM-derived edges appear in `8_kg_edges.csv`. This is documented explicitly in `final_audit.json` under `prism_audit.drug_mapping_performed: false`.

---

### Secondary Dataset — Generated Knowledge Graph

The pipeline produces a custom secondary dataset from the six primary sources above. This is the actual input to model training.

| File | Contents | Records |
| :--- | :--- | :--- |
| `8_kg_nodes.csv` | All KG nodes with Node ID, Node Type, Label, Source | **5,354 nodes** |
| `8_kg_edges.csv` | All KG edges with Source ID, Target ID, Relation, Source | **9,934 edges** |
| `8_kg_summary.json` | Node and edge type breakdown | — |
| `8_verified_drug_target_pairs.csv` | Drug–target pairs verified via Open Targets mechanisms | 96 pairs |

**Node type breakdown:**

| Node Type | Count | Source |
| :--- | :--- | :--- |
| Sample | 1,700 | AACR GENIE |
| Drug | 1,072 | Open Targets + ChEMBL |
| Cell Line | 967 | GDSC2 |
| Variant | 874 | AACR GENIE |
| Pathway | 167 | Reactome |
| Target | 5 | Open Targets (EGFR, ALK, TP53, KRAS, MET) |
| Disease | 1 | Open Targets (MONDO_0005233) |
| **Total** | **5,354** | |

**Edge type breakdown:**

| Relation | Count | Meaning |
| :--- | :--- | :--- |
| `HAS_MUTATION` | 2,591 | Sample carries a somatic variant |
| `INDICATED_FOR` | 1,072 | Drug has NSCLC clinical indication |
| `TESTED_IN_GDSC2` | 2,878 | Drug tested in a cancer cell line (IC50/AUC) |
| `IN_GENE` | 874 | Somatic variant maps to a target gene |
| `PART_OF_PATHWAY` | 184 | Target gene participates in a Reactome pathway |
| `TARGETS` | 96 | Drug has verified mechanism on a seed target gene |
| `INTERACTS_WITH` | 8 | Protein–protein interaction from STRING |
| **Total** | **9,934** | |

**Integrity audit results (from `final_audit.json`, run 2026-09-16):**

- Duplicate node IDs: 0
- Duplicate edges: 0
- Dangling edges (edges referencing missing nodes): 0
- Synthetic data generated: No
- Fabricated relationships: No
- Unsupported ancestral inferences: No

---

## Known Limitations

The following limitations are documented transparently and are recorded verbatim in `data/raw/bglc_dataset_complete_backup/provenance.json`:

1. **Ancestry & Proxy Cohort:** The external validation cohort is sourced from the MSK-LUAD 2023 "Asian-ancestry" subset. It is used as a proxy due to the scarcity of publicly available, large-scale Bangladeshi genomic data. A genuinely Bangladesh-specific population layer requires a separately matched local cohort.
2. **GDSC2 drug gaps:** Alectinib and Sotorasib returned zero records in the GDSC2 `24Jul22` release and were not substituted with approximations.
3. **PRISM not integrated:** PRISM compound-to-drug-name mapping was not completed due to unverified BRD identifier annotations. No PRISM data appears in the KG.
4. **Model performance vs. Baselines:** The GNN achieves an AUROC of ~0.85 on the held-out test set. However, classical baselines like XGBoost outperform the GNN on raw node features (AUROC ~0.93), indicating that message-passing provides limited marginal gain on this sparse graph.
5. **STRING edge count:** Only 8 PPI edges are present because the query is intentionally restricted to pairwise interactions among the 5 seed genes. No broader interactome expansion was performed.
6. **Target-Embedding Collapse:** Diagnostics reveal the GNN decoder may produce near-identical drug rankings across different target genes, suggesting predictions are strongly driven by drug-side Morgan fingerprint features rather than nuanced target embeddings.
7. **XAI Saliency Proxy:** Due to computational constraints preventing full-graph backpropagation on 22k edges, gradient saliency is computed via a first-order input-projection approximation. It does not perfectly reflect the full message-passing model.
8. **Untrained Identity Embeddings:** The model relies on random (untrained) identity embeddings for five node types (`sample`, `variant`, `pathway`, `disease`, `cell_line`), limiting the incorporation of real biological features for these entities.

---

## Reproducibility

### Environment Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ is required. Key dependencies: `torch`, `torch-geometric`, `pandas`, `networkx`, `requests`, `tqdm`, `matplotlib`, `seaborn`, `flask`.

### Step 1 — Dataset Construction

Run `src/data_processing/dataset-pipeline.ipynb` on Kaggle (recommended) or locally.

**Requires:** A valid AACR GENIE API token stored as a Kaggle Secret under the key `GENIE_AUTH_TOKEN`. Access to GENIE requires registration at [genie.cbioportal.org](https://genie.cbioportal.org).

**Produces:**
- `data/raw/bglc_dataset_complete_backup/` — all CSV, JSON, and PNG outputs listed above
- 16 EDA figures under `data/raw/bglc_dataset_complete_backup/figures/`

### Step 2 — Model Training

Run `src/models/training-model.ipynb`.

**Requires:** The graph files from Step 1.

### Step 3 — Patient Inference

Run `src/inference/bglc-kg-notebook-3.ipynb`.

### Step 4 — XAI Explanation

Run `src/xai/notebook4-xai-model.ipynb`.

### Step 5 — Web Application

```bash
cd webapp
python app.py
```

Open `http://127.0.0.1:5000` in a browser. The dashboard loads data directly from the CSV/JSON files in `data/raw/bglc_dataset_complete_backup/`.

---

## Repository Structure

```
.
├── src/
│   ├── data_processing/
│   │   └── dataset-pipeline.ipynb                  # Step 1: KG construction pipeline
│   ├── models/
│   │   └── training-model.ipynb   # Step 2: HeteroGraphSAGE training
│   ├── inference/
│   │   └── bglc-kg-notebook-3.ipynb  # Step 3: Patient inference
│   └── xai/
│       └── notebook4-xai-model.ipynb    # Step 4: XAI path extraction
├── webapp/
│   ├── app.py                             # Flask backend (5 API routes)
│   ├── templates/index.html               # 4-tab dashboard UI
│   └── static/
│       ├── script.js
│       ├── style.css
│       └── figures/                       # 16 EDA PNGs
├── data/
│   └── raw/
│       └── bglc_dataset_complete_backup/  # All pipeline output files
├── requirements.txt
└── README.md
```

---

## Comprehensive Literature Review

| Author & Reference | Dataset Used | Model / Algorithm | Key Limitation |
| :--- | :--- | :--- | :--- |
| Ryu et al. (2026) [1] | OncoKB, PubMed, TxGNN KG, CPTAC | Rule-based heuristic prioritization (IDAP) | Non-causal co-mentions; heuristic scores sensitive to weights; lacks deep XAI path extraction |
| Perdomo-Quinteiro et al. (2026) [2] | NeDRex KG, DrugMechDB | Heterogeneous GraphSAGE + XAIPath | Path evaluation increases computation exponentially; lacks patient-level multi-omics |
| Khodadadi AghGhaleh et al. (2026) [3] | RepoDB, SIDER, STRING, DisGeNET | Word2Vec + Dual-Channel 1D-CNN | Relies on trial-and-error grid search; lacks an XAI module |
| Li & Xie (2026) [4] | TCGA, NCG, COSMIC, PPI | MNDGNN (Multiplex Directed GNN) | Identifies driver genes, not drug repurposing candidates |
| Gonzalez-Cavazos et al. (2026) [5] | MIND KG, DrugMechDB | DBR-X (Case-Based Reasoning + GraphSAGE) | Similarity retrieval relies on inner products; lacks localized genomic profiling |
| Islam et al. (2023) [6] | NICRH Hospital Registry (Bangladesh) | Statistical survival analysis | Purely observational; no AI/GNN modeling or drug repurposing |
| Aamer et al. (2026) [7] | PrimeKG, FDA Approvals | COMIC (Contrastive Masking) | Performance degrades on sparse graphs; DDI congestion obscures mechanistic paths |
| Abo-Dahab et al. (2026) [8] | ChEMBL 36 | TransR, ComplEx, Heterogeneous GNN | Transductive setup limits cold-start entity generalization |
| Xiong et al. (2025) [9] | BioSNAP, DrugBank, BindingDB | Geometric GNN (GPS-DTI) with CAM | Focuses on paired binding affinity rather than patient knowledge graphs |
| Khan et al. (2025) [10] | DrugBank, RCSB PDB | Molecular docking & MD simulations | Purely structural; lacks population-specific genomics or GNN link prediction |
| Wu et al. (2025) [11] | Multicenter NSCLC cohort | Integrated ML survival framework | Focuses on survival modeling; lacks XAI graph path extraction |

---

## References

[1] Y. Ryu, H.-E. Jeong, and J.-Y. An, "IDAP: An integrated literature- and knowledge-graph-driven evidence prioritization pipeline for precision oncology," *Bioinformatics*, vol. 42, 2026.

[2] P. Perdomo-Quinteiro, E. Guney, and A. Belmonte-Hernández, "Generating explainable hypotheses for drug repurposing with graph neural networks," *Sci. Rep.*, vol. 16, 2026.

[3] M. Khodadadi AghGhaleh et al., "ConvAHKG: Action-based hybrid knowledge graph with a dual-channel convolutional approach for drug repurposing," *Sci. Rep.*, vol. 16, 2026.

[4] P. Li and M. Xie, "Multiplex networks-based directed graph neural networks for cancer driver gene identification," *PLOS Comput. Biol.*, vol. 22, 2026.

[5] A. C. Gonzalez-Cavazos, R. Tu, M. Sinha, and A. I. Su, "A case-based explainable graph neural network framework for mechanistic drug repositioning," *Bioinformatics*, vol. 42, 2026.

[6] M. R. Islam et al., "Lung cancer in Bangladesh," *J. Thorac. Oncol.*, vol. 18, pp. 972–980, 2023.

[7] N. Aamer, M. N. Asim, and A. Dengel, "COMIC: Explainable drug repurposing via contrastive masking for interpretable connections," *BMC Bioinformatics*, vol. 27, 2026.

[8] Y. Abo-Dahab, R. Hernández, and I. C. Arechiga Durán, "Pharmacology knowledge graphs enable drug repurposing without chemical structure information," *Discov. Artif. Intell.*, vol. 6, 2026.

[9] A. Xiong et al., "An interpretable geometric graph neural network for enhancing the generalizability of drug-target interaction prediction," *BMC Biol.*, vol. 23, 2025.

[10] M. S. Khan, A. Shamsi, A. Zuberi, and M. Shahwan, "In silico repurposing of FDA-approved drugs against MEK1: Structural and dynamic insights into lung cancer therapeutics," *Front. Pharmacol.*, vol. 16, 2025.

[11] X. Wu et al., "Integrated machine learning survival framework for consensus modeling in a large multicenter cohort of NSCLC resistant to aumolertinib," *Sci. Rep.*, vol. 15, 2025.
