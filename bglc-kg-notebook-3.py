# ==============================================================================
# CELL 1: Package installation
# ==============================================================================
import importlib, subprocess, sys

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *args])

if importlib.util.find_spec("torch_geometric") is None:
    pip("torch-geometric")
    print("Installed torch-geometric")
else:
    print("torch-geometric already available")

print("All packages ready.")

#================================================================================

# ==============================================================================
# CELL 2: Imports and device setup
# ==============================================================================
import os, json, pickle, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv

warnings.filterwarnings("ignore")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device :", DEVICE)
if DEVICE.type == "cuda":
    print("GPU    :", torch.cuda.get_device_name(0))

#================================================================================

# ==============================================================================
# CELL 3: Locate Notebook 2 output artifacts (Kaggle Input Dataset)
# ==============================================================================

GNN_OUTPUT_DIR = None
if Path("/kaggle/input").exists():
    for root, dirs, files in os.walk("/kaggle/input"):
        if "bglc_gnn_model.pt" in files:
            GNN_OUTPUT_DIR = Path(root)
            break

if GNN_OUTPUT_DIR is None:
    for _p in [
        Path("E:/Localized_KG_Drug_Repurposing/data/processed/bglc_gnn_outputs"),
        Path("/kaggle/working/bglc_gnn"),
    ]:
        if (_p / "bglc_gnn_model.pt").exists():
            GNN_OUTPUT_DIR = _p
            break

if GNN_OUTPUT_DIR is None:
    raise FileNotFoundError(
        "Cannot find bglc_gnn_model.pt. "
        "Attach the bglc_gnn_outputs dataset from Notebook 2 as a Kaggle Input."
    )
print("GNN_OUTPUT_DIR :", GNN_OUTPUT_DIR)

KG_DATA_DIR = None
if Path("/kaggle/input").exists():
    for root, dirs, files in os.walk("/kaggle/input"):
        if "8_kg_nodes.csv" in files:
            KG_DATA_DIR = Path(root)
            break

if KG_DATA_DIR is None:
    for _p in [
        Path("E:/Localized_KG_Drug_Repurposing/data/raw/bglc_dataset_complete_backup"),
    ]:
        if (_p / "8_kg_nodes.csv").exists():
            KG_DATA_DIR = _p
            break

if KG_DATA_DIR is None:
    raise FileNotFoundError(
        "Cannot find 8_kg_nodes.csv. Attach the bglc_dataset_complete_backup dataset."
    )
print("KG_DATA_DIR    :", KG_DATA_DIR)

OUTPUT_DIR = (
    Path("/kaggle/working/bglc_inference")
    if Path("/kaggle/working").exists()
    else Path("bglc_inference")
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("OUTPUT_DIR     :", OUTPUT_DIR)

#================================================================================

# ==============================================================================
# Q1 REVISION: BGLC_GNN Architecture (Bilinear + BPR + Multi-Task + Weighted)
# ==============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, HeteroConv

class BPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, pos_scores, neg_scores):
        if pos_scores.dim() == 1 and neg_scores.dim() == 1:
            diff = pos_scores - neg_scores
        else:
            diff = pos_scores.unsqueeze(1) - neg_scores
        loss = -F.logsigmoid(diff).mean()
        return loss

class WeightedHeteroEncoder(nn.Module):
    def __init__(self, num_nodes_dict, feat_dims, hidden_dim, embed_dim, num_layers, dropout, edge_types, node_types):
        super().__init__()
        self.node_types = node_types
        self.feat_dims = feat_dims
        self.node_emb = nn.ModuleDict()
        
        for ntype in node_types:
            if ntype not in feat_dims:
                emb = nn.Embedding(num_nodes_dict[ntype], hidden_dim)
                emb.weight.requires_grad = False
                self.node_emb[ntype] = emb
            else:
                self.node_emb[ntype] = nn.Embedding(num_nodes_dict[ntype], hidden_dim)
                nn.init.xavier_uniform_(self.node_emb[ntype].weight)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {et: SAGEConv((-1, -1), hidden_dim) for et in edge_types}
            self.convs.append(HeteroConv(conv_dict, aggr='sum'))

    def forward(self, x_dict, n_id_dict, edge_index_dict, edge_weight_dict=None):
        z_dict = {}
        for ntype in self.node_types:
            z_dict[ntype] = self.node_emb[ntype](n_id_dict[ntype])
            
        for conv in self.convs:
            z_dict = conv(z_dict, edge_index_dict, edge_weight_dict=edge_weight_dict)
            z_dict = {key: F.relu(x) for key, x in z_dict.items()}
        return z_dict

class BilinearDecoder(nn.Module):
    def __init__(self, hidden_channels, out_channels=1):
        super().__init__()
        self.bilinear = nn.Bilinear(hidden_channels, hidden_channels, out_channels)
    
    def forward(self, z_src, z_dst):
        # FIX: Restored strict 2-argument signature (z_src, z_dst) for backward compatibility 
        # with evaluate_model() and external inference loops across all notebooks.
        out = self.bilinear(z_src, z_dst)
        return out.squeeze(-1)

class BGLC_GNN(nn.Module):
    def __init__(self, num_nodes_dict, feat_dims, cfg, edge_types, node_types):
        super().__init__()
        self.encoder = WeightedHeteroEncoder(num_nodes_dict, feat_dims, cfg["hidden_dim"], cfg["embed_dim"], cfg["num_layers"], cfg["dropout"], edge_types, node_types)
        
        self.decoder = BilinearDecoder(cfg["hidden_dim"])
        
        self.loss_fn = BPRLoss()
        self.src_t = cfg["target_edge"][0]
        self.dst_t = cfg["target_edge"][2]
        self.feat_dims = feat_dims

    def encode(self, graph_data):
        device = next(self.parameters()).device
        x_dict = {ntype: graph_data[ntype].x.to(device) for ntype in graph_data.node_types if ntype in self.feat_dims}
        n_id_dict = {ntype: torch.arange(graph_data[ntype].num_nodes, device=device) for ntype in graph_data.node_types}
        ei_dict = {et: graph_data[et].edge_index.to(device) for et in graph_data.edge_types if hasattr(graph_data[et], 'edge_index')}
        
        edge_weight_dict = None
        
        enc_out = self.encoder(x_dict, n_id_dict, ei_dict, edge_weight_dict)
        return enc_out

    def decode(self, z_dict, pos_ei, neg_ei):
        z_src = z_dict[self.src_t]
        z_dst = z_dict[self.dst_t]
        pos_logits = self.decoder(z_src[pos_ei[0]], z_dst[pos_ei[1]])
        neg_logits = self.decoder(z_src[neg_ei[0]], z_dst[neg_ei[1]])
        loss = self.loss_fn(pos_logits, neg_logits)
        return loss, pos_logits, neg_logits

    def forward(self, graph_data, pos_ei, neg_ei):
        z_dict = self.encode(graph_data)
        return self.decode(z_dict, pos_ei, neg_ei)


#================================================================================

# ==============================================================================
# CELL 5: Load Notebook 2 artifacts
# ==============================================================================

print("Loading Notebook 2 artifacts...")

# 1. Model checkpoint
_ckpt    = torch.load(GNN_OUTPUT_DIR / "bglc_gnn_model.pt", map_location="cpu", weights_only=False)
CFG      = _ckpt["cfg"]
in_dims  = _ckpt["in_dims"]
NODE_TYPES = _ckpt["node_types"]
edge_types = _ckpt["edge_types"]
_ckpt_auroc = _ckpt.get("test_metrics", {}).get("auroc", None)
if _ckpt_auroc is not None:
    print("  [1] Model checkpoint -- AUROC(test)={:.4f}".format(_ckpt_auroc))
else:
    print("  [1] Model checkpoint loaded (AUROC not stored in checkpoint)")
print("      CFG: hidden_dim={}, embed_dim={}, layers={}, dropout={}".format(
    CFG["hidden_dim"], CFG["embed_dim"], CFG["num_layers"], CFG["dropout"]))

# 2. Graph metadata
with open(GNN_OUTPUT_DIR / "graph_metadata.pkl", "rb") as _f:
    META = pickle.load(_f)
global_to_local  = META["global_to_local"]
local_to_global  = META["local_to_global"]
node_id_to_label = META["node_id_to_label"]
node_id_to_type  = META["node_id_to_type"]
type_to_nodes    = META["type_to_nodes"]
print("  [2] Graph metadata loaded")
for t in NODE_TYPES:
    print("      {:12s}: {} nodes".format(t, len(type_to_nodes.get(t, []))))

# 3. Full graph data
data = torch.load(GNN_OUTPUT_DIR / "full_graph_data.pt", map_location=DEVICE, weights_only=False)
print("  [3] Full graph data -- edge types:", len(data.edge_types))

# 4. Pre-computed node embeddings
_z_cpu = torch.load(GNN_OUTPUT_DIR / "node_embeddings.pt", map_location="cpu", weights_only=False)
Z = {k: v.to(DEVICE) for k, v in _z_cpu.items()}
print("  [4] Node embeddings loaded")
for ntype, emb in Z.items():
    print("      {:12s}: {}".format(ntype, tuple(emb.shape)))

#================================================================================

# ==============================================================================
# CELL 6: Reconstruct model and load weights
# ==============================================================================

num_nodes_dict = {ntype: len(type_to_nodes[ntype]) for ntype in NODE_TYPES}

model = BGLC_GNN(
    num_nodes_dict=num_nodes_dict,
    feat_dims=in_dims,
    cfg=CFG,
    edge_types=edge_types,
    node_types=NODE_TYPES,
).to(DEVICE)

model.load_state_dict(_ckpt["model_state"], strict=True)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print("BGLC_GNN loaded: {:,} parameters".format(total_params))

print("\nEmbedding sanity check:")
for ntype, emb in Z.items():
    std = emb.std().item()
    assert std > 1e-3, "FAIL: {} embeddings degenerate (std={:.5f})".format(ntype, std)
    print("  {:12s}: shape={}, std={:.4f}  OK".format(ntype, tuple(emb.shape), std))

print("\nAll embeddings have non-degenerate variance.")

#================================================================================

# ==============================================================================
# CELL 7: Build drug and target label lookup tables from KG CSVs
# ==============================================================================

df_nodes      = pd.read_csv(KG_DATA_DIR / "8_kg_nodes.csv")
df_chembl     = pd.read_csv(KG_DATA_DIR / "3_chembl_drug_properties.csv")
df_targets_ot = pd.read_csv(KG_DATA_DIR / "2_open_targets_drug_target_seed_edges.csv")

# Drug local index -> ChEMBL ID and preferred name
drug_local_to_chembl = {}
drug_local_to_name   = {}
for local_idx, nid in enumerate(type_to_nodes["drug"]):
    cid   = str(nid).replace("DRUG::", "")
    label = node_id_to_label.get(nid, cid)
    row   = df_chembl[df_chembl["Drug_ChEMBL_ID"] == cid]
    pref  = row["Pref_Name"].iloc[0] if not row.empty and pd.notna(row["Pref_Name"].iloc[0]) else label
    drug_local_to_chembl[local_idx] = cid
    drug_local_to_name[local_idx]   = str(pref).title() if pref else cid

# Target local index -> gene symbol
target_local_to_gene = {}
gene_to_target_local = {}
for local_idx, nid in enumerate(type_to_nodes["target"]):
    gene = str(node_id_to_label.get(nid, nid)).strip().upper()
    target_local_to_gene[local_idx] = gene
    gene_to_target_local[gene]      = local_idx

print("Drug nodes   : {:,}".format(len(drug_local_to_chembl)))
print("Target nodes : {:,}".format(len(target_local_to_gene)))
print("Genes in KG  :", sorted(gene_to_target_local.keys()))

#================================================================================

# ==============================================================================
# CELL 8: Define patient profile
# Edit PATIENT_ID, MUTATED_GENES, ALPHA, and TOP_K as needed.
# Only genes present in the KG (17 NSCLC driver genes) are valid.
# ==============================================================================

# ----------------------------------------------------------
# EDIT THIS SECTION for your patient
PATIENT_ID    = "PATIENT_BGLC_001"
MUTATED_GENES = ["EGFR", "TP53"]  # change as needed
ALPHA         = 0.7               # weight for global GNN score
TOP_K         = 20                # number of candidates to return
# ----------------------------------------------------------

valid_genes   = [g.upper() for g in MUTATED_GENES if g.upper() in gene_to_target_local]
invalid_genes = [g.upper() for g in MUTATED_GENES if g.upper() not in gene_to_target_local]

if invalid_genes:
    print("WARNING -- genes not found in KG (ignored): {}".format(invalid_genes))

if not valid_genes:
    raise ValueError(
        "None of the provided genes {} are present in the KG. "
        "Available genes: {}".format(MUTATED_GENES, sorted(gene_to_target_local.keys()))
    )

mutated_gene_local_indices = [gene_to_target_local[g] for g in valid_genes]

print("Patient ID        :", PATIENT_ID)
print("Mutated genes (KG):", valid_genes)
print("Target local idxs :", mutated_gene_local_indices)
print("Alpha (global wt) :", ALPHA)
print("Top-K             :", TOP_K)

#================================================================================

# ==============================================================================
# CELL 9: Personalized Inference Engine
# Uses pre-computed embeddings from Notebook 2 (no re-forward pass needed).
# ==============================================================================

n_drugs   = len(type_to_nodes["drug"])
n_targets = len(type_to_nodes["target"])

src_t = CFG["target_edge"][0]   # "drug"
dst_t = CFG["target_edge"][2]   # "target"

z_drug   = Z[src_t]   # shape: (n_drugs,   embed_dim)
z_target = Z[dst_t]   # shape: (n_targets, embed_dim)

print("Running personalized inference...")
print("  Drug embedding  :", z_drug.shape)
print("  Target embedding:", z_target.shape)

with torch.no_grad():

    # 1. Global drug-target score per mutated gene
    all_gene_scores = []
    for g_local in mutated_gene_local_indices:
        z_t_rep = z_target[g_local].unsqueeze(0).expand(n_drugs, -1)
        logits  = model.decoder(z_drug, z_t_rep)
        scores  = torch.sigmoid(logits).cpu().numpy()
        all_gene_scores.append(scores)

    global_scores = np.mean(all_gene_scores, axis=0)   # (n_drugs,)

    # 2. Personalised affinity: cosine similarity to patient gene centroid
    patient_gene_vec = z_target[mutated_gene_local_indices].mean(dim=0, keepdim=True)
    personal_raw     = F.cosine_similarity(z_drug, patient_gene_vec).cpu().numpy()
    personal_scaled  = (personal_raw + 1.0) / 2.0   # map [-1,1] -> [0,1]

    # 3. Final personalized score
    final_scores = ALPHA * global_scores + (1.0 - ALPHA) * personal_scaled

# Build results DataFrame
records = []
for d_idx in range(n_drugs):
    best_gi = int(np.argmax([all_gene_scores[i][d_idx] for i in range(len(valid_genes))]))
    records.append({
        "Rank"                    : 0,
        "Drug_Name"               : drug_local_to_name[d_idx],
        "ChEMBL_ID"               : drug_local_to_chembl[d_idx],
        "Best_Target_Gene"        : valid_genes[best_gi],
        "Global_GNN_Score"        : round(float(global_scores[d_idx]), 6),
        "Patient_Affinity_Score"  : round(float(personal_scaled[d_idx]), 6),
        "Final_Personalized_Score": round(float(final_scores[d_idx]), 6),
        "Drug_Local_Idx"          : d_idx,
    })

df_results = (
    pd.DataFrame(records)
    .sort_values("Final_Personalized_Score", ascending=False)
    .reset_index(drop=True)
)
df_results["Rank"] = df_results.index + 1

# Enrich with ChEMBL clinical phase
_phase_map = dict(zip(df_chembl["Drug_ChEMBL_ID"], df_chembl["Max_Phase"]))
df_results["Max_Phase"] = df_results["ChEMBL_ID"].map(_phase_map)

# Enrich with mechanism of action
_moa_map = {}
for _, row in df_targets_ot.iterrows():
    gene = str(row.get("Target_Gene_Symbol", "")).upper()
    if gene in valid_genes:
        cid = str(row.get("Drug_ChEMBL_ID", ""))
        moa = str(row.get("Mechanism_of_Action", "")).replace("nan", "")
        act = str(row.get("Action_Type", "")).replace("nan", "")
        if cid and moa:
            _moa_map[cid] = {"moa": moa, "action": act, "gene": gene}

df_results["Mechanism_of_Action"] = df_results["ChEMBL_ID"].map(
    lambda c: _moa_map.get(c, {}).get("moa", ""))
df_results["Action_Type"] = df_results["ChEMBL_ID"].map(
    lambda c: _moa_map.get(c, {}).get("action", ""))
df_results["Verified_KG_Target"] = df_results["ChEMBL_ID"].map(
    lambda c: _moa_map.get(c, {}).get("gene", ""))

_csv_path = OUTPUT_DIR / "personalized_predictions_{}.csv".format(PATIENT_ID)
df_results.to_csv(_csv_path, index=False)

print("\nInference complete -- {:,} drug candidates scored.".format(len(df_results)))
print("Saved:", _csv_path)

display_cols = [
    "Rank", "Drug_Name", "ChEMBL_ID", "Best_Target_Gene",
    "Global_GNN_Score", "Patient_Affinity_Score",
    "Final_Personalized_Score", "Max_Phase", "Action_Type",
]
print("\nTop {} candidates:".format(min(TOP_K, 15)))
print(df_results[[c for c in display_cols if c in df_results.columns]]
      .head(min(TOP_K, 15)).to_string(index=False))

#================================================================================

# ==============================================================================
# CELL 10: Build Ground Truth for Evaluation
#
# Positive set: drug local indices that have a verified TARGETS edge in the KG
# to at least one of the patient's mutated genes.
# Source: 2_open_targets_drug_target_seed_edges.csv (TARGETS edges in 8_kg_edges.csv).
# These drugs are the gold-standard labels for ranking metric computation.
# ==============================================================================

print("Building ground-truth positive set from KG TARGETS edges...")

df_edges = pd.read_csv(KG_DATA_DIR / "8_kg_edges.csv")

# Filter TARGETS edges for the patient's mutated genes
targets_edges = df_edges[df_edges["Relation"] == "TARGETS"].copy()

# Build ChEMBL ID -> drug local index map
chembl_to_drug_local = {v: k for k, v in drug_local_to_chembl.items()}

gt_drug_local_indices = set()
for _, row in targets_edges.iterrows():
    src_id  = str(row["Source_ID"]).replace("DRUG::", "")
    dst_id  = str(row["Target_ID"]).replace("TARGET::", "")
    gene    = dst_id.strip().upper()
    if gene in valid_genes and src_id in chembl_to_drug_local:
        gt_drug_local_indices.add(chembl_to_drug_local[src_id])

# Fallback: also check by gene symbol in target node labels
for _, row in targets_edges.iterrows():
    src_id = str(row["Source_ID"]).replace("DRUG::", "")
    dst_id = str(row["Target_ID"])
    # Try looking up gene symbol via node label
    lbl = str(node_id_to_label.get(dst_id, "")).upper()
    if lbl in valid_genes and src_id in chembl_to_drug_local:
        gt_drug_local_indices.add(chembl_to_drug_local[src_id])

# Also include drugs verified in Open Targets seed edges CSV
for _, row in df_targets_ot.iterrows():
    gene = str(row.get("Target_Gene_Symbol", "")).upper()
    cid  = str(row.get("Drug_ChEMBL_ID", ""))
    if gene in valid_genes and cid in chembl_to_drug_local:
        gt_drug_local_indices.add(chembl_to_drug_local[cid])

gt_drug_local_indices = list(gt_drug_local_indices)

print("  Positive (ground-truth) drugs for genes {}: {}".format(
    valid_genes, len(gt_drug_local_indices)))

if len(gt_drug_local_indices) == 0:
    print(
        "WARNING: No ground-truth positive drugs found for genes {}. "
        "Ranking metrics (P@K, MRR, MAP, NDCG) will be zero. "
        "Check that TARGETS edges exist for these genes in 8_kg_edges.csv.".format(valid_genes)
    )

# Print which verified drugs are in the ground truth
gt_names = [
    "{} ({})".format(drug_local_to_name.get(i, i), drug_local_to_chembl.get(i, ""))
    for i in gt_drug_local_indices
]
print("  Ground-truth drugs:", gt_names[:20])
if len(gt_names) > 20:
    print("  ... and {} more".format(len(gt_names) - 20))

#================================================================================

# ==============================================================================
# CELL 11: Compute All Evaluation Metrics
#
# Metrics:
#   Precision@K    -- fraction of top-K drugs that are ground-truth positives
#   Recall@K       -- fraction of all positives retrieved in top-K
#   Hit Rate@K     -- 1 if at least one positive is in top-K, else 0
#   F1@K           -- harmonic mean of P@K and R@K
#   MRR            -- 1 / rank of first positive in ranked list
#   MAP@K          -- mean of precision values at each rank where a positive is retrieved
#   NDCG@K         -- normalized discounted cumulative gain
#   AUROC          -- area under the ROC curve (binary: positive vs negative)
#   AUPRC          -- area under the precision-recall curve
#   Score Gap      -- mean score of positives minus mean score of negatives
#   Score Ratio    -- mean score of positives divided by mean score of all drugs
# ==============================================================================

K_VALUES = [1, 3, 5, 10, 20, 50]

# Ranked list of drug local indices by final personalized score (descending)
ranked_drug_indices = df_results["Drug_Local_Idx"].tolist()
gt_set = set(gt_drug_local_indices)
n_pos  = len(gt_set)
n_total = len(ranked_drug_indices)

# Binary relevance vector aligned to ranked order
relevance = np.array([1 if idx in gt_set else 0 for idx in ranked_drug_indices])

# Score vector aligned to ranked order
score_vector = df_results["Final_Personalized_Score"].values

# Binary label vector (same length as all drugs) for AUROC / AUPRC
binary_labels = np.array([1 if i in gt_set else 0 for i in range(n_total)])


def precision_at_k(relevance, k):
    if k == 0:
        return 0.0
    return float(relevance[:k].sum()) / k


def recall_at_k(relevance, k, n_pos):
    if n_pos == 0:
        return 0.0
    return float(relevance[:k].sum()) / n_pos


def hit_rate_at_k(relevance, k):
    return 1.0 if relevance[:k].sum() > 0 else 0.0


def f1_at_k(p, r):
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def mean_reciprocal_rank(relevance):
    for rank, rel in enumerate(relevance, start=1):
        if rel == 1:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(relevance, k):
    """
    AP@K: mean of precision values at each rank where a relevant item is retrieved,
    clipped to top-K.
    """
    relevance_k = relevance[:k]
    n_pos_k     = relevance_k.sum()
    if n_pos_k == 0:
        return 0.0
    cumulative  = 0.0
    running_tp  = 0
    for i, rel in enumerate(relevance_k, start=1):
        if rel == 1:
            running_tp += 1
            cumulative += running_tp / i
    return cumulative / n_pos_k


def mean_average_precision(relevance, k):
    """
    MAP@K: for a single query, MAP@K = AP@K.
    Returned as-is (caller can average over multiple queries if needed).
    """
    return average_precision_at_k(relevance, k)


def dcg_at_k(relevance, k):
    relevance_k = relevance[:k].astype(float)
    positions   = np.arange(2, k + 2)  # positions 2..k+1
    return float(np.sum(relevance_k / np.log2(positions[:len(relevance_k)])))


def ndcg_at_k(relevance, k, n_pos):
    actual_dcg = dcg_at_k(relevance, k)
    # Ideal DCG: all positives ranked first
    ideal_rel  = np.ones(min(n_pos, k))
    ideal_dcg  = dcg_at_k(ideal_rel, k)
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


# Compute all metrics
metric_rows = []
for k in K_VALUES:
    p    = precision_at_k(relevance, k)
    r    = recall_at_k(relevance, k, n_pos)
    hr   = hit_rate_at_k(relevance, k)
    f1   = f1_at_k(p, r)
    ap   = average_precision_at_k(relevance, k)
    nd   = ndcg_at_k(relevance, k, n_pos)
    metric_rows.append({
        "K"         : k,
        "Precision@K": round(p, 6),
        "Recall@K"   : round(r, 6),
        "HitRate@K"  : round(hr, 6),
        "F1@K"       : round(f1, 6),
        "MAP@K"      : round(ap, 6),
        "NDCG@K"     : round(nd, 6),
    })

df_metrics = pd.DataFrame(metric_rows)

# MRR (single value)
mrr = mean_reciprocal_rank(relevance)

# AUROC and AUPRC (require at least one positive and one negative)
if n_pos > 0 and n_pos < n_total:
    auroc = roc_auc_score(relevance, score_vector)  # FIX: Aligned labels to sorted score_vector
    auprc = average_precision_score(relevance, score_vector)  # FIX: Aligned labels to sorted score_vector
else:
    auroc = float("nan")
    auprc = float("nan")
    print("WARNING: AUROC/AUPRC undefined (n_pos={}, n_total={})".format(n_pos, n_total))

# Score gap metrics
pos_scores_arr = score_vector[binary_labels == 1]
neg_scores_arr = score_vector[binary_labels == 0]
score_gap   = float(pos_scores_arr.mean() - neg_scores_arr.mean()) if n_pos > 0 else float("nan")
score_ratio = float(pos_scores_arr.mean() / (neg_scores_arr.mean() + 1e-9)) if n_pos > 0 else float("nan")

# Rank of first positive
first_pos_rank = next((r + 1 for r, rel in enumerate(relevance) if rel == 1), None)

print("=" * 70)
print("FULL EVALUATION METRICS -- Patient: {}  Mutations: {}".format(PATIENT_ID, valid_genes))
print("Ground-truth positive drugs: {}  Total drugs: {:,}".format(n_pos, n_total))
print("=" * 70)
print("\n[1] RANKING METRICS (K-based)")
print("-" * 70)
print(df_metrics.to_string(index=False))
print("\n[2] GLOBAL RANKING METRICS")
print("-" * 70)
print("  MRR  (Mean Reciprocal Rank)       : {:.6f}".format(mrr))
_fmt_val = lambda v: f"{v:.6f}" if v is not None and not __import__("math").isnan(v) else "N/A (undefined)"
print("  AUROC (ROC AUC, known vs novel)   : " + _fmt_val(auroc))
print("  AUPRC (PR AUC, known vs novel)    : " + _fmt_val(auprc))
print("\n[3] SCORE QUALITY METRICS")
print("-" * 70)
print("  Mean score (positive drugs)       : {:.6f}".format(pos_scores_arr.mean() if n_pos > 0 else float("nan")))
print("  Mean score (negative drugs)       : {:.6f}".format(neg_scores_arr.mean() if len(neg_scores_arr) > 0 else float("nan")))
print("  Score gap (pos mean - neg mean)   : {:.6f}".format(score_gap))
print("  Score ratio (pos mean / neg mean) : {:.6f}".format(score_ratio))
print("  Std score (positive drugs)        : {:.6f}".format(pos_scores_arr.std() if n_pos > 0 else float("nan")))
print("  Std score (negative drugs)        : {:.6f}".format(neg_scores_arr.std() if len(neg_scores_arr) > 0 else float("nan")))
print("  Rank of first positive drug       : {}".format(first_pos_rank))
print("=" * 70)

#================================================================================

# ==============================================================================
# CELL 12: Clinical Phase Distribution in Top-K
# ==============================================================================

print("[4] CLINICAL PHASE DISTRIBUTION IN TOP-K")
print("-" * 70)

phase_rows = []
for k in K_VALUES:
    df_k = df_results.head(k)
    phase_counts = df_k["Max_Phase"].fillna(0).value_counts().sort_index()
    phase4 = int((df_k["Max_Phase"].fillna(0) == 4).sum())
    phase3 = int((df_k["Max_Phase"].fillna(0) == 3).sum())
    phase2 = int((df_k["Max_Phase"].fillna(0) == 2).sum())
    phase1 = int((df_k["Max_Phase"].fillna(0) == 1).sum())
    pre    = int((df_k["Max_Phase"].fillna(0) == 0).sum())
    phase_rows.append({
        "K"       : k,
        "Phase4"  : phase4,
        "Phase3"  : phase3,
        "Phase2"  : phase2,
        "Phase1"  : phase1,
        "Pre/None": pre,
        "Frac_Phase4": round(phase4 / k, 4),
    })

df_phase = pd.DataFrame(phase_rows)
print(df_phase.to_string(index=False))

print("\n[5] GROUND-TRUTH DRUG RANKS IN FULL RANKED LIST")
print("-" * 70)
gt_rank_info = []
for g_idx in gt_drug_local_indices:
    pos_in_ranked = next(
        (rank for rank, ridx in enumerate(ranked_drug_indices, start=1) if ridx == g_idx),
        None
    )
    gt_rank_info.append({
        "Drug_Name"  : drug_local_to_name.get(g_idx, str(g_idx)),
        "ChEMBL_ID"  : drug_local_to_chembl.get(g_idx, ""),
        "Rank"       : pos_in_ranked,
        "Final_Score": round(float(final_scores[g_idx]), 6),
    })

df_gt_ranks = (
    pd.DataFrame(gt_rank_info)
    .sort_values("Rank")
    .reset_index(drop=True)
)
print(df_gt_ranks.to_string(index=False))

#================================================================================

# ==============================================================================
# CELL 13: Validation Assertions
# ==============================================================================

print("=" * 60)
print("CELL 13 -- Inference Validation")
print("=" * 60)

assert len(df_results) > 0, \
    "FAIL: No drug candidates"
assert df_results["Final_Personalized_Score"].max() <= 1.0 + 1e-6, \
    "FAIL: Score > 1.0 detected ({:.4f})".format(df_results["Final_Personalized_Score"].max())
assert df_results["Final_Personalized_Score"].min() >= -1e-6, \
    "FAIL: Negative score detected ({:.4f})".format(df_results["Final_Personalized_Score"].min())
assert df_results["Rank"].is_monotonic_increasing, \
    "FAIL: Ranks not sorted monotonically"
assert 0.0 <= mrr <= 1.0, \
    "FAIL: MRR out of bounds ({:.4f})".format(mrr)
assert df_metrics["NDCG@K"].between(0.0, 1.0 + 1e-9).all(), \
    "FAIL: NDCG@K out of [0,1] range"
assert df_metrics["Precision@K"].between(0.0, 1.0 + 1e-9).all(), \
    "FAIL: Precision@K out of [0,1] range"

print("  Candidates scored                 : {:,}".format(len(df_results)))
print("  Score range                       : [{:.4f}, {:.4f}]".format(
    df_results["Final_Personalized_Score"].min(),
    df_results["Final_Personalized_Score"].max()))
print("  MRR                               : {:.4f}".format(mrr))
print("  AUROC                             : {:.4f}".format(auroc))
print("  AUPRC                             : {:.4f}".format(auprc))
print("  NDCG@10                           : {:.4f}".format(
    df_metrics.loc[df_metrics["K"] == 10, "NDCG@K"].values[0]
    if 10 in df_metrics["K"].values else float("nan")))
print("  #1 drug                           : {} ({})".format(
    df_results.iloc[0]["Drug_Name"], df_results.iloc[0]["ChEMBL_ID"]))
print("  #1 final score                    : {:.4f}".format(
    df_results.iloc[0]["Final_Personalized_Score"]))

print("\n  PASSED -- All inference and metric assertions satisfied.")
print("=" * 60)

#================================================================================

# ==============================================================================
# CELL 14: Evaluation Metric Plots
# Plot 1: Precision@K, Recall@K, F1@K, NDCG@K vs K (line chart)
# Plot 2: ROC curve and Precision-Recall curve
# Plot 3: Score distribution (known vs novel drugs)
# Plot 4: MAP@K and HitRate@K vs K
# ==============================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(
    "Evaluation Metrics -- {} | Mutations: {}".format(PATIENT_ID, ", ".join(valid_genes)),
    fontsize=13, fontweight="bold", y=1.01
)

# --------------------------------------------------------------------------
# Plot 1: Ranking metrics vs K
# --------------------------------------------------------------------------
ax = axes[0, 0]
k_vals = df_metrics["K"].tolist()
for col, color, ls in [
    ("Precision@K", "steelblue",  "-"),
    ("Recall@K",    "darkorange", "--"),
    ("F1@K",        "seagreen",   "-."),
    ("NDCG@K",      "purple",     ":"),
]:
    ax.plot(k_vals, df_metrics[col].tolist(), marker="o", label=col, color=color, linestyle=ls)

ax.set_xlabel("K", fontweight="bold")
ax.set_ylabel("Score", fontweight="bold")
ax.set_title("Precision, Recall, F1, NDCG vs K", fontweight="bold")
ax.set_ylim(-0.05, 1.05)
ax.set_xticks(k_vals)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# --------------------------------------------------------------------------
# Plot 2: ROC curve and Precision-Recall curve
# --------------------------------------------------------------------------
ax2 = axes[0, 1]
if not np.isnan(auroc):
    fpr, tpr, _ = roc_curve(binary_labels, score_vector)
    ax2.plot(fpr, tpr, color="steelblue", lw=2,
             label="ROC curve (AUROC = {:.4f})".format(auroc))
    ax2.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax2.set_xlabel("False Positive Rate", fontweight="bold")
    ax2.set_ylabel("True Positive Rate", fontweight="bold")
    ax2.set_title("ROC Curve (Known vs Novel Drugs)", fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
else:
    ax2.text(0.5, 0.5, "AUROC undefined\n(no positive drugs found)",
             ha="center", va="center", fontsize=11, color="red")
    ax2.set_title("ROC Curve", fontweight="bold")

# --------------------------------------------------------------------------
# Plot 3: Score distribution -- known (positive) vs novel (negative)
# --------------------------------------------------------------------------
ax3 = axes[1, 0]
ax3.hist(neg_scores_arr, bins=60, alpha=0.6, color="steelblue",
         label="Novel drugs (n={:,})".format(len(neg_scores_arr)), density=True)
if n_pos > 0:
    ax3.hist(pos_scores_arr, bins=max(5, n_pos), alpha=0.85, color="crimson",
             label="Known target drugs (n={})".format(n_pos), density=True)
ax3.axvline(neg_scores_arr.mean(), color="steelblue",  linestyle="--", lw=1.5,
            label="Novel mean = {:.4f}".format(neg_scores_arr.mean()))
if n_pos > 0:
    ax3.axvline(pos_scores_arr.mean(), color="crimson", linestyle="--", lw=1.5,
                label="Known mean = {:.4f}".format(pos_scores_arr.mean()))
ax3.set_xlabel("Final Personalized Score", fontweight="bold")
ax3.set_ylabel("Density", fontweight="bold")
ax3.set_title("Score Distribution: Known vs Novel Drugs", fontweight="bold")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# --------------------------------------------------------------------------
# Plot 4: MAP@K and HitRate@K vs K
# --------------------------------------------------------------------------
ax4 = axes[1, 1]
ax4.plot(k_vals, df_metrics["MAP@K"].tolist(),     marker="s", color="darkorange",
         lw=2, label="MAP@K")
ax4.plot(k_vals, df_metrics["HitRate@K"].tolist(), marker="^", color="seagreen",
         lw=2, linestyle="--", label="Hit Rate@K")
ax4.axhline(1.0 / n_total if n_total > 0 else 0, color="gray", linestyle=":",
            lw=1.5, label="Random baseline (1/n_drugs)")
ax4.set_xlabel("K", fontweight="bold")
ax4.set_ylabel("Score", fontweight="bold")
ax4.set_title("MAP@K and Hit Rate@K vs K", fontweight="bold")
ax4.set_ylim(-0.05, 1.05)
ax4.set_xticks(k_vals)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
_fig_eval = OUTPUT_DIR / "evaluation_metrics_{}.png".format(PATIENT_ID)
plt.savefig(_fig_eval, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", _fig_eval)

#================================================================================

# ==============================================================================
# CELL 15: Precision-Recall Curve (separate figure)
# ==============================================================================

fig, ax = plt.subplots(figsize=(7, 6))
if not np.isnan(auprc):
    prec_arr, rec_arr, _ = precision_recall_curve(binary_labels, score_vector)
    ax.plot(rec_arr, prec_arr, color="darkorange", lw=2,
            label="PR curve (AUPRC = {:.4f})".format(auprc))
    # Random baseline: fraction of positives
    random_baseline = n_pos / n_total if n_total > 0 else 0
    ax.axhline(random_baseline, color="gray", linestyle="--", lw=1.5,
               label="Random baseline = {:.4f}".format(random_baseline))
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title(
        "Precision-Recall Curve\nPatient: {}  Mutations: {}".format(
            PATIENT_ID, ", ".join(valid_genes)),
        fontweight="bold"
    )
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
else:
    ax.text(0.5, 0.5, "AUPRC undefined", ha="center", va="center", fontsize=12, color="red")

plt.tight_layout()
_fig_pr = OUTPUT_DIR / "pr_curve_{}.png".format(PATIENT_ID)
plt.savefig(_fig_pr, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", _fig_pr)

#================================================================================

# ==============================================================================
# CELL 16: Score Distribution Plot (Global, Affinity, Final)
# ==============================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col, color, title in zip(
    axes,
    ["Global_GNN_Score", "Patient_Affinity_Score", "Final_Personalized_Score"],
    ["steelblue", "darkorange", "seagreen"],
    ["Global GNN Score", "Patient Affinity Score", "Final Personalized Score"],
):
    ax.hist(df_results[col], bins=50, color=color, alpha=0.85, edgecolor="white")
    top1 = df_results.iloc[0][col]
    ax.axvline(top1, color="red", lw=2, linestyle="--",
               label="Top-1: {:.3f}".format(top1))
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "Score Distributions -- {}  |  Mutations: {}".format(PATIENT_ID, ", ".join(valid_genes)),
    fontweight="bold", fontsize=12
)
plt.tight_layout()
_fig_dist = OUTPUT_DIR / "score_distributions_{}.png".format(PATIENT_ID)
plt.savefig(_fig_dist, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", _fig_dist)

#================================================================================

# ==============================================================================
# CELL 17: Top-20 Candidates Bar Chart
# ==============================================================================

TOP_DISPLAY = min(TOP_K, 20)
df_top = df_results.head(TOP_DISPLAY).copy()

fig, ax = plt.subplots(figsize=(14, 7))
unique_genes = df_top["Best_Target_Gene"].unique()
gene_colors  = plt.cm.Set2(np.linspace(0, 1, max(len(unique_genes), 1)))
gene_color_map = dict(zip(unique_genes, gene_colors))
bar_colors = [gene_color_map[g] for g in df_top["Best_Target_Gene"]]

bars = ax.barh(
    range(TOP_DISPLAY), df_top["Final_Personalized_Score"],
    color=bar_colors, edgecolor="white", height=0.75
)
ax.set_yticks(range(TOP_DISPLAY))
ax.set_yticklabels(
    ["#{:2d}  {}".format(r, n[:30]) for r, n in zip(df_top["Rank"], df_top["Drug_Name"])],
    fontsize=9
)
ax.invert_yaxis()

for bar, row in zip(bars, df_top.itertuples()):
    phase = " Ph{}".format(int(row.Max_Phase)) \
        if hasattr(row, "Max_Phase") and pd.notna(row.Max_Phase) and row.Max_Phase > 0 else ""
    gt_mark = " [GT]" if drug_local_to_chembl.get(row.Drug_Local_Idx, "") in \
        {drug_local_to_chembl.get(g, "") for g in gt_drug_local_indices} else ""
    ax.text(
        bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
        "{:.3f}{}{}".format(row.Final_Personalized_Score, phase, gt_mark),
        va="center", ha="left", fontsize=8, color="black"
    )

patches = [mpatches.Patch(color=gene_color_map[g], label=g) for g in unique_genes]
ax.legend(handles=patches, title="Best Target Gene", loc="lower right", fontsize=9)
ax.set_xlabel("Final Personalized Score", fontweight="bold")
ax.set_title(
    "Top-{} Drug Candidates -- {}  |  Mutations: {}  ([GT] = ground-truth verified)".format(
        TOP_DISPLAY, PATIENT_ID, ", ".join(valid_genes)),
    fontweight="bold", fontsize=11
)
ax.set_xlim(0, df_top["Final_Personalized_Score"].max() * 1.15)
plt.tight_layout()
_fig_bar = OUTPUT_DIR / "top{}_candidates_{}.png".format(TOP_DISPLAY, PATIENT_ID)
plt.savefig(_fig_bar, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", _fig_bar)

#================================================================================

# ==============================================================================
# CELL 18: Gene-Score Heatmap (drug x mutated gene)
# ==============================================================================

TOP_HEAT   = min(15, TOP_K)
df_heat_top = df_results.head(TOP_HEAT)

heat_data = np.zeros((TOP_HEAT, len(valid_genes)))
for gi, g_local in enumerate(mutated_gene_local_indices):
    for di, d_local in enumerate(df_heat_top["Drug_Local_Idx"]):
        heat_data[di, gi] = all_gene_scores[gi][d_local]

fig, ax = plt.subplots(
    figsize=(max(6, len(valid_genes) * 1.5), max(6, TOP_HEAT * 0.5 + 2))
)
im = ax.imshow(heat_data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label="GNN Score (Drug to Gene)")
ax.set_xticks(range(len(valid_genes)))
ax.set_xticklabels(valid_genes, fontweight="bold")
ax.set_yticks(range(TOP_HEAT))
ax.set_yticklabels(
    ["#{} {}".format(r, n[:22]) for r, n in zip(df_heat_top["Rank"], df_heat_top["Drug_Name"])],
    fontsize=8
)
for yi in range(TOP_HEAT):
    for xi in range(len(valid_genes)):
        ax.text(xi, yi, "{:.2f}".format(heat_data[yi, xi]), ha="center", va="center",
                fontsize=7, color="black" if heat_data[yi, xi] < 0.6 else "white")

ax.set_title(
    "GNN Score Heatmap -- Top-{} Drugs x Mutated Genes\nPatient: {}".format(
        TOP_HEAT, PATIENT_ID),
    fontweight="bold"
)
plt.tight_layout()
_fig_heat = OUTPUT_DIR / "score_heatmap_{}.png".format(PATIENT_ID)
plt.savefig(_fig_heat, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", _fig_heat)

#================================================================================

# ==============================================================================
# CELL 19: Save Evaluation Report JSON and Predictions JSON for Notebook 4 (XAI)
# ==============================================================================

# Full evaluation report
eval_report = {
    "patient_id"         : PATIENT_ID,
    "mutated_genes"      : valid_genes,
    "alpha"              : ALPHA,
    "n_drugs_scored"     : int(n_total),
    "n_ground_truth_pos" : int(n_pos),
    "first_positive_rank": int(first_pos_rank) if first_pos_rank else None,
    "mrr"                : round(float(mrr), 6),
    "auroc"              : round(float(auroc), 6) if not np.isnan(auroc) else None,
    "auprc"              : round(float(auprc), 6) if not np.isnan(auprc) else None,
    "score_gap"          : round(float(score_gap), 6)  if not np.isnan(score_gap)  else None,
    "score_ratio"        : round(float(score_ratio), 6) if not np.isnan(score_ratio) else None,
    "mean_score_positive": round(float(pos_scores_arr.mean()), 6) if n_pos > 0 else None,
    "mean_score_negative": round(float(neg_scores_arr.mean()), 6) if len(neg_scores_arr) > 0 else None,
    "std_score_positive" : round(float(pos_scores_arr.std()),  6) if n_pos > 0 else None,
    "std_score_negative" : round(float(neg_scores_arr.std()),  6) if len(neg_scores_arr) > 0 else None,
    "ranking_metrics_by_k": df_metrics.to_dict(orient="records"),
    "clinical_phase_by_k" : df_phase.to_dict(orient="records"),
    "ground_truth_drug_ranks": df_gt_ranks.to_dict(orient="records"),
    "notebook_2_test_auroc": float(_ckpt["test_metrics"]["auroc"]),
    "notebook_2_test_auprc": float(_ckpt["test_metrics"].get("auprc", float("nan"))),
}

_eval_path = OUTPUT_DIR / "evaluation_report_{}.json".format(PATIENT_ID)
with open(_eval_path, "w") as _f:
    json.dump(eval_report, _f, indent=2, default=str)
print("Evaluation report saved:", _eval_path)

# Predictions JSON for Notebook 4 (XAI)
top_preds_for_xai = []
for _, row in df_results.head(TOP_K).iterrows():
    top_preds_for_xai.append({
        "rank"                    : int(row["Rank"]),
        "patient_id"              : PATIENT_ID,
        "mutated_genes"           : valid_genes,
        "mutated_gene_local_idxs" : mutated_gene_local_indices,
        "drug_name"               : row["Drug_Name"],
        "chembl_id"               : row["ChEMBL_ID"],
        "drug_local_idx"          : int(row["Drug_Local_Idx"]),
        "best_target_gene"        : row["Best_Target_Gene"],
        "global_gnn_score"        : float(row["Global_GNN_Score"]),
        "patient_affinity_score"  : float(row["Patient_Affinity_Score"]),
        "final_personalized_score": float(row["Final_Personalized_Score"]),
        "max_phase"               : (None if pd.isna(row.get("Max_Phase")) else float(row["Max_Phase"])),
        "mechanism_of_action"     : row.get("Mechanism_of_Action", ""),
        "action_type"             : row.get("Action_Type", ""),
        "verified_kg_target"      : row.get("Verified_KG_Target", ""),
        "is_ground_truth"         : int(row["Drug_Local_Idx"]) in gt_set,
    })

_json_path = OUTPUT_DIR / "personalized_predictions.json"
with open(_json_path, "w") as _f:
    json.dump(top_preds_for_xai, _f, indent=2, default=str)
print("Predictions JSON saved for Notebook 4:", _json_path)

#================================================================================

# ==============================================================================
# CELL 20: Final Summary
# ==============================================================================

print("=" * 70)
print("NOTEBOOK 3 COMPLETE -- Personalized Inference and Evaluation Summary")
print("=" * 70)
print("  Patient ID                        : {}".format(PATIENT_ID))
print("  Mutated genes                     : {}".format(valid_genes))
print("  Alpha (global weight)             : {}".format(ALPHA))
print("  Total drugs scored                : {:,}".format(n_total))
print("  Ground-truth positive drugs       : {}".format(n_pos))
print()
print("  --- Ranking Metrics ---")
print("  MRR                               : {:.4f}".format(mrr))
print("  AUROC                             : {:.4f}".format(auroc))
print("  AUPRC                             : {:.4f}".format(auprc))
print("  Score Gap                         : {:.4f}".format(score_gap))
for _, mrow in df_metrics.iterrows():
    print("  P@{:<3d} R@{:<3d} HR@{:<3d} F1@{:<3d} MAP@{:<3d} NDCG@{:<3d}: "
          "{:.4f}  {:.4f}  {:.4f}  {:.4f}  {:.4f}  {:.4f}".format(
        int(mrow["K"]), int(mrow["K"]), int(mrow["K"]),
        int(mrow["K"]), int(mrow["K"]), int(mrow["K"]),
        mrow["Precision@K"], mrow["Recall@K"], mrow["HitRate@K"],
        mrow["F1@K"], mrow["MAP@K"], mrow["NDCG@K"],
    ))
print()
print("  --- Top Drug Candidate ---")
print("  #1  {} ({})".format(
    df_results.iloc[0]["Drug_Name"], df_results.iloc[0]["ChEMBL_ID"]))
print("  Final score: {:.4f}  |  Global: {:.4f}  |  Affinity: {:.4f}".format(
    df_results.iloc[0]["Final_Personalized_Score"],
    df_results.iloc[0]["Global_GNN_Score"],
    df_results.iloc[0]["Patient_Affinity_Score"],
))
print()
print("  Artifacts written:")
for p in sorted(OUTPUT_DIR.iterdir()):
    print("  {:45s}  ({:.1f} KB)".format(p.name, p.stat().st_size / 1024))
print()
print("  Ready for Notebook 4: BGLC_KG_XAI_Explainer.ipynb")
print("=" * 70)

#================================================================================

# ==============================================================================
# CELL 21: Package and download all outputs (Kaggle convenience)
# ==============================================================================
import shutil
from IPython.display import FileLink

zip_name = "/kaggle/working/bglc_inference_outputs"
print("Zipping inference outputs...")
shutil.make_archive(zip_name, "zip", str(OUTPUT_DIR))
print("Done. Click the link below to download:")
display(FileLink("bglc_inference_outputs.zip"))

#================================================================================

# ==============================================================================
# Q1 REVISION: Score Distribution (Cohen's d) & Enrichment Curve
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
plt.style.use('seaborn-v0_8-whitegrid')

def plot_score_distribution_with_cohens_d(known_scores, novel_scores):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.kdeplot(known_scores, fill=True, label='Known Positive', color='#2ca02c', ax=ax)
    sns.kdeplot(novel_scores, fill=True, label='Novel / Unobserved', color='#7f7f7f', ax=ax)
    
    mean_diff = np.mean(known_scores) - np.mean(novel_scores)
    pooled_std = np.sqrt((np.std(known_scores)**2 + np.std(novel_scores)**2) / 2)
    d = mean_diff / (pooled_std + 1e-9)
    
    ax.set_title(f"Score Distribution (Cohen's d = {d:.3f})", fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig("figure_score_distribution.pdf", dpi=300)
    plt.show()

def plot_enrichment_curve(df_ranking):
    fig, ax = plt.subplots(figsize=(8, 6))
    cumulative_hits = np.cumsum(df_ranking['is_known'].values)
    total_hits = cumulative_hits.iloc[-1] if hasattr(cumulative_hits, 'iloc') else cumulative_hits[-1]
    total_drugs = len(df_ranking)
    
    ax.plot(range(1, total_drugs + 1), cumulative_hits, label='GNN Ranking', color='#1f77b4', linewidth=2)
    ax.plot([1, total_drugs], [0, total_hits], linestyle='--', color='gray', label='Random Guessing')
    
    ax.set_title("Cumulative True-Positive Enrichment", fontweight='bold')
    ax.set_xlabel("Rank Position")
    ax.set_ylabel("Cumulative True Positives Recovered")
    ax.legend()
    plt.tight_layout()
    plt.savefig("figure_enrichment_curve.pdf", dpi=300)
    plt.show()


#================================================================================

import os
import zipfile
from IPython.display import FileLink, display

def zip_kaggle_working_dir(folder_path, zip_path):
    """Zips the contents of the given folder, excluding the zip file itself."""
    with zipfile.ZipFile(zip_path, mode='w', compression=zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                # Prevent the zip file from zipping itself
                if file_path != zip_path:
                    # Keep folder structure inside the zip
                    arcname = os.path.relpath(file_path, folder_path)
                    zipf.write(file_path, arcname)

# Define the Kaggle output directory and the name of your zip file
working_dir = '/kaggle/working'
zip_filename = 'notebook3_all_outputs.zip'
zip_file_path = os.path.join(working_dir, zip_filename)

print("Compressing outputs into a zip file... Please wait.")
zip_kaggle_working_dir(working_dir, zip_file_path)
print(f"Successfully created: {zip_filename}")

# Generate a direct download link in the cell output
display(FileLink(zip_filename))

#================================================================================

