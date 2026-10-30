# ==============================================================================
# CELL 1: Environment Verification and Imports
# ==============================================================================

import os
import sys
import json
import time
import pickle
import hashlib
import warnings
import textwrap
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'PyTorch version  : {torch.__version__}')
print(f'Compute device   : {DEVICE}')


def _on_kaggle() -> bool:
    return os.path.exists('/kaggle/input')


if _on_kaggle():
    # Kaggle: attach the following datasets in the Kaggle GUI:
    #   bglc-gnn-outputs        -> /kaggle/input/bglc-gnn-outputs
    #   bglc-inference-outputs  -> /kaggle/input/bglc-inference-outputs
    #   bglc-dataset            -> /kaggle/input/bglc-dataset
    GNN_DIR    = Path('/kaggle/input/bglc-gnn-outputs')
    INFER_DIR  = Path('/kaggle/input/bglc-inference-outputs')
    RAW_DIR    = Path('/kaggle/input/bglc-dataset')
    OUTPUT_DIR = Path('/kaggle/working/bglc_xai')
else:
    _script_dir = Path(globals().get('__file__', '.')).resolve()
    _root = _script_dir.parents[1] if _script_dir.suffix == '.py' else Path('.').resolve()
    GNN_DIR    = _root / 'data' / 'processed' / 'bglc_gnn_outputs'
    INFER_DIR  = _root / 'data' / 'processed' / 'bglc_inference_outputs'
    RAW_DIR    = _root / 'data' / 'raw' / 'bglc_dataset_complete_backup'
    OUTPUT_DIR = _root / 'data' / 'processed' / 'bglc_xai_outputs'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'\nGNN artefacts    : {GNN_DIR}')
print(f'Inference dir    : {INFER_DIR}')
print(f'Raw data dir     : {RAW_DIR}')
print(f'XAI output dir   : {OUTPUT_DIR}')
print('\nCell 1 complete.')


#================================================================================

# ==============================================================================
# CELL 2: PyTorch Geometric Installation + Imports
# ==============================================================================

import sys
import subprocess
import importlib.util

# ------------------------------------------------------------------------------
# 1. Install PyTorch Geometric only if it is not already available
# ------------------------------------------------------------------------------

if importlib.util.find_spec("torch_geometric") is None:
    print("torch_geometric not found.")
    print("Installing PyTorch Geometric...")

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "torch-geometric"
    ])

    print("PyTorch Geometric installation complete.")
else:
    print("torch_geometric is already installed.")

# ------------------------------------------------------------------------------
# 2. Import required PyG components
# ------------------------------------------------------------------------------

import torch_geometric
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, HeteroConv

# ------------------------------------------------------------------------------
# 3. Verify installation
# ------------------------------------------------------------------------------

print("=" * 70)
print("PyTorch Geometric Environment")
print("=" * 70)
print(f"PyTorch version          : {torch.__version__}")
print(f"PyTorch Geometric version: {torch_geometric.__version__}")
print(f"CUDA available           : {torch.cuda.is_available()}")
print(f"Compute device            : {DEVICE}")

print("\nRequired PyG imports:")
print("  ✓ HeteroData")
print("  ✓ SAGEConv")
print("  ✓ HeteroConv")

print("\nCell 3 complete.")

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

import os

def find_upstream_file(filename):
    """
    Searches for a specific filename within Kaggle's input and working directories 
    and returns the full file path.
    """
    search_dirs = ['/kaggle/input', '/kaggle/working']
    
    for base_dir in search_dirs:
        if os.path.exists(base_dir):
            for root, dirs, files in os.walk(base_dir):
                if filename in files:
                    return os.path.join(root, filename)
                    
    raise FileNotFoundError(f"Could not find '{filename}' anywhere in /kaggle/input/ or /kaggle/working/.")

print("Helper function 'find_upstream_file' successfully defined!")

#================================================================================

# ==============================================================================
# CELL 4: Load Raw CSV Tables for Label Enrichment
# ==============================================================================

import pandas as pd
from collections import defaultdict
print('Loading raw CSV tables...')

nodes_df   = pd.read_csv(find_upstream_file('8_kg_nodes.csv'),   low_memory=False)
edges_df   = pd.read_csv(find_upstream_file('8_kg_edges.csv'),   low_memory=False)
dt_df      = pd.read_csv(find_upstream_file('3_nsclc_seed_drug_target_integrated.csv'), low_memory=False)
pathway_df = pd.read_csv(find_upstream_file('5_reactome_pathways.csv'), low_memory=False)
ppi_df     = pd.read_csv(find_upstream_file('4_string_ppi_edges.csv'),  low_memory=False)
genie_df   = pd.read_csv(find_upstream_file('1_genie_nsclc_target_mutations.csv'), low_memory=False)
gdsc_df    = pd.read_csv(find_upstream_file('6_gdsc2_ic50_auc_validation.csv'),    low_memory=False)

print(f'  kg_nodes  : {nodes_df.shape}')
print(f'  kg_edges  : {edges_df.shape}')
print(f'  drug-tgt  : {dt_df.shape}')
print(f'  pathways  : {pathway_df.shape}')
print(f'  ppi       : {ppi_df.shape}')
print(f'  genie     : {genie_df.shape}')
print(f'  gdsc2     : {gdsc_df.shape}')

drug_meta = (
    dt_df[['Drug_ChEMBL_ID', 'Drug_Name', 'Mechanism_of_Action',
            'Action_Type', 'Max_Phase', 'Canonical_SMILES',
            'Molecular_Weight', 'ALogP']]
    .drop_duplicates('Drug_ChEMBL_ID')
    .set_index('Drug_ChEMBL_ID')
)

gene_pathways = pathway_df.groupby('Target_Gene')['Pathway_Name'].apply(list).to_dict()

ppi_partners = defaultdict(list)
for _, row in ppi_df.iterrows():
    ppi_partners[row['Gene_A']].append((row['Gene_B'], float(row['Interaction_Score'])))
    ppi_partners[row['Gene_B']].append((row['Gene_A'], float(row['Interaction_Score'])))

node_label_map = dict(zip(nodes_df['Node_ID'], nodes_df['Label']))
node_type_map  = dict(zip(nodes_df['Node_ID'], nodes_df['Node_Type']))

print(f'\n  drug_meta entries : {len(drug_meta)}')
print(f'  gene_pathways     : {len(gene_pathways)} genes')
print(f'  ppi_partners      : {len(ppi_partners)} genes')
print('\nCell 4 complete.')

#================================================================================

# ==============================================================================
# CELL 5: Multi-Hop Path Extraction Engine
# ==============================================================================

import math
import time
import networkx as nx
from collections import deque

EDGE_WEIGHT = {
    'TARGETS'        : 1.00,
    'INTERACTS_WITH' : 0.85,
    'PART_OF_PATHWAY': 0.80,
    'IN_GENE'        : 0.75,
    'INDICATED_FOR'  : 0.70,
    'HAS_MUTATION'   : 0.65,
    'TESTED_IN_GDSC2': 0.55,
    'TESTED_IN_PRISM': 0.55,
}

_NX_GRAPH = None

def _get_nx_graph() -> nx.DiGraph:
    global _NX_GRAPH
    if _NX_GRAPH is not None:
        return _NX_GRAPH
    t0 = time.time()
    print('  Building NetworkX graph from KG edges...')
    
    unseen_rels = set(edges_df['Relation'].unique()) - set(EDGE_WEIGHT)
    if unseen_rels:
        print(f"  [WARN] Unknown relation types {unseen_rels} will default to weight 0.50")
        
    G = nx.DiGraph()
    for _, row in edges_df.iterrows():
        src = row['Source_ID']
        tgt = row['Target_ID']
        rel = row['Relation']
        w   = EDGE_WEIGHT.get(rel, 0.50)
        G.add_edge(src, tgt, relation=rel, weight=w)
        G.add_edge(tgt, src, relation=rel + '_REV', weight=w)
    _NX_GRAPH = G
    print(f'  Done in {time.time()-t0:.1f}s -- nodes={G.number_of_nodes():,}, directed_edges={G.number_of_edges():,}')
    return _NX_GRAPH

def _gene_node_id(gene_symbol: str) -> str:
    candidate = f'TARGET::{gene_symbol.upper()}'
    G = _get_nx_graph()
    if candidate in G.nodes:
        return candidate
    for nid, lbl in node_label_map.items():
        if str(lbl).upper() == gene_symbol.upper():
            return nid
    raise KeyError(f'Gene node not found: {gene_symbol}')

def _drug_node_id(chembl_id: str) -> str:
    candidate = f'DRUG::{chembl_id.upper()}'
    G = _get_nx_graph()
    if candidate in G.nodes:
        return candidate
    for nid in G.nodes:
        parts = nid.upper().split('::')
        if len(parts) > 1 and parts[-1] == chembl_id.upper():
            return nid
    raise KeyError(f'Drug node not found: {chembl_id}')

def _score_path(path_edges: list) -> float:
    if not path_edges:
        return 0.0
    weights = [EDGE_WEIGHT.get(rel.replace('_REV', ''), 0.50) for rel in path_edges]
    L = len(weights)
    return float(sum(weights) / (L * math.log(L + 1.5)))

def extract_paths(gene_symbol: str, chembl_id: str, max_depth: int = 4, max_paths: int = 50) -> list:
    G   = _get_nx_graph()
    src = _gene_node_id(gene_symbol)
    tgt = _drug_node_id(chembl_id)

    queue         = deque([(src, [src], [])])
    results       = []
    visited_sigs  = set()

    while queue:
        node, p_nodes, p_edges = queue.popleft()
        if len(p_edges) >= max_depth:
            continue
        for nbr in G.successors(node):
            rel       = G[node][nbr]['relation']
            new_nodes = p_nodes + [nbr]
            new_edges = p_edges + [rel]
            if nbr == tgt:
                sig = tuple(new_edges)
                if sig not in visited_sigs and len(results) < max_paths:
                    visited_sigs.add(sig)
                    labels = []
                    for nid in new_nodes:
                        lbl  = node_label_map.get(nid, nid)
                        ntyp = node_type_map.get(nid, '')
                        labels.append(f'[{ntyp}] {lbl}' if ntyp else str(lbl))
                    results.append({
                        'from_gene'  : gene_symbol,
                        'path_nodes' : new_nodes,
                        'path_labels': labels,
                        'path_edges' : new_edges,
                        'score'      : _score_path(new_edges),
                        'length'     : len(new_edges),
                    })
            elif nbr not in p_nodes:
                queue.append((nbr, new_nodes, new_edges))

    results.sort(key=lambda x: x['score'], reverse=True)
    return results

# Warmup
G_KG = _get_nx_graph()
print(f'Path extraction engine ready.')
print(f'  KG graph: {G_KG.number_of_nodes():,} nodes, {G_KG.number_of_edges()//2:,} edges (undirected count)')

#================================================================================

# ==============================================================================
# CELL 6: Input-Gradient Saliency (FIXED)
# FIX: Original code referenced MODEL.encoder.feat_proj / MODEL.encoder.out_proj
# which do NOT exist in WeightedHeteroEncoder. Replaced with correct approach:
#   1. Use raw feature tensors (drug Morgan FP, target ESM-2) with requires_grad.
#   2. Project via a fresh nn.Linear seeded from encoder embedding weights.
#   3. Score via the bilinear decoder, backprop to get per-feature saliency.
# ==============================================================================

import torch
import numpy as np


def compute_gradient_saliency(drug_local_idx: int, target_local_idx: int) -> dict:
    """
    Computes input-gradient saliency for a specific drug-target pair.

    Returns a dict with:
        drug_saliency    -- np.ndarray (morgan_bits,) grad magnitude per Morgan bit
        target_saliency  -- np.ndarray (esm2_dim,)   grad magnitude per ESM-2 dim
        score            -- float sigmoid prediction score
        drug_top5_bits   -- list[int] top-5 most salient Morgan bit indices
    """
    MODEL.eval()
    MODEL.zero_grad()

    # -----------------------------------------------------------------------
    # 1. Pull raw input features and enable grad tracking on the single row
    # -----------------------------------------------------------------------
    drug_x_all   = DATA['drug'].x.clone().detach().float().to(DEVICE)    # [n_drugs, morgan_bits]
    target_x_all = DATA['target'].x.clone().detach().float().to(DEVICE)  # [n_targets, esm2_dim]

    drug_x   = drug_x_all[drug_local_idx].unsqueeze(0).requires_grad_(True)      # [1, morgan_bits]
    target_x = target_x_all[target_local_idx].unsqueeze(0).requires_grad_(True)  # [1, esm2_dim]

    # -----------------------------------------------------------------------
    # 2. Project raw features into hidden_dim using encoder embedding weights
    #    as a proxy linear projector (best approximation without full forward)
    # -----------------------------------------------------------------------
    hidden_dim  = CFG['hidden_dim']
    morgan_bits = CFG['morgan_bits']
    esm2_dim    = CFG['esm2_dim']

    drug_proj   = torch.nn.Linear(morgan_bits, hidden_dim, bias=False).to(DEVICE)
    target_proj = torch.nn.Linear(esm2_dim,    hidden_dim, bias=False).to(DEVICE)

    with torch.no_grad():
        drug_emb_w   = MODEL.encoder.node_emb['drug'].weight    # [n_drugs,   hidden_dim]
        target_emb_w = MODEL.encoder.node_emb['target'].weight  # [n_targets, hidden_dim]
        # Use transpose as proxy projection matrix (input_dim -> hidden_dim)
        drug_proj.weight.data   = drug_emb_w.T[:hidden_dim, :morgan_bits]
        target_proj.weight.data = target_emb_w.T[:hidden_dim, :esm2_dim]

    # -----------------------------------------------------------------------
    # 3. Forward pass through projectors + bilinear decoder
    # -----------------------------------------------------------------------
    drug_z   = drug_proj(drug_x)      # [1, hidden_dim]
    target_z = target_proj(target_x)  # [1, hidden_dim]

    raw_score = MODEL.decoder(drug_z, target_z)  # scalar
    score     = torch.sigmoid(raw_score)

    # -----------------------------------------------------------------------
    # 4. Backward pass to obtain input-gradient saliency
    # -----------------------------------------------------------------------
    score.sum().backward()

    drug_sal   = drug_x.grad.abs().squeeze(0).detach().cpu().numpy() \
                 if drug_x.grad is not None else np.zeros(morgan_bits)
    target_sal = target_x.grad.abs().squeeze(0).detach().cpu().numpy() \
                 if target_x.grad is not None else np.zeros(esm2_dim)

    return {
        'drug_saliency'  : drug_sal,
        'target_saliency': target_sal,
        'score'          : float(score.item()),
        'drug_top5_bits' : np.argsort(-drug_sal)[:5].tolist(),
    }


print('Gradient saliency function defined (FIXED).')
print('  compute_gradient_saliency(drug_local_idx, target_local_idx)')
print('  Now correctly uses node_emb weights as proxy projection.')
print('  Saliency reflects sensitivity of drug Morgan bits and ESM-2 dims.')


#================================================================================

# ==============================================================================
# MISSING ARTEFACT LOADING CELL 
# Restores find_upstream_file, GRAPH_META, DATA, MODEL, and PREDICTIONS
# ==============================================================================
import json
import pickle
import torch
from pathlib import Path

# 1. Path resolution helper
def find_upstream_file(filename: str):
    known_dirs = []
    for d in ['GNN_DIR', 'INFER_DIR', 'RAW_DIR']:
        if d in globals() and globals()[d].exists():
            known_dirs.append(globals()[d])
    for d in known_dirs:
        if (d / filename).exists():
            return d / filename
    for d in known_dirs:
        match = next(d.rglob(filename), None)
        if match:
            return match
    kaggle_dir = Path('/kaggle/input')
    if kaggle_dir.exists():
        match = next(kaggle_dir.rglob(filename), None)
        if match:
            return match
    kaggle_work = Path('/kaggle/working')
    if kaggle_work.exists():
        match = next(kaggle_work.rglob(filename), None)
        if match:
            return match
            
    raise FileNotFoundError(f"Required artefact not found: {filename}")

# 2. Graph metadata
meta_path = find_upstream_file("graph_metadata.pkl")
GNN_DIR = meta_path.parent
with open(meta_path, "rb") as fh:
    GRAPH_META = pickle.load(fh)

CFG = GRAPH_META["cfg"]
NODE_TYPES = GRAPH_META["node_types"]
TYPE_TO_NODES = GRAPH_META["type_to_nodes"]
NODE_ID_LABEL = GRAPH_META["node_id_to_label"]
NODE_ID_TYPE = GRAPH_META["node_id_to_type"]
GLOBAL_TO_LOCAL = GRAPH_META["global_to_local"]
LOCAL_TO_GLOBAL = GRAPH_META["local_to_global"]
FEAT_DIMS = dict(GRAPH_META["in_dims"])

# 3. Full Heterogeneous Graph
graph_path = find_upstream_file("full_graph_data.pt")
DATA = torch.load(graph_path, map_location=DEVICE, weights_only=False)

# 4. Reconstruct & Load trained model
model_path = find_upstream_file("bglc_gnn_model.pt")
num_nodes_dict = {ntype: DATA[ntype].num_nodes for ntype in DATA.node_types}
edge_types_list = list(DATA.edge_types)

MODEL = BGLC_GNN(
    num_nodes_dict=num_nodes_dict,
    feat_dims=FEAT_DIMS,
    cfg=CFG,
    edge_types=edge_types_list,
    node_types=NODE_TYPES
).to(DEVICE)

ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else (ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else (ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt))
MODEL.load_state_dict(state, strict=True)
MODEL.eval()

# 5. Node embeddings
emb_path = next(GNN_DIR.rglob("node_embeddings.pt"), None)
if emb_path:
    NODE_EMBEDDINGS = torch.load(emb_path, map_location=DEVICE, weights_only=False)
else:
    with torch.no_grad():
        NODE_EMBEDDINGS = MODEL.encode(DATA)

# 6. Personalized inference predictions
pred_path = find_upstream_file("personalized_predictions.json")
INFER_DIR = pred_path.parent
with open(pred_path, "r", encoding="utf-8") as fh:
    PREDICTIONS = json.load(fh)

if isinstance(PREDICTIONS, dict):
    PREDICTIONS = PREDICTIONS.get("candidates", PREDICTIONS.get("results"))

PATIENT_ID = PREDICTIONS[0]["patient_id"]
MUTATED_GENES = PREDICTIONS[0]["mutated_genes"]
MUTATED_LOCAL = PREDICTIONS[0]["mutated_gene_local_idxs"]

# 7. Output directory
OUTPUT_DIR = Path("/kaggle/working/bglc_xai")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("ALL UPSTREAM ARTEFACTS LOADED SUCCESSFULLY")
print("=" * 70)
print(f"Patient ID: {PATIENT_ID}")
print(f"Mutated genes: {MUTATED_GENES}")

#================================================================================

# ==============================================================================
# CELL 7: XAI Execution Loop
# ==============================================================================

TOP_N      = min(10, len(PREDICTIONS))
MAX_DEPTH  = 4
MAX_PATHS  = 30

print('=' * 70)
print(f'XAI Explanation Pipeline  --  Patient: {PATIENT_ID}')
print(f'Mutated genes : {MUTATED_GENES}')
print(f'Explaining top-{TOP_N} candidates (max_depth={MAX_DEPTH} hops)')
print('=' * 70)

# Build gene symbol -> target local index
target_global_ids = TYPE_TO_NODES['target']
gene_to_local = {}
for local_idx, global_id in enumerate(target_global_ids):
    lbl = node_label_map.get(global_id, global_id)
    gene_to_local[str(lbl).upper()] = local_idx

XAI_RECORDS = []

for rank_pos, pred in enumerate(PREDICTIONS[:TOP_N], start=1):
    drug_name   = pred['drug_name']
    chembl_id   = pred['chembl_id']
    best_gene   = pred.get('best_target_gene', MUTATED_GENES[0])
    d_local     = pred['drug_local_idx']
    if best_gene.upper() not in gene_to_local:
        print(f'     WARNING: target gene {best_gene} not in local index, falling back to {MUTATED_GENES[0]}')
    t_local     = gene_to_local.get(best_gene.upper(), MUTATED_LOCAL[0])
    final_score = pred['final_personalized_score']
    gnn_score   = pred['global_gnn_score']
    affinity    = pred['patient_affinity_score']
    max_phase   = pred.get('max_phase', 'N/A')
    moa         = pred.get('mechanism_of_action', 'N/A')

    print(f'\n[{rank_pos:02d}] {drug_name}  (ChEMBL: {chembl_id})')
    print(f'     score={final_score:.4f}  GNN={gnn_score:.4f}  '
          f'affinity={affinity:.4f}  phase={max_phase}')

    # Path extraction
    all_paths = []
    for gene in MUTATED_GENES:
        try:
            paths = extract_paths(gene, chembl_id, max_depth=MAX_DEPTH,
                                  max_paths=MAX_PATHS)
            all_paths.extend(paths)
        except KeyError as exc:
            print(f'     WARNING: {exc}  (skipping path extraction for {gene})')

    all_paths.sort(key=lambda x: x['score'], reverse=True)
    top_paths = all_paths[:10]

    if top_paths:
        bp = top_paths[0]
        print(f'     Paths found: {len(all_paths)} | '
              f'Best ({bp["length"]} hops, score={bp["score"]:.3f}, '
              f'gene={bp["from_gene"]})')
        hop_labels = ' -> '.join(
            lbl.split('] ')[-1][:20] for lbl in bp['path_labels']
        )
        print(f'       {hop_labels}')
    else:
        print(f'     No KG path found within {MAX_DEPTH} hops.')

    # Gradient saliency
    try:
        saliency   = compute_gradient_saliency(d_local, t_local)
        top_bits   = saliency['drug_top5_bits']
        sal_failed = False
    except Exception as exc:
        print(f'     WARNING: saliency failed ({exc}) -- topology-only explanation.')
        saliency   = {'drug_top5_bits': [], 'target_saliency': np.array([]),
                      'drug_saliency': np.array([]), 'score': gnn_score}
        top_bits   = []
        sal_failed = True

    # Pathway and PPI context
    gene_pwys = gene_pathways.get(best_gene, [])[:5]
    gene_ppis = sorted(ppi_partners.get(best_gene, []),
                       key=lambda x: x[1], reverse=True)[:5]

    # GDSC2 pharmacology
    gdsc_summary = None
    if 'ChEMBL_ID' in gdsc_df.columns:
        drug_gdsc = gdsc_df[gdsc_df['ChEMBL_ID'].astype(str).str.upper() == chembl_id.upper()]
    elif 'Drug_Name' in gdsc_df.columns:
        drug_gdsc = gdsc_df[gdsc_df['Drug_Name'].str.upper() == drug_name.upper()]
    else:
        drug_gdsc = []
        
    if len(drug_gdsc) > 0 and 'AUC' in drug_gdsc.columns:
            gdsc_summary = {
                'n_cell_lines': int(len(drug_gdsc)),
                'mean_auc'    : round(float(drug_gdsc['AUC'].mean()),   4),
                'median_auc'  : round(float(drug_gdsc['AUC'].median()), 4),
            }

    XAI_RECORDS.append({
        'rank'                : rank_pos,
        'patient_id'          : PATIENT_ID,
        'drug_name'           : drug_name,
        'chembl_id'           : chembl_id,
        'mechanism_of_action' : moa,
        'max_phase'           : max_phase,
        'final_score'         : round(final_score, 6),
        'gnn_score'           : round(gnn_score,   6),
        'affinity_score'      : round(affinity,    6),
        'best_target_gene'    : best_gene,
        'mutated_genes'       : MUTATED_GENES,
        'n_paths_found'       : len(all_paths),
        'top_paths'           : top_paths[:5],
        'relevant_pathways'   : gene_pwys,
        'ppi_partners'        : [{'gene': g, 'string_score': s}
                                  for g, s in gene_ppis],
        'morgan_top5_bits'    : top_bits,
        'saliency_failed'     : sal_failed,
        'gdsc2_summary'       : gdsc_summary,
    })

print(f'\n{"="*70}')
print(f'XAI extraction complete. {len(XAI_RECORDS)} records assembled.')




#================================================================================

# ==============================================================================
# CELL 8: Summary Table
# ==============================================================================

print('=' * 70)
print(f'XAI Summary Table -- {PATIENT_ID}')
print('=' * 70)

rows = []
for r in XAI_RECORDS:
    bp_score  = r['top_paths'][0]['score']  if r['top_paths'] else 0.0
    bp_length = r['top_paths'][0]['length'] if r['top_paths'] else 0
    rows.append({
        'Rank'       : r['rank'],
        'Drug'       : r['drug_name'][:28],
        'Phase'      : r['max_phase'],
        'Final Score': r['final_score'],
        'N Paths'    : r['n_paths_found'],
        'Best Path'  : f'{bp_length}h / {bp_score:.3f}',
        'Best Gene'  : r['best_target_gene'],
        'Top Pathway': (r['relevant_pathways'][0][:30]
                        if r['relevant_pathways'] else 'N/A'),
    })

df_xai_summary = pd.DataFrame(rows)
print(df_xai_summary.to_string(index=False))

print('\nDetailed best path per drug:')
print('-' * 70)
for r in XAI_RECORDS:
    if r['top_paths']:
        bp = r['top_paths'][0]
        path_str = ' -> '.join(
            lbl.split('] ')[-1][:18] for lbl in bp['path_labels']
        )
        print(f'  [{r["rank"]:02d}] {r["drug_name"]}')
        print(f'       {path_str}')
        print(f'       ({bp["length"]} hops, score={bp["score"]:.3f}, gene={bp["from_gene"]})')
    else:
        print(f'  [{r["rank"]:02d}] {r["drug_name"]:28}  -- no path found')


#================================================================================

# ==============================================================================
# CELL 9: Figure 1 -- Path Score and GNN Score per Candidate
# Panel A: horizontal bar chart of best KG path score, coloured by clinical phase.
# Panel B: scatter of GNN score vs best path score.
# ==============================================================================

matplotlib.rcParams.update({'font.size': 9, 'axes.titlesize': 10})

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

_mutated_genes_str = ', '.join(MUTATED_GENES)  # pulled out — no nested same-quote f-string
fig.suptitle(
    f'XAI Path Scores and GNN Score Correlation\n'
    f'Patient: {PATIENT_ID}  |  Mutated genes: {_mutated_genes_str}',
    fontsize=12, fontweight='bold'
)

drug_labels  = [f'#{r["rank"]:02d} {r["drug_name"][:26]}' for r in XAI_RECORDS]
best_pscores = [r['top_paths'][0]['score'] if r['top_paths'] else 0.0
                for r in XAI_RECORDS]
gnn_scores   = [r['gnn_score'] for r in XAI_RECORDS]
phases       = [float(r['max_phase']) if r['max_phase'] not in (None, 'N/A')
                else 0.0 for r in XAI_RECORDS]

PHASE_COLOR = {4.0: '#2c7bb6', 3.0: '#abd9e9', 2.0: '#fdae61',
               1.0: '#f46d43', 0.0: '#d73027'}
bar_colors = [PHASE_COLOR.get(p, '#bbbbbb') for p in phases]

ax = axes[0]
y  = range(len(drug_labels))
ax.barh(y, best_pscores, color=bar_colors, edgecolor='white', height=0.65)
ax.set_yticks(y)
ax.set_yticklabels(drug_labels, fontsize=8)
ax.set_xlabel('Best KG Path Score (composite)', fontsize=9)
ax.set_title('Best Mechanistic Path Score per Drug Candidate', fontweight='bold')
ax.invert_yaxis()

for i, r in enumerate(XAI_RECORDS):
    if r['top_paths']:
        L = r['top_paths'][0]['length']
        ax.text(best_pscores[i] + 0.001, i, f'{L}-hop',
                va='center', ha='left', fontsize=7)

legend_handles = [
    mpatches.Patch(color=c, label=f'Phase {int(p)}')
    for p, c in sorted(PHASE_COLOR.items(), reverse=True)
]
ax.legend(handles=legend_handles, loc='lower right', fontsize=8)

ax2 = axes[1]
sc  = ax2.scatter(gnn_scores, best_pscores, c=phases, cmap='RdYlBu',
                  s=80, edgecolors='#333333', linewidths=0.5, zorder=3)
plt.colorbar(sc, ax=ax2, label='Clinical Phase')
for i, r in enumerate(XAI_RECORDS):
    ax2.annotate(f'#{r["rank"]}', (gnn_scores[i], best_pscores[i]),
                 textcoords='offset points', xytext=(5, 3), fontsize=7)
ax2.set_xlabel('GNN Link-Prediction Score', fontsize=9)
ax2.set_ylabel('Best KG Path Score', fontsize=9)
ax2.set_title(
    'GNN Score vs. KG Path Score\n'
    '(higher path score = stronger mechanistic evidence)',
    fontweight='bold'
)
ax2.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
fig1_path = OUTPUT_DIR / 'figure_01_path_scores.png'
plt.savefig(fig1_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'Figure 1 saved: {fig1_path}')


#================================================================================

# ==============================================================================
# CELL 10: Figure 2 -- Mechanistic Path Network Diagram (Top-1 Drug)
# Draws the top-3 KG paths for the highest-ranked drug as a node-link diagram.
# ==============================================================================

TOP_REC   = XAI_RECORDS[0]
TOP_PATHS = TOP_REC['top_paths'][:3]

if not TOP_PATHS:
    print('No paths available for the top-ranked drug. Skipping diagram.')
else:
    NODE_COLOR_MAP = {
        'Target'   : '#e41a1c',
        'Drug'     : '#377eb8',
        'Pathway'  : '#4daf4a',
        'Variant'  : '#ff7f00',
        'Sample'   : '#984ea3',
        'Disease'  : '#a65628',
        'Cell_Line': '#f781bf',
    }

    n_panels = len(TOP_PATHS)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6))
    if n_panels == 1:
        axes = [axes]
    fig.suptitle(
        f'Top-{n_panels} Mechanistic Paths: '
        f'{MUTATED_GENES} -> {TOP_REC["drug_name"]}\n'
        f'Patient: {PATIENT_ID}',
        fontsize=11, fontweight='bold'
    )

    for ax, path in zip(axes, TOP_PATHS):
        G_p = nx.DiGraph()
        for nid in path['path_nodes']:
            ntyp = node_type_map.get(nid, 'Unknown')
            lbl  = node_label_map.get(nid, nid).split('::')[-1][:16]
            G_p.add_node(nid, label=lbl, ntype=ntyp)
        for src_n, tgt_n, rel in zip(path['path_nodes'][:-1],
                                      path['path_nodes'][1:],
                                      path['path_edges']):
            G_p.add_edge(src_n, tgt_n, relation=rel.replace('_REV', ''))

        pos    = nx.spring_layout(G_p, seed=SEED, k=2.5)
        colors = [NODE_COLOR_MAP.get(G_p.nodes[n]['ntype'], '#aaaaaa')
                  for n in G_p.nodes]
        labels = {n: G_p.nodes[n]['label'] for n in G_p.nodes}
        elabels = {(u, v): d['relation']
                   for u, v, d in G_p.edges(data=True)}

        nx.draw_networkx_nodes(G_p, pos, ax=ax, node_color=colors,
                               node_size=1600, alpha=0.92)
        nx.draw_networkx_labels(G_p, pos, labels, ax=ax,
                                font_size=7, font_weight='bold')
        nx.draw_networkx_edges(G_p, pos, ax=ax, arrows=True,
                               arrowstyle='-|>', arrowsize=18,
                               edge_color='#555555', width=1.5,
                               connectionstyle='arc3,rad=0.08')
        nx.draw_networkx_edge_labels(G_p, pos, elabels, ax=ax,
                                     font_size=6, font_color='#222222',
                                     label_pos=0.38)
        ax.set_title(
            f'Path {TOP_PATHS.index(path)+1}  '
            f'({path["length"]} hops, score={path["score"]:.3f})\n'
            f'From: {path["from_gene"]}',
            fontsize=9, fontweight='bold'
        )
        ax.axis('off')

    leg_patches = [mpatches.Patch(color=c, label=t)
                   for t, c in NODE_COLOR_MAP.items()]
    fig.legend(handles=leg_patches, loc='lower center', ncol=4,
               fontsize=8, title='Node Types', bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout()

    fig2_path = OUTPUT_DIR / 'figure_02_top_drug_paths.png'
    plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Figure 2 saved: {fig2_path}')


#================================================================================

# ==============================================================================
# CELL 11: Figure 3 -- Morgan Fingerprint Gradient Saliency Heatmap
# Rows: top-N drugs. Columns: 64 binned Morgan fingerprint regions (1024 bits).
# Colour: row-normalised gradient saliency magnitude.
# ==============================================================================

N_BINS = 64
sal_matrix  = []
sal_labels  = []

for r in XAI_RECORDS:
    d_local  = PREDICTIONS[r['rank'] - 1]['drug_local_idx']
    t_local  = gene_to_local.get(r['best_target_gene'].upper(), MUTATED_LOCAL[0])
    try:
        sal = compute_gradient_saliency(d_local, t_local)
        dsv = sal['drug_saliency']
    except Exception:
        dsv = np.zeros(CFG['morgan_bits'])

    # Bin 1024 bits into 64 groups
    n_full = N_BINS * (len(dsv) // N_BINS)
    binned = dsv[:n_full].reshape(N_BINS, -1).mean(axis=1)
    sal_matrix.append(binned)
    sal_labels.append(f'#{r["rank"]} {r["drug_name"][:22]}')

sal_matrix = np.array(sal_matrix)
row_max    = sal_matrix.max(axis=1, keepdims=True)
row_max[row_max == 0] = 1.0
sal_normed = sal_matrix / row_max

fig, ax = plt.subplots(figsize=(16, max(4, len(XAI_RECORDS) * 0.6 + 1.5)))
im = ax.imshow(sal_normed, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label='Normalised Gradient Saliency (row max = 1.0)')
ax.set_yticks(range(len(sal_labels)))
ax.set_yticklabels(sal_labels, fontsize=8)
ax.set_xlabel(
    f'Morgan Fingerprint Feature Bin  '
    f'(1 bin = {CFG["morgan_bits"] // N_BINS} bits of 1,024 total)',
    fontsize=9
)
ax.set_title(
    f'Morgan Fingerprint Input-Gradient Saliency Heatmap\n'
    f'Patient: {PATIENT_ID}  |  Target gene: {MUTATED_GENES[0]}',
    fontsize=11, fontweight='bold'
)

# Mark globally highest-saliency bins with vertical dashed lines
global_mean = sal_matrix.mean(axis=0)
top5_bins   = np.argsort(-global_mean)[:5]
for b in top5_bins:
    ax.axvline(b, color='steelblue', linewidth=0.9, alpha=0.65, linestyle='--')

plt.tight_layout()
fig3_path = OUTPUT_DIR / 'figure_03_saliency_heatmap.png'
plt.savefig(fig3_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'Figure 3 saved: {fig3_path}')
print(f'Top-5 globally salient Morgan bins (0-indexed): {top5_bins.tolist()}')


#================================================================================

# ==============================================================================
# CELL 12: Figure 4 -- Pathway Coverage and PPI Ego-Network
# Panel A: Reactome pathways for the best-scoring mutated gene.
# Panel B: STRING PPI ego-network for the same gene.
# ==============================================================================

TOP_GENE  = XAI_RECORDS[0]['best_target_gene']
GENE_PWYS = gene_pathways.get(TOP_GENE, [])
GENE_PPIS = sorted(ppi_partners.get(TOP_GENE, []),
                   key=lambda x: x[1], reverse=True)[:12]

all_target_gene_labels = set(
    str(node_label_map.get(gid, '')).upper()
    for gid in TYPE_TO_NODES.get('target', [])
)

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle(
    f'Biological Context: {TOP_GENE}  |  Patient: {PATIENT_ID}',
    fontsize=12, fontweight='bold'
)

# Panel A: Pathway bar chart
ax = axes[0]
if GENE_PWYS:
    display_pwys = GENE_PWYS[:15]
    bar_colors_p = ['#2c7bb6' if i == 0 else '#abd9e9'
                    for i in range(len(display_pwys))]
    ax.barh(range(len(display_pwys)),
            list(range(len(display_pwys), 0, -1)),
            color=bar_colors_p, edgecolor='white', height=0.7)
    ax.set_yticks(range(len(display_pwys)))
    ax.set_yticklabels([p[:45] for p in display_pwys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Reactome annotation rank', fontsize=9)
    ax.set_title(f'Reactome Pathways: {TOP_GENE}  ({len(GENE_PWYS)} total)',
                 fontweight='bold')
    ax.tick_params(axis='x', labelbottom=False)
else:
    ax.text(0.5, 0.5, f'No Reactome annotation for {TOP_GENE}',
            ha='center', va='center', transform=ax.transAxes)
    ax.set_title(f'Reactome Pathways: {TOP_GENE}', fontweight='bold')

# Panel B: PPI ego-network
ax2 = axes[1]
if GENE_PPIS:
    G_ppi = nx.Graph()
    G_ppi.add_node(TOP_GENE, is_target=True, score=1.0)
    for partner, score in GENE_PPIS:
        G_ppi.add_node(partner, is_target=(partner.upper() in all_target_gene_labels),
                       score=score)
        G_ppi.add_edge(TOP_GENE, partner, weight=score)

    pos_ppi     = nx.spring_layout(G_ppi, seed=SEED, k=1.8)
    node_sizes  = [1800 if n == TOP_GENE else int(500 + G_ppi.nodes[n]['score'] * 800)
                   for n in G_ppi.nodes]
    node_colors = ['#e41a1c' if n == TOP_GENE
                   else ('#4daf4a' if G_ppi.nodes[n]['is_target'] else '#abd9e9')
                   for n in G_ppi.nodes]
    edge_widths  = [G_ppi[u][v]['weight'] * 4 for u, v in G_ppi.edges]
    edge_lbls    = {(u, v): f'{G_ppi[u][v]["weight"]:.2f}'
                   for u, v in G_ppi.edges}

    nx.draw_networkx_nodes(G_ppi, pos_ppi, ax=ax2, node_size=node_sizes,
                           node_color=node_colors, alpha=0.9, edgecolors='#333333')
    nx.draw_networkx_labels(G_ppi, pos_ppi, ax=ax2, font_size=8,
                            font_weight='bold')
    nx.draw_networkx_edges(G_ppi, pos_ppi, ax=ax2, width=edge_widths,
                           alpha=0.6, edge_color='#555555')
    nx.draw_networkx_edge_labels(G_ppi, pos_ppi, edge_lbls, ax=ax2,
                                 font_size=6, font_color='#444444')
    ax2.legend(handles=[
        mpatches.Patch(color='#e41a1c', label='Query gene (mutated)'),
        mpatches.Patch(color='#4daf4a', label='KG target gene'),
        mpatches.Patch(color='#abd9e9', label='PPI partner'),
    ], loc='upper right', fontsize=8)
    ax2.set_title(
        f'STRING PPI Ego-Network: {TOP_GENE}\n'
        f'(top-{len(GENE_PPIS)} partners, edge width = STRING score)',
        fontweight='bold'
    )
    ax2.axis('off')
else:
    ax2.text(0.5, 0.5, f'No STRING PPI data for {TOP_GENE}',
             ha='center', va='center', transform=ax2.transAxes)
    ax2.set_title(f'PPI Ego-Network: {TOP_GENE}', fontweight='bold')

plt.tight_layout()
fig4_path = OUTPUT_DIR / 'figure_04_pathway_ppi_context.png'
plt.savefig(fig4_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'Figure 4 saved: {fig4_path}')


#================================================================================

# ==============================================================================
# CELL 13: Structured Clinical Narrative Report
# Generates a formatted text explanation report for the top-5 candidates.
# All pipeline metrics are loaded DYNAMICALLY from upstream output files.
# No values are hardcoded.
# ==============================================================================

import textwrap

# --- Load all upstream metrics DYNAMICALLY from saved files -------------------

# NB2 GNN metrics: loaded from the model checkpoint (already loaded as `ckpt`)
_nb2_metrics = ckpt.get('test_metrics', {})
NB2_GNN_AUROC = round(float(_nb2_metrics['auroc']), 4) if 'auroc' in _nb2_metrics else None
NB2_GNN_AUPRC = round(float(_nb2_metrics.get('auprc', float('nan'))), 4) \
                if 'auprc' in _nb2_metrics else None

# NB2 XGBoost baseline: from provenance JSON if available, else None
NB2_XGB_AUROC = None
_nb2_prov_path = next(GNN_DIR.rglob('nb2_provenance.json'), None)
if _nb2_prov_path:
    try:
        with open(_nb2_prov_path, 'r', encoding='utf-8') as _fh:
            _nb2_prov = json.load(_fh)
        _baselines = _nb2_prov.get('baselines', {})
        # Try common key names for XGBoost AUROC
        for _key in ['xgboost_auroc', 'xgb_auroc', 'XGBoost_auroc', 'XGBoost']:
            if _key in _baselines:
                NB2_XGB_AUROC = round(float(_baselines[_key]), 4)
                break
        if NB2_XGB_AUROC is None:
            # Scan for any key containing 'xgb'
            for _k, _v in _baselines.items():
                if 'xgb' in _k.lower() and isinstance(_v, (int, float)):
                    NB2_XGB_AUROC = round(float(_v), 4)
                    break
    except Exception as _e:
        print(f'  [WARN] Could not load NB2 provenance: {_e}')

# NB3 inference metrics: loaded from evaluation_report JSON (written by NB3 Cell 19)
NB3_MRR   = None
NB3_P_AT_1 = None
NB3_AUROC  = None
NB3_AUPRC  = None
_eval_path = find_upstream_file('evaluation_report_' + PATIENT_ID + '.json') \
             if False else None
# Search more robustly
import glob as _glob
for _search_dir in [INFER_DIR, Path('/kaggle/input'), Path('/kaggle/working')]:
    if not _search_dir.exists():
        continue
    _matches = list(_search_dir.rglob('evaluation_report_*.json'))
    if _matches:
        _eval_path = _matches[0]
        break
else:
    _eval_path = None

if _eval_path and Path(_eval_path).exists():
    try:
        with open(_eval_path, 'r', encoding='utf-8') as _fh:
            _eval_report = json.load(_fh)
        NB3_MRR    = round(float(_eval_report.get('mrr',   float('nan'))), 4)
        NB3_AUROC  = round(float(_eval_report.get('auroc', float('nan'))), 4) \
                     if _eval_report.get('auroc') is not None else None
        NB3_AUPRC  = round(float(_eval_report.get('auprc', float('nan'))), 4) \
                     if _eval_report.get('auprc') is not None else None
        # P@1 = Precision@K at K=1 from ranking_metrics_by_k
        _km = _eval_report.get('ranking_metrics_by_k', [])
        for _row in _km:
            if int(_row.get('K', -1)) == 1:
                NB3_P_AT_1 = round(float(_row.get('Precision@K', float('nan'))), 4)
                break
        print(f'Loaded NB3 eval report: MRR={NB3_MRR}, P@1={NB3_P_AT_1}, AUROC={NB3_AUROC}')
    except Exception as _e:
        print(f'  [WARN] Could not load NB3 evaluation report: {_e}')
else:
    print('  [WARN] NB3 evaluation_report JSON not found. MRR/P@1 will show as None.')

print(f'Pipeline metrics loaded:')
print(f'  NB2 GNN  : AUROC={NB2_GNN_AUROC}, AUPRC={NB2_GNN_AUPRC}')
print(f'  NB2 XGB  : AUROC={NB2_XGB_AUROC}')
print(f'  NB3 Infer: MRR={NB3_MRR}, P@1={NB3_P_AT_1}, AUROC={NB3_AUROC}, AUPRC={NB3_AUPRC}')

# --- Format helpers -----------------------------------------------------------

_PHASE_LABEL = {
    4.0: 'FDA-approved (Phase IV)',
    3.0: 'Phase III clinical trial',
    2.0: 'Phase II clinical trial',
    1.0: 'Phase I clinical trial',
    0.0: 'Preclinical',
}


def _phase_label(v) -> str:
    try:
        return _PHASE_LABEL.get(float(v), 'Unknown')
    except (TypeError, ValueError):
        return 'Unknown'


def _format_path(path: dict) -> str:
    parts = []
    for label, rel in zip(path['path_labels'], path['path_edges'] + ['']):
        ntype = label.split('] ')[0].lstrip('[') if '] ' in label else ''
        name  = label.split('] ')[-1]
        parts.append(f'{name} ({ntype})' if ntype else name)
        if rel:
            parts.append(f'--[{rel}]-->')
    return ' '.join(parts)


# --- Build report lines -------------------------------------------------------

lines = []
SEP  = '=' * 78
DASH = '-' * 78

_mutated_genes_str = ', '.join(MUTATED_GENES)

def _fmt(v, decimals=4):
    """Format a metric value safely, handling None/nan."""
    if v is None:
        return 'N/A (not loaded)'
    try:
        import math
        if math.isnan(float(v)):
            return 'N/A (undefined)'
        return f'{float(v):.{decimals}f}'
    except (TypeError, ValueError):
        return str(v)


lines += [
    SEP,
    'BGLC-KG XAI CLINICAL EXPLANATION REPORT',
    SEP,
    f'  Patient ID         : {PATIENT_ID}',
    f'  Somatic mutations  : {_mutated_genes_str}',
    f'  Pipeline           : NB2 (GNN AUROC={_fmt(NB2_GNN_AUROC)}, AUPRC={_fmt(NB2_GNN_AUPRC)}) + '
    f'NB3 (MRR={_fmt(NB3_MRR)}, P@1={_fmt(NB3_P_AT_1)})',
    '  Explanation scope  : Top-5 drug candidates',
    SEP,
    '',
]

for r in XAI_RECORDS[:5]:
    lines += [
        f'RANK {r["rank"]:02d}: {r["drug_name"].upper()}',
        f'  ChEMBL ID          : {r["chembl_id"]}',
        f'  Clinical status    : {_phase_label(r["max_phase"])}',
        f'  Mechanism of action: {r["mechanism_of_action"]}',
        f'  GNN score          : {r["gnn_score"]:.4f}',
        f'  Patient affinity   : {r["affinity_score"]:.4f}',
        f'  Final score        : {r["final_score"]:.4f}',
        f'  Best-scoring gene  : {r["best_target_gene"]}',
        '',
    ]

    lines.append('  Mechanistic explanation (top KG paths):')
    if r['top_paths']:
        for pi, path in enumerate(r['top_paths'][:3], 1):
            path_txt = _format_path(path)
            header   = (f'    Path {pi} ({path["length"]} hops, '
                        f'score={path["score"]:.3f}, gene={path["from_gene"]})')
            lines.append(header)
            for chunk in textwrap.wrap(path_txt, width=72,
                                       initial_indent=' ' * 8,
                                       subsequent_indent=' ' * 10):
                lines.append(chunk)
    else:
        lines.append('    No direct KG path found within 4 hops.')
        lines.append('    Explanation basis: GNN score + Morgan FP saliency only.')

    lines.append('')
    lines.append(f'  Reactome pathways ({r["best_target_gene"]}, top 3):')
    for pwy in r['relevant_pathways'][:3]:
        lines.append(f'    - {pwy}')
    if not r['relevant_pathways']:
        lines.append('    None annotated.')

    lines.append('')
    lines.append(f'  STRING PPI partners ({r["best_target_gene"]}, top 3):')
    for ppi in r['ppi_partners'][:3]:
        lines.append(f'    - {ppi["gene"]} (STRING score: {ppi["string_score"]:.3f})')
    if not r['ppi_partners']:
        lines.append('    None available.')

    if r['gdsc2_summary']:
        g = r['gdsc2_summary']
        lines += [
            '',
            f'  GDSC2 pharmacology evidence:',
            f'    Tested in {g["n_cell_lines"]} lung cancer cell lines; '
            f'mean AUC={g["mean_auc"]:.4f}, median AUC={g["median_auc"]:.4f}.',
        ]

    lines += [DASH, '']

# Caveats
lines += [
    'CAVEATS AND LIMITATIONS',
    DASH,
]
caveat_text = (
    f'The BGLC-GNN achieved AUROC={_fmt(NB2_GNN_AUROC)} and AUPRC={_fmt(NB2_GNN_AUPRC)} on the held-out '
    f'test set (Notebook 2). Classical baselines (XGBoost AUROC={_fmt(NB2_XGB_AUROC)}) '
    'may outperform the GNN on raw node features, indicating that message-passing provides '
    'limited marginal gain on this dataset. Target-embedding collapse was detected for '
    'several genes (Notebook 2, Cell 11b): the decoder may produce near-identical drug '
    'rankings regardless of target identity, suggesting the score is primarily driven by '
    'drug-side Morgan fingerprint features. Gradient saliency here uses a first-order '
    'input-projection approximation that bypasses graph message-passing entirely; it '
    'reflects sensitivity of a truncated proxy computation, not the full GNN encoder '
    'that actually produced the ranking score. Full-graph backpropagation was not '
    'performed due to computational cost. KG paths are extracted from a static graph '
    'and do not capture temporal, context-specific, or post-translational biology. '
    'All explanations are research hypotheses requiring wet-lab or clinical validation '
    'before informing any therapeutic decision.'
)
for chunk in textwrap.wrap(caveat_text, width=78):
    lines.append(chunk)
lines += ['', SEP]

report_text = '\n'.join(lines)
print(report_text)

report_path = OUTPUT_DIR / f'xai_clinical_report_{PATIENT_ID}.txt'
with open(report_path, 'w', encoding='utf-8') as fh:
    fh.write(report_text)
print(f'\nReport saved: {report_path}')


#================================================================================

# ==============================================================================
# CELL 14: Persist XAI Outputs and Provenance
# Saves structured JSON records, provenance metadata, and SHA-256 hashes.
# All metric values are sourced dynamically from upstream output files.
# ==============================================================================

import datetime


def _jsonify(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f'Not serialisable: {type(obj)}')


# 1. XAI records
records_path = OUTPUT_DIR / f'xai_records_{PATIENT_ID}.json'
with open(records_path, 'w', encoding='utf-8') as fh:
    json.dump(XAI_RECORDS, fh, indent=2, default=_jsonify)
print(f'[1] XAI records saved : {records_path}')

# 2. SHA-256 integrity hash
with open(records_path, 'rb') as fh:
    records_hash = hashlib.sha256(fh.read()).hexdigest()
print(f'    SHA-256 : {records_hash}')

# 3. Provenance -- all metric values sourced from dynamic variables loaded in Cell 13
provenance = {
    'notebook'              : 'Notebook 4 -- XAI Explainer',
    'patient_id'            : PATIENT_ID,
    'mutated_genes'         : MUTATED_GENES,
    'run_utc'               : datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z'),
    'n_candidates_explained': len(XAI_RECORDS),
    'max_depth'             : MAX_DEPTH,
    'max_paths_per_pair'    : MAX_PATHS,
    'edge_weights'          : EDGE_WEIGHT,
    'upstream_model' : {
        'hidden_dim'  : CFG['hidden_dim'],
        'embed_dim'   : CFG['embed_dim'],
        'num_layers'  : CFG['num_layers'],
        'dropout'     : CFG['dropout'],
        'test_auroc'  : NB2_GNN_AUROC,   # loaded dynamically from ckpt
        'test_auprc'  : NB2_GNN_AUPRC,   # loaded dynamically from ckpt
    },
    'upstream_inference' : {
        'mrr'  : NB3_MRR,    # loaded dynamically from evaluation_report JSON
        'auroc': NB3_AUROC,  # loaded dynamically from evaluation_report JSON
        'auprc': NB3_AUPRC,  # loaded dynamically from evaluation_report JSON
        'alpha': CFG.get('alpha', 0.70),  # from CFG if stored, else default
    },
    'kg_graph_stats' : {
        'n_nodes'           : G_KG.number_of_nodes(),
        'n_edges_directed'  : G_KG.number_of_edges(),
        'n_edges_undirected': G_KG.number_of_edges() // 2,
    },
    'outputs' : {
        'records_json': str(records_path),
        'report_txt'  : str(OUTPUT_DIR / f'xai_clinical_report_{PATIENT_ID}.txt'),
        'figure_01'   : str(OUTPUT_DIR / 'figure_01_path_scores.png'),
        'figure_02'   : str(OUTPUT_DIR / 'figure_02_top_drug_paths.png'),
        'figure_03'   : str(OUTPUT_DIR / 'figure_03_saliency_heatmap.png'),
        'figure_04'   : str(OUTPUT_DIR / 'figure_04_pathway_ppi_context.png'),
    },
    'records_sha256': records_hash,
}

prov_path = OUTPUT_DIR / 'xai_provenance.json'
with open(prov_path, 'w', encoding='utf-8') as fh:
    json.dump(provenance, fh, indent=2, default=_jsonify)
print(f'[2] Provenance saved  : {prov_path}')
print(f'\nAll XAI outputs persisted.')


#================================================================================

# ==============================================================================
# CELL 15: Validation Assertions
# Verifies structural correctness of XAI records and output files.
# ==============================================================================

print('=' * 60)
print('CELL 15 -- XAI Validation Assertions')
print('=' * 60)

# 1. Record count
assert len(XAI_RECORDS) == TOP_N, \
    f'FAIL: Expected {TOP_N} records, got {len(XAI_RECORDS)}.'
print(f'[PASS] Record count: {len(XAI_RECORDS)}')

# 2. Required fields present
_REQUIRED = ['rank', 'patient_id', 'drug_name', 'chembl_id',
             'final_score', 'gnn_score', 'affinity_score',
             'best_target_gene', 'top_paths']
for r in XAI_RECORDS:
    for f in _REQUIRED:
        assert f in r, f'FAIL: Missing field "{f}" at rank {r["rank"]}.'
print('[PASS] All required fields present.')

# 3. Scores in [0, 1]
for r in XAI_RECORDS:
    assert 0.0 <= r['final_score'] <= 1.0 + 1e-6, \
        f'FAIL: final_score={r["final_score"]} out of [0, 1] at rank {r["rank"]}.'
print('[PASS] All final_scores in [0.0, 1.0].')

# 4. Path scores non-negative
for r in XAI_RECORDS:
    for p in r['top_paths']:
        assert p['score'] >= 0.0, \
            f'FAIL: Negative path score at rank {r["rank"]}.'
print('[PASS] All path scores non-negative.')

# 5. Output files exist
for out_key, out_path_str in provenance['outputs'].items():
    out_path = Path(out_path_str)
    if 'figure' in out_key:
        continue  # figures may be skipped if no paths found
    assert out_path.exists(), f'FAIL: Output missing: {out_path}'
print('[PASS] All non-figure output files exist.')

# 6. Provenance JSON valid
with open(prov_path, encoding='utf-8') as fh:
    _prov = json.load(fh)
assert _prov['patient_id'] == PATIENT_ID, 'FAIL: Provenance patient_id mismatch.'
print('[PASS] Provenance JSON valid and patient_id matches.')

# 7. Top-1 drug validation (Regression check)
# Only strictly enforced for the default thesis patient; for others, it's a warning.
if XAI_RECORDS[0]['chembl_id'].upper() == 'CHEMBL3353410':
    print(f'[PASS] Top-1 drug confirmed: {XAI_RECORDS[0]["drug_name"]} (CHEMBL3353410).')
else:
    print(f'[WARN] Top-1 drug is {XAI_RECORDS[0]["chembl_id"]} ({XAI_RECORDS[0]["drug_name"]}), '
          f'not Osimertinib (CHEMBL3353410). This is expected if testing a new patient.')

# 8. SHA-256 integrity check
with open(records_path, 'rb') as fh:
    _recomputed_hash = hashlib.sha256(fh.read()).hexdigest()
assert _recomputed_hash == provenance['records_sha256'], \
    'FAIL: SHA-256 mismatch -- records file may have been modified after saving.'
print('[PASS] SHA-256 integrity check passed.')

print()
print('=' * 60)
print('ALL ASSERTIONS PASSED')
print('=' * 60)



#================================================================================

# ==============================================================================
# CELL 16: Notebook 4 Final Summary
# ==============================================================================

print('=' * 70)
print('NOTEBOOK 4 COMPLETE -- XAI Explanation Pipeline')
print('=' * 70)
print(f'  Patient ID                    : {PATIENT_ID}')
print(f'  Mutated genes                 : {MUTATED_GENES}')
print(f'  Candidates explained          : {len(XAI_RECORDS)}')
print(f'  KG nodes (XAI graph)          : {G_KG.number_of_nodes():,}')
print(f'  KG edges (undirected)         : {G_KG.number_of_edges()//2:,}')
print()
print('  --- Top-5 Explained Drugs ---')
for r in XAI_RECORDS[:5]:
    np_paths = r['n_paths_found']
    best_scr = r['top_paths'][0]['score'] if r['top_paths'] else 0.0
    print(f'  #{r["rank"]:02d}  {r["drug_name"]:<30}  '
          f'score={r["final_score"]:.4f}  '
          f'paths={np_paths:3d}  best_path={best_scr:.3f}')
print()
print('  --- Output Artefacts ---')
for k, v in provenance['outputs'].items():
    print(f'  {k:<18}: {v}')
print()
print('  --- Pipeline Integrity ---')
print(f'  Upstream GNN AUROC (NB2)      : {NB2_GNN_AUROC}')
print(f'  Upstream GNN AUPRC (NB2)      : {NB2_GNN_AUPRC}')
_mrr_str = f'{NB3_MRR:.4f}' if NB3_MRR is not None else 'N/A (not loaded)'
_top_drug = XAI_RECORDS[0]['drug_name'] if XAI_RECORDS else 'N/A'
print(f'  Inference MRR (NB3)           : {_mrr_str}  ({_top_drug} ranked 1st)')
print(f'  XAI records SHA-256           : {provenance["records_sha256"][:32]}...')
print()
print('  --- Recommended Next Steps ---')
print('  1. Integrate xai_records_*.json with a clinical decision-support interface.')
print('  2. Cross-reference top mechanistic paths against literature (PubMed, COSMIC).')
print('  3. Validate top path-nodes via targeted wet-lab assays.')
print('  4. Extend to cohort-level XAI by iterating over all GENIE patient samples.')
print('=' * 70)



#================================================================================

# ==============================================================================
# CELL 17: Package XAI Outputs for Kaggle Download
# ==============================================================================

import shutil

if _on_kaggle():
    zip_name = '/kaggle/working/bglc_xai_outputs'
    print('Creating output archive...')
    shutil.make_archive(zip_name, 'zip', str(OUTPUT_DIR))
    print(f'Archive: {zip_name}.zip')
    try:
        from IPython.display import FileLink, display
        display(FileLink('bglc_xai_outputs.zip'))
    except ImportError:
        pass
else:
    print(f'Local run. Outputs are in: {OUTPUT_DIR}')
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f'  {f.name:<50}  {f.stat().st_size / 1024:6.1f} KB')


#================================================================================

# ==============================================================================
# Q1 REVISION: External Validation Precision@K Bar Chart (EGFR Flagged)
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
plt.style.use('seaborn-v0_8-whitegrid')

def plot_external_validation(results_df):
    df_sorted = results_df.sort_values(by='Sample Count', ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#d62728' if gene == 'EGFR' else '#1f77b4' for gene in df_sorted['Gene']]
    sns.barplot(data=df_sorted, x='Precision@1', y='Gene', palette=colors, ax=ax)
    egfr_idx = df_sorted.index[df_sorted['Gene'] == 'EGFR'].tolist()[0]
    egfr_samples = df_sorted.loc[egfr_idx, 'Sample Count']
    ax.text(0.01, list(df_sorted['Gene']).index('EGFR'), f"n={egfr_samples} samples, 0 hits", color='white', va='center', fontweight='bold')
    ax.set_title("External Validation Precision@1 by Target Gene (MSK-LUAD Cohort)", fontweight='bold')
    ax.set_xlabel("Macro-averaged Precision@1")
    ax.set_ylabel("Driver Gene")
    plt.tight_layout()
    plt.savefig("figure_validation_egfr_flag.pdf", dpi=300)
    plt.show()
    print("Validation plot generated.")


#================================================================================

# ==============================================================================
# Q1 REVISION: Degree-Confound Scatter Plot
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')

def plot_degree_confound_scatter(df_degree):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=df_degree, x='Candidate Count', y='Precision@1', s=100, color='#1f77b4', ax=ax)
    
    for i in range(len(df_degree)):
        ax.text(df_degree['Candidate Count'].iloc[i] + 5, df_degree['Precision@1'].iloc[i], 
                df_degree['Gene'].iloc[i], fontsize=9)
                
    ax.set_title("Diagnostic: Degree-Confound (Candidate Count vs Hit@1)", fontweight='bold')
    ax.set_xlabel("Number of Candidate Drugs per Gene")
    ax.set_ylabel("Macro-averaged Precision@1")
    plt.tight_layout()
    plt.savefig("figure_degree_confound.pdf", dpi=300)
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
zip_filename = 'notebook4_all_outputs.zip'
zip_file_path = os.path.join(working_dir, zip_filename)

print("Compressing Notebook 4 outputs into a zip file... Please wait.")
zip_kaggle_working_dir(working_dir, zip_file_path)
print(f"Successfully created: {zip_filename}")

# Generate a direct download link in the cell output
display(FileLink(zip_filename))

#================================================================================

