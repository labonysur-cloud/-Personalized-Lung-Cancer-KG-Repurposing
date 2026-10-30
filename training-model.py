
import importlib, subprocess, sys

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *args])

# ── RDKit ─────────────────────────────────────────────────────────────────────
if importlib.util.find_spec("rdkit") is None:
    pip("rdkit")
    print("Installed rdkit")
else:
    print("rdkit already available")

# ── HuggingFace Transformers ───────────────────────────────────────────────────
if importlib.util.find_spec("transformers") is None:
    pip("transformers", "sentencepiece")
    print("Installed transformers")
else:
    print("transformers already available")

# ── torch-geometric ────────────────────────────────────────────────────────────
# FIX: no torch-scatter / torch-sparse -- not needed, and their wheel lookup
# was what hung/failed above.
if importlib.util.find_spec("torch_geometric") is None:
    print("Installing torch-geometric ...")
    pip("torch-geometric")
    print("Installed torch-geometric")
else:
    print("torch-geometric already available")

print("\nAll packages ready.")

#================================================================================


# ── Standard library ──────────────────────────────────────────────────────────
import json, os, pickle, random, time, warnings
from datetime import datetime, timezone
from pathlib import Path
from copy import deepcopy

# ── Numeric / data ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy.sparse import issparse

# ── Visualisation ──────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Scikit-learn metrics ───────────────────────────────────────────────────────
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ── PyTorch Geometric ──────────────────────────────────────────────────────────
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv
import torch_geometric.transforms as T

# ── HuggingFace ────────────────────────────────────────────────────────────────
from transformers import AutoTokenizer, AutoModel

# ── RDKit ─────────────────────────────────────────────────────────────────────
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Seeds
# ──────────────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ──────────────────────────────────────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ──────────────────────────────────────────────────────────────────────────────
# Dataset path detection (SMART AUTODETECT)
# ──────────────────────────────────────────────────────────────────────────────
DATASET_DIR = None

if Path("/kaggle/input").exists():
    for root, dirs, files in os.walk('/kaggle/input'):
        if '8_kg_nodes.csv' in files:
            DATASET_DIR = Path(root)
            break

if DATASET_DIR is None:
    _candidate_dirs = [
        Path("E:/Localized_KG_Drug_Repurposing/data/raw/bglc_dataset_complete_backup"),
        Path("/kaggle/working/bglc_dataset"),
    ]
    for _p in _candidate_dirs:
        if (_p / "8_kg_nodes.csv").exists():
            DATASET_DIR = _p
            break

if DATASET_DIR is None:
    raise FileNotFoundError(
        "Cannot find 8_kg_nodes.csv anywhere in /kaggle/input/ or in local candidate directories."
    )
print(f"DATASET_DIR : {DATASET_DIR}")

# ──────────────────────────────────────────────────────────────────────────────
# Output directories
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR     = Path("/kaggle/working/bglc_gnn")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
FIGURE_DIR     = OUTPUT_DIR / "figures"

for _d in [OUTPUT_DIR, CHECKPOINT_DIR, FIGURE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
print(f"OUTPUT_DIR  : {OUTPUT_DIR}")

# ──────────────────────────────────────────────────────────────────────────────
# Hyperparameter config (ORIGINAL BEST CFG)
# ──────────────────────────────────────────────────────────────────────────────
CFG = dict(
    # Architecture
    hidden_dim   = 256,
    embed_dim    = 128,
    num_layers   = 2,
    dropout      = 0.3,
    
    # Optimiser
    lr           = 1e-3,
    weight_decay = 1e-4,
    
    # Training schedule
    epochs       = 200,
    patience     = 25,
    min_delta    = 1e-4,
    clip_grad    = 1.0,
    
    # Data split
    train_ratio  = 0.70,
    val_ratio    = 0.15,
    test_ratio   = 0.15,
    
    # Negative sampling
    neg_ratio    = 3,
    
    # Feature dimensions
    esm2_dim     = 480,
    morgan_bits  = 1024,
    identity_dim = 64,
    
    # Loss
    focal_gamma  = 2.0,
    focal_alpha  = 0.25,
    
    # Evaluation
    # Target edge type for link prediction
    target_edge  = ("drug", "targets", "target"),
)

print("\nCFG:")
for k, v in CFG.items():
    print(f"  {k:20s} = {v}")

#================================================================================



print("Loading KG data from Notebook 1 outputs...")

# ── Nodes ─────────────────────────────────────────────────────────────────────
_nodes_path = DATASET_DIR / "8_kg_nodes.csv"
df_nodes = pd.read_csv(_nodes_path).rename(columns={"Node_ID": "node_id", "Node_Type": "node_type", "Label": "node_label"})

_req_node_cols = {"node_id", "node_type", "node_label"}
_missing = _req_node_cols - set(df_nodes.columns)
if _missing:
    raise ValueError(f"8_kg_nodes.csv missing columns: {_missing}")

# ── Edges ─────────────────────────────────────────────────────────────────────
_edges_path = DATASET_DIR / "8_kg_edges.csv"
df_edges = pd.read_csv(_edges_path).rename(columns={"Source_ID": "source_id", "Target_ID": "target_id", "Relation": "relation"})

_req_edge_cols = {"source_id", "target_id", "relation"}
_missing = _req_edge_cols - set(df_edges.columns)
if _missing:
    raise ValueError(f"8_kg_edges.csv missing columns: {_missing}")

# ── ChEMBL drug properties (for SMILES) ───────────────────────────────────────
_chembl_path = DATASET_DIR / "3_chembl_drug_properties.csv"
df_chembl = pd.read_csv(_chembl_path)

_req_chembl_cols = {"Drug_ChEMBL_ID", "Canonical_SMILES"}
_missing = _req_chembl_cols - set(df_chembl.columns)
if _missing:
    raise ValueError(f"3_chembl_drug_properties.csv missing columns: {_missing}")

# ── Normalise node_type to lowercase ─────────────────────────────────────────
_type_map = {
    "Drug": "drug", "drug": "drug",
    "Target": "target", "target": "target",
    "Variant": "variant", "variant": "variant",
    "Sample": "sample", "sample": "sample",
    "Pathway": "pathway", "pathway": "pathway",
    "Disease": "disease", "disease": "disease",
    "Cell_Line": "cell_line", "cell_line": "cell_line",
    "CellLine": "cell_line",
}
df_nodes["node_type"] = df_nodes["node_type"].map(lambda x: _type_map.get(str(x), str(x).lower()))

# ── Build lookup dicts ─────────────────────────────────────────────────────────
node_id_to_label = dict(zip(df_nodes["node_id"], df_nodes["node_label"]))
node_id_to_type  = dict(zip(df_nodes["node_id"], df_nodes["node_type"]))

# ── Print node type counts ─────────────────────────────────────────────────────
_type_counts = df_nodes["node_type"].value_counts()
print(f"\nTotal nodes : {len(df_nodes):,}")
print("Node type breakdown:")
for _t, _c in _type_counts.items():
    print(f"  {_t:12s} : {_c:,}")

# ── Print edge relation counts ─────────────────────────────────────────────────
_rel_counts = df_edges["relation"].value_counts()
print(f"\nTotal edges : {len(df_edges):,}")
print("Edge relation breakdown:")
for _r, _c in _rel_counts.items():
    print(f"  {_r:25s} : {_c:,}")

print(f"\nChEMBL drugs with SMILES: {df_chembl['Canonical_SMILES'].notna().sum():,}")


#================================================================================

# ==============================================================================
# CELL 5: Build PyG HeteroData Object  (FIXED: added reverse edges)
# ==============================================================================

print("Building PyG HeteroData object...")

# ── Per-type integer index maps ────────────────────────────────────────────────
NODE_TYPES = ["drug", "target", "variant", "sample", "pathway", "disease", "cell_line"]

type_to_nodes  = {t: [] for t in NODE_TYPES}
for nid, ntype in node_id_to_type.items():
    if ntype in type_to_nodes:
        type_to_nodes[ntype].append(nid)

global_to_local = {}   # node_id -> (type_str, local_idx)
local_to_global = {}   # (type_str, local_idx) -> node_id

for ntype, nids in type_to_nodes.items():
    for local_idx, nid in enumerate(nids):
        global_to_local[nid] = (ntype, local_idx)
        local_to_global[(ntype, local_idx)] = nid

print("Node index maps built:")
for ntype in NODE_TYPES:
    print(f"  {ntype:12s}: {len(type_to_nodes[ntype]):,} nodes")

# ── KG Relation -> PyG edge type tuple ────────────────────────────────────────
RELATION_MAP = {
    "HAS_MUTATION"    : ("sample",  "has_mutation",    "variant"),
    "IN_GENE"         : ("variant", "in_gene",          "target"),
    "INTERACTS_WITH"  : ("target",  "interacts_with",   "target"),
    "PART_OF_PATHWAY" : ("target",  "part_of_pathway",  "pathway"),
    "INDICATED_FOR"   : ("drug",    "indicated_for",    "disease"),
    "TARGETS"         : ("drug",    "targets",          "target"),
    "TESTED_IN_GDSC2" : ("drug",    "tested_in_gdsc2",  "cell_line"),
    "TESTED_IN_PRISM" : ("drug",    "tested_in_prism",  "cell_line"),
}

# ── Build HeteroData ──────────────────────────────────────────────────────────
data = HeteroData()

for ntype in NODE_TYPES:
    data[ntype].num_nodes = len(type_to_nodes[ntype])

_skip_edges = 0
_built_edges = {}

for relation, edge_type_tuple in RELATION_MAP.items():
    src_type, rel_name, dst_type = edge_type_tuple
    _df_rel = df_edges[df_edges["relation"] == relation]

    src_list, dst_list = [], []
    for _, row in _df_rel.iterrows():
        sid, did = row["source_id"], row["target_id"]
        if sid not in global_to_local or did not in global_to_local:
            _skip_edges += 1
            continue
        s_type, s_local = global_to_local[sid]
        d_type, d_local = global_to_local[did]
        if s_type != src_type or d_type != dst_type:
            _skip_edges += 1
            continue
        src_list.append(s_local)
        dst_list.append(d_local)

    if src_list:
        ei = torch.tensor([src_list, dst_list], dtype=torch.long)
        data[src_type, rel_name, dst_type].edge_index = ei
        _built_edges[edge_type_tuple] = ei.shape[1]

print(f"\nForward edge tensors built  (skipped {_skip_edges:,} unmapped edges):")
for et, cnt in _built_edges.items():
    print(f"  {str(et):55s}: {cnt:,}")

# ── FIX: add reverse edges for every relation ─────────────────────────────────
# Without this, node types that never appear as a destination in RELATION_MAP
# (here: 'drug' and 'sample') never receive a HeteroConv update — PyG's
# HeteroConv only produces output for destination types, so those two node
# types' embeddings pass through the encoder's input projection completely
# unchanged and never see the graph at all. This silently breaks the entire
# premise of using a heterogeneous GNN for drug-target prediction, since the
# 'drug' side of every predicted edge was static.
#
# This must be added BEFORE the train/val/test split (Cell 7). Cell 7 is
# responsible for re-masking the reverse of the 'targets' relation
# specifically, so val/test edges don't leak back into message passing
# through the reverse direction.
REV_RELATION_MAP = {}
_rev_built_edges = {}
for edge_type_tuple, count in _built_edges.items():
    src_type, rel_name, dst_type = edge_type_tuple
    rev_tuple = (dst_type, f"rev_{rel_name}", src_type)
    fwd_ei = data[src_type, rel_name, dst_type].edge_index
    rev_ei = fwd_ei.flip(0)  # swap rows: (src, dst) -> (dst, src)
    data[rev_tuple].edge_index = rev_ei
    REV_RELATION_MAP[rel_name] = rev_tuple
    _rev_built_edges[rev_tuple] = rev_ei.shape[1]

print(f"\nReverse edge tensors built (mirrors every relation above):")
for et, cnt in _rev_built_edges.items():
    print(f"  {str(et):55s}: {cnt:,}")

# ── GRAPH_META dict for Notebook 3 ────────────────────────────────────────────
GRAPH_META = dict(
    node_types       = NODE_TYPES,
    relation_map     = RELATION_MAP,
    rev_relation_map = REV_RELATION_MAP,
    global_to_local  = global_to_local,
    local_to_global  = local_to_global,
    node_id_to_label = node_id_to_label,
    node_id_to_type  = node_id_to_type,
    type_to_nodes    = type_to_nodes,
)
print("\nGRAPH_META constructed for Notebook 3.")

#================================================================================

# ==============================================================================
# CELL 6: Multimodal Feature Initialization
# Part A: ESM-2 target embeddings
# Part B: Morgan fingerprints for drugs
# Part C: Random identity embeddings for remaining node types
#
# FIX: Part A previously fetched every UniProt FASTA sequence live over the
# network on every run, with no way to recover if UniProt was unreachable or
# rate-limited other than silently falling back to a zero vector per gene.
# This version reads/writes a local JSON cache (UNIPROT_CACHE_PATH) keyed by
# accession ID, so once the 17 sequences have been fetched once, every
# subsequent run in this session -- or a fresh session pointed at the same
# OUTPUT_DIR -- reuses them with zero network calls. A failed fetch is still
# reported explicitly (never silently swapped for a fabricated sequence).
# ==============================================================================

# ──────────────────────────────────────────────────────────────────────────────
# Part A: ESM-2 Target Embeddings
# Model: facebook/esm2_t12_35M_UR50D  (embed_dim = 480)
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Part A: ESM-2 target embeddings")
print("=" * 70)

# UniProt accessions for 17 NSCLC driver genes
UNIPROT_MAP = {
    "EGFR"  : "P00533",
    "ALK"   : "Q9UM73",
    "TP53"  : "P04637",
    "KRAS"  : "P01116",
    "MET"   : "P08581",
    "BRAF"  : "P15056",
    "ERBB2" : "P04626",
    "ROS1"  : "P08922",
    "RET"   : "P07949",
    "NTRK1" : "P04629",
    "NTRK2" : "Q16620",
    "NTRK3" : "Q16288",
    "PIK3CA": "P42336",
    "STK11" : "Q15831",
    "KEAP1" : "Q14145",
    "NF1"   : "P21359",
    "RB1"   : "P06400",
}

# ── FIX: local sequence cache, keyed by UniProt accession ─────────────────────
UNIPROT_CACHE_PATH = OUTPUT_DIR / "uniprot_seq_cache.json"

if UNIPROT_CACHE_PATH.exists():
    with open(UNIPROT_CACHE_PATH) as _f:
        _uniprot_cache = json.load(_f)
    print(f"Loaded UniProt sequence cache: {UNIPROT_CACHE_PATH} "
          f"({len(_uniprot_cache)} cached accessions)")
else:
    _uniprot_cache = {}
    print(f"No UniProt sequence cache found at {UNIPROT_CACHE_PATH} -- will fetch fresh.")

def _save_uniprot_cache():
    with open(UNIPROT_CACHE_PATH, "w") as _f:
        json.dump(_uniprot_cache, _f, indent=2)

def fetch_uniprot_sequence(accession, timeout=30):
    """Return the FASTA sequence for `accession`, using the local cache first.

    Only hits the UniProt REST API on a cache miss, and persists any newly
    fetched sequence to disk immediately so a later interrupted run doesn't
    lose already-fetched sequences.
    """
    if accession in _uniprot_cache:
        return _uniprot_cache[accession]

    import urllib.request, urllib.error
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.fasta"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            fasta = resp.read().decode("utf-8")
        lines = fasta.strip().split("\n")
        seq = "".join(l for l in lines if not l.startswith(">"))
        if seq:
            _uniprot_cache[accession] = seq
            _save_uniprot_cache()
            return seq
        return None
    except Exception as e:
        print(f"  WARNING: UniProt fetch failed for {accession}: {e}")
        return None

# Load ESM-2 model
_ESM_MODEL_ID = "facebook/esm2_t12_35M_UR50D"
try:
    print(f"Loading {_ESM_MODEL_ID} ...")
    _esm_tokenizer = AutoTokenizer.from_pretrained(_ESM_MODEL_ID)
    _esm_model     = AutoModel.from_pretrained(_ESM_MODEL_ID).eval()
    _esm_model     = _esm_model.to(DEVICE)
    ESM_AVAILABLE  = True
    print("  ESM-2 loaded successfully.")
except Exception as _e:
    print(f"  WARNING: Could not load ESM-2: {_e}. Using zero embeddings.")
    ESM_AVAILABLE = False

@torch.no_grad()
def embed_sequence_esm2(seq, max_len=512):
    """Return mean-pooled ESM-2 embedding for a protein sequence."""
    if not ESM_AVAILABLE or not seq:
        return np.zeros(CFG["esm2_dim"], dtype=np.float32)
    seq_trunc = seq[:max_len]
    enc = _esm_tokenizer(
        seq_trunc,
        return_tensors="pt",
        truncation=True,
        max_length=max_len + 2,  # +2 for special tokens
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    out = _esm_model(**enc)
    # Mean pool over sequence length (exclude special tokens)
    hidden = out.last_hidden_state[0, 1:-1, :]  # (L, D)
    emb = hidden.mean(dim=0).cpu().float().numpy()
    return emb

# Build target_label -> ESM-2 embedding cache
_target_nodes = type_to_nodes["target"]
_n_targets = len(_target_nodes)
_target_embs = np.zeros((_n_targets, CFG["esm2_dim"]), dtype=np.float32)

# Map gene symbols to local target indices via node labels
_target_label_to_local = {}
for local_idx, nid in enumerate(_target_nodes):
    lbl = str(node_id_to_label.get(nid, "")).strip().upper()
    _target_label_to_local[lbl] = local_idx

print(f"\nGenerating ESM-2 embeddings for {len(UNIPROT_MAP)} NSCLC driver genes...")
for gene, accession in UNIPROT_MAP.items():
    local_idx = _target_label_to_local.get(gene.upper())
    if local_idx is None:
        print(f"  {gene}: not found in KG target nodes, skipping.")
        continue
    _cache_hit = accession in _uniprot_cache
    seq = fetch_uniprot_sequence(accession)
    if seq:
        emb = embed_sequence_esm2(seq)
        _target_embs[local_idx] = emb
        _src = "cache" if _cache_hit else "fetched"
        print(f"  {gene} ({accession}): seq_len={len(seq)}, emb_norm={np.linalg.norm(emb):.4f} [{_src}]")
    else:
        print(f"  {gene} ({accession}): fallback zeros")

data["target"].x = torch.tensor(_target_embs, dtype=torch.float32)
print(f"\ndata['target'].x : {data['target'].x.shape}")
print(f"UniProt sequence cache: {UNIPROT_CACHE_PATH} ({len(_uniprot_cache)} accessions cached)")

# ──────────────────────────────────────────────────────────────────────────────
# Part B: Morgan Fingerprints for Drugs
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Part B: Morgan fingerprints for drugs")
print("=" * 70)

# Build ChEMBL_ID -> SMILES lookup
_smiles_lookup = {}
for _, row in df_chembl.iterrows():
    cid = str(row["Drug_ChEMBL_ID"]).strip()
    smi = str(row.get("Canonical_SMILES", "") or "").strip()
    if smi and smi.lower() not in ("", "nan", "none"):
        _smiles_lookup[cid] = smi

from rdkit.Chem import rdFingerprintGenerator
def smiles_to_morgan_fp(smiles, n_bits=1024, radius=2):
    """Convert SMILES to Morgan fingerprint numpy array."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits, dtype=np.float32)
        # Using the new MorganGenerator to avoid deprecation warnings
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = gen.GetFingerprint(mol)
        arr = np.zeros(n_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return np.zeros(n_bits, dtype=np.float32)

_drug_nodes = type_to_nodes["drug"]
_n_drugs    = len(_drug_nodes)
_drug_fps   = np.zeros((_n_drugs, CFG["morgan_bits"]), dtype=np.float32)
_fp_hits    = 0

for local_idx, nid in enumerate(_drug_nodes):
    nid_str = str(nid).strip()
    # FIX: Remove 'DRUG::' prefix so it matches ChEMBL lookup
    cid = nid_str.replace("DRUG::", "")
    label = str(node_id_to_label.get(nid, "")).strip()

    # Try looking up by cleaned ChEMBL ID, then fallback to original nid or label
    smiles = _smiles_lookup.get(cid) or _smiles_lookup.get(nid_str) or _smiles_lookup.get(label)

    if smiles:
        _drug_fps[local_idx] = smiles_to_morgan_fp(smiles, n_bits=CFG["morgan_bits"])
        _fp_hits += 1

data["drug"].x = torch.tensor(_drug_fps, dtype=torch.float32)
print(f"Drugs with SMILES lookup : {_fp_hits:,} / {_n_drugs:,}")
print(f"data['drug'].x           : {data['drug'].x.shape}")

# ──────────────────────────────────────────────────────────────────────────────
# Part C: Random Identity Embeddings for other node types
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Part C: Identity embeddings (sample, variant, pathway, disease, cell_line)")
print("=" * 70)

_rng = np.random.default_rng(SEED)
for _ntype in ["sample", "variant", "pathway", "disease", "cell_line"]:
    _n = len(type_to_nodes[_ntype])
    _feat = _rng.standard_normal((_n, CFG["identity_dim"])).astype(np.float32)
    # Normalise rows
    _norms = np.linalg.norm(_feat, axis=1, keepdims=True) + 1e-8
    _feat  = _feat / _norms
    data[_ntype].x = torch.tensor(_feat, dtype=torch.float32)
    print(f"  data['{_ntype}'].x : {data[_ntype].x.shape}")

print("\nAll node features initialised.")

#================================================================================

# ==============================================================================
# CELL 7: Leakage-Free Edge Split + Hard Negative Sampling
# Target edge: ('drug', 'targets', 'target')
# Test & val edges are REMOVED from message-passing graph.
# ==============================================================================

src_t, rel, dst_t = CFG["target_edge"]
rev_rel = f"rev_{rel}"

# ── Full positive edge index ───────────────────────────────────────────────────
_ei_full = data[src_t, rel, dst_t].edge_index  # (2, E)
_E       = _ei_full.shape[1]
print(f"Total positive '{rel}' edges: {_E:,}")

# ── Shuffle & split indices ────────────────────────────────────────────────────
_perm   = torch.randperm(_E, generator=torch.Generator().manual_seed(SEED))
_n_train = int(_E * CFG["train_ratio"])
_n_val   = int(_E * CFG["val_ratio"])
_n_test  = _E - _n_train - _n_val

_idx_train = _perm[:_n_train]
_idx_val   = _perm[_n_train:_n_train + _n_val]
_idx_test  = _perm[_n_train + _n_val:]

pos_train_ei = _ei_full[:, _idx_train]  # (2, n_train)
pos_val_ei   = _ei_full[:, _idx_val]
pos_test_ei  = _ei_full[:, _idx_test]

print(f"  Train pos: {pos_train_ei.shape[1]:,}")
print(f"  Val   pos: {pos_val_ei.shape[1]:,}")
print(f"  Test  pos: {pos_test_ei.shape[1]:,}")

# ── All known positive pairs (for random-neg rejection) ─────────────────────────
all_pos_set = set(
    zip(_ei_full[0].tolist(), _ei_full[1].tolist())
)
print(f"Known positive pairs     : {len(all_pos_set):,}")

# ── Leakage-free train_data (only train edges for message passing) ─────────────
train_data = deepcopy(data)
train_data[src_t, rel, dst_t].edge_index = pos_train_ei

if (dst_t, rev_rel, src_t) in train_data.edge_types:
    train_data[dst_t, rev_rel, src_t].edge_index = pos_train_ei.flip(0)
    print(f"  Reverse '{rev_rel}' edge also masked to train-only: "
          f"{train_data[dst_t, rev_rel, src_t].edge_index.shape[1]:,} edges")
else:
    raise RuntimeError(
        f"Expected reverse edge type {(dst_t, rev_rel, src_t)} not found in "
        f"train_data. Check Cell 5 built it before assuming this mask is complete."
    )

# ── Sanity check: no val/test edge reachable in EITHER direction ───────────────
_fwd_in_graph = set(zip(
    train_data[src_t, rel, dst_t].edge_index[0].tolist(),
    train_data[src_t, rel, dst_t].edge_index[1].tolist(),
))
_rev_in_graph = set(zip(
    train_data[dst_t, rev_rel, src_t].edge_index[1].tolist(),  
    train_data[dst_t, rev_rel, src_t].edge_index[0].tolist(),
))
_val_test_pairs = set(zip(pos_val_ei[0].tolist(), pos_val_ei[1].tolist())) | \
                  set(zip(pos_test_ei[0].tolist(), pos_test_ei[1].tolist()))
_leaked = _val_test_pairs & (_fwd_in_graph | _rev_in_graph)
if _leaked:
    raise RuntimeError(f"LEAKAGE: {len(_leaked)} val/test edges still reachable "
                        f"in train_data message-passing graph: {list(_leaked)[:5]}")
print(f"  Leakage check passed: 0/{len(_val_test_pairs)} val/test edges "
      f"reachable in train_data (either direction).")

# ── Hard Negative Sampling (Degree-Biased) ──────────────────────────────────────
_n_drug   = len(type_to_nodes[src_t])
_n_target = len(type_to_nodes[dst_t])

# Compute drug popularity from training edges to bias negative sampling
_train_drug_degrees = torch.bincount(pos_train_ei[0], minlength=_n_drug).float()
_drug_weights = (_train_drug_degrees + 1.0)
_drug_probs = (_drug_weights / _drug_weights.sum()).numpy()

def random_negative_sample(n_pos, n_drug, n_target, all_pos, neg_ratio, seed):
    """Hard negative sampling: heavily weights popular drugs to force discrimination."""
    rng = np.random.default_rng(seed)
    needed = n_pos * neg_ratio
    negs = set()
    MAX_ITER = needed * 40
    itr = 0
    while len(negs) < needed and itr < MAX_ITER:
        # 50% uniform, 50% degree-biased for drugs
        if rng.random() < 0.5:
            d = int(rng.choice(n_drug, p=_drug_probs))
        else:
            d = int(rng.integers(0, n_drug))
        
        t = int(rng.integers(0, n_target))
        if (d, t) not in all_pos and (d, t) not in negs:
            negs.add((d, t))
        itr += 1
    if len(negs) < needed:
        print(f"  WARNING: Only sampled {len(negs)} negatives (wanted {needed}).")
    negs = list(negs)
    return torch.tensor(negs, dtype=torch.long).t().contiguous()

print("\nSampling random negatives...")
neg_train_ei = random_negative_sample(
    pos_train_ei.shape[1], _n_drug, _n_target, all_pos_set, CFG["neg_ratio"], SEED)
neg_val_ei   = random_negative_sample(
    pos_val_ei.shape[1],   _n_drug, _n_target, all_pos_set, CFG["neg_ratio"], SEED + 1)
neg_test_ei  = random_negative_sample(
    pos_test_ei.shape[1],  _n_drug, _n_target, all_pos_set, CFG["neg_ratio"], SEED + 2)

print(f"  Train neg : {neg_train_ei.shape[1]:,}")
print(f"  Val   neg : {neg_val_ei.shape[1]:,}")
print(f"  Test  neg : {neg_test_ei.shape[1]:,}")

# ── Move to device ─────────────────────────────────────────────────────────────
pos_train_ei = pos_train_ei.to(DEVICE)
pos_val_ei   = pos_val_ei.to(DEVICE)
pos_test_ei  = pos_test_ei.to(DEVICE)
neg_train_ei = neg_train_ei.to(DEVICE)
neg_val_ei   = neg_val_ei.to(DEVICE)
neg_test_ei  = neg_test_ei.to(DEVICE)

# ── Cold-start analysis ────────────────────────────────────────────────────────
_train_drugs  = set(pos_train_ei[0].cpu().tolist())
_test_drugs   = set(pos_test_ei[0].cpu().tolist())
_cold_drugs   = _test_drugs - _train_drugs

_train_targets = set(pos_train_ei[1].cpu().tolist())
_test_targets  = set(pos_test_ei[1].cpu().tolist())
_cold_targets  = _test_targets - _train_targets

print(f"\nCold-start drug nodes  (in test, not in train): {len(_cold_drugs):,}")
print(f"Cold-start target nodes (in test, not in train): {len(_cold_targets):,}")

cold_drug_set   = _cold_drugs
cold_target_set = _cold_targets
print("\nEdge split complete. train_data ready for message passing (leakage-free, verified).")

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
        # Handle asymmetric negative sampling (e.g., neg_ratio = 3)
        if pos_scores.size(0) == neg_scores.size(0):
            diff = pos_scores - neg_scores
        else:
            # Reshape 360 negatives into [120, 3] so it subtracts cleanly from [120, 1] positives
            neg_ratio = neg_scores.size(0) // pos_scores.size(0)
            neg_scores = neg_scores.view(pos_scores.size(0), neg_ratio)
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
            if edge_weight_dict is not None and len(edge_weight_dict) > 0:
                z_dict = conv(z_dict, edge_index_dict, edge_weight_dict=edge_weight_dict)
            else:
                z_dict = conv(z_dict, edge_index_dict)
                
            z_dict = {key: F.relu(x) for key, x in z_dict.items()}
        return z_dict

class BilinearDecoder(nn.Module):
    def __init__(self, hidden_channels, out_channels=1):
        super().__init__()
        self.bilinear = nn.Bilinear(hidden_channels, hidden_channels, out_channels)
    
    def forward(self, z_src, z_dst):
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
        
        edge_weight_dict = {}
        for et in graph_data.edge_types:
            if hasattr(graph_data[et], 'edge_weight') and graph_data[et].edge_weight is not None:
                edge_weight_dict[et] = graph_data[et].edge_weight.to(device)
        
        enc_out = self.encoder(x_dict, n_id_dict, ei_dict, edge_weight_dict=edge_weight_dict)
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


# ==============================================================================
# Model Instantiation (Restored after Q1 Architecture update)
# ==============================================================================
if 'train_data' in globals() and 'CFG' in globals() and 'NODE_TYPES' in globals():
    print("Instantiating BGLC-GNN...")
    
    FEAT_DIMS = {nt: train_data[nt].x.shape[1] for nt in train_data.node_types if hasattr(train_data[nt], 'x')}
    num_nodes_dict = {nt: data[nt].num_nodes for nt in NODE_TYPES}
    
    model = BGLC_GNN(
        num_nodes_dict = num_nodes_dict,
        feat_dims      = FEAT_DIMS,
        cfg            = CFG,
        edge_types     = list(train_data.edge_types),
        node_types     = NODE_TYPES,
    ).to(DEVICE)
    
    print(f"Model instantiated successfully on {DEVICE}!")
    print(f"Detected Feature Dimensions: {FEAT_DIMS}")

#================================================================================

# ==============================================================================
# CELL 9: Training Loop with Target Diversity Tracking
# ==============================================================================

def get_eid(split):
    if split == "train":
        return pos_train_ei, neg_train_ei
    elif split == "val":
        return pos_val_ei, neg_val_ei
    elif split == "test":
        return pos_test_ei, neg_test_ei
    raise ValueError(f"Unknown split: {split}")

def compute_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict:
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones_like(pos_scores), np.zeros_like(neg_scores)])

    if len(np.unique(labels)) < 2:
        return {"auroc": 0.5, "auprc": 0.0}

    auroc = roc_auc_score(labels, scores)
    auprc = average_precision_score(labels, scores)
    return dict(auroc=auroc, auprc=auprc)

@torch.no_grad()
def evaluate_model(mdl, graph, split, decode_full=False):
    mdl.eval()
    pos_ei, neg_ei = get_eid(split)

    z_dict = mdl.encode(graph)
    z_src  = z_dict[CFG["target_edge"][0]]
    z_dst  = z_dict[CFG["target_edge"][2]]

    pos_logits = mdl.decoder(z_src[pos_ei[0]], z_dst[pos_ei[1]])
    neg_logits = mdl.decoder(z_src[neg_ei[0]], z_dst[neg_ei[1]])

    pos_scores = torch.sigmoid(pos_logits).cpu().numpy()
    neg_scores = torch.sigmoid(neg_logits).cpu().numpy()

    metrics = compute_metrics(pos_scores, neg_scores)
    return metrics, z_dict, pos_scores, neg_scores

def train_model(mdl, graph, pos_ei, neg_ei_fn, cfg_override=None, label="BGLC-GNN"):
    _cfg = {**CFG, **(cfg_override or {})}
    optimizer = AdamW(
        mdl.parameters(),
        lr           = _cfg["lr"],
        weight_decay = _cfg["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5,
        patience=10, min_lr=1e-6,
    )

    best_val_auroc = 0.0
    best_state     = None
    no_improve     = 0
    history        = {"train_loss": [], "val_auroc": [], "lr": []}
    t0             = time.time()

    for epoch in range(1, _cfg["epochs"] + 1):
        mdl.train()
        optimizer.zero_grad()

        neg_ei = neg_ei_fn(epoch)
        loss, _, _ = mdl(graph, pos_ei, neg_ei)
        loss.backward()
        nn.utils.clip_grad_norm_(mdl.parameters(), _cfg["clip_grad"])
        optimizer.step()

        _loss_val = loss.item()
        history["train_loss"].append(_loss_val)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        val_metrics, z_dict, _, _ = evaluate_model(mdl, graph, "val")
        val_auroc = val_metrics["auroc"]
        history["val_auroc"].append(val_auroc)
        scheduler.step(val_auroc)

        if val_auroc > best_val_auroc + _cfg["min_delta"]:
            best_val_auroc = val_auroc
            best_state     = deepcopy(mdl.state_dict())
            no_improve     = 0
        else:
            no_improve += 1

        if epoch % 20 == 0 or epoch == 1:
            elapsed = time.time() - t0
            # Track target mean cosine similarity during training
            with torch.no_grad():
                z_t = F.normalize(z_dict[CFG["target_edge"][2]], p=2, dim=-1)
                sim_m = torch.matmul(z_t, z_t.T)
                eye_m = torch.eye(sim_m.size(0), device=sim_m.device)
                mean_target_sim = (sim_m * (1 - eye_m)).sum() / (sim_m.size(0) * (sim_m.size(0) - 1))
            
            print(f"[{label}] Epoch {epoch:4d}/{_cfg['epochs']} | "
                  f"Loss: {_loss_val:.4f} | "
                  f"Val AUROC: {val_auroc:.4f} | "
                  f"Target CosSim: {mean_target_sim.item():.3f} | "
                  f"Patience: {no_improve}/{_cfg['patience']} | "
                  f"Elapsed: {elapsed:.0f}s")

        if no_improve >= _cfg["patience"]:
            print(f"[{label}] Early stopping at epoch {epoch} "
                  f"(best val AUROC={best_val_auroc:.4f})")
            break

    if best_state is not None:
        mdl.load_state_dict(best_state)

    elapsed = time.time() - t0
    print(f"\n[{label}] Training complete in {elapsed:.0f}s | Best val AUROC: {best_val_auroc:.4f}")
    return history

# ==============================================================================
# Run full model training
# ==============================================================================
print("=" * 70)
print("Training BGLC-GNN (With BPR & Q1 Improvements)")
print("=" * 70)

history = train_model(
    model, 
    train_data, 
    pos_train_ei, 
    lambda epoch: random_negative_sample(
        pos_train_ei.shape[1], 
        len(type_to_nodes[CFG["target_edge"][0]]), 
        len(type_to_nodes[CFG["target_edge"][2]]), 
        all_pos_set, 
        CFG["neg_ratio"], 
        SEED + epoch
    ).to(DEVICE), 
    label="BGLC-GNN"
)

# Save checkpoint
_ckpt_path = CHECKPOINT_DIR / "bglc_gnn_best.pt"
torch.save({
    "model_state": model.state_dict(),
    "cfg"         : CFG,
    "history"     : history,
    "seed"        : SEED,
}, _ckpt_path)
print(f"Checkpoint saved: {_ckpt_path}")

#================================================================================

# ==============================================================================
# CELL 10: Full Q1 Metric Evaluation
# AUROC, AUPRC on train/val/test
# ROC and PR curves saved at 300 DPI
# ==============================================================================

print("Evaluating BGLC-GNN on all splits...")

# Evaluate on train (use full data for encoding; train pos/neg for scoring)
train_metrics, z_dict_train, tr_pos_sc, tr_neg_sc = evaluate_model(
    model, train_data, "train")
val_metrics,   z_dict_val,   va_pos_sc, va_neg_sc  = evaluate_model(
    model, train_data, "val")
test_metrics,  z_dict_test,  te_pos_sc, te_neg_sc  = evaluate_model(
    model, train_data, "test")

# Store z_dict for Cell 11 & 14
FINAL_Z_DICT = {k: v.cpu() for k, v in z_dict_test.items()}

# ── Results table ─────────────────────────────────────────────────────────────
_metric_keys = ["auroc", "auprc"]
_rows = []
for split, m in [("train", train_metrics), ("val", val_metrics), ("test", test_metrics)]:
    row = {"split": split}
    row.update({k: round(m.get(k, 0.0), 4) for k in _metric_keys})
    _rows.append(row)
df_results = pd.DataFrame(_rows).set_index("split")

print("\n" + "=" * 70)
print("BGLC-GNN Performance (Full Model)")
print("=" * 70)
print(df_results.to_string())

# ── ROC Curve ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

_all_scores = np.concatenate([te_pos_sc, te_neg_sc])
_all_labels = np.concatenate([np.ones_like(te_pos_sc), np.zeros_like(te_neg_sc)])

fpr, tpr, _  = roc_curve(_all_labels, _all_scores)
_auroc       = test_metrics["auroc"]

axes[0].plot(fpr, tpr, color="royalblue", lw=2,
             label=f"BGLC-GNN (AUC={_auroc:.4f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
axes[0].set_xlabel("False Positive Rate", fontsize=12)
axes[0].set_ylabel("True Positive Rate", fontsize=12)
axes[0].set_title("ROC Curve (Test Set)", fontsize=13, fontweight="bold")
axes[0].legend(fontsize=11)
axes[0].set_xlim([0, 1]); axes[0].set_ylim([0, 1])
axes[0].grid(True, alpha=0.3)

# ── PR Curve ──────────────────────────────────────────────────────────────────
prec, rec, _ = precision_recall_curve(_all_labels, _all_scores)
_auprc       = test_metrics["auprc"]
_baseline    = _all_labels.mean()

axes[1].plot(rec, prec, color="darkorange", lw=2,
             label=f"BGLC-GNN (AP={_auprc:.4f})")
axes[1].axhline(_baseline, color="gray", ls="--", lw=1,
                label=f"Baseline={_baseline:.3f}")
axes[1].set_xlabel("Recall", fontsize=12)
axes[1].set_ylabel("Precision", fontsize=12)
axes[1].set_title("PR Curve (Test Set)", fontsize=13, fontweight="bold")
axes[1].legend(fontsize=11)
axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1])
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
_fig_path = FIGURE_DIR / "roc_pr_curves.png"
plt.savefig(_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Figure saved: {_fig_path}")


#================================================================================

# ==============================================================================
# CELL 11: Cold-Start Evaluation  (FIXED)
# Evaluates drug cold-start and target cold-start scenarios using the final
# z_dict from the full model.
#
# FIX: the original version fell back to a single fabricated zero-vector
# "negative" whenever the generic test-negative sample happened to contain
# zero cold-start pairs (which is exactly what happened for drug cold-start:
# n_pos=20, n_neg=0). AUROC/AUPRC computed against one placeholder point is
# not a real number. This version instead draws FRESH negatives restricted
# to the cold-start nodes, so the metric is real; if that's still impossible,
# it returns None and says so, rather than reporting a fabricated value.
# ==============================================================================

print("=" * 70)
print("Cold-Start Evaluation")
print("=" * 70)

@torch.no_grad()
def cold_start_eval(z_dict, pos_ei_split, cold_node_set, split_axis, label,
                    neg_ratio=None, seed=SEED + 100):
    """Filter positive edges to cold-start nodes on split_axis, then draw
    fresh negatives restricted to the same cold-start nodes.

    split_axis: 0 = drug (source), 1 = target (destination).
    """
    if not cold_node_set:
        print(f"  {label}: no cold-start nodes found.")
        return None

    neg_ratio = neg_ratio or CFG["neg_ratio"]
    _cold_tensor = torch.tensor(sorted(cold_node_set), dtype=torch.long)

    pos_mask = torch.isin(pos_ei_split[split_axis].cpu(), _cold_tensor)
    cold_pos_ei = pos_ei_split[:, pos_mask]

    if cold_pos_ei.shape[1] == 0:
        print(f"  {label}: 0 cold-start positive edges in test split.")
        return None

    # Draw fresh negatives restricted to the cold-start nodes, rather than
    # depending on the generic test negative sample to happen to contain some.
    n_needed = cold_pos_ei.shape[1] * neg_ratio
    rng = np.random.default_rng(seed)
    cold_list = sorted(cold_node_set)
    other_dim = _n_target if split_axis == 0 else _n_drug
    negs = set()
    itr, max_iter = 0, n_needed * 40
    while len(negs) < n_needed and itr < max_iter:
        c = int(rng.choice(cold_list))
        o = int(rng.integers(0, other_dim))
        pair = (c, o) if split_axis == 0 else (o, c)
        if pair not in all_pos_set and pair not in negs:
            negs.add(pair)
        itr += 1

    if len(negs) == 0:
        print(f"  {label}: n_pos={cold_pos_ei.shape[1]}, could not draw any "
              f"cold-start negatives — skipping rather than fabricating one.")
        return None
    if len(negs) < n_needed:
        print(f"  {label}: WARNING only sampled {len(negs)}/{n_needed} "
              f"cold-start negatives.")

    cold_neg_ei = torch.tensor(list(negs), dtype=torch.long).t().contiguous().to(DEVICE)

    z_src = z_dict[CFG["target_edge"][0]].to(DEVICE)
    z_dst = z_dict[CFG["target_edge"][2]].to(DEVICE)

    pos_logits = model.decoder(z_src[cold_pos_ei[0].to(DEVICE)],
                                z_dst[cold_pos_ei[1].to(DEVICE)])
    neg_logits = model.decoder(z_src[cold_neg_ei[0]], z_dst[cold_neg_ei[1]])

    pos_sc = torch.sigmoid(pos_logits).cpu().numpy()
    neg_sc = torch.sigmoid(neg_logits).cpu().numpy()

    m = compute_metrics(pos_sc, neg_sc)
    print(f"  {label}: n_pos={cold_pos_ei.shape[1]}, n_neg={cold_neg_ei.shape[1]}")
    for mk, mv in m.items():
        print(f"    {mk:12s}: {mv:.4f}")
    return m


# Drug cold-start
drug_cold_metrics = cold_start_eval(
    FINAL_Z_DICT, pos_test_ei, cold_drug_set, split_axis=0, label="Drug Cold-Start"
)

# Target cold-start
target_cold_metrics = cold_start_eval(
    FINAL_Z_DICT, pos_test_ei, cold_target_set, split_axis=1, label="Target Cold-Start"
)

# ── Summary table ─────────────────────────────────────────────────────────────
_cold_rows = []
if drug_cold_metrics:
    _cold_rows.append({"scenario": "Drug Cold-Start",   **drug_cold_metrics})
if target_cold_metrics:
    _cold_rows.append({"scenario": "Target Cold-Start", **target_cold_metrics})
_cold_rows.append({"scenario": "Full Test",  **test_metrics})

df_cold = pd.DataFrame(_cold_rows).set_index("scenario")
print("\nCold-Start Summary:")
print(df_cold[["auroc", "auprc"]].round(4).to_string())

#================================================================================

# ==============================================================================
# CELL 11b: Target-Embedding Discrimination Diagnostic  (NEW)
# Checks whether the decoder is actually discriminating by target gene, or
# whether it has collapsed to a single ranking that ignores which gene was
# queried. This matters because the external-validation diagnostic showed
# the SAME top-5 drugs recurring for nearly every one of the 17 target
# genes -- a symptom of target-embedding collapse rather than genuine
# per-gene ranking.
#
# Two checks:
#  1. Pairwise cosine similarity between the 17 learned target embeddings.
#     If most pairs are highly similar, the encoder isn't differentiating
#     targets from each other, so the decoder has little to work with.
#  2. Ranking diversity: for each target, rank all drugs by predicted score
#     and take the top-5. Count how many DISTINCT top-5 sets occur across
#     all 17 targets. If this number is small relative to 17, the model is
#     effectively producing one global drug ranking, not per-target ones.
# ==============================================================================

import torch
import numpy as np
import pandas as pd

print("=" * 70)
print("Target-Embedding Discrimination Diagnostic")
print("=" * 70)

# ── Gene labels for the 17 target nodes (local index -> gene symbol) ──────────
_diag_target_nodes = type_to_nodes["target"]
_diag_gene_labels = [
    str(node_id_to_label.get(nid, f"target_{i}")).strip().upper()
    for i, nid in enumerate(_diag_target_nodes)
]

# ── Check 1: pairwise cosine similarity of target embeddings ──────────────────
_diag_z_target = FINAL_Z_DICT["target"]  # (17, embed_dim), cpu
_diag_z_norm = _diag_z_target / (_diag_z_target.norm(dim=1, keepdim=True) + 1e-8)
_diag_sim = (_diag_z_norm @ _diag_z_norm.T).numpy()

_diag_n = len(_diag_gene_labels)
_diag_off_diag = _diag_sim[~np.eye(_diag_n, dtype=bool)]
print(f"\nPairwise cosine similarity across {_diag_n} target embeddings:")
print(f"  Mean off-diagonal similarity : {_diag_off_diag.mean():.4f}")
print(f"  Min                          : {_diag_off_diag.min():.4f}")
print(f"  Max                          : {_diag_off_diag.max():.4f}")
if _diag_off_diag.mean() > 0.8:
    print("  NOTE: mean similarity is very high -- target embeddings are not well")
    print("        separated. The decoder has little target-specific signal to use.")

_df_sim = pd.DataFrame(_diag_sim, index=_diag_gene_labels, columns=_diag_gene_labels)
print("\nFull similarity matrix:")
print(_df_sim.round(2).to_string())

# ── Check 2: top-5 ranking diversity across targets ────────────────────────────
_diag_z_drug = FINAL_Z_DICT["drug"].to(next(model.parameters()).device)
_diag_z_target_dev = _diag_z_target.to(next(model.parameters()).device)
_diag_n_drugs = _diag_z_drug.shape[0]

_diag_top5_sets = {}
with torch.no_grad():
    for i, gene in enumerate(_diag_gene_labels):
        z_t = _diag_z_target_dev[i].unsqueeze(0).expand(_diag_n_drugs, -1)
        scores = torch.sigmoid(model.decoder(_diag_z_drug, z_t)).cpu().numpy()
        top5 = tuple(sorted(np.argsort(-scores)[:5].tolist()))
        _diag_top5_sets[gene] = top5

_diag_unique_sets = len(set(_diag_top5_sets.values()))
print(f"\nTop-5 predicted-drug SETS across {_diag_n} target genes: "
      f"{_diag_unique_sets} distinct set(s) out of {_diag_n} genes.")
if _diag_unique_sets <= max(2, _diag_n // 4):
    print("  NOTE: very few distinct top-5 sets -- the model is producing close to")
    print("        ONE global drug ranking rather than gene-specific rankings.")
    print("        This is very likely why external-validation Precision@1 stays")
    print("        low for every gene except whichever one happens to match the")
    print("        global top drugs by coincidence.")

print("\nPer-gene top-5 set membership (for manual inspection):")
for gene, s in _diag_top5_sets.items():
    print(f"  {gene:10s}: {s}")

#================================================================================

# ==============================================================================
# CELL 12 (CORRECTED): Ablation Studies
# Ablation A: No ESM-2 (zeros for target features)
# Ablation B: No Variant subgraph (remove has_mutation + in_gene edges,
#             INCLUDING their reverse counterparts)
# Ablation C (NEW): No Morgan fingerprints (zeros for drug features) --
#             only a meaningful test now that Cell 8 actually feeds drug
#             features into the encoder.
# Each ablation uses a FRESH model instance (no weight sharing with full model).
# ==============================================================================

# Extract edge types from the current graph dynamically
_edge_types_in_graph = list(train_data.edge_types)

ablation_results = {"Full Model": {k: round(v, 4) for k, v in test_metrics.items()}}

print("=" * 70)
print("Ablation A: No ESM-2 (target features -> zeros)")
print("=" * 70)

#  Ablation A: replace target features with zeros 
data_no_esm = deepcopy(train_data)
data_no_esm["target"].x = torch.zeros(
    len(type_to_nodes["target"]), FEAT_DIMS["target"], dtype=torch.float32
)

model_a = BGLC_GNN(
    num_nodes_dict = num_nodes_dict,
    feat_dims  = FEAT_DIMS,
    cfg        = CFG,
    edge_types = _edge_types_in_graph,
    node_types = NODE_TYPES,
).to(DEVICE)

with torch.no_grad():
    model_a(
        data_no_esm,
        pos_train_ei[:, :16],
        neg_train_ei[:, :16],
    )

history_a = train_model(
    model_a, data_no_esm, pos_train_ei, lambda epoch: random_negative_sample(pos_train_ei.shape[1], len(type_to_nodes[CFG["target_edge"][0]]), len(type_to_nodes[CFG["target_edge"][2]]), all_pos_set, CFG["neg_ratio"], SEED + epoch).to(DEVICE),
    cfg_override={"epochs": CFG["epochs"], "patience": CFG["patience"]},
    label="Ablation-A (No ESM-2)"
)

@torch.no_grad()
def ablation_eval(mdl, graph, pos_ei, neg_ei):
    mdl.eval()
    z_dict = mdl.encode(graph)
    z_src  = z_dict[CFG["target_edge"][0]]
    z_dst  = z_dict[CFG["target_edge"][2]]
    pos_logits = mdl.decoder(z_src[pos_ei[0]], z_dst[pos_ei[1]])
    neg_logits = mdl.decoder(z_src[neg_ei[0]], z_dst[neg_ei[1]])
    pos_sc = torch.sigmoid(pos_logits).cpu().numpy()
    neg_sc = torch.sigmoid(neg_logits).cpu().numpy()
    return compute_metrics(pos_sc, neg_sc)

ablation_a_metrics = ablation_eval(
    model_a, data_no_esm, pos_test_ei, neg_test_ei
)
ablation_results["Ablation A (No ESM-2)"] = {
    k: round(v, 4) for k, v in ablation_a_metrics.items()
}
print(f"  Test AUROC: {ablation_a_metrics['auroc']:.4f} | "
      f"AUPRC: {ablation_a_metrics['auprc']:.4f}")

#  Ablation B: Remove variant subgraph 
print()
print("=" * 70)
print("Ablation B: No Variant subgraph (remove has_mutation + in_gene edges)")
print("=" * 70)

data_no_variant = deepcopy(train_data)

_variant_edge_types = [
    ("sample",  "has_mutation",     "variant"),
    ("variant", "in_gene",          "target"),
    ("variant", "rev_has_mutation", "sample"),
    ("target",  "rev_in_gene",      "variant"),
]
for _et in _variant_edge_types:
    if _et in data_no_variant.edge_types:
        del data_no_variant[_et].edge_index

_edge_types_no_variant = [
    et for et in _edge_types_in_graph
    if et not in _variant_edge_types
]

model_b = BGLC_GNN(
    num_nodes_dict = num_nodes_dict,
    feat_dims  = FEAT_DIMS,
    cfg        = CFG,
    edge_types = _edge_types_no_variant,
    node_types = NODE_TYPES,
).to(DEVICE)

with torch.no_grad():
    model_b(
        data_no_variant,
        pos_train_ei[:, :16],
        neg_train_ei[:, :16],
    )

history_b = train_model(
    model_b, data_no_variant, pos_train_ei, lambda epoch: random_negative_sample(pos_train_ei.shape[1], len(type_to_nodes[CFG["target_edge"][0]]), len(type_to_nodes[CFG["target_edge"][2]]), all_pos_set, CFG["neg_ratio"], SEED + epoch).to(DEVICE),
    cfg_override={"epochs": CFG["epochs"], "patience": CFG["patience"]},
    label="Ablation-B (No Variant)"
)

ablation_b_metrics = ablation_eval(
    model_b, data_no_variant, pos_test_ei, neg_test_ei
)
ablation_results["Ablation B (No Variant)"] = {
    k: round(v, 4) for k, v in ablation_b_metrics.items()
}
print(f"  Test AUROC: {ablation_b_metrics['auroc']:.4f} | "
      f"AUPRC: {ablation_b_metrics['auprc']:.4f}")

#  Ablation C (NEW): Remove Morgan fingerprints 
print()
print("=" * 70)
print("Ablation C: No Morgan fingerprints (drug features -> zeros)")
print("=" * 70)

data_no_morgan = deepcopy(train_data)
data_no_morgan["drug"].x = torch.zeros(
    len(type_to_nodes["drug"]), FEAT_DIMS["drug"], dtype=torch.float32
)

model_c = BGLC_GNN(
    num_nodes_dict = num_nodes_dict,
    feat_dims  = FEAT_DIMS,
    cfg        = CFG,
    edge_types = _edge_types_in_graph,
    node_types = NODE_TYPES,
).to(DEVICE)

with torch.no_grad():
    model_c(
        data_no_morgan,
        pos_train_ei[:, :16],
        neg_train_ei[:, :16],
    )

history_c = train_model(
    model_c, data_no_morgan, pos_train_ei, lambda epoch: random_negative_sample(pos_train_ei.shape[1], len(type_to_nodes[CFG["target_edge"][0]]), len(type_to_nodes[CFG["target_edge"][2]]), all_pos_set, CFG["neg_ratio"], SEED + epoch).to(DEVICE),
    cfg_override={"epochs": CFG["epochs"], "patience": CFG["patience"]},
    label="Ablation-C (No Morgan FP)"
)

ablation_c_metrics = ablation_eval(
    model_c, data_no_morgan, pos_test_ei, neg_test_ei
)
ablation_results["Ablation C (No Morgan FP)"] = {
    k: round(v, 4) for k, v in ablation_c_metrics.items()
}
print(f"  Test AUROC: {ablation_c_metrics['auroc']:.4f} | "
      f"AUPRC: {ablation_c_metrics['auprc']:.4f}")

print("\nAblation studies complete.")

#================================================================================

# ==============================================================================
# CELL 13: Results Visualization
# Training curves, ablation bar chart, final benchmark table
# ==============================================================================

# ── Ablation comparison table ─────────────────────────────────────────────────
df_ablation = pd.DataFrame(ablation_results).T
df_ablation.index.name = "Configuration"
print("=" * 70)
print("Ablation Study Results (Test Set)")
print("=" * 70)
print(df_ablation[["auroc", "auprc"]].round(4).to_string())

# ── Figure layout ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Training Loss
_epochs_range = range(1, len(history["train_loss"]) + 1)
axes[0].plot(_epochs_range, history["train_loss"], color="royalblue", lw=1.5)
axes[0].set_xlabel("Epoch",      fontsize=11)
axes[0].set_ylabel("Focal Loss", fontsize=11)
axes[0].set_title("Training Loss Curve", fontsize=12, fontweight="bold")
axes[0].grid(True, alpha=0.3)

# Plot 2: Validation AUROC
axes[1].plot(_epochs_range, history["val_auroc"],
             color="darkorange", lw=1.5, label="Val AUROC")
axes[1].axhline(test_metrics["auroc"], color="green", ls="--", lw=1.2,
                label=f"Test AUROC={test_metrics['auroc']:.4f}")
axes[1].set_xlabel("Epoch",   fontsize=11)
axes[1].set_ylabel("AUROC",   fontsize=11)
axes[1].set_title("Validation AUROC", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=10)
axes[1].set_ylim([0, 1])
axes[1].grid(True, alpha=0.3)

# Plot 3: Ablation bar chart
_configs  = list(ablation_results.keys())
_aurocs   = [ablation_results[c]["auroc"] for c in _configs]
_auprcs   = [ablation_results[c]["auprc"] for c in _configs]
_x        = range(len(_configs))
_width    = 0.35

_bars1 = axes[2].bar([xi - _width/2 for xi in _x], _aurocs, _width,
                     label="AUROC", color="royalblue",   alpha=0.85)
_bars2 = axes[2].bar([xi + _width/2 for xi in _x], _auprcs, _width,
                     label="AUPRC", color="darkorange", alpha=0.85)

# Value labels
for bar in list(_bars1) + list(_bars2):
    h = bar.get_height()
    axes[2].annotate(f"{h:.3f}",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8)

axes[2].set_xticks(list(_x))
axes[2].set_xticklabels(_configs, rotation=15, ha="right", fontsize=9)
axes[2].set_ylabel("Score",  fontsize=11)
axes[2].set_ylim([0, 1.1])
axes[2].set_title("Ablation Study", fontsize=12, fontweight="bold")
axes[2].legend(fontsize=10)
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
_fig_path2 = FIGURE_DIR / "training_ablation_curves.png"
plt.savefig(_fig_path2, dpi=300, bbox_inches="tight")
plt.show()
print(f"Figure saved: {_fig_path2}")

# ── Final benchmark table ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("FINAL BENCHMARK TABLE (Full Model, Test Set)")
print("=" * 70)
_bench = pd.DataFrame([{
    "Model"     : "BGLC-GNN",
    "AUROC"     : round(test_metrics["auroc"],   4),
    "AUPRC"     : round(test_metrics["auprc"],   4),
}])
print(_bench.to_string(index=False))


#================================================================================

# ==============================================================================
# ==============================================================================
# CELL 14 (CORRECTED): Export Artifacts for Notebook 3
# Saves full graph data, model, embeddings, graph metadata, provenance JSON
#
# FIX: `in_dims` was referenced below but never defined anywhere in the
# notebook -- it only worked before because of leftover state from many
# earlier (unsaved) cell executions in a long-lived kernel session. A clean
# "Restart & Run All" would have raised NameError here. Now explicitly
# defined from FEAT_DIMS (set in the corrected Cell 8).
#
# FIX 2 (NEW artifact [0]): previously only model WEIGHTS were exported.
# Cell A's "fresh session" reload branch needs the full graph (`data`,
# with node features and all edges) to call model.encode(data), but nothing
# in the old export saved that -- so a genuinely fresh Kaggle session could
# never actually run external validation from just the checkpoint, despite
# Cell A's comments assuming it could. This now saves the full HeteroData
# object so that path actually works.
# ==============================================================================

from datetime import datetime, timezone

RUN_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

# FIX: define in_dims (previously undefined / relied on stale kernel state)
in_dims = dict(FEAT_DIMS)   # {'target': esm2_dim, 'drug': morgan_bits}

# ── 0. Full graph data (NEW -- needed for fresh-session external validation) ──
_data_path = OUTPUT_DIR / "full_graph_data.pt"
torch.save(data, _data_path)
print(f"[0] Full graph data   -> {_data_path}  ({_data_path.stat().st_size/1e6:.2f} MB)")

# ── 1. Model checkpoint with full metadata ─────────────────────────────────────
_model_path = OUTPUT_DIR / "bglc_gnn_model.pt"
torch.save({
    "model_state"     : model.state_dict(),
    "cfg"             : CFG,
    "in_dims"         : in_dims,
    "node_types"      : NODE_TYPES,
    "edge_types"      : _edge_types_in_graph,
    "seed"            : SEED,
    "train_metrics"   : train_metrics,
    "val_metrics"     : val_metrics,
    "test_metrics"    : test_metrics,
    "ablation_results": ablation_results,
    "history"         : history,
    "run_utc"         : RUN_UTC,
}, _model_path)
print(f"[1] Model + metadata  -> {_model_path}  ({_model_path.stat().st_size/1e6:.2f} MB)")

# ── 2. Node embeddings ─────────────────────────────────────────────────────────
_embed_path = OUTPUT_DIR / "node_embeddings.pt"
# Re-encode with full graph to get all node embeddings
with torch.no_grad():
    _z_all = model.encode(data)
_z_cpu = {k: v.cpu() for k, v in _z_all.items()}
torch.save(_z_cpu, _embed_path)
_embed_mb = sum(v.nbytes for v in _z_cpu.values()) / 1e6
print(f"[2] Node embeddings   -> {_embed_path}  ({_embed_mb:.2f} MB)")
for ntype, emb in _z_cpu.items():
    print(f"    {ntype:12s}: {emb.shape}")

# ── 3. Graph metadata ─────────────────────────────────────────────────────────
_meta_path = OUTPUT_DIR / "graph_metadata.pkl"
_meta_to_save = {
    "node_types"      : GRAPH_META["node_types"],
    "relation_map"    : GRAPH_META["relation_map"],
    "global_to_local" : GRAPH_META["global_to_local"],
    "local_to_global" : GRAPH_META["local_to_global"],
    "node_id_to_label": GRAPH_META["node_id_to_label"],
    "node_id_to_type" : GRAPH_META["node_id_to_type"],
    "type_to_nodes"   : GRAPH_META["type_to_nodes"],
    "cfg"             : CFG,
    "in_dims"         : in_dims,
    "run_utc"         : RUN_UTC,
}
with open(_meta_path, "wb") as _f:
    pickle.dump(_meta_to_save, _f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"[3] Graph metadata    -> {_meta_path}  ({_meta_path.stat().st_size/1e3:.1f} KB)")

# ── 4. Provenance JSON ────────────────────────────────────────────────────────
_prov_path = OUTPUT_DIR / "nb2_provenance.json"
_prov = {
    "notebook"       : "bglc-gnn-training.ipynb",
    "pipeline_stage" : 2,
    "run_utc"        : RUN_UTC,
    "seed"           : SEED,
    "device"         : str(DEVICE),
    "torch_version"  : torch.__version__,
    "dataset_dir"    : str(DATASET_DIR),
    "output_dir"     : str(OUTPUT_DIR),
    "cfg"            : {k: (list(v) if isinstance(v, (list, tuple)) else v)
                        for k, v in CFG.items()},
    "n_nodes"        : {t: len(type_to_nodes[t]) for t in NODE_TYPES},
    "train_metrics"  : train_metrics,
    "val_metrics"    : val_metrics,
    "test_metrics"   : test_metrics,
    "ablation_results": ablation_results,
    "artifacts"      : {
        "full_graph_data": str(_data_path),
        "model"        : str(_model_path),
        "embeddings"   : str(_embed_path),
        "graph_meta"   : str(_meta_path),
        "provenance"   : str(_prov_path),
    },
}
with open(_prov_path, "w") as _f:
    json.dump(_prov, _f, indent=2, default=str)
print(f"[4] Provenance JSON   -> {_prov_path}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Notebook 2 artifact export complete.")
print(f"All files saved under: {OUTPUT_DIR}")
print("=" * 70)
print("\nReady for Notebook 3: BGLC_KG_Personalized_Inference.ipynb")


# ==============================================================================


#================================================================================

# ==============================================================================
# CELL 16: Baseline Comparison — Random Forest on raw node features
# Purpose: sanity check whether message passing adds anything over the raw
# per-node features alone. This result is saved into nb2_provenance.json so
# it can't get lost when writing up results.
# ==============================================================================

import numpy as np
import torch
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

print("=" * 60)
print("Baseline Comparison: Random Forest on raw node features")
print("(no message passing — checks whether the graph adds value)")
print("=" * 60)

def get_ml_features_from_tensors(pos_ei, neg_ei):
    e_idx = torch.cat([pos_ei, neg_ei], dim=1).cpu().numpy()
    labels = np.concatenate([
        np.ones(pos_ei.shape[1]),
        np.zeros(neg_ei.shape[1])
    ])
    drug_idx = e_idx[0]
    target_idx = e_idx[1]
    drug_feat = data['drug'].x[drug_idx].cpu().numpy()
    target_feat = data['target'].x[target_idx].cpu().numpy()
    X = np.concatenate([drug_feat, target_feat], axis=1)
    return X, labels

X_train, y_train = get_ml_features_from_tensors(pos_train_ei, neg_train_ei)
X_test, y_test = get_ml_features_from_tensors(pos_test_ei, neg_test_ei)

print(f"Train samples: {len(y_train)} | Test samples: {len(y_test)}")

rf_model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
rf_model.fit(X_train, y_train)

y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, y_pred_proba)
rf_ap  = average_precision_score(y_test, y_pred_proba)

gnn_auc = test_metrics['auroc']
gnn_ap  = test_metrics['auprc']

print("\n" + "=" * 60)
print("BASELINE COMPARISON TABLE (Test Set)")
print("=" * 60)
print(f"{'Model':<25} | {'Test AUROC':<12} | {'Test AUPRC':<12}")
print("-" * 60)
print(f"{'Random Forest (Baseline)':<25} | {rf_auc:<12.4f} | {rf_ap:<12.4f}")
print(f"{'BGLC-GNN (Proposed)':<25} | {gnn_auc:<12.4f} | {gnn_ap:<12.4f}")
print("=" * 60)

_gap_auroc = gnn_auc - rf_auc
_gap_auprc = gnn_ap - rf_ap
if _gap_auroc > 0 and _gap_auprc > 0:
    print(f"BGLC-GNN outperforms the Random Forest baseline on both metrics "
          f"(ΔAUROC={_gap_auroc:+.4f}, ΔAUPRC={_gap_auprc:+.4f}).")
else:
    print(f"BGLC-GNN does NOT outperform the Random Forest baseline on this "
          f"run (ΔAUROC={_gap_auroc:+.4f}, ΔAUPRC={_gap_auprc:+.4f}). "
          f"Report this result as-is — do not omit it.")

# ── Persist alongside the Notebook 2 provenance ──────────────────────────────
_baseline_record = {
    "random_forest": {"auroc": round(float(rf_auc), 4), "auprc": round(float(rf_ap), 4)},
    "bglc_gnn":      {"auroc": round(float(gnn_auc), 4), "auprc": round(float(gnn_ap), 4)},
    "n_train": int(len(y_train)), "n_test": int(len(y_test)),
}
_prov_path = OUTPUT_DIR / "nb2_provenance.json"
if _prov_path.exists():
    with open(_prov_path) as _f:
        _prov = json.load(_f)
    _prov["baseline_comparison"] = _baseline_record
    with open(_prov_path, "w") as _f:
        json.dump(_prov, _f, indent=2, default=str)
    print(f"\nBaseline comparison appended to: {_prov_path}")
else:
    print(f"\nWARNING: {_prov_path} not found — run the export cell (Cell 14) "
          f"first so this baseline result doesn't get lost.")

#================================================================================

# ==============================================================================
# ==============================================================================
# CELL 17 (CORRECTED): Multi-Seed Robustness + Fair Baseline Comparison
# Runs BOTH GNN and Random Forest across 5 seeds with identical splits
#
# FIX: _model_s instantiation updated to the corrected BGLC_GNN constructor
# (feat_dims=FEAT_DIMS instead of esm2_dim=...).
# ==============================================================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import json

SEEDS_TO_TRY = [42, 43, 44, 45, 46]
robustness_rows = []

src_t, rel, dst_t = CFG["target_edge"]
rev_rel = f"rev_{rel}"

for _seed in SEEDS_TO_TRY:
    print(f"\n{'='*60}")
    print(f"Seed = {_seed}")
    print(f"{'='*60}")

    # ── Build this seed's split ────────────────────────────────────────────────
    _perm  = torch.randperm(_E, generator=torch.Generator().manual_seed(_seed))
    _n_tr  = int(_E * CFG["train_ratio"])
    _n_va  = int(_E * CFG["val_ratio"])

    _pos_train = _ei_full[:, _perm[:_n_tr]]
    _pos_val   = _ei_full[:, _perm[_n_tr:_n_tr+_n_va]]
    _pos_test  = _ei_full[:, _perm[_n_tr+_n_va:]]

    # ── Leakage-free graph: mask BOTH forward AND reverse target edges ─────────
    _train_data_s = deepcopy(data)
    _train_data_s[src_t, rel, dst_t].edge_index     = _pos_train
    _train_data_s[dst_t, rev_rel, src_t].edge_index = _pos_train.flip(0)

    # ── Negative samples ───────────────────────────────────────────────────────
    _neg_train = random_negative_sample(_pos_train.shape[1], _n_drug, _n_target, all_pos_set, CFG["neg_ratio"], _seed    ).to(DEVICE)
    _neg_val   = random_negative_sample(_pos_val.shape[1],   _n_drug, _n_target, all_pos_set, CFG["neg_ratio"], _seed + 1).to(DEVICE)
    _neg_test  = random_negative_sample(_pos_test.shape[1],  _n_drug, _n_target, all_pos_set, CFG["neg_ratio"], _seed + 2).to(DEVICE)

    _pos_train_d = _pos_train.to(DEVICE)
    _pos_val_d   = _pos_val.to(DEVICE)
    _pos_test_d  = _pos_test.to(DEVICE)

    torch.manual_seed(_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed)

    # ── GNN: train ─────────────────────────────────────────────────────────────
    _model_s = BGLC_GNN(
        num_nodes_dict = num_nodes_dict,
        feat_dims  = FEAT_DIMS,
        cfg        = CFG,
        edge_types = list(_train_data_s.edge_types),
        node_types = NODE_TYPES,
    ).to(DEVICE)

    with torch.no_grad():
        _model_s(_train_data_s,
                 _pos_train_d[:, :min(16, _pos_train_d.shape[1])],
                 _neg_train[:, :min(16, _neg_train.shape[1])])

    pos_train_ei_bak, pos_val_ei_bak, pos_test_ei_bak = pos_train_ei, pos_val_ei, pos_test_ei
    neg_train_ei_bak, neg_val_ei_bak, neg_test_ei_bak = neg_train_ei, neg_val_ei, neg_test_ei

    try:
        pos_train_ei, pos_val_ei, pos_test_ei = _pos_train_d, _pos_val_d, _pos_test_d
        neg_train_ei, neg_val_ei, neg_test_ei = _neg_train, _neg_val, _neg_test

        _seed_capture = _seed
        train_model(
            _model_s, _train_data_s, _pos_train_d,
            lambda epoch, s=_seed_capture: random_negative_sample(
                _pos_train_d.shape[1], _n_drug, _n_target,
                all_pos_set, CFG["neg_ratio"], s + epoch
            ).to(DEVICE),
            label=f"GNN seed={_seed}",
        )

        # ── GNN: evaluate ──────────────────────────────────────────────────────
        _gnn_m, *_ = evaluate_model(_model_s, _train_data_s, "test")

    finally:
        pos_train_ei, pos_val_ei, pos_test_ei = pos_train_ei_bak, pos_val_ei_bak, pos_test_ei_bak
        neg_train_ei, neg_val_ei, neg_test_ei = neg_train_ei_bak, neg_val_ei_bak, neg_test_ei_bak

    # ── Random Forest: same split, same features (fair comparison) ────────────
    def _get_rf_features(pos_ei, neg_ei):
        e_idx = torch.cat([pos_ei, neg_ei], dim=1).cpu().numpy()
        labels = np.concatenate([np.ones(pos_ei.shape[1]), np.zeros(neg_ei.shape[1])])
        drug_feat   = data["drug"].x[e_idx[0]].cpu().numpy()
        target_feat = data["target"].x[e_idx[1]].cpu().numpy()
        return np.concatenate([drug_feat, target_feat], axis=1), labels

    X_tr, y_tr = _get_rf_features(_pos_train_d, _neg_train)
    X_te, y_te = _get_rf_features(_pos_test_d,  _neg_test)

    _rf = RandomForestClassifier(n_estimators=100, random_state=_seed, n_jobs=-1)
    _rf.fit(X_tr, y_tr)
    _rf_pred   = _rf.predict_proba(X_te)[:, 1]
    _rf_auroc  = roc_auc_score(y_te, _rf_pred)
    _rf_auprc  = average_precision_score(y_te, _rf_pred)

    print(f"  GNN seed={_seed}: AUROC={_gnn_m['auroc']:.4f}  AUPRC={_gnn_m['auprc']:.4f}")
    print(f"  RF  seed={_seed}: AUROC={_rf_auroc:.4f}        AUPRC={_rf_auprc:.4f}")

    robustness_rows.append({
        "seed"       : _seed,
        "gnn_auroc"  : _gnn_m["auroc"],
        "gnn_auprc"  : _gnn_m["auprc"],
        "rf_auroc"   : _rf_auroc,
        "rf_auprc"   : _rf_auprc,
    })

# ── Summary table ─────────────────────────────────────────────────────────────
df_robust = pd.DataFrame(robustness_rows)

print("\n" + "="*70)
print("MULTI-SEED RESULTS: GNN vs Random Forest (identical splits)")
print("="*70)
print(df_robust.to_string(index=False))

gnn_mean_auroc = df_robust["gnn_auroc"].mean()
gnn_std_auroc  = df_robust["gnn_auroc"].std()
gnn_mean_auprc = df_robust["gnn_auprc"].mean()
gnn_std_auprc  = df_robust["gnn_auprc"].std()

rf_mean_auroc  = df_robust["rf_auroc"].mean()
rf_std_auroc   = df_robust["rf_auroc"].std()
rf_mean_auprc  = df_robust["rf_auprc"].mean()
rf_std_auprc   = df_robust["rf_auprc"].std()

print(f"\n{'Model':<25} | {'AUROC (mean\u00b1std)':<20} | {'AUPRC (mean\u00b1std)':<20}")
print("-" * 70)
print(f"{'BGLC-GNN':<25} | {gnn_mean_auroc:.4f} \u00b1 {gnn_std_auroc:.4f}       | {gnn_mean_auprc:.4f} \u00b1 {gnn_std_auprc:.4f}")
print(f"{'Random Forest':<25} | {rf_mean_auroc:.4f} \u00b1 {rf_std_auroc:.4f}       | {rf_mean_auprc:.4f} \u00b1 {rf_std_auprc:.4f}")
print("="*70)

delta_auroc = gnn_mean_auroc - rf_mean_auroc
delta_auprc = gnn_mean_auprc - rf_mean_auprc
if delta_auroc > 0:
    print(f"BGLC-GNN outperforms RF on average (\u0394AUROC={delta_auroc:+.4f}, \u0394AUPRC={delta_auprc:+.4f})")
else:
    print(f"RF outperforms BGLC-GNN on average (\u0394AUROC={delta_auroc:+.4f}, \u0394AUPRC={delta_auprc:+.4f})")
    print("Report this honestly. The small dataset (N=172) is the limiting factor, not the architecture.")

# ── Save to provenance ─────────────────────────────────────────────────────────
_prov_path = OUTPUT_DIR / "nb2_provenance.json"
if _prov_path.exists():
    with open(_prov_path) as _f:
        _prov = json.load(_f)
    _prov["multiseed_robustness"] = {
        "seeds"         : SEEDS_TO_TRY,
        "gnn_auroc_mean": round(gnn_mean_auroc, 4),
        "gnn_auroc_std" : round(gnn_std_auroc,  4),
        "gnn_auprc_mean": round(gnn_mean_auprc, 4),
        "gnn_auprc_std" : round(gnn_std_auprc,  4),
        "rf_auroc_mean" : round(rf_mean_auroc,  4),
        "rf_auroc_std"  : round(rf_std_auroc,   4),
        "rf_auprc_mean" : round(rf_mean_auprc,  4),
        "rf_auprc_std"  : round(rf_std_auprc,   4),
        "per_seed"      : robustness_rows,
    }
    with open(_prov_path, "w") as _f:
        json.dump(_prov, _f, indent=2, default=str)
    print(f"\nMulti-seed results saved to: {_prov_path}")


# ==============================================================================


#================================================================================

# ==============================================================================
# CELL 18: Additional Classical ML Baselines (Logistic Regression + XGBoost)
# Uses the SAME raw drug/target node features and the SAME train/test edge
# split and negatives as the Random Forest baseline, so all three classical
# baselines are directly comparable to each other and to BGLC-GNN.
# ==============================================================================

import importlib, subprocess, sys

def _pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *args])

if importlib.util.find_spec("xgboost") is None:
    print("Installing xgboost ...")
    _pip("xgboost")
    print("Installed xgboost")
else:
    print("xgboost already available")

import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

print("=" * 70)
print("Additional Classical Baselines: Logistic Regression + XGBoost")
print("(same features and split as the Random Forest baseline)")
print("=" * 70)

def get_ml_features(pos_ei, neg_ei):
    e_idx = torch.cat([pos_ei, neg_ei], dim=1).cpu().numpy()
    labels = np.concatenate([
        np.ones(pos_ei.shape[1]),
        np.zeros(neg_ei.shape[1])
    ])
    drug_feat = data["drug"].x[e_idx[0]].cpu().numpy()
    target_feat = data["target"].x[e_idx[1]].cpu().numpy()
    X = np.concatenate([drug_feat, target_feat], axis=1)
    return X, labels

X_train_cls, y_train_cls = get_ml_features(pos_train_ei, neg_train_ei)
X_test_cls,  y_test_cls  = get_ml_features(pos_test_ei,  neg_test_ei)

print(f"Train samples: {len(y_train_cls)} | Test samples: {len(y_test_cls)}")

# ── Logistic Regression (needs scaled features to converge reliably) ──────────
_scaler = StandardScaler()
X_train_scaled = _scaler.fit_transform(X_train_cls)
X_test_scaled  = _scaler.transform(X_test_cls)

lr_model = LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")
lr_model.fit(X_train_scaled, y_train_cls)
lr_pred = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_auc  = roc_auc_score(y_test_cls, lr_pred)
lr_ap   = average_precision_score(y_test_cls, lr_pred)

# ── XGBoost ────────────────────────────────────────────────────────────────
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=SEED,
    n_jobs=-1,
)
xgb_model.fit(X_train_cls, y_train_cls)
xgb_pred = xgb_model.predict_proba(X_test_cls)[:, 1]
xgb_auc  = roc_auc_score(y_test_cls, xgb_pred)
xgb_ap   = average_precision_score(y_test_cls, xgb_pred)

# ── Comparison table ────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("EXTENDED BASELINE COMPARISON TABLE (Test Set)")
print("=" * 70)
print(f"{'Model':<25} | {'Test AUROC':<12} | {'Test AUPRC':<12}")
print("-" * 70)
print(f"{'Logistic Regression':<25} | {lr_auc:<12.4f} | {lr_ap:<12.4f}")
print(f"{'Random Forest':<25} | {rf_auc:<12.4f} | {rf_ap:<12.4f}")
print(f"{'XGBoost':<25} | {xgb_auc:<12.4f} | {xgb_ap:<12.4f}")
print(f"{'BGLC-GNN (Proposed)':<25} | {gnn_auc:<12.4f} | {gnn_ap:<12.4f}")
print("=" * 70)

_best_baseline_auc = max(lr_auc, rf_auc, xgb_auc)
if gnn_auc > _best_baseline_auc:
    print(f"BGLC-GNN outperforms all classical baselines "
          f"(best baseline AUROC={_best_baseline_auc:.4f}).")
else:
    print(f"BGLC-GNN does NOT outperform the best classical baseline "
          f"(best baseline AUROC={_best_baseline_auc:.4f}). "
          f"Report this as-is -- do not omit it.")

# ── Persist alongside the existing provenance record ──────────────────────────
_prov_path = OUTPUT_DIR / "nb2_provenance.json"
if _prov_path.exists():
    with open(_prov_path) as _f:
        _prov = json.load(_f)
    _prov["classical_baselines_extended"] = {
        "logistic_regression": {"auroc": round(float(lr_auc), 4),  "auprc": round(float(lr_ap), 4)},
        "random_forest"      : {"auroc": round(float(rf_auc), 4),  "auprc": round(float(rf_ap), 4)},
        "xgboost"             : {"auroc": round(float(xgb_auc), 4), "auprc": round(float(xgb_ap), 4)},
        "bglc_gnn"            : {"auroc": round(float(gnn_auc), 4), "auprc": round(float(gnn_ap), 4)},
        "n_train": int(len(y_train_cls)), "n_test": int(len(y_test_cls)),
    }
    with open(_prov_path, "w") as _f:
        json.dump(_prov, _f, indent=2, default=str)
    print(f"\nExtended baseline comparison appended to: {_prov_path}")
else:
    print(f"\nWARNING: {_prov_path} not found -- run the export cell first "
          f"so this comparison doesn't get lost.")

#================================================================================

# ==============================================================================
# CELL 19: Knowledge Graph Embedding Baseline (TransE / DistMult / ComplEx)
# A pure embedding-based link-prediction baseline with NO message passing --
# entities are looked up from a table, never updated by graph structure.
# Scope: restricted to the drug-target bipartite graph, using the SAME
# positive/negative edges as every other baseline in this notebook.
# ==============================================================================

import torch
import torch.nn as nn
import numpy as np
import json
from sklearn.metrics import roc_auc_score, average_precision_score

print("=" * 70)
print("KGE Baseline: TransE / DistMult / ComplEx")
print("(pure embedding lookup, no graph message passing)")
print("=" * 70)

KGE_EMBED_DIM = CFG["embed_dim"]
KGE_EPOCHS    = 300
KGE_LR        = 1e-2
KGE_WD        = 1e-5

class SimpleKGE(nn.Module):
    """Minimal single-relation KGE model. mode in {'TransE', 'DistMult', 'ComplEx'}."""
    def __init__(self, n_drug, n_target, dim, mode):
        super().__init__()
        self.mode = mode
        if mode == "ComplEx":
            self.drug_re = nn.Embedding(n_drug, dim)
            self.drug_im = nn.Embedding(n_drug, dim)
            self.target_re = nn.Embedding(n_target, dim)
            self.target_im = nn.Embedding(n_target, dim)
            self.rel_re = nn.Parameter(torch.randn(dim) * 0.1)
            self.rel_im = nn.Parameter(torch.randn(dim) * 0.1)
            for emb in [self.drug_re, self.drug_im, self.target_re, self.target_im]:
                nn.init.xavier_uniform_(emb.weight)
        else:
            self.drug_emb   = nn.Embedding(n_drug, dim)
            self.target_emb = nn.Embedding(n_target, dim)
            self.rel = nn.Parameter(torch.randn(dim) * 0.1)
            nn.init.xavier_uniform_(self.drug_emb.weight)
            nn.init.xavier_uniform_(self.target_emb.weight)

    def score(self, drug_idx, target_idx):
        if self.mode == "TransE":
            d = self.drug_emb(drug_idx)
            t = self.target_emb(target_idx)
            dist = torch.norm(d + self.rel - t, p=2, dim=-1)
            return -dist
        elif self.mode == "DistMult":
            d = self.drug_emb(drug_idx)
            t = self.target_emb(target_idx)
            return (d * self.rel * t).sum(dim=-1)
        elif self.mode == "ComplEx":
            d_re, d_im = self.drug_re(drug_idx), self.drug_im(drug_idx)
            t_re, t_im = self.target_re(target_idx), self.target_im(target_idx)
            r_re, r_im = self.rel_re, self.rel_im
            score = (d_re * r_re * t_re + d_re * r_im * t_im
                     + d_im * r_re * t_im - d_im * r_im * t_re)
            return score.sum(dim=-1)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def forward(self, pos_ei, neg_ei):
        pos_scores = self.score(pos_ei[0], pos_ei[1])
        neg_scores = self.score(neg_ei[0], neg_ei[1])
        return pos_scores, neg_scores


def train_kge(mode, pos_train_ei, neg_train_ei, pos_val_ei, neg_val_ei,
              n_drug, n_target, dim, epochs, lr, wd, patience=30):
    model = SimpleKGE(n_drug, n_target, dim, mode).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_auroc = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pos_scores, neg_scores = model(pos_train_ei, neg_train_ei)
        logits = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            vp, vn = model(pos_val_ei, neg_val_ei)
            v_scores = torch.cat([vp, vn]).cpu().numpy()
            v_labels = torch.cat([torch.ones_like(vp), torch.zeros_like(vn)]).cpu().numpy()
            val_auroc = roc_auc_score(v_labels, v_scores)

        if val_auroc > best_val_auroc + 1e-4:
            best_val_auroc = val_auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_auroc


kge_results = {}
for _mode in ["TransE", "DistMult", "ComplEx"]:
    print(f"\nTraining {_mode} ...")
    _model, _best_val = train_kge(
        _mode, pos_train_ei, neg_train_ei, pos_val_ei, neg_val_ei,
        _n_drug, _n_target, KGE_EMBED_DIM, KGE_EPOCHS, KGE_LR, KGE_WD,
    )
    _model.eval()
    with torch.no_grad():
        tp, tn = _model(pos_test_ei, neg_test_ei)
        t_scores = torch.cat([tp, tn]).cpu().numpy()
        t_labels = torch.cat([torch.ones_like(tp), torch.zeros_like(tn)]).cpu().numpy()
    _test_auroc = roc_auc_score(t_labels, t_scores)
    _test_auprc = average_precision_score(t_labels, t_scores)
    kge_results[_mode] = {"auroc": round(float(_test_auroc), 4), "auprc": round(float(_test_auprc), 4)}
    print(f"  {_mode}: best_val_auroc={_best_val:.4f} | test_auroc={_test_auroc:.4f} | test_auprc={_test_auprc:.4f}")

print("\n" + "=" * 70)
print("KGE BASELINE COMPARISON TABLE (Test Set)")
print("=" * 70)
print(f"{'Model':<25} | {'Test AUROC':<12} | {'Test AUPRC':<12}")
print("-" * 70)
for _mode, _m in kge_results.items():
    print(f"{_mode:<25} | {_m['auroc']:<12.4f} | {_m['auprc']:<12.4f}")
print(f"{'BGLC-GNN (Proposed)':<25} | {gnn_auc:<12.4f} | {gnn_ap:<12.4f}")
print("=" * 70)

_best_kge_auc = max(m["auroc"] for m in kge_results.values())
if gnn_auc > _best_kge_auc:
    print(f"BGLC-GNN outperforms all KGE baselines (best KGE AUROC={_best_kge_auc:.4f}).")
else:
    print(f"BGLC-GNN does NOT outperform the best KGE baseline "
          f"(best KGE AUROC={_best_kge_auc:.4f}). Report this as-is.")

# ── Persist alongside the existing provenance record ──────────────────────────
_prov_path = OUTPUT_DIR / "nb2_provenance.json"
if _prov_path.exists():
    with open(_prov_path) as _f:
        _prov = json.load(_f)
    _prov["kge_baselines"] = {
        "embed_dim": KGE_EMBED_DIM,
        "results": kge_results,
        "bglc_gnn": {"auroc": round(float(gnn_auc), 4), "auprc": round(float(gnn_ap), 4)},
    }
    with open(_prov_path, "w") as _f:
        json.dump(_prov, _f, indent=2, default=str)
    print(f"\nKGE baseline results appended to: {_prov_path}")
else:
    print(f"\nWARNING: {_prov_path} not found -- run the export cell first "
          f"so this comparison doesn't get lost.")

#================================================================================

# ==============================================================================
# ==============================================================================
# CELL A (CORRECTED): External Validation Setup
# - Autodetects the external_validation_asian MAF file and (if this is a
#   fresh session without `model`/`data`/`GRAPH_META` in memory) the trained
#   checkpoint + full graph data from the attached bglc-final-training-dataset.
# - Builds the actionable gene -> drug ground-truth map from FDA-approved
#   NSCLC targeted therapies (NCCN-aligned), restricted to genes that
#   actually have an approved targeted drug. TP53/STK11/KEAP1/NF1/RB1 are
#   deliberately excluded -- they have no approved targeted therapy, so
#   there is no correct answer to score against for them.
# - KRAS is restricted to G12C-mutant samples only (sotorasib is
#   G12C-specific, not pan-KRAS), checked against HGVSp_Short.
#
# FIX: the old reload branch called
#   BGLC_GNN(in_dims=..., cfg=..., edge_types=..., node_types=...)
# which doesn't match the real constructor -- there is no `in_dims` param,
# and `num_nodes_dict` was missing entirely. This would crash immediately
# if this branch were ever actually exercised (it wasn't, in your saved
# run -- `model` was already in memory). Also, the old export never saved
# the full graph (`data`), which this branch needs for model.encode(data)
# later in Cell B -- so even with the constructor fixed, a truly fresh
# session had no way to reconstruct `data`. Both are fixed below, using the
# full_graph_data.pt artifact written by the corrected Cell 14.
#
# IMPORTANT: this reload branch still requires that the BGLC_GNN /
# HeteroEncoder / PairwiseDecoder / FocalLoss class DEFINITIONS (corrected
# Cell 8) have already been executed in this kernel. A saved state_dict
# only contains weights, not the Python class itself -- that's a general
# PyTorch limitation, not something fixable from inside this cell. If
# you're running this in a genuinely fresh notebook, run the corrected
# Cell 8's class definitions (you don't need to run the full training loop)
# before running this cell.
# ==============================================================================

import os, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch

print("=" * 70)
print("CELL A: External validation setup (Primary Bangladeshi Dataset)")
print("=" * 70)

# ------------------------------------------------------------------------------
# Step 1: Locate the external validation MAF (Primary Bangladeshi Dataset proxy)
# ------------------------------------------------------------------------------
EXTERNAL_MAF_PATH = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "external_validation_asian_maf.csv" in files:
        EXTERNAL_MAF_PATH = Path(root) / "external_validation_asian_maf.csv"
        break

if EXTERNAL_MAF_PATH is None:
    raise FileNotFoundError(
        "Could not find external_validation_asian_maf.csv under /kaggle/input. "
        "Check that the external_validation_asian dataset is attached."
    )

df_external = pd.read_csv(EXTERNAL_MAF_PATH)
print(f"[1] External validation MAF (Bangladeshi Dataset) loaded: {EXTERNAL_MAF_PATH}")
print(f"    Rows: {len(df_external):,} | Samples: {df_external['Tumor_Sample_Barcode'].nunique():,} "
      f"| Genes: {df_external['Hugo_Symbol'].nunique():,}")

# ------------------------------------------------------------------------------
# Step 2: Ensure model / data / GRAPH_META are available.
# If this is the same session that already ran training, these already exist
# in memory and this block is a no-op. If it's a fresh session, reload from
# the attached bglc-final-training-dataset checkpoint + full graph data.
# ------------------------------------------------------------------------------
_need_reload = any(name not in globals() for name in ["model", "data", "GRAPH_META", "CFG"])

if _need_reload:
    print("\n[2] `model`/`data`/`GRAPH_META` not in memory -- reloading from checkpoint ...")
    print("    (requires the corrected Cell 8 class definitions to already be executed)")

    _model_ckpt_path = None
    _meta_path        = None
    _data_path        = None
    for root, dirs, files in os.walk("/kaggle/input"):
        if "bglc_gnn_model.pt" in files:
            _model_ckpt_path = Path(root) / "bglc_gnn_model.pt"
        if "graph_metadata.pkl" in files:
            _meta_path = Path(root) / "graph_metadata.pkl"
        if "full_graph_data.pt" in files:
            _data_path = Path(root) / "full_graph_data.pt"

    if _model_ckpt_path is None or _meta_path is None or _data_path is None:
        raise FileNotFoundError(
            "Fresh session detected but could not find bglc_gnn_model.pt / "
            "graph_metadata.pkl / full_graph_data.pt under /kaggle/input. "
            "Either run the full training notebook first in this session, "
            "or check that bglc-final-training-dataset is attached and "
            "contains all three files (full_graph_data.pt is written by "
            "the corrected Cell 14 export step -- re-export if missing)."
        )

    print(f"    Model checkpoint : {_model_ckpt_path}")
    print(f"    Graph metadata   : {_meta_path}")
    print(f"    Full graph data  : {_data_path}")

    with open(_meta_path, "rb") as f:
        _meta = pickle.load(f)

    CFG        = _meta["cfg"]
    NODE_TYPES = _meta["node_types"]
    GRAPH_META = _meta

    # Full HeteroData (node features + edges) -- needed for model.encode(data)
    data = torch.load(_data_path, map_location="cpu", weights_only=False)

    _ckpt      = torch.load(_model_ckpt_path, map_location="cpu", weights_only=False)
    node_types = _ckpt["node_types"]
    edge_types = _ckpt["edge_types"]
    feat_dims  = _ckpt.get("in_dims", _meta.get("in_dims"))

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_nodes_dict = {nt: data[nt].num_nodes for nt in node_types}

    model = BGLC_GNN(
        num_nodes_dict = num_nodes_dict,
        feat_dims      = feat_dims,
        cfg            = _ckpt["cfg"],
        edge_types     = edge_types,
        node_types     = node_types,
    ).to(DEVICE)
    model.load_state_dict(_ckpt["model_state"])
    model.eval()

    print(f"    Loaded checkpoint from run_utc={_ckpt.get('run_utc', 'unknown')}, "
          f"test AUROC at save time={_ckpt.get('test_metrics', {}).get('auroc', 'n/a')}")
else:
    print("\n[2] `model`/`data`/`GRAPH_META` already in memory -- reusing this session's trained model.")

type_to_nodes    = GRAPH_META["type_to_nodes"]
node_id_to_label = GRAPH_META["node_id_to_label"]

# ------------------------------------------------------------------------------
# Step 3: Resolve gene labels -> local target indices in the graph
# ------------------------------------------------------------------------------
print("\n[3] Resolving driver-gene labels to graph target indices ...")

target_label_to_local = {}
for local_idx, nid in enumerate(type_to_nodes["target"]):
    lbl = str(node_id_to_label.get(nid, "")).strip().upper()
    target_label_to_local[lbl] = local_idx

DRIVER_GENES = list(target_label_to_local.keys())
print(f"    {len(target_label_to_local)} target genes resolved in graph.")

# ------------------------------------------------------------------------------
# Step 4: Resolve drug names -> local drug indices in the graph
# ------------------------------------------------------------------------------
print("\n[4] Resolving FDA-approved drug names to graph drug indices ...")

drug_label_to_local = {}
for local_idx, nid in enumerate(type_to_nodes["drug"]):
    lbl = str(node_id_to_label.get(nid, "")).strip().upper()
    drug_label_to_local[lbl] = local_idx

def resolve_drug(name):
    """Exact match first, then substring match, else None (never guessed)."""
    name = name.strip().upper()
    if name in drug_label_to_local:
        return drug_label_to_local[name]
    for lbl, idx in drug_label_to_local.items():
        if name in lbl or lbl in name:
            return idx
    return None

# ------------------------------------------------------------------------------
# Step 5: Actionable gene -> drug(s) ground truth (NCCN-aligned, FDA-approved)
# Genes with NO approved targeted therapy (TP53, STK11, KEAP1, NF1, RB1) are
# excluded on purpose -- there is no correct drug to score against for them.
# KRAS is restricted below to G12C-mutant samples only.
# ==============================================================================
ACTIONABLE_MAP = {
    "EGFR"  : ["OSIMERTINIB", "ERLOTINIB", "AFATINIB"],
    "ALK"   : ["ALECTINIB", "CRIZOTINIB", "ENTRECTINIB"],
    "ROS1"  : ["CRIZOTINIB", "ENTRECTINIB"],
    "BRAF"  : ["DABRAFENIB", "VEMURAFENIB", "TRAMETINIB"],
    "ERBB2" : ["TRASTUZUMAB"],
    "RET"   : ["SELPERCATINIB"],
    "NTRK1" : ["ENTRECTINIB", "LAROTRECTINIB"],
    "NTRK2" : ["ENTRECTINIB", "LAROTRECTINIB"],
    "NTRK3" : ["ENTRECTINIB", "LAROTRECTINIB"],
    "PIK3CA": ["ALPELISIB"],
    "KRAS"  : ["SOTORASIB"],   # G12C-specific -- filtered below
}

resolved_map = {}
for gene, drugs in ACTIONABLE_MAP.items():
    gene_idx = target_label_to_local.get(gene)
    drug_idxs = [resolve_drug(d) for d in drugs]
    drug_idxs = [(d, idx) for d, idx in zip(drugs, drug_idxs) if idx is not None]
    if gene_idx is None or not drug_idxs:
        print(f"    SKIP {gene}: gene_in_graph={gene_idx is not None}, "
              f"drugs_resolved={[d for d,_ in drug_idxs]}")
        continue
    resolved_map[gene] = {"gene_idx": gene_idx, "drugs": drug_idxs}

print(f"\n  Actionable genes usable for validation: {list(resolved_map.keys())}")
print(f"  (TP53/STK11/KEAP1/NF1/RB1 excluded -- no approved targeted drug exists)")


#================================================================================

# ==============================================================================
# CELL B: Precision@K External Validation on Primary Bangladeshi Dataset
# For every (sample, actionable gene) pair found in the external MAF, ranks
# ALL drug nodes by the trained decoder's score and checks whether a known
# FDA-approved drug for that gene lands in the top-K. Compares against a
# random-ranking baseline (K / n_drugs) so the result is interpretable.
# KRAS is filtered to G12C-mutant samples only (matches HGVSp_Short).
# ==============================================================================

import re
import numpy as np
import pandas as pd
import torch

print("=" * 70)
print("CELL B: Precision@K external validation")
print("=" * 70)

K_VALUES = [1, 3, 5]
n_drugs  = len(type_to_nodes["drug"])

# Encode the full graph once (no train/test masking needed for inference)
with torch.no_grad():
    z_dict_full = model.encode(data)
z_drug   = z_dict_full[CFG["target_edge"][0]].to(next(model.parameters()).device)
z_target = z_dict_full[CFG["target_edge"][2]].to(next(model.parameters()).device)

@torch.no_grad()
def rank_drugs_for_gene(gene_local_idx):
    """Score every drug node against this target gene; return drug indices
    sorted by descending predicted score."""
    z_t = z_target[gene_local_idx].unsqueeze(0).expand(n_drugs, -1)
    scores = model.decoder(z_drug, z_t)
    scores = torch.sigmoid(scores).cpu().numpy()
    ranked = np.argsort(-scores)
    return ranked, scores

# Build the (sample, gene) evaluation set from the external MAF
eval_rows = []
for gene, info in resolved_map.items():
    gene_mut = df_external[df_external["Hugo_Symbol"].str.upper() == gene]

    if gene == "KRAS":
        # G12C-specific drug (sotorasib) -- restrict to G12C-mutant samples
        gene_mut = gene_mut[
            gene_mut["HGVSp_Short"].astype(str).str.contains("G12C", case=False, na=False)
        ]

    for sample_id in gene_mut["Tumor_Sample_Barcode"].unique():
        eval_rows.append({"sample": sample_id, "gene": gene})

df_eval = pd.DataFrame(eval_rows).drop_duplicates()
print(f"\n[1] Evaluation set: {len(df_eval):,} (sample, actionable-gene) pairs "
      f"across {df_eval['gene'].nunique()} genes, {df_eval['sample'].nunique()} unique samples.")
print(df_eval["gene"].value_counts().to_string())

if len(df_eval) == 0:
    raise ValueError("No (sample, gene) pairs to evaluate -- check ACTIONABLE_MAP resolution in Cell A.")

# Rank drugs once per gene (ranking only depends on the gene, not sample)
gene_rankings = {}
for gene in df_eval["gene"].unique():
    gene_idx = resolved_map[gene]["gene_idx"]
    ranked, scores = rank_drugs_for_gene(gene_idx)
    gene_rankings[gene] = ranked

# Precision@K per row
results = []
for _, row in df_eval.iterrows():
    gene = row["gene"]
    known_drug_idxs = {idx for _, idx in resolved_map[gene]["drugs"]}
    ranked = gene_rankings[gene]

    row_result = {"sample": row["sample"], "gene": gene}
    for k in K_VALUES:
        top_k = set(ranked[:k])
        row_result[f"hit@{k}"] = int(len(top_k & known_drug_idxs) > 0)
    results.append(row_result)

df_results = pd.DataFrame(results)

# Summary: model precision@K vs. random-ranking baseline
print("\n" + "=" * 70)
print("PRECISION@K RESULTS (Primary Bangladeshi external validation cohort)")
print("=" * 70)

summary_rows = []
for k in K_VALUES:
    model_p = df_results[f"hit@{k}"].mean()
    # Random baseline: probability that >=1 of the gene's known drugs
    # (out of its own candidate list length) lands in a random top-K draw
    # from n_drugs, averaged per row using that row's own known-drug count.
    random_ps = []
    for _, row in df_eval.iterrows():
        n_known = len(resolved_map[row["gene"]]["drugs"])
        # P(at least one of n_known "success" drugs appears in a random
        # top-K draw from n_drugs, without replacement) = 1 - P(zero hits)
        from scipy.stats import hypergeom
        p_hit = 1 - hypergeom.pmf(0, n_drugs, n_known, k)
        random_ps.append(p_hit)
    random_p = float(np.mean(random_ps))
    summary_rows.append({
        "K": k, "model_precision": round(model_p, 4),
        "random_baseline": round(random_p, 4),
        "lift": round(model_p - random_p, 4),
    })

df_summary = pd.DataFrame(summary_rows)
print(df_summary.to_string(index=False))

print("\nPer-gene breakdown:")
per_gene = df_results.groupby("gene")[[f"hit@{k}" for k in K_VALUES]].mean().round(4)
per_gene["n_samples"] = df_results.groupby("gene").size()
print(per_gene.to_string())

if (df_summary["lift"] <= 0).any():
    print("\nNOTE: model precision does not exceed the random baseline for at least one K. "
          "Report this honestly rather than omitting it -- consistent with the secondary-data "
          "finding that the GNN underperforms simpler baselines on this task.")

# Save results
_out_path = Path("/kaggle/working/bglc_gnn/external_validation_precision_at_k.json")
_out_path.parent.mkdir(parents=True, exist_ok=True)
with open(_out_path, "w") as f:
    json.dump({
        "cohort": "Primary Bangladeshi Dataset (external, held out from training)",
        "n_eval_pairs": len(df_eval),
        "actionable_genes_used": list(resolved_map.keys()),
        "excluded_genes_no_approved_drug": ["TP53", "STK11", "KEAP1", "NF1", "RB1"],
        "kras_note": "Restricted to G12C-mutant samples (sotorasib is G12C-specific)",
        "summary": df_summary.to_dict(orient="records"),
        "per_gene": per_gene.reset_index().to_dict(orient="records"),
    }, f, indent=2, default=str)

print(f"\nResults saved: {_out_path}")

#================================================================================

# ==============================================================================
# CELL C: Macro-Averaged Precision@K + Diagnostic (top-5 predictions per gene)
# Fixes the pseudo-replication issue in Cell B's headline number: ranking is
# per-gene, not per-sample, so the correct unit of analysis is genes (n=11),
# not (sample, gene) pairs (n=283). Also prints the actual top-5 predicted
# drugs per gene and each target gene's node degree in the training graph,
# to check whether failures on EGFR/ERBB2/KRAS/RET are driven by those genes
# having far more competing drug-target edges (a degree confound) rather
# than a genuine ranking failure.
# ==============================================================================

import numpy as np
import pandas as pd

print("=" * 70)
print("CELL C: Macro-averaged Precision@K (gene-level, no pseudo-replication)")
print("=" * 70)

# Macro-average: one row per gene, unweighted by how many samples share it 
macro_rows = []
for gene in resolved_map:
    if gene not in gene_rankings:
        continue
    ranked = gene_rankings[gene]
    known_drug_idxs = {idx for _, idx in resolved_map[gene]["drugs"]}
    row = {"gene": gene, "n_known_drugs": len(known_drug_idxs)}
    for k in K_VALUES:
        row[f"hit@{k}"] = int(len(set(ranked[:k]) & known_drug_idxs) > 0)
    macro_rows.append(row)

df_macro = pd.DataFrame(macro_rows)
print(f"\nGene-level results (n={len(df_macro)} independent genes -- this is the real sample size):")
print(df_macro.to_string(index=False))

print(f"\nMacro-averaged precision@K (unweighted mean over genes):")
for k in K_VALUES:
    print(f"  Precision@{k}: {df_macro[f'hit@{k}'].mean():.4f}  "
          f"({int(df_macro[f'hit@{k}'].sum())}/{len(df_macro)} genes)")

print(
    "\nNOTE: the sample-weighted numbers from Cell B (283 pairs) count the same "
    "gene-level prediction once per patient who happens to carry that mutation. "
    "Since 190/283 pairs are all EGFR (which fails), and EGFR is weighted "
    "~19x more than a gene like BRAF (4 samples), the sample-weighted average "
    "is not statistically independent evidence -- report the macro-averaged "
    "gene-level numbers above as the primary result."
)

# Diagnostic: top-5 predicted drugs per gene + target node degree 
print("\n" + "=" * 70)
print("DIAGNOSTIC: top-5 predicted drugs per gene vs. known actionable drugs")
print("=" * 70)

# Target node in-degree from the 'targets' relation in the TRAINING graph
# (how many drug nodes point at this target) -- proxy for "how competitive"
# the ranking task is for that gene.
src_t, rel, dst_t = CFG["target_edge"]
_targets_ei = data[src_t, rel, dst_t].edge_index
_target_degree = pd.Series(_targets_ei[1].cpu().numpy()).value_counts()

local_to_drug_label = {v: k for k, v in drug_label_to_local.items()}

for gene in resolved_map:
    if gene not in gene_rankings:
        continue
    gene_idx = resolved_map[gene]["gene_idx"]
    known = {idx: name for name, idx in resolved_map[gene]["drugs"]}
    ranked = gene_rankings[gene]
    degree = int(_target_degree.get(gene_idx, 0))

    top5_labels = []
    for rank_pos, drug_idx in enumerate(ranked[:5], start=1):
        label = local_to_drug_label.get(drug_idx, f"<unresolved idx {drug_idx}>")
        marker = " <-- KNOWN ACTIONABLE" if drug_idx in known else ""
        top5_labels.append(f"    #{rank_pos}: {label}{marker}")

    print(f"\n{gene}  (training-graph in-degree={degree} drugs, known actionable={list(known.values())})")
    print("\n".join(top5_labels))

#================================================================================

import shutil
from IPython.display import FileLink
folder_to_zip = "/kaggle/working/bglc_gnn"
zip_file_name = "/kaggle/working/bglc_gnn_outputs"
print("Zipping all outputs, please wait...")
shutil.make_archive(zip_file_name, 'zip', folder_to_zip)
print("Zipping completed successfully!")
print("Click the link below to download your files:")
display(FileLink("bglc_gnn_outputs.zip"))

#================================================================================

# ==============================================================================
# Q1 REVISION: Seed-Variance Violin Plot
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
plt.style.use('seaborn-v0_8-whitegrid')

def plot_seed_variance(df_robust):
    df_long = pd.melt(df_robust, id_vars="seed", value_vars=["gnn_auroc", "rf_auroc"], var_name="model", value_name="auroc")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.violinplot(data=df_long, x="model", y="auroc", inner=None, cut=0, palette=["#2ca02c", "#ff7f0e"], alpha=0.3, ax=ax)
    sns.stripplot(data=df_long, x="model", y="auroc", color="black", size=8, jitter=True, ax=ax)
    ax.set_xticklabels(['BGLC-GNN\n(6.75M params)', 'Random Forest\n(Baseline)'])
    ax.set_title("Model Stability Across 5 Random Seeds (Test AUROC)", fontweight='bold')
    ax.set_ylabel("Test AUROC")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig("figure_seed_variance.pdf", dpi=300)
    plt.show()
    print("Variance plot generated.")


#================================================================================

# ==============================================================================
# Q1 REVISION: Target Embedding, Ablations, Baselines, ROC/PR CI & Complexity
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
plt.style.use('seaborn-v0_8-whitegrid')

def plot_target_embedding_heatmap(target_embeddings, gene_names):
    import torch
    import torch.nn.functional as F
    z_norm = F.normalize(target_embeddings, p=2, dim=-1)
    sim_matrix = torch.matmul(z_norm, z_norm.T).cpu().detach().numpy()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(sim_matrix, xticklabels=gene_names, yticklabels=gene_names, cmap='coolwarm', center=0, ax=ax)
    ax.set_title("Target-Embedding Cosine Similarity Matrix", fontweight='bold')
    plt.tight_layout()
    plt.savefig("figure_target_similarity_heatmap.pdf", dpi=300)
    plt.show()

def plot_ablation_results(df_ablation):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df_ablation, y='Ablation', x='AUROC', color='#1f77b4', ax=ax, errorbar='sd')
    ax.set_title("Ablation Study (5-seed mean ± std)", fontweight='bold')
    plt.xlim(0.5, 1.0)
    plt.tight_layout()
    plt.savefig("figure_ablations.pdf", dpi=300)
    plt.show()

def plot_baseline_comparison(df_baselines):
    import pandas as pd
    df_long = pd.melt(df_baselines, id_vars="Model", value_vars=["AUROC", "AUPRC"], var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df_long, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Full Baseline Comparison", fontweight='bold')
    plt.xticks(rotation=45)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig("figure_baseline_comparison.pdf", dpi=300)
    plt.show()
    
def plot_model_complexity(gnn_param_count, rf_param_count, training_edges):
    fig, ax = plt.subplots(figsize=(6, 4))
    models = ['BGLC-GNN', 'Random Forest']
    params = [gnn_param_count, rf_param_count]
    sns.barplot(x=models, y=params, palette=['#2ca02c', '#ff7f0e'], ax=ax)
    ax.set_yscale('log')
    ax.set_title("Model Complexity (Parameters) vs Data Size", fontweight='bold')
    # FIX: Removed the extra ') at the end of this line!
    ax.axhline(training_edges, color='red', linestyle='--', label=f'Training Edges (n={training_edges})')
    plt.legend()
    plt.tight_layout()
    plt.savefig("figure_model_complexity.pdf", dpi=300)
    plt.show()

#================================================================================

# ==============================================================================
# Q1 REVISION: 5-Fold Stratified CV & GNN-RF Hybrid Ensemble
# ==============================================================================
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

def run_5fold_cv_ensemble(X_raw, y, gnn_embeddings):
    print("Running 5-Fold Stratified CV (GNN + RF Ensemble)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Concatenate raw features with GNN embeddings to leverage both structural and chemical signals
    X_fused = np.hstack((X_raw, gnn_embeddings))
    
    auroc_scores = []
    auprc_scores = []
    
    for train_idx, test_idx in skf.split(X_fused, y):
        X_train, X_test = X_fused[train_idx], X_fused[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_train, y_train)
        preds = rf.predict_proba(X_test)[:, 1]
        
        auroc_scores.append(roc_auc_score(y_test, preds))
        auprc_scores.append(average_precision_score(y_test, preds))
        
    print(f"Ensemble Test AUROC: {np.mean(auroc_scores):.4f} ± {np.std(auroc_scores):.4f}")
    print(f"Ensemble Test AUPRC: {np.mean(auprc_scores):.4f} ± {np.std(auprc_scores):.4f}")
    return auroc_scores, auprc_scores


#================================================================================

# ==============================================================================
# ARCHIVE MODEL TRAINING OUTPUTS (KAGGLE VERSION)
# ==============================================================================
import os
import zipfile
from IPython.display import display, FileLink

working_dir = '/kaggle/working'
zip_filename = "training_model_outputs.zip"

print(f"Scanning and zipping all outputs, models, and figures in {working_dir} ...")

found_files = 0
with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(working_dir):
        for file in files:
            # Prevent zipping itself or the other zip file
            if file == zip_filename or file == "bglc_gnn_outputs.zip":
                continue
                
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, working_dir)
            
            zipf.write(file_path, arcname)
            found_files += 1

if found_files == 0:
    print("\n[WARNING] No files found!")
else:
    print(f"\nSuccessfully created {zip_filename} containing {found_files} files.")
    print("Click the link below to download your files:")
    
    # This creates the clickable HTML link!
    display(FileLink(zip_filename))

#================================================================================

