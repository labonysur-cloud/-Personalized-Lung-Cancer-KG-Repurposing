import json
import re

nb2_path = r'E:\Localized_KG_Drug_Repurposing\src\models\bglc-gnn-training.ipynb'
with open(nb2_path, 'r', encoding='utf-8') as f:
    nb2 = json.load(f)

for cell in nb2['cells']:
    if cell['cell_type'] == 'code':
        s = cell['source']
        s_str = ''.join(s) if isinstance(s, list) else s
        
        original_s_str = s_str

        # 1. Cell 4: Add column renaming logic
        if '8_kg_nodes.csv' in s_str and 'pd.read_csv' in s_str:
            s_str = re.sub(
                r'df_nodes = pd.read_csv\(_nodes_path\)',
                'df_nodes = pd.read_csv(_nodes_path).rename(columns={"Node_ID": "node_id", "Node_Type": "node_type", "Label": "node_label"})',
                s_str
            )
            s_str = re.sub(
                r'df_edges = pd.read_csv\(_edges_path\)',
                'df_edges = pd.read_csv(_edges_path).rename(columns={"Source_ID": "source_id", "Target_ID": "target_id", "Relation": "relation"})',
                s_str
            )
            
        # 2. Cell 8: Rename BilinearDecoder to MLPDecoder
        if 'class BilinearDecoder' in s_str:
            s_str = s_str.replace('BilinearDecoder', 'MLPDecoder')
        if 'self.decoder = BilinearDecoder(' in s_str:
            s_str = s_str.replace('self.decoder = BilinearDecoder(', 'self.decoder = MLPDecoder(')
            
        # 3. Cell 14: Checkpoint filename bglc_rgcn_model.pt -> bglc_gnn_model.pt
        if 'bglc_rgcn_model.pt' in s_str:
            s_str = s_str.replace('bglc_rgcn_model.pt', 'bglc_gnn_model.pt')
            
        # 7. Cell 14: Encode on `data` instead of `train_data`
        if '_z_all = model.encode(train_data)' in s_str:
            s_str = s_str.replace('_z_all = model.encode(train_data)', '_z_all = model.encode(data)')
            
        # 4 & 5 & 7. Cell 9 & 12: train_model signature and resample negatives
        # In Cell 9:
        if 'def train_model(mdl, cfg_override=None, label="BGLC-GNN"):' in s_str:
            s_str = s_str.replace('def train_model(mdl, cfg_override=None, label="BGLC-GNN"):', 'def train_model(mdl, graph, pos_ei, neg_ei_fn, cfg_override=None, label="BGLC-GNN"):')
            s_str = s_str.replace('loss, _, _ = mdl(train_data, pos_train_ei, neg_train_ei)', 'neg_ei = neg_ei_fn()\n        loss, _, _ = mdl(graph, pos_ei, neg_ei)')
            s_str = s_str.replace('val_metrics, _, _, _ = evaluate_model(mdl, train_data, "val")', 'val_metrics, _, _, _ = evaluate_model(mdl, graph, "val")')
            
            s_str = s_str.replace('history = train_model(model, label="BGLC-GNN")', 'history = train_model(model, train_data, pos_train_ei, lambda: hard_negative_sample(pos_train_ei.shape[1], len(type_to_nodes[CFG["target_edge"][0]]), len(type_to_nodes[CFG["target_edge"][2]]), all_pos_set, CFG["neg_ratio"], int(time.time())).to(DEVICE), label="BGLC-GNN")')

        # Cell 12:
        if 'history_a = train_model(' in s_str:
            s_str = re.sub(
                r'history_a = train_model\(\n\s*model_a,\n\s*cfg_override=\{"epochs": ABLATION_EPOCHS, "patience": 15\},\n\s*label="Ablation-A \(No ESM-2\)"\n\s*\)',
                'history_a = train_model(\n    model_a, data_no_esm, pos_train_ei, lambda: hard_negative_sample(pos_train_ei.shape[1], len(type_to_nodes[CFG["target_edge"][0]]), len(type_to_nodes[CFG["target_edge"][2]]), all_pos_set, CFG["neg_ratio"], int(time.time())).to(DEVICE),\n    cfg_override={"epochs": CFG["epochs"], "patience": CFG["patience"]},\n    label="Ablation-A (No ESM-2)"\n)',
                s_str, flags=re.MULTILINE
            )
        if 'history_b = train_model(' in s_str:
            s_str = re.sub(
                r'history_b = train_model\(\n\s*model_b,\n\s*cfg_override=\{"epochs": ABLATION_EPOCHS, "patience": 15\},\n\s*label="Ablation-B \(No Variant\)"\n\s*\)',
                'history_b = train_model(\n    model_b, data_no_variant, pos_train_ei, lambda: hard_negative_sample(pos_train_ei.shape[1], len(type_to_nodes[CFG["target_edge"][0]]), len(type_to_nodes[CFG["target_edge"][2]]), all_pos_set, CFG["neg_ratio"], int(time.time())).to(DEVICE),\n    cfg_override={"epochs": CFG["epochs"], "patience": CFG["patience"]},\n    label="Ablation-B (No Variant)"\n)',
                s_str, flags=re.MULTILINE
            )
            # Remove the global mutations in Cell 12
            s_str = s_str.replace('train_data = data_no_esm        # swap for training function\n', '')
            s_str = s_str.replace('train_data = _orig_train_data   # restore\n', '')
            s_str = s_str.replace('_orig_train_data = train_data  # save reference\n', '')
            s_str = s_str.replace('train_data = data_no_variant  # swap\n', '')

        # 6. Negative Sampling names: "Hard Negative Sampling" -> "Random Negative Sampling"
        if 'Hard Negative Sampling' in s_str or 'hard_negative_sample' in s_str or 'hard negative' in s_str.lower():
            s_str = s_str.replace('Hard Negative Sampling', 'Random Negative Sampling')
            s_str = s_str.replace('hard negative', 'random negative')
            s_str = s_str.replace('hard-neg', 'random-neg')
            # I will leave the function name `hard_negative_sample` as is to avoid breaking function calls, or rename it everywhere. Let's rename it everywhere.
            s_str = s_str.replace('hard_negative_sample', 'random_negative_sample')

        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

    elif cell['cell_type'] == 'markdown':
        s = cell['source']
        s_str = ''.join(s) if isinstance(s, list) else s
        original_s_str = s_str
        
        if 'Hard Negative Sampling' in s_str or 'hard negative' in s_str.lower():
            s_str = s_str.replace('Hard Negative Sampling', 'Random Negative Sampling')
            s_str = s_str.replace('hard negative', 'random negative')
        
        if 'BilinearDecoder' in s_str:
            s_str = s_str.replace('BilinearDecoder', 'MLPDecoder')
        
        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

with open(nb2_path, 'w', encoding='utf-8') as f:
    json.dump(nb2, f, indent=1)

print('Nb2 patched')
