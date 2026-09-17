import json
import re

nb_path = r'E:\Localized_KG_Drug_Repurposing\src\models\bglc-gnn-training.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        s = cell['source']
        s_str = ''.join(s) if isinstance(s, list) else s
        original_s_str = s_str

        if 'def compute_metrics' in s_str:
            # Re-write the function body completely for safety
            func = '''def compute_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict:
    """Compute AUROC and AUPRC."""
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones_like(pos_scores),
                              np.zeros_like(neg_scores)])

    if len(np.unique(labels)) < 2:
        return {"auroc": 0.5, "auprc": 0.0}

    auroc = roc_auc_score(labels, scores)
    auprc = average_precision_score(labels, scores)

    return dict(auroc=auroc, auprc=auprc)'''
            
            s_str = re.sub(r'def compute_metrics.*?return dict\(auroc=auroc, auprc=auprc\)', func, s_str, flags=re.DOTALL)

        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Nb2 compute_metrics cleaned')
