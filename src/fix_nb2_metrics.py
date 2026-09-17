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

        # Remove Hits@K and MRR computation from compute_metrics
        if 'def compute_metrics(' in s_str:
            s_str = re.sub(
                r'# \s*Ranking metrics \(per positive edge, rank among all negatives\)[\s\S]*?hits = \{f"hits@\{k\}": hit_counts\[k\] / len\(pos_scores\) for k in hits_k\}',
                '',
                s_str
            )
            s_str = s_str.replace('return dict(auroc=auroc, auprc=auprc, mrr=mrr, **hits)', 'return dict(auroc=auroc, auprc=auprc)')
            s_str = s_str.replace('return {"auroc": 0.5, "auprc": 0.0, "mrr": 0.0,\n                **{f"hits@{k}": 0.0 for k in hits_k}}', 'return {"auroc": 0.5, "auprc": 0.0}')

        # Remove Hits@K and MRR from the final benchmark table
        if 'FINAL BENCHMARK TABLE' in s_str:
            s_str = re.sub(r'\s*"MRR".*?\n', '\n', s_str)
            s_str = re.sub(r'\s*"Hits@1".*?\n', '\n', s_str)
            s_str = re.sub(r'\s*"Hits@5".*?\n', '\n', s_str)
            s_str = re.sub(r'\s*"Hits@10".*?\n', '\n', s_str)
            s_str = re.sub(r'\s*"Hits@20".*?\n', '\n', s_str)
            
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
        
        # Remove Hits@K mentions from markdown if any
        if 'Hits@' in s_str or 'MRR' in s_str:
            s_str = re.sub(r', Hits@K, MRR', '', s_str)
            s_str = re.sub(r'and Hits@K ', '', s_str)
            
        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Nb2 patched for metrics')
