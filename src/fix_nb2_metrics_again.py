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

        # Remove ranking metrics from metric_keys
        if '_metric_keys = ["auroc", "auprc", "mrr"] + [f"hits@{k}" for k in CFG["hits_k"]]' in s_str:
            s_str = s_str.replace(
                '_metric_keys = ["auroc", "auprc", "mrr"] + [f"hits@{k}" for k in CFG["hits_k"]]',
                '_metric_keys = ["auroc", "auprc"]'
            )
            
        # Remove ranking metrics from ablation printing
        if 'df_ablation[["auroc", "auprc", "mrr", "hits@10"]]' in s_str:
            s_str = s_str.replace(
                'df_ablation[["auroc", "auprc", "mrr", "hits@10"]]',
                'df_ablation[["auroc", "auprc"]]'
            )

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

        # Add disclaimer to top cell
        if '# BGLC-GNN: Heterogeneous Graph Neural Network for NSCLC Drug Repurposing' in s_str:
            if 'Important Scope Limitation' not in s_str:
                disclaimer = '\n\n**Important Scope Limitation:** This is a pilot study on a severely data-limited cohort. Any model performance metrics (like AUROC/AUPRC) on the test split are based on a very small sample of positive edges and should be interpreted with extreme caution due to high variance.\n\n'
                s_str = s_str.replace(
                    '## Notebook 2 of 3  Model Training & Evaluation',
                    '## Notebook 2 of 3  Model Training & Evaluation' + disclaimer
                )
                # It might have been `## Notebook 2 of 3  Model Training & Evaluation\n` so let's use regex
                s_str = re.sub(
                    r'## Notebook 2 of 3.*?Model Training & Evaluation',
                    lambda m: m.group(0) + disclaimer,
                    s_str
                )
                
        # Remove Hits@K and MRR paragraph
        if '**Hits@K and MRR.**' in s_str:
            s_str = re.sub(
                r'\*\*Hits@K and MRR\.\*\*(.*?)\n\n---\n',
                '\n---\n',
                s_str,
                flags=re.DOTALL
            )
            
        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Nb2 patched metrics perfectly')
