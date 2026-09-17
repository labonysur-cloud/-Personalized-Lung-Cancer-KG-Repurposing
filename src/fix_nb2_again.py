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

        if 'ABLATION_EPOCHS = 100' in s_str:
            s_str = s_str.replace('ABLATION_EPOCHS = 100\n', '')
            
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

        # Focal loss justification
        if 'α=0.25 re-balances the contribution of the minority positive class' in s_str:
            s_str = s_str.replace(
                'α=0.25 re-balances the contribution of the minority positive class',
                'α=0.25 down-weights the positive class (while γ corrects for the vast imbalance)'
            )
            
        # Limitations language (if not already added)
        if 'pilot study on a severely data-limited cohort' not in s_str and '# BGLC Graph Neural Network' in s_str:
            s_str = s_str.replace(
                '# BGLC Graph Neural Network Training',
                '# BGLC Graph Neural Network Training\n\n**Important Scope Limitation:** This is a pilot study on a severely data-limited cohort. Any model performance metrics (like AUROC/AUPRC) on the test split are based on a very small sample of positive edges and should be interpreted with extreme caution due to high variance.'
            )

        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Nb2 patched again')
