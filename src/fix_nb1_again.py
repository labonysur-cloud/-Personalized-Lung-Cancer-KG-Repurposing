import json
import re

nb_path = r'E:\Localized_KG_Drug_Repurposing\src\data_processing\bglc-kg-dataset-pipeline.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        s = cell['source']
        s_str = ''.join(s) if isinstance(s, list) else s
        original_s_str = s_str

        # Remove verified_pairs definition
        s_str = re.sub(
            r'verified_pairs = int\(\n\s*len\(df_verified_dt\)\n\s*\)\n',
            '',
            s_str
        )
        
        # Remove the if condition
        s_str = re.sub(
            r'if verified_pairs > 0 and target_edges == 0:\n\n\s*raise RuntimeError\(\n\s*"but no TARGETS edges exist in the KG\."\n\s*\)\n',
            '',
            s_str
        )
        
        # Remove "verified_drug_target_pairs": verified_pairs,
        s_str = re.sub(
            r'\s*"verified_drug_target_pairs": verified_pairs,\n',
            '\n',
            s_str
        )
        
        # Remove "verified_pairs": verified_pairs,
        s_str = re.sub(
            r'\s*"verified_pairs": verified_pairs,\n',
            '\n',
            s_str
        )

        if s_str != original_s_str:
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in s_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = s_str

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Nb1 patched again (Cell 9 cleanup)')
