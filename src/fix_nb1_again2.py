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

        # Remove "real_drug_target_data"
        s_str = re.sub(
            r'\s*"real_drug_target_data": len\(df_verified_dt\) > 0,\n',
            '\n',
            s_str
        )
        
        # Remove load_csv
        s_str = re.sub(
            r'\s*df_verified_dt = load_csv\(VERIFIED_DT_FILE\)\n',
            '\n',
            s_str
        )
        
        # Remove VERIFIED_DT_FILE definition if it exists
        s_str = re.sub(
            r'VERIFIED_DT_FILE = os\.path\.join\(\n\s*DATASET_DIR,\n\s*"8_verified_drug_target_pairs\.csv"\n\s*\)\n',
            '',
            s_str
        )
        
        # Remove source_stats["verified_drug_target_pairs"] = int(len(df_verified_dt))
        s_str = re.sub(
            r'\s*source_stats\["verified_drug_target_pairs"\] = int\(len\(df_verified_dt\)\)\n',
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

print('Nb1 patched thoroughly')
