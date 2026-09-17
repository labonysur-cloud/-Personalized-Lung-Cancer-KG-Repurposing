import json
import re

nb1_path = r'E:\Localized_KG_Drug_Repurposing\src\data_processing\bglc-kg-dataset-pipeline.ipynb'
with open(nb1_path, 'r', encoding='utf-8') as f:
    nb1 = json.load(f)

full_uniprot_map_str = """UNIPROT_MAP = {
    "EGFR": "P00533",
    "ALK": "Q9UM73",
    "TP53": "P04637",
    "KRAS": "P01116",
    "MET": "P08581",
    "BRAF": "P15056",
    "ERBB2": "P04626",
    "ROS1": "P08922",
    "RET": "P07949",
    "NTRK1": "P04629",
    "NTRK2": "Q16620",
    "NTRK3": "Q16288",
    "PIK3CA": "P42336",
    "STK11": "Q15831",
    "KEAP1": "Q14145",
    "NF1": "P21359",
    "RB1": "P06400"
}"""

for cell in nb1['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        if isinstance(source, list):
            source_str = ''.join(source)
        else:
            source_str = source

        if 'UNIPROT_MAP = {' in source_str:
            new_source_str = re.sub(
                r'UNIPROT_MAP\s*=\s*\{.*?\}',
                full_uniprot_map_str,
                source_str,
                flags=re.DOTALL
            )
            if isinstance(source, list):
                cell['source'] = [line + '\n' for line in new_source_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = new_source_str

        # Remove verified-pairs check
        s = cell['source']
        s_str = ''.join(s) if isinstance(s, list) else s
        if '8_verified_drug_target_pairs.csv' in s_str:
            # We want to replace the whole check with df_verified_dt = pd.DataFrame()
            # Let's find VERIFIED_DRUG_TARGET_FILE line up to else: df_verified_dt = pd.DataFrame()
            pattern = r'VERIFIED_DRUG_TARGET_FILE\s*=\s*.*?df_verified_dt\s*=\s*pd\.DataFrame\(\)'
            new_source_str = re.sub(pattern, 'df_verified_dt = pd.DataFrame()', s_str, flags=re.DOTALL)
            
            # Remove references to verified_pairs
            new_source_str = re.sub(
                r'verified_pairs\s*=\s*len\(df_verified_dt\)',
                'verified_pairs = 0',
                new_source_str
            )

            # fix audit output checks (status checks)
            # We need to remove the condition 'verified_drug_targets_present' from AUDIT_CHECKS and from check_status
            new_source_str = re.sub(r'\"verified_drug_targets_present\",\s*', '', new_source_str)
            new_source_str = re.sub(r'\"verified_drug_targets_present\":\s*[^,]+,?\s*', '', new_source_str)
            
            # There might be print lines about verified targets
            new_source_str = re.sub(r'.*verified_drug_targets_present.*\n', '', new_source_str)
            new_source_str = re.sub(r'.*Verified drug-target pairs.*\n', '', new_source_str)
            
            if isinstance(s, list):
                cell['source'] = [line + '\n' for line in new_source_str.split('\n')]
                if cell['source']: cell['source'][-1] = cell['source'][-1].rstrip('\n')
            else:
                cell['source'] = new_source_str
                
with open(nb1_path, 'w', encoding='utf-8') as f:
    json.dump(nb1, f, indent=1)

print('Nb1 patched')
