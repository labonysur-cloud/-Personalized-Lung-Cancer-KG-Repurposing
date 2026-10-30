import sys
sys.stdout.reconfigure(encoding='utf-8')
with open('dataset-pipeline.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for i, line in enumerate(lines):
        if 'GDSC2_fitted_dose_response_24Jul22.csv' in line or 'Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv' in line:
            print(f'{i+1}: {line.strip()[:100]}')
