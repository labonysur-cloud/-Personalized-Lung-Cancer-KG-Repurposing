import re, sys
sys.stdout.reconfigure(encoding='utf-8')
files = ['dataset-pipeline.py', 'bglc-kg-notebook-3.py', 'training-model.py', 'notebook4-xai-model.py']

for f in files:
    try:
        with open(f, 'r', encoding='utf-8') as file:
            content = file.readlines()
            for i, line in enumerate(content):
                if re.search(r'\.to_csv\(', line) or re.search(r'read_csv\(', line) or re.search(r'\.json', line):
                    pass
                if 'pd.DataFrame({' in line:
                    print(f'=== {f} === DataFrame creation')
                    print(f'  line {i+1}: {line.strip()[:100]}')
    except Exception as e:
        pass
