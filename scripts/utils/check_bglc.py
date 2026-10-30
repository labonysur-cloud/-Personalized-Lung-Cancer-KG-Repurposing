import sys
sys.stdout.reconfigure(encoding='utf-8')
with open('bglc-kg-notebook-3.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for i, line in enumerate(lines):
        if 'pd.DataFrame' in line or 'to_csv' in line or 'nx.write' in line:
            print(f'{i+1}: {line.strip()}')
