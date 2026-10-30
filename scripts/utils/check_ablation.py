import sys
sys.stdout.reconfigure(encoding='utf-8')
with open('training-model.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for i in range(1300, 1500):
        if 'ablation_' in lines[i]:
            print(f'{i+1}: {lines[i].strip()}')
