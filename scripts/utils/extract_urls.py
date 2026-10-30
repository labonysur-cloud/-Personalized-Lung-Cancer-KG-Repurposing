import re, sys
sys.stdout.reconfigure(encoding='utf-8')
files = ['dataset-pipeline.py', 'bglc-kg-notebook-3.py', 'training-model.py', 'notebook4-xai-model.py']

urls = set()
for f in files:
    try:
        with open(f, 'r', encoding='utf-8') as file:
            content = file.read()
            found = re.findall(r'https?://[^\s\"\']+', content)
            for u in found:
                urls.add(u)
    except Exception as e:
        pass

for u in urls:
    print(u)
