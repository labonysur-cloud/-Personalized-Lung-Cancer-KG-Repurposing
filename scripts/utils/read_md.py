import sys
sys.stdout.reconfigure(encoding='utf-8')
with open('markdown_out.txt', 'r', encoding='utf-16le') as f:
    text = f.read()
    # Strip BOM if present
    if text.startswith('\ufeff'):
        text = text[1:]
    print(text[:4000])
