import json
notebooks = [
    r"E:\Localized_KG_Drug_Repurposing\src\data_processing\dataset-pipeline.ipynb",
    r"E:\Localized_KG_Drug_Repurposing\src\inference\bglc-kg-notebook-3.ipynb",
    r"E:\Localized_KG_Drug_Repurposing\src\models\training-model.ipynb",
    r"E:\Localized_KG_Drug_Repurposing\src\xai\notebook4-xai-model.ipynb"
]

for nb_path in notebooks:
    print(f"\n{'='*80}\nMARKDOWN IN {nb_path}\n{'='*80}")
    try:
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "markdown":
                print("".join(cell.get("source", [])).strip())
                print('-'*40)
    except Exception as e:
        print(f"Error parsing {nb_path}: {e}")
