import json
from pathlib import Path

notebooks = [
    r"E:\Localized_KG_Drug_Repurposing\src\data_processing\dataset-pipeline.ipynb",
    r"E:\Localized_KG_Drug_Repurposing\src\inference\bglc-kg-notebook-3.ipynb",
    r"E:\Localized_KG_Drug_Repurposing\src\models\training-model.ipynb",
    r"E:\Localized_KG_Drug_Repurposing\src\xai\notebook4-xai-model.ipynb"
]

for nb_path in notebooks:
    try:
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        
        output_name = Path(nb_path).stem + ".py"
        with open(output_name, "w", encoding="utf-8") as out:
            for cell in nb.get("cells", []):
                if cell.get("cell_type") == "code":
                    source = "".join(cell.get("source", []))
                    out.write(source + "\n\n#" + "="*80 + "\n\n")
        print(f"Extracted {output_name}")
    except Exception as e:
        print(f"Error parsing {nb_path}: {e}")
