"""
Create a full Swagger-ready sample request with all selected model features.

Run from project root:

    python deployment/create_sample_request_from_dataset.py

This reads:
    data/outputs/04_selected_modeling_dataset.csv

and creates:
    deployment/sample_request_full_features.json
"""

from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / \
    "outputs" / "04_selected_modeling_dataset.csv"
DEPLOY_DIR = PROJECT_ROOT / "deployment"

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Selected modeling dataset not found: {DATASET_PATH}\n"
        "Please run 04_Feature_Selection.ipynb first."
    )

df = pd.read_csv(DATASET_PATH)

feature_cols = [
    col for col in df.columns
    if col not in [ID_COL, TARGET_COL]
]

# sample_row = df[feature_cols].iloc[0].to_dict()
sample_row = df[feature_cols].sample(n=1).iloc[0].to_dict()

sample_request = {
    "features": sample_row
}

output_file = DEPLOY_DIR / "sample_request_full_features.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(sample_request, file, indent=4)

print("Full sample request created successfully.")
print("Output file:", output_file)
print("Number of features:", len(feature_cols))
