import json
import os

import pandas as pd

os.makedirs("samples", exist_ok=True)
row = pd.read_csv("data/raw/dataset.csv").drop(columns=["target"]).iloc[0].tolist()
with open("samples/sample.json", "w", encoding="utf-8") as f:
    json.dump({"features": row}, f)
with open("samples/bad.json", "w", encoding="utf-8") as f:
    json.dump({"features": [1, 2]}, f)
print("Saved samples/sample.json (30 features) and samples/bad.json (2 features)")