import pandas as pd
import numpy as np

np.random.seed(42)

# Core material archetypes with real published values
archetypes = [
    {"name":"PLA",       "tensile":60, "elongation":6,   "wvp":15, "biodeg_compost":180, "biodeg_landfill":400, "biodeg_marine":600, "cost":2.1, "temp_resist":60},
    {"name":"PHA",       "tensile":40, "elongation":15,  "wvp":10, "biodeg_compost":120, "biodeg_landfill":300, "biodeg_marine":90,  "cost":5.2, "temp_resist":80},
    {"name":"TPS",       "tensile":25, "elongation":35,  "wvp":35, "biodeg_compost":60,  "biodeg_landfill":120, "biodeg_marine":180, "cost":0.8, "temp_resist":50},
    {"name":"Chitosan",  "tensile":35, "elongation":12,  "wvp":20, "biodeg_compost":90,  "biodeg_landfill":200, "biodeg_marine":300, "cost":3.8, "temp_resist":70},
    {"name":"NFC",       "tensile":80, "elongation":8,   "wvp":8,  "biodeg_compost":240, "biodeg_landfill":600, "biodeg_marine":800, "cost":4.5, "temp_resist":90},
    {"name":"PBAT",      "tensile":18, "elongation":700, "wvp":18, "biodeg_compost":150, "biodeg_landfill":350, "biodeg_marine":240, "cost":1.9, "temp_resist":55},
]

# Application labels based on material properties
def assign_labels(row):
    labels = []
    if row["wvp"] < 25 and row["temp_resist"] >= 50: labels.append("food")
    if row["wvp"] < 20 and row["biodeg_compost"] <= 180: labels.append("pharma")
    if row["tensile"] >= 20 and row["cost"] < 4.0: labels.append("ecommerce")
    if row["tensile"] >= 50 or row["temp_resist"] >= 80: labels.append("industrial")
    return labels if labels else ["ecommerce"]

rows = []
for arch in archetypes:
    n = 40 if arch["name"] in ["PLA","PHA"] else 30
    for _ in range(n):
        noise = lambda v, pct=0.15: v * (1 + np.random.uniform(-pct, pct))
        row = {k: round(noise(v), 2) if isinstance(v, float) else v for k, v in arch.items()}
        for app in ["food","pharma","ecommerce","industrial"]:
            row[f"app_{app}"] = 0
        for app in assign_labels(row):
            row[f"app_{app}"] = 1
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("data/processed/cleaned_materials.csv", index=False)
print(f"Dataset built: {len(df)} rows")