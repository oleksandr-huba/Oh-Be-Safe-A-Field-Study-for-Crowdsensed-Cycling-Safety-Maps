import os
import re
import json
import pandas as pd

# Hardcoded folders
INPUT_FOLDER = r"D:\summer-of-research\Experiments\01. OBS Experiment\05. OBS GPS accuracy analysis\processed (Map-Matching .CSV files)"
OUTPUT_FOLDER = r"D:\summer-of-research\STAI safety score\Safety map\v2 - For each route\prepared"
JSON_PATH = r"D:\summer-of-research\Experiments\01. OBS Experiment\10. Processed data\experiment_to_route.json"

# Create output folder + route subfolders
for r in range(1, 6):
    os.makedirs(os.path.join(OUTPUT_FOLDER, f"route_{r}"), exist_ok=True)

with open(JSON_PATH, "r", encoding="utf-8") as f:
    mapping_list = json.load(f)

# Convert list of objects to dict {experiment_id: route_id}
ROUTE_MAP = {item["experiment_id"]: item["route_id"] for item in mapping_list}

# Regex to pull experiment number from filename
EXP_RE = re.compile(r"Exp(\d+)_", re.IGNORECASE)

for filename in os.listdir(INPUT_FOLDER):
    if not filename.lower().endswith(".csv"):
        continue

    match = EXP_RE.search(filename)
    if not match:
        print(f"Skipping {filename}: cannot extract experiment number")
        continue

    exp_id = int(match.group(1))
    route = ROUTE_MAP.get(exp_id)

    if route is None:
        print(f"Skipping {filename}: no route mapping for exp {exp_id}")
        continue

    path = os.path.join(INPUT_FOLDER, filename)
    df = pd.read_csv(path)

    # Required columns check
    required = {"timestamp", "lat", "lon", "confirmed", "left", "right"}
    if not required.issubset(df.columns):
        print(f"Skipping {filename}, missing columns")
        continue

    # --- Time shift (+2h) and formatting ---
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce") + pd.Timedelta(
        hours=2
    )
    df["timestamp"] = df["timestamp"].dt.strftime("%d-%m-%Y %H:%M:%S")

    # --- Filter confirmed == 0 ---
    df = df[df["confirmed"] != 0].copy()
    if df.empty:
        continue

    def evaluate_row(row):
        left = row["left"]
        right = row["right"]

        # Drop rules
        if left == 0 and right == 0:
            return None
        if left == 0 and right < 20:
            return None
        if right == 0 and left < 20:
            return None

        # Safety / unsafe rules
        if 20 < left < 150 and 20 < right < 150:
            return "unsafe"
        if left > 150 and right > 150:
            return "safe"
        if left > 150 and right == 0:
            return "safe"
        if right > 150 and left == 0:
            return "safe"
        if left == 0 and 20 < right < 150:
            return "unsafe"
        if right == 0 and 20 < left < 150:
            return "unsafe"

        return None

    df["safety"] = df.apply(evaluate_row, axis=1)
    df = df.dropna(subset=["safety"])

    # Final output path
    out_path = os.path.join(OUTPUT_FOLDER, f"route_{route}", filename)
    df.to_csv(out_path, index=False)

    print(f"Processed exp {exp_id} → route {route} → {filename}")

print("Done")
