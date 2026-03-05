"""
Description
-----------
This script processes experiment CSV files to identify heart rate peaks relative to a participant's 
resting heart rate. Each CSV represents one experiment (e.g., "exp01_combined.csv") and contains 
minimum and maximum heart rate values for each timestamp. The script calculates a new binary column 
`peak_hr`, indicating whether a heart rate spike occurred at that time point.

A separate JSON file provides resting heart rates for each experiment ID. The script matches experiment 
IDs between CSV filenames and JSON entries to determine the appropriate resting heart rate threshold.

A heart rate peak (`peak_hr = 1`) is marked when the difference between `max_HR` and `min_HR` is 
greater than or equal to one-sixth of the resting heart rate. Otherwise, `peak_hr = 0`.

Steps
-----
1. Load resting heart rate data from the specified JSON file.
2. Traverse all CSV files in the input directory (filenames must follow the pattern "exp<id>_combined.csv").
3. Extract the experiment ID from each filename (supports single-, double-, and triple-digit IDs).
4. For each CSV:
      - Match its experiment ID with the corresponding resting HR from the JSON.
      - Load the data and verify that `min_HR` and `max_HR` columns exist.
      - Compute a new column `peak_hr` using:
            peak_hr = 1  if (max_HR - min_HR) >= (resting_HR / 6)
                     0  otherwise
5. Save the updated CSV with the new column to the output directory, preserving the filename.
"""

import os
import re
import json
import pandas as pd

INPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\2. OBS-6s-window"
JSON_PATH = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\assets\resting-hr.json"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\3. OBS-and-peak-hr"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:
    resting_hr_map = {i["exp_id"]: float(i["resting_hr"]) for i in json.load(f)}

for file in os.listdir(INPUT_DIR):
    if not file.endswith(".csv"):
        continue

    match = re.search(r"exp(\d+)_", file, re.IGNORECASE)
    if not match:
        print(f"[ERROR] Could not extract experiment ID from {file}, skipping.")
        continue
    exp_id = match.group(1)

    if exp_id not in resting_hr_map:
        print(f"[ERROR] No resting HR found for experiment {exp_id}, skipping.")
        continue

    rest_hr = resting_hr_map[exp_id]
    df = pd.read_csv(os.path.join(INPUT_DIR, file), sep=";", low_memory=False)
    if not {"min_HR", "max_HR"}.issubset(df.columns):
        print(f"[ERROR] Missing columns in {file}, skipping.")
        continue

    df["peak_hr"] = ((df["max_HR"] - df["min_HR"]) >= (rest_hr / 10)).astype(int)
    df.to_csv(os.path.join(OUTPUT_DIR, file), sep=";", index=False)
    print(f"[DONE] {file} processed.")
