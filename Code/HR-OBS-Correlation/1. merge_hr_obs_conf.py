"""
Description
-----------
This script matches heart rate and OBS observation datasets
based on the experiment ID embedded in their filenames.
It performs a left join on the 'Timestamp' column for matching pairs
and saves the combined CSV into a designated output directory.

Steps
-----
1. Traverse the 'obs' and 'hr' directories for CSV files.
2. Extract experiment IDs from filenames:
3. For each HR file:
      - Find corresponding OBS file by experiment ID.
      - If no match found => log a warning and skip.
      - If found => read both CSVs and perform LEFT JOIN on 'Timestamp'.
4. Save the merged CSV into OUTPUT_DIR
"""

import os
import re
import pandas as pd

# Hardcoded directories
OBS_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\assets\OBS-only-confirmed"
HR_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\assets\HR"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\1. OBS-and-HR"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Helpers
def extract_experiment_id(filename: str) -> str:
    """
    Extract the two-digit experiment ID from filenames.
    Examples:
        Exp01_2025-07-29_11-02_cleaned.csv -> '01'
        exp01_Miran_route2_watch.csv       -> '01'
    """
    match = re.search(r'[Ee]xp(\d{1,3})', filename)
    return match.group(1).zfill(2) if match else None


# Build lookup for OBS files
obs_files = {
    extract_experiment_id(f): os.path.join(OBS_DIR, f)
    for f in os.listdir(OBS_DIR)
    if f.lower().endswith(".csv")
}

# Process HR files
for hr_file in os.listdir(HR_DIR):
    if not hr_file.lower().endswith(".csv"):
        continue

    hr_id = extract_experiment_id(hr_file)
    if not hr_id:
        print(f"[ERROR] Could not extract experiment ID from {hr_file}")
        continue

    if hr_id not in obs_files:
        print(f"[ERROR] No matching OBS file found for experiment {hr_id} ({hr_file})")
        continue

    obs_path = obs_files[hr_id]
    hr_path = os.path.join(HR_DIR, hr_file)
    print(f"[DONE] Matching found for experiment {hr_id}: merging {hr_file} and {os.path.basename(obs_path)}")

    try:
        df_hr = pd.read_csv(hr_path, sep=';', low_memory=False)
        df_obs = pd.read_csv(obs_path, sep=';', low_memory=False)

        # Normalize column names
        df_hr.columns = [c.strip() for c in df_hr.columns]
        df_obs.columns = [c.strip() for c in df_obs.columns]

        # Perform left join on 'Timestamp'
        merged = pd.merge(df_hr, df_obs, on="Timestamp", how="left", suffixes=("_HR", "_OBS"))

        # Save
        output_name = f"exp{hr_id}_combined.csv"
        output_path = os.path.join(OUTPUT_DIR, output_name)
        merged.to_csv(output_path, sep=';', index=False)
        print(f"[DONE] Saved merged file: {output_name}")

    except Exception as e:
        print(f"[ERROR] Error processing experiment {hr_id}: {e}")

print("Done")
