"""
Description:
    This script merges experiment data from two sources: OBS and smartwatch recordings
    based on matching timestamps. It aligns corresponding measurements for each experiment 
    ID and outputs unified CSV files for further safety analysis.

Main Steps:
    1. Load OBS and smartwatch CSV filenames from predefined directories
    2. Extract experiment IDs from filenames using regular expressions
    3. Match corresponding OBS and smartwatch files by experiment ID
    4. Read and parse timestamp columns into datetime objects
    5. Perform a left join on timestamps to merge OBS data into smartwatch records
    6. Remove duplicate columns and ensure consistent formatting
    7. Save merged CSVs into the output directory with filenames like 'exp01_merged.csv'
"""

import os
import pandas as pd
import re

# Hardcoded folder paths
OBS_PATH = r"D:\summer-of-research\Experiments\01. OBS Experiment\10. Processed data\OBS-only-confirmed"
WATCH_PATH = r"D:\summer-of-research\Experiments\01. OBS Experiment\10. Processed data\Smartwatch"
OUTPUT_PATH = r"D:\summer-of-research\STAI safety score\Safety map\Merged"

# Ensure output directory exists
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Regex patterns to extract experiment ID
OBS_PATTERN = re.compile(r"Exp(\d+)_.*\.csv", re.IGNORECASE)
WATCH_PATTERN = re.compile(r"exp(\d+)_.*\.csv", re.IGNORECASE)

def extract_id(filename, pattern):
    """Extracts experiment ID (e.g., '01') from a filename using regex."""
    match = pattern.search(filename)
    return match.group(1).zfill(2) if match else None

# Read filenames
obs_files = {extract_id(f, OBS_PATTERN): os.path.join(OBS_PATH, f)
             for f in os.listdir(OBS_PATH) if f.lower().endswith(".csv")}
watch_files = {extract_id(f, WATCH_PATTERN): os.path.join(WATCH_PATH, f)
               for f in os.listdir(WATCH_PATH) if f.lower().endswith(".csv")}

# Find all IDs and check matches
all_ids = sorted(set(obs_files.keys()) | set(watch_files.keys()))

for exp_id in all_ids:
    obs_path = obs_files.get(exp_id)
    watch_path = watch_files.get(exp_id)

    if not obs_path:
        print(f"[WARN] No OBS file found for experiment ID {exp_id}")
        continue
    if not watch_path:
        print(f"[WARN] No Smartwatch file found for experiment ID {exp_id}")
        continue

    print(f"[INFO] Processing experiment {exp_id}...")

    # Read CSVs 
    obs_df = pd.read_csv(obs_path, sep=';', decimal='.', dtype=str)
    watch_df = pd.read_csv(watch_path, sep=';', decimal='.', dtype=str)

    # Parse timestamps 
    obs_df['Timestamp'] = pd.to_datetime(obs_df['Timestamp'], format='%d-%m-%Y %H:%M:%S', errors='coerce')
    watch_df['Timestamp'] = pd.to_datetime(watch_df['Timestamp'], format='%d-%m-%Y %H:%M:%S', errors='coerce')

    # Merge (left join on Timestamp)
    merged = pd.merge(
        watch_df,
        obs_df,
        on='Timestamp',
        how='left',
        suffixes=('', '_OBS')
    )

    # Drop duplicate Timestamp columns
    merged = merged.loc[:, ~merged.columns.duplicated()]

    # Save result
    output_name = f"exp{exp_id}_merged.csv"
    output_path = os.path.join(OUTPUT_PATH, output_name)
    merged.to_csv(output_path, sep=';', index=False)

    print(f"[OK] Saved merged CSV for experiment {exp_id}: {output_path}")

print("\n[DONE] All available experiments processed.")
