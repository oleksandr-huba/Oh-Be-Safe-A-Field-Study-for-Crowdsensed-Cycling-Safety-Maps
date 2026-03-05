"""
Description
-----------
This script extracts confirmed observation events and associates them with nearby
heart rate (HR) values from synchronized datasets. Each CSV file in the input folder 
contains time-series data of observations and HR measurements. For every row where 
the "Confirmed" column is non-zero, the script computes the minimum and maximum HR 
values observed within a 3-second window centered on that timestamp.

Only the confirmed rows are kept in the final output file, which includes two new 
columns: "min_HR" and "max_HR". All results are stored in a separate output directory.

Steps
-----
1. Read all CSV files from the hardcoded input directory.
2. Parse the "Timestamp" column into datetime objects.
3. Convert the "Confirmed" column to numeric values and filter out rows with empty or zero values.
4. For each remaining (confirmed) row:
     a. Define a 6-second time window (3 seconds before and after the event).
     b. Collect all HR readings within this window.
     c. Compute the minimum and maximum HR within that range.
5. Append "min_HR" and "max_HR" columns to the confirmed rows.
6. Save only the confirmed rows with their calculated HR statistics as new CSV files 
   into the output directory.
"""

import os
import pandas as pd
from datetime import datetime, timedelta

# Config
INPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\1. OBS-and-HR"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\2. OBS-6s-window"
TIME_WINDOW_SEC = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Helper functions
def parse_timestamp(ts: str) -> datetime:
    return datetime.strptime(ts, "%d-%m-%Y %H:%M:%S")


# Main script
for file in os.listdir(INPUT_DIR):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(INPUT_DIR, file)
    print(f"Processing {file}...")

    try:
        df = pd.read_csv(path, sep=";", low_memory=False)
    except Exception as e:
        print(f"[ERROR] Failed to read {file}: {e}")
        continue

    # Required columns
    required_cols = {"Timestamp", "HR (bpm)", "Confirmed"}
    if not required_cols.issubset(df.columns):
        print(f"[ERROR] Missing required columns in {file}")
        continue

    # Parse timestamp
    try:
        df["Timestamp"] = df["Timestamp"].apply(parse_timestamp)
    except Exception as e:
        print(f"[ERROR] Timestamp parsing error in {file}: {e}")
        continue

    # Convert Confirmed to numeric (force empty/invalid to NaN)
    df["Confirmed"] = pd.to_numeric(df["Confirmed"], errors="coerce")

    # Filter: only numeric and not equal to 0
    confirmed_rows = df[df["Confirmed"].notna() & (df["Confirmed"] != 0)].copy()
    if confirmed_rows.empty:
        print(f"[WARNING] No confirmed events in {file}")
        continue

    # Calculate min/max HR in ±TIME_WINDOW_SEC
    min_HRs, max_HRs = [], []
    for _, row in confirmed_rows.iterrows():
        ts = row["Timestamp"]
        window_start = ts - timedelta(seconds=TIME_WINDOW_SEC)
        window_end = ts + timedelta(seconds=TIME_WINDOW_SEC)
        window_df = df[(df["Timestamp"] >= window_start) & (df["Timestamp"] <= window_end)]

        hr_values = pd.to_numeric(window_df["HR (bpm)"], errors="coerce").dropna()
        if hr_values.empty:
            min_HRs.append(None)
            max_HRs.append(None)
        else:
            min_HRs.append(hr_values.min())
            max_HRs.append(hr_values.max())

    confirmed_rows["min_HR"] = min_HRs
    confirmed_rows["max_HR"] = max_HRs

    # Save only confirmed rows
    out_path = os.path.join(OUTPUT_DIR, file)
    confirmed_rows.to_csv(out_path, sep=";", index=False)
    print(f"[DONE] Saved {len(confirmed_rows)} confirmed rows to {out_path}")

print("Done! All files processed successfully")
