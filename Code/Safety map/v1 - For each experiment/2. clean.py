"""
Description:
    This script processes raw cycling safety CSV files by cleaning, filtering, and enriching them 
    with heart rate (HR) change metrics. It classifies each overtake as 'safe' or 'unsafe' based 
    on proximity thresholds and confirmed events, then computes the average HR change before and 
    after each event within time windows of 10 seconds and 20 seconds.

Main Steps:
    1. Read and parse CSV files from the input directory
    2. Convert timestamps and numeric columns to proper data types
    3. Classify each row as 'safe' or 'unsafe' based on overtaking distances and confirmation flag
    4. Filter out rows without valid classification
    5. For each defined time window (10 s, 20 s), compute the mean HR delta before and after events
    6. Round all numeric columns to two decimals
    7. Save the processed datasets into separate subfolders ('10s', '20s') under the output directory
"""

import os
import pandas as pd
from datetime import timedelta

# Config
INPUT_FOLDER = r"D:\summer-of-research\STAI safety score\Safety map\Merged"
OUTPUT_BASE = r"D:\summer-of-research\STAI safety score\Safety map\Cleaned"
WINDOWS = [10, 20]  # seconds

# Helper functions
def classify_overtake(left, right, confirmed):
    """Return 'safe', 'unsafe', or '' depending on logic."""
    if pd.isna(confirmed) or confirmed == 0:
        return ""

    valid = []
    if pd.notna(left) and left >= 20:
        valid.append(left)
    if pd.notna(right) and right >= 20:
        valid.append(right)

    if not valid:
        return ""
    return "unsafe" if any(d < 150 for d in valid) else "safe"


def compute_hr_delta(df, current_time, window_seconds):
    """Compute mean HR difference between before and after window."""
    half_window = timedelta(seconds=window_seconds / 2)
    before = df[(df["Timestamp"] >= current_time - half_window) &
                (df["Timestamp"] < current_time)]
    after = df[(df["Timestamp"] > current_time) &
               (df["Timestamp"] <= current_time + half_window)]

    mean_before = before["HR (bpm)"].mean()
    mean_after = after["HR (bpm)"].mean()

    if pd.isna(mean_before) or pd.isna(mean_after):
        return None
    return mean_after - mean_before


def round_numeric_columns(df):
    """Round all numeric columns to two decimal places."""
    numeric_cols = df.select_dtypes(include=["float", "int"]).columns
    df[numeric_cols] = df[numeric_cols].round(2)
    return df


def process_csv(file_path):
    """Process one CSV into both 10s and 20s versions."""
    print(f"Processing {os.path.basename(file_path)} ...")
    df = pd.read_csv(file_path, sep=";", dtype=str)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    # Convert numeric columns
    for col in ["HR (bpm)", "Left", "Right", "Confirmed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Step 1: classify each row
    df["Safety"] = [
        classify_overtake(row["Left"], row["Right"], row["Confirmed"])
        for _, row in df.iterrows()
    ]

    # Step 2: keep only interesting rows (where confirmed logic passed)
    filtered = df[df["Safety"] != ""].copy()

    # Step 3: compute HR_delta_mean for each window
    for window in WINDOWS:
        df_out = filtered.copy()
        df_out["HR_delta_mean"] = [
            compute_hr_delta(df, t, window) for t in df_out["Timestamp"]
        ]

        # Round all numeric columns to 2 decimals
        df_out = round_numeric_columns(df_out)

        # Create output folder
        out_folder = os.path.join(OUTPUT_BASE, f"{window}s")
        os.makedirs(out_folder, exist_ok=True)

        # Save file
        output_path = os.path.join(out_folder, os.path.basename(file_path))
        df_out.to_csv(output_path, sep=";", index=False)
        print(f" => Saved: {output_path}")


def main():
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    for filename in os.listdir(INPUT_FOLDER):
        if filename.lower().endswith(".csv"):
            process_csv(os.path.join(INPUT_FOLDER, filename))


if __name__ == "__main__":
    main()
