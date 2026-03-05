"""
Description
-----------
This script processes OBS data from overtaking events. Each input CSV file contains second-by-second
measurements such as overtaking distances on the left and right side, and confirmation flags that
indicate when an overtaking actually occurred.

The script groups these records into 5-second intervals and produces aggregated
summaries describing overtaking counts, safety classifications, and side 
statistics.

Steps
-----
1. Read all CSV files from the folder.
2. For each file:
   a. Parse the timestamp column into Python datetime objects.
   b. Assign each record to a 5-second time window
   c. For each 5-second window:
      - Count all confirmed overtaking events.
      - Determine whether each overtaking is *safe* or *unsafe*:
        * If the measured distance < 150 cm => unsafe.
        * Otherwise => safe.
      - Classify the side of overtaking (left or right) based on available 
        distance values.
      - Keep arrays with all raw distance values per type (Safe_Array, etc.).
      - Compute the representative timestamp for the window as the **maximum 
        timestamp rounded up to the next 5-second mark.**
   d. Write all aggregated results into a new CSV file in output folder.

3. Continue for all files in the input directory.
"""

import os
import pandas as pd
from datetime import datetime, timedelta

# CONFIGURATION
INPUT_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\assets\OBS"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\output\1. OBS-grouped"

# HELPERS
def parse_timestamp(ts_str):
    """Parse timestamp string '29-07-2025 11:02:22' → datetime."""
    return datetime.strptime(ts_str, "%d-%m-%Y %H:%M:%S")

def floor_to_5_seconds(dt):
    """Round down datetime to nearest multiple of 5 seconds."""
    floored_sec = (dt.second // 5) * 5
    return dt.replace(second=floored_sec, microsecond=0)

def ceil_to_5_seconds(dt):
    """Round *up* to next multiple of 5 seconds."""
    return floor_to_5_seconds(dt) + timedelta(seconds=5)

# CORE PROCESSING
def process_csv(file_path, output_folder):
    df = pd.read_csv(file_path, sep=";", decimal=".", dtype=str)

    # Convert numeric columns safely
    for col in ["Left", "Right", "Confirmed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Parse timestamps and assign 5-second windows
    df["Timestamp_dt"] = df["Timestamp"].apply(parse_timestamp)
    df["Window_Start"] = df["Timestamp_dt"].apply(floor_to_5_seconds)

    results = []

    for window_start, group in df.groupby("Window_Start"):
        confirmed = group[group["Confirmed"] != 0]

        confirmed_count = 0
        safe = unsafe = left_side = right_side = 0
        safe_array, unsafe_array, left_array, right_array = [], [], [], []

        for _, row in confirmed.iterrows():
            left = row["Left"]
            right = row["Right"]

            # both empty or zero
            if left == 0 and right == 0:
                confirmed_count += 1
                continue

            # use only available side
            if left == 0 and right != 0:
                value = right
                side = "right"
            elif right == 0 and left != 0:
                value = left
                side = "left"
            else:
                # both present
                value = min(left, right)
                side = "left" if left < right else "right"

            confirmed_count += 1

            # classify safety
            if value < 150:
                unsafe += 1
                unsafe_array.append(value)
            else:
                safe += 1
                safe_array.append(value)

            # record side stats
            if side == "left":
                left_side += 1
            else:
                right_side += 1

            left_array.append(left)
            right_array.append(right)

        # timestamp of this 5s bin = max timestamp rounded up to next 5s
        max_ts = group["Timestamp_dt"].max()
        label_time = ceil_to_5_seconds(max_ts)

        results.append({
            "Timestamp": label_time.strftime("%d-%m-%Y %H:%M:%S"),
            "Confirmed_Count_Overtaking": confirmed_count,
            "Safe_Overtaking": safe,
            "Unsafe_Overtaking": unsafe,
            "Left_Overtakings": left_side,
            "Right_Overtakings": right_side,
            "Safe_Array": safe_array,
            "Unsafe_Array": unsafe_array,
            "Left_Array": left_array,
            "Right_Array": right_array,
        })

    out_df = pd.DataFrame(results)
    os.makedirs(output_folder, exist_ok=True)
    out_name = os.path.basename(file_path)
    out_path = os.path.join(output_folder, out_name)
    out_df.to_csv(out_path, sep=";", index=False)
    print(f"Processed: {out_name} → {out_path}")

# RUN
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(".csv")]

    for csv_file in csv_files:
        file_path = os.path.join(INPUT_DIR, csv_file)
        process_csv(file_path, OUTPUT_DIR)

    print("\nAll CSVs processed successfully.")
