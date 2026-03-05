"""
Description
-----------
This script matches and merges traffic data with grouped observation OBS data
based on experiment IDs and synchronized timestamps.  
It is designed to combine two datasets: one with detailed traffic counts and one
with cyclist observation metrics into unified CSV files aligned to the same
5-second intervals.

Steps
-----
1. Locate and match files on experiment ID

2. Preprocess traffic data
   - Computes a new column `Traffic_Total` as the sum of all traffic classes  
     (`car`, `bicycle`, `person`, `motorcycle`, `bus`, `truck`).
   - Rounds each traffic timestamp to the nearest 5-second interval

3. Align and merge
   - Converts observation timestamps to datetime objects.
   - Performs a left join: all observation timestamps are kept,
     traffic data are joined by matching rounded timestamps.

4. Output
   - Saves each merged table in OUTPUT_DIR.
   - Reports in console if traffic data are missing for any experiment.
"""

import os
import glob
import pandas as pd
from datetime import datetime, timedelta

# ==============================
# Hardcoded directories
# ==============================
TRAFFIC_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\assets\Traffic"
OBS_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\output\1. OBS-grouped"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\output\2. Traffic-and-OBS5s"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================
# Helper: parse experiment ID
# ==============================
def get_experiment_id(filename: str) -> str:
    """
    Extract experiment ID from filename like:
    - exp01_summary.csv  -> 01
    - exp01_route2_obs.csv -> 01
    """
    name = os.path.basename(filename).lower()
    if name.startswith("exp") and len(name) > 5:
        return name[3:5]  # two digits after 'exp'
    return None


# ==============================
# Helper: round timestamps
# ==============================
def round_to_nearest_5s(ts_str: str) -> datetime:
    """
    Round timestamp to the nearest 5-second interval.
    OBS timestamps are every 5 seconds (ending in 00, 05, 10, ...).
    """
    dt = datetime.strptime(ts_str, "%d-%m-%Y %H:%M:%S")
    seconds = (dt.second // 5) * 5
    remainder = dt.second % 5
    if remainder >= 3:  # round up if closer to next 5s
        seconds += 5
    if seconds == 60:
        dt += timedelta(minutes=1)
        seconds = 0
    return dt.replace(second=seconds, microsecond=0)


# ==============================
# Main processing
# ==============================
def main():
    traffic_files = glob.glob(os.path.join(TRAFFIC_DIR, "exp*_summary.csv"))
    obs_files = glob.glob(os.path.join(OBS_DIR, "exp*_route*_obs.csv"))

    traffic_map = {get_experiment_id(f): f for f in traffic_files}
    obs_map = {get_experiment_id(f): f for f in obs_files}

    for exp_id, obs_path in obs_map.items():
        if exp_id not in traffic_map:
            print(f"[INFO] No matching traffic CSV for experiment {exp_id}")
            continue

        traffic_path = traffic_map[exp_id]
        print(f"[PROCESSING] Matching exp{exp_id}:")
        print(f"  OBS: {os.path.basename(obs_path)}")
        print(f"  TRAFFIC: {os.path.basename(traffic_path)}")

        df_obs = pd.read_csv(obs_path, sep=";")
        df_traffic = pd.read_csv(traffic_path, sep=";")

        # ---- Add total traffic count ----
        traffic_classes = ["car", "bicycle", "person", "motorcycle", "bus", "truck"]
        df_traffic["Traffic_Total"] = df_traffic[traffic_classes].sum(axis=1, numeric_only=True)

        # ---- Round timestamps ----
        df_traffic["Rounded_Timestamp"] = df_traffic["Timestamp"].apply(round_to_nearest_5s)
        df_obs["Timestamp_dt"] = pd.to_datetime(df_obs["Timestamp"], format="%d-%m-%Y %H:%M:%S")

        # ---- Left join ----
        merged = pd.merge(
            df_obs,
            df_traffic,
            how="left",
            left_on="Timestamp_dt",
            right_on="Rounded_Timestamp",
            suffixes=("_obs", "_traffic")
        )

        merged.drop(columns=["Rounded_Timestamp", "Timestamp_dt"], inplace=True)

        output_path = os.path.join(OUTPUT_DIR, f"exp{exp_id}_merged.csv")
        merged.to_csv(output_path, sep=";", index=False)
        print(f"[SAVED] {output_path}")

    print("\n[DONE] All matching experiments processed.")


if __name__ == "__main__":
    main()
