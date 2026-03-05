"""
Description
-----------
This script calculates statistical correlations between traffic- and observation-related 
metrics for each experiment dataset, including correlation coefficients and p-values.
It processes all CSV files from the input directory, computes pairwise correlations across
selected numeric columns, and saves the results to the output directory.

Each file is assumed to represent a single experiment that has already been combined. 
For every pair of relevant numeric variables found in the file, the script computes:
    * Pearson  - measures linear correlation
    * Spearman - measures rank-based monotonic correlation
    * Kendall Tau - measures ordinal association strength

For each correlation, both the coefficient and p-value are reported.

Steps
-----
1. Load all CSV files from the input directory.
2. Identify numeric columns present in each file from the predefined list.
3. For each unique pair of numeric columns:
      - Drop missing values
      - Skip if either variable has only one unique value
      - Compute Pearson, Spearman, and Kendall Tau correlations with p-values
4. Save all pairwise results as a new CSV file in the output directory.

Notes
-----
- The script automatically skips non-CSV files and those lacking numeric data.
- Missing or non-numeric values are coerced to NaN before correlation computation.
- Only pairs of variables with more than one unique value are considered valid.
- p-values < 0.05 typically indicate statistically significant correlations.
"""

import os
import pandas as pd
from itertools import combinations
from scipy.stats import pearsonr, spearmanr, kendalltau

# ==============================
# CONFIGURATION
# ==============================
INPUT_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\output\2. Traffic-and-OBS5s"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\Traffic-OBS-Correlation\output\3. Correlations"

NUMERIC_COLS = [
    "Confirmed_Count_Overtaking", "Safe_Overtaking", "Unsafe_Overtaking",
    "Left_Overtakings", "Right_Overtakings",
    "car", "bicycle", "person", "motorcycle", "bus", "truck", "Traffic_Total"
]

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# PROCESS FILES
for file in os.listdir(INPUT_DIR):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(INPUT_DIR, file)
    print(f"Processing {file} ...")

    try:
        df = pd.read_csv(path, sep=';', low_memory=False)
    except Exception as e:
        print(f"[ERROR] Could not read {file}: {e}")
        continue

    cols_present = [c for c in NUMERIC_COLS if c in df.columns]
    numeric_df = df[cols_present].apply(pd.to_numeric, errors='coerce')

    if numeric_df.empty:
        print(f"[ERROR] No numeric columns found in {file}")
        continue

    results = []

    # COMPUTE CORRELATIONS + P-VALUES
    for col1, col2 in combinations(cols_present, 2):
        s1 = numeric_df[col1].dropna()
        s2 = numeric_df[col2].dropna()

        # Align lengths
        combined = pd.concat([s1, s2], axis=1).dropna()
        if combined.empty or len(combined[col1].unique()) < 2 or len(combined[col2].unique()) < 2:
            continue

        x, y = combined[col1], combined[col2]

        try:
            pearson_r, pearson_p = pearsonr(x, y)
        except Exception:
            pearson_r, pearson_p = None, None

        try:
            spearman_r, spearman_p = spearmanr(x, y)
        except Exception:
            spearman_r, spearman_p = None, None

        try:
            kendall_r, kendall_p = kendalltau(x, y)
        except Exception:
            kendall_r, kendall_p = None, None

        results.append({
            "Variable_1": col1,
            "Variable_2": col2,
            "Pearson_r": pearson_r,
            "Pearson_p": pearson_p,
            "Spearman_r": spearman_r,
            "Spearman_p": spearman_p,
            "Kendall_Tau_r": kendall_r,
            "Kendall_Tau_p": kendall_p
        })

    # SAVE RESULTS
    if results:
        out_df = pd.DataFrame(results)
        out_name = file.replace(".csv", "_pairwise_correlations.csv")
        out_path = os.path.join(OUTPUT_DIR, out_name)
        out_df.to_csv(out_path, sep=';', index=False)
        print(f"[DONE] Saved {len(out_df)} correlations => {out_path}")
    else:
        print(f"[ERROR] No valid correlations computed for {file}")

print("Done")
