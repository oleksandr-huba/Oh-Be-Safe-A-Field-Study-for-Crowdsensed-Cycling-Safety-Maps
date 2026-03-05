"""
Description
-----------
This script computes pairwise statistical correlations among all numeric columns
in CSV files from a given input directory. For each file, it calculates:

    * Pearson correlation and its p-value
    * Spearman rank correlation and its p-value
    * Kendall Tau correlation and its p-value

The results are saved as a new CSV file for each input file in the specified output directory.

Steps
-----
1. Traverse all CSV files in the input directory.
2. Load data using pandas and detect numeric columns automatically.
3. For each unique pair of numeric columns:
      - Drop NaN values pairwise
      - Skip pairs with constant or empty data
      - Compute Pearson, Spearman, and Kendall correlations and p-values
4. Save the resulting correlations as a CSV file with the same base name
   into the output directory.

"""

import os
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau

# Configuration
INPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\3. OBS-and-peak-hr"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\HR-OBS-Correlation\output\4. Correlations"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(INPUT_DIR):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(INPUT_DIR, file)
    print(f"Processing {file} ...")

    try:
        df = pd.read_csv(path, sep=";", low_memory=False)
    except Exception as e:
        print(f"[ERROR] Failed to read {file}: {e}")
        continue

    # Keep only numeric columns
    df_numeric = df.select_dtypes(include="number").dropna(axis=1, how="all")
    numeric_cols = df_numeric.columns.tolist()

    if len(numeric_cols) < 2:
        print(f"[SKIP] {file}: less than two numeric columns.")
        continue

    results = []

    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col1, col2 = numeric_cols[i], numeric_cols[j]

            sub_df = df_numeric[[col1, col2]].dropna()
            if sub_df[col1].nunique() < 2 or sub_df[col2].nunique() < 2:
                continue

            try:
                pearson_r, pearson_p = pearsonr(sub_df[col1], sub_df[col2])
                spearman_r, spearman_p = spearmanr(sub_df[col1], sub_df[col2])
                kendall_r, kendall_p = kendalltau(sub_df[col1], sub_df[col2])
            except Exception:
                continue

            results.append({
                "Var1": col1,
                "Var2": col2,
                "Pearson_r": round(pearson_r, 4),
                "Pearson_p": round(pearson_p, 6),
                "Spearman_r": round(spearman_r, 4),
                "Spearman_p": round(spearman_p, 6),
                "Kendall_tau": round(kendall_r, 4),
                "Kendall_p": round(kendall_p, 6),
            })

    if not results:
        print(f"[SKIP] {file}: no valid numeric pairs found.")
        continue

    out_df = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, f"correlations_{file}")
    out_df.to_csv(out_path, sep=";", index=False)
    print(f"[DONE] Saved correlations to {out_path}")
