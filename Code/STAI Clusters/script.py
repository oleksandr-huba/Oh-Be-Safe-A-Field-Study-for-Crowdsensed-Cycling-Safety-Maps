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
5. Save the updated CSV with the new column into a subfolder inside the output directory.
6. Run regression and create plots per experiment.
"""

import os
import re
import json
import pandas as pd
import statsmodels.formula.api as smf
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm

INPUT_DIR = r"D:\summer-of-research\STAI safety score\STAI Clusters\stressed\not_experienced\import"
JSON_PATH = r"D:\summer-of-research\Experiments\01. OBS Experiment\06. Additional metadata\10. Resting HR w experiment ID.json"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\STAI Clusters\stressed\not_experienced\output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:  # fixed: should be 'r', not 'w'
    resting_hr_map = {str(i["exp_id"]): float(i["resting_hr"]) for i in json.load(f)}

# Process all CSV files in the input directory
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
    input_path = os.path.join(INPUT_DIR, file)
    subfolder = os.path.join(OUTPUT_DIR, os.path.splitext(file)[0])
    os.makedirs(subfolder, exist_ok=True)
    output_path = os.path.join(subfolder, file)

    try:
        df = pd.read_csv(input_path, sep=";", low_memory=False)
    except Exception as e:
        print(f"[ERROR] Could not read {file}: {e}")
        continue

    # if not {"min_HR", "max_HR"}.issubset(df.columns):
    #     print(f"[ERROR] Missing columns in {file}, skipping.")
    #     continue

    df["peak_hr"] = ((df["max_HR"] - df["min_HR"]) >= (rest_hr / 6)).astype(int)
    df["hr_change_pct"] = (((df["max_HR"] - df["min_HR"]) / rest_hr) * 100).astype(
        float
    )

    df.to_csv(output_path, sep=";", index=False)
    print(f"[DONE] {file} processed and saved to {subfolder}.")

# ---------------------------------------------------------------------
# Post-processing for ALL CSVs in the output folder
# ---------------------------------------------------------------------
for folder in os.listdir(OUTPUT_DIR):
    subfolder_path = os.path.join(OUTPUT_DIR, folder)
    if not os.path.isdir(subfolder_path):
        continue

    csv_files = [f for f in os.listdir(subfolder_path) if f.endswith(".csv")]
    if not csv_files:
        continue

    csv_path = os.path.join(subfolder_path, csv_files[0])
    df = pd.read_csv(csv_path, sep=";", low_memory=False)

    if "Confirmed" not in df.columns or "hr_change_pct" not in df.columns:
        print(
            f"[INFO] Skipping {folder}: missing 'Confirmed' or 'hr_change_pct' column."
        )
        continue

    print(f"[INFO] Running analysis for {folder}...")

    # --- visualization ---
    plt.scatter(df["Confirmed"], df["hr_change_pct"], color="teal")
    plt.xlabel("Number of Overtaking Events (Confirmed)")
    plt.ylabel("Heart Rate Change (%)")
    plt.title(f"Heart Rate Reactivity vs. Overtaking Events — {folder}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(subfolder_path, f"{folder}_scatter.png"))
    plt.close()

    X = sm.add_constant(df["Confirmed"])
    y = df["hr_change_pct"]

    bins = df.groupby(
        pd.cut(df["Confirmed"], bins=[0, 5, 10, 15]),
        observed=False,  # prevents FutureWarning in newer pandas
    )["hr_change_pct"].mean()

    # (0, 5]      3.679654
    # (5, 10]     3.262787
    # (10, 15]    2.698413

    # Quadratic model
    model = smf.ols("hr_change_pct ~ Confirmed + I(Confirmed**2)", data=df).fit()
    summary_text = model.summary().as_text()
    with open(
        os.path.join(subfolder_path, f"{folder}_regression.txt"), "w", encoding="utf-8"
    ) as f:
        f.write(summary_text)

    sns.regplot(
        data=df,
        x="Confirmed",
        y="hr_change_pct",
        order=2,  # quadratic fit
        scatter_kws={"color": "teal"},
        line_kws={"color": "crimson"},
    )
    # todo
    # plt.title("Non-linear Stress Adaptation Pattern (HR% vs Overtaking Events)")
    plt.tight_layout()
    plt.savefig(os.path.join(subfolder_path, f"{folder}_regplot.png"))
    plt.close()

    plt.scatter(np.arange(len(df["Confirmed"])), df["hr_change_pct"])
    plt.title(f"HR Change Distribution — {folder}")
    plt.xlabel("Observation Index")
    plt.ylabel("Heart Rate Change (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(subfolder_path, f"{folder}_distribution.png"))
    plt.close()

    print(f"[DONE] Analysis and plots saved for {folder}.\n")

# ---------------------------------------------------------------------
# Previous code
# ---------------------------------------------------------------------
# df = pd.read_csv(os.path.join(OUTPUT_DIR, "exp55_combined.csv"), sep=";", low_memory=False)
#
# plt.scatter(df["Confirmed"], df["hr_change_pct"], color='teal')
# plt.xlabel("Number of Overtaking Events (Confirmed)")
# plt.ylabel("Heart Rate Change (%)")
# plt.title("Heart Rate Reactivity vs. Overtaking Events")
# plt.grid(True)
# plt.show()
#
# import statsmodels.api as sm
#
# X = sm.add_constant(df["Confirmed"])
# y = df["hr_change_pct"]
#
# bins = df.groupby(pd.cut(df["Confirmed"], bins=[0,5,10,15]))["hr_change_pct"].mean()
#
# model = smf.ols("hr_change_pct ~ Confirmed + I(Confirmed**2)", data=df).fit()
# print(model.summary())
#
# sns.regplot(
#     data=df, x="Confirmed", y="hr_change_pct",
#     order=2,  # quadratic fit
#     scatter_kws={'color':'teal'}, line_kws={'color':'crimson'}
# )
# plt.scatter(np.arange(len(df["Confirmed"])), df["hr_change_pct"])
