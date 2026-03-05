import numpy as np
import os
import re
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from sklearn.linear_model import HuberRegressor


INPUT_DIR = r"D:\summer-of-research\STAI safety score\STAI Clusters\stressed\experienced\import"
JSON_PATH = r"D:\summer-of-research\Experiments\01. OBS Experiment\06. Additional metadata\10. Resting HR w experiment ID.json"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\STAI Clusters\stressed\experienced\output2"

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

    y = df["hr_change_pct"]
    x = np.arange(len(df["Confirmed"]))

    # plotting the rolling average over 6-timewindow

    rolling_mean = pd.Series(y).rolling(window=6, center=True).mean()
    plt.plot(x, y, "o")
    plt.plot(x, rolling_mean, "r-", linewidth=2)

    # Huber fit to check a linear fit with sudden peaks, slope = 0, no change, slope>0, stress fatigue

    # and slope<0, habituation




    # Fit model

    x_reshaped = x.reshape(-1, 1)

    huber = HuberRegressor().fit(x_reshaped, y)

    # Predictions

    y_pred = huber.predict(x_reshaped)

    # Plot

    plt.scatter(x, y, alpha=0.7, label="Data")

    plt.plot(x, y_pred, color="red", label="Huber fit", linewidth=2)

    plt.xlabel("Overtaking event")

    plt.ylabel("Δ Heart rate (%)")

    plt.legend()

    plt.show()

    # Optional: Inspect robustness

    print("Huber coefficients:", huber.coef_, "intercept:", huber.intercept_)

    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(x.reshape(-1, 1))
    model = sm.OLS(y, X_poly).fit()
    print(model.summary())

    plt.scatter(x, y, alpha=0.6)
    plt.plot(x, model.predict(X_poly), color="red", linewidth=2)
    plt.xlabel("Overtaking event")
    plt.ylabel("Δ HR (%)")
    plt.title("Polynomial regression of HR reactivity over time")
    plt.show()
