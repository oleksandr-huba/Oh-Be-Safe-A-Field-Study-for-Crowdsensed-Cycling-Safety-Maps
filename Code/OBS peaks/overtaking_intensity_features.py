import os
import pandas as pd
import plotly.graph_objects as go
import logging
from datetime import datetime

# === CONFIGURATION ===
INPUT_DIR = r"D:\summer-of-research\Experiments\01. OBS Experiment\10. Processed data\OBS"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\OBS peaks\assets\csv"
REPORT_DIR = r"D:\summer-of-research\STAI safety score\OBS peaks\assets\html"
LOG_DIR = r"D:\summer-of-research\STAI safety score\OBS peaks\assets\logs"

# Columns to remove in the output
COLUMNS_TO_DROP = ["Course", "HDOP", "Satellites", "BatteryLevel", "InsidePrivacyArea"]

# Create directories if not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# === HELPER FUNCTIONS ===
def setup_logger(log_path):
    """Create a new logger instance for each CSV."""
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    # Remove previous handlers to avoid duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(handler)
    return logger


def find_valid_neighbor(series, index, direction):
    """Finds the nearest valid neighbor (not NaN, > 20) in the given direction"""
    i = index + direction
    while 0 <= i < len(series):
        val = series.iloc[i]
        if pd.notna(val) and val > 20:
            return val
        i += direction
    return None


def extract_date_only(ts_series):
    """Extracts the first valid date (DD-MM-YYYY) from the Timestamp column"""
    for ts in ts_series.dropna():
        try:
            date_part = str(ts).split()[0]
            datetime.strptime(date_part, "%d-%m-%Y")
            return date_part
        except Exception:
            continue
    return "Unknown Date"


def format_time_only(ts_series):
    """Converts timestamps to HH:MM:SS only."""
    times = []
    for ts in ts_series:
        try:
            dt = datetime.strptime(str(ts), "%d-%m-%Y %H:%M:%S")
            times.append(dt.strftime("%H:%M:%S"))
        except Exception:
            times.append(ts)
    return times


def generate_html_reports(df, filename, report_dir, logger):
    """Creates two separate interactive HTML charts: one for Power², one for Power3"""
    date_caption = extract_date_only(df['Timestamp'])
    time_only = format_time_only(df['Timestamp'])

    # --- Power 2 Chart ---
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=time_only,
        y=df['Total_Power2'],
        mode='lines',
        name='Total_Power2',
        line=dict(width=2, color='steelblue')
    ))
    fig2.update_layout(
        title=f"Overtaking Power² — {filename}<br><sub>Date: {date_caption}</sub>",
        xaxis_title="Time (HH:MM:SS)",
        yaxis_title="Total_Power2",
        hovermode="x unified",
        template="plotly_white"
    )
    report2_path = os.path.join(report_dir, filename.replace(".csv", "_power2.html"))
    fig2.write_html(report2_path)
    logger.info(f"📊 HTML report created: {report2_path}")

    # --- Power 3 Chart (lila color) ---
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=time_only,
        y=df['Total_Power3'],
        mode='lines',
        name='Total_Power3',
        line=dict(width=2, color='mediumorchid')
    ))
    fig3.update_layout(
        title=f"Overtaking Power³ — {filename}<br><sub>Date: {date_caption}</sub>",
        xaxis_title="Time (HH:MM:SS)",
        yaxis_title="Total_Power3",
        hovermode="x unified",
        template="plotly_white"
    )
    report3_path = os.path.join(report_dir, filename.replace(".csv", "_power3.html"))
    fig3.write_html(report3_path)
    logger.info(f"📊 HTML report created: {report3_path}")


# Main processing
print("Processing CSVs...")

for file in os.listdir(INPUT_DIR):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(INPUT_DIR, file)
    log_path = os.path.join(LOG_DIR, file.replace(".csv", "_log.txt"))
    logger = setup_logger(log_path)

    logger.info(f"=== Processing started for {file} ===")

    try:
        df = pd.read_csv(path, sep=';', decimal='.', low_memory=False)
    except Exception as e:
        logger.error(f"[ERROR] Failed to read {file}: {e}")
        continue

    if 'Left' not in df.columns or 'Right' not in df.columns:
        logger.warning(f"[ERROR] Skipped {file}: missing 'Left' or 'Right' columns.")
        continue

    # Convert to numeric safely and enforce float dtype
    df['Left'] = pd.to_numeric(df['Left'], errors='coerce').astype(float)
    df['Right'] = pd.to_numeric(df['Right'], errors='coerce').astype(float)

    # Compute global max for NaN replacement
    all_values = pd.concat([df['Left'], df['Right']])
    max_val = all_values.dropna().max()
    if pd.isna(max_val):
        logger.warning(f"[ERROR] No valid numeric data in {file}, skipping.")
        continue

    replacements_count = 0

    # === Cleaning loop ===
    for col in ['Left', 'Right']:
        series = df[col]
        for i, val in series.items():
            if pd.isna(val):
                df.at[i, col] = max_val
                replacements_count += 1
                logger.info(f"{col}[{i}] empty -> replaced with max ({max_val}).")
                continue

            if val <= 20:
                prev_val = find_valid_neighbor(series, i, -1)
                next_val = find_valid_neighbor(series, i, +1)

                if prev_val is not None and next_val is not None:
                    new_val = (prev_val + next_val) / 2
                    reason = f"avg({prev_val:.2f},{next_val:.2f})"
                elif prev_val is not None:
                    new_val = prev_val
                    reason = f"prev({prev_val:.2f})"
                elif next_val is not None:
                    new_val = next_val
                    reason = f"next({next_val:.2f})"
                else:
                    logger.warning(f"{col}[{i}]={val} (≤20) -> no valid neighbors")
                    continue

                df.at[i, col] = new_val
                replacements_count += 1
                logger.info(f"{col}[{i}]={val} (≤20) -> replaced with {reason} = {new_val:.2f}.")

    # Feature calculation
    df['Total_Power2'] = (df['Left'] + df['Right']) ** 2
    df['Total_Power3'] = (df['Left'] + df['Right']) ** 3

    # Drop unnecessary columns
    cols_to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        logger.info(f"Dropped columns: {', '.join(cols_to_drop)}")

    # Save cleaned CSV
    out_path = os.path.join(OUTPUT_DIR, file)
    try:
        df.to_csv(out_path, sep=';', index=False)
        logger.info(f"[DONE] Saved cleaned CSV: {file} ({replacements_count} replacements).")
    except Exception as e:
        logger.error(f"[ERROR] Failed to save {file}: {e}")
        continue

    # Create HTML reports
    try:
        generate_html_reports(df, file, REPORT_DIR, logger)
    except Exception as e:
        logger.error(f"[ERROR] Failed to generate HTML reports for {file}: {e}")

    logger.info(f"Finished processing {file}\n")

print("All CSVs processed")
