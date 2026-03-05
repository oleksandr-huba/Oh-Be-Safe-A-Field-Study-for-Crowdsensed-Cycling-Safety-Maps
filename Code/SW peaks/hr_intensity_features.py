import os
import sys
import traceback
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio


# Config
INPUT_DIR = r"D:\summer-of-research\Experiments\01. OBS Experiment\10. Processed data\Smartwatch"
OUTPUT_DIR = r"D:\summer-of-research\STAI safety score\SW peaks\assets\csv"
HTML_DIR = r"D:\summer-of-research\STAI safety score\SW peaks\assets\html"
LOG_DIR = r"D:\summer-of-research\STAI safety score\SW peaks\assets\logs"


# Window durations to process
WINDOWS = [5, 10, 15]


def ensure_dirs(*paths: str):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def log_message(log_path: str, message: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def read_hr_csv(path: str, log_path: str) -> pd.DataFrame:
    """Read HR CSV with semicolon delimiter and parse Timestamp + HR."""
    try:
        df = pd.read_csv(path, sep=";", dtype=str, engine="python")
        df.columns = [c.strip() for c in df.columns]
    except Exception as e:
        log_message(log_path, f"[ERROR] Failed to read {path}: {e}")
        raise

    if "Timestamp" not in df.columns or "HR (bpm)" not in df.columns:
        raise ValueError("Missing required columns: 'Timestamp' or 'HR (bpm)'")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
    df["HR (bpm)"] = pd.to_numeric(df["HR (bpm)"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    log_message(log_path, f"[INFO] Loaded {len(df)} rows from {Path(path).name}")
    return df


def compute_window_stats(
    df: pd.DataFrame, window_s: int, log_path: str
) -> pd.DataFrame:
    """Compute HR window stats for given duration."""
    if df.empty:
        log_message(log_path, f"[WARN] Empty dataframe — skipped ({window_s}s).")
        return pd.DataFrame(
            columns=[
                "window_start",
                "window_end",
                "max_bpm",
                "min_bpm",
                "diff_power2",
                "diff_power3",
            ]
        )

    hr_col = "HR (bpm)"
    s = df.set_index("Timestamp")[hr_col]
    rule = f"{window_s}s"  # lowercase to avoid FutureWarning
    agg = s.resample(rule, origin="start_day", label="right", closed="right").agg(
        ["max", "min"]
    )
    agg = agg.dropna(how="any")

    if agg.empty:
        log_message(log_path, f"[WARN] No valid windows found ({window_s}s).")
        return pd.DataFrame(
            columns=[
                "window_start",
                "window_end",
                "max_bpm",
                "min_bpm",
                "diff_power2",
                "diff_power3",
            ]
        )

    diff = (agg["max"] - agg["min"]).astype(float)
    window_end = agg.index
    window_start = window_end - timedelta(seconds=window_s)

    out_df = pd.DataFrame(
        {
            "window_start": window_start,
            "window_end": window_end,
            "max_bpm": agg["max"].astype(float),
            "min_bpm": agg["min"].astype(float),
            "diff_power2": diff**2,
            "diff_power3": diff**3,
        }
    ).reset_index(drop=True)

    log_message(log_path, f"[INFO] Computed {len(out_df)} windows ({window_s}s).")
    return out_df


def save_csv(out_df: pd.DataFrame, out_path: str, log_path: str):
    out_df.to_csv(out_path, index=False, sep=";", date_format="%d-%m-%Y %H:%M:%S")
    log_message(log_path, f"[INFO] Saved CSV: {out_path}")


def build_title_with_date(base_title: str, dt_series: pd.Series) -> str:
    dt = pd.to_datetime(dt_series.dropna().iloc[0])
    return f"{base_title} — {dt.strftime('%d-%m-%Y')}"


def plot_html(
    out_df: pd.DataFrame, y_col: str, chart_title: str, html_path: str, log_path: str
):
    """Generate chart with hover text showing start & end of window."""
    if out_df.empty:
        log_message(log_path, f"[WARN] Empty dataset for {y_col}, chart skipped.")
        return

    color = "#C8A2C8" if y_col == "diff_power3" else "#1f77b4"
    hover_texts = [
        f"Start: {s.strftime('%H:%M:%S')}<br>End: {e.strftime('%H:%M:%S')}<br>{y_col}: {v:.2f}"
        for s, e, v in zip(out_df["window_start"], out_df["window_end"], out_df[y_col])
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=out_df["window_end"],
            y=out_df[y_col],
            mode="lines+markers",
            marker=dict(color=color),
            line=dict(color=color),
            hoverinfo="text",
            hovertext=hover_texts,
            name=y_col,
        )
    )

    title_with_date = build_title_with_date(chart_title, out_df["window_end"])
    fig.update_layout(
        title=title_with_date,
        xaxis_title="Time (HH:MM:SS)",
        yaxis_title=y_col,
        showlegend=False,
        margin=dict(l=60, r=30, t=60, b=60),
    )
    fig.update_xaxes(tickformat="%H:%M:%S")

    pio.write_html(fig, file=html_path, include_plotlyjs="cdn", full_html=True)
    log_message(log_path, f"[INFO] Saved chart: {Path(html_path).name}")


def process_file(in_path: str):
    """Main per-file processing for all window durations."""
    fname = Path(in_path).name
    stem = Path(in_path).stem
    log_path = os.path.join(LOG_DIR, f"{stem}.log")

    log_message(log_path, f"=== Processing {fname} ===")

    try:
        df = read_hr_csv(in_path, log_path)

        for window_s in WINDOWS:
            log_message(log_path, f"[INFO] Starting window = {window_s}s")

            out_df = compute_window_stats(df, window_s, log_path)

            # Bundle subfolders
            csv_subdir = os.path.join(OUTPUT_DIR, f"{window_s}s")
            html_subdir = os.path.join(HTML_DIR, f"{window_s}s")
            ensure_dirs(csv_subdir, html_subdir)

            out_csv = os.path.join(csv_subdir, f"{stem}_{window_s}s_features.csv")
            html_power2 = os.path.join(html_subdir, f"{stem}_{window_s}s_power2.html")
            html_power3 = os.path.join(html_subdir, f"{stem}_{window_s}s_power3.html")

            save_csv(out_df, out_csv, log_path)
            plot_html(
                out_df,
                "diff_power2",
                f"HR Δ² per {window_s}s window",
                html_power2,
                log_path,
            )
            plot_html(
                out_df,
                "diff_power3",
                f"HR Δ³ per {window_s}s window",
                html_power3,
                log_path,
            )

        log_message(log_path, f"[SUCCESS] Completed {fname}")
        print(f"[OK] {fname}")

    except Exception as e:
        log_message(log_path, f"[ERROR] {e}")
        traceback.print_exc()


def main():
    ensure_dirs(OUTPUT_DIR, HTML_DIR, LOG_DIR)
    for w in WINDOWS:
        ensure_dirs(os.path.join(OUTPUT_DIR, f"{w}s"), os.path.join(HTML_DIR, f"{w}s"))

    in_dir = Path(INPUT_DIR)
    if not in_dir.exists():
        print(f"[FATAL] Input folder does not exist: {INPUT_DIR}")
        sys.exit(1)

    files = sorted(in_dir.glob("*.csv"))
    if not files:
        print(f"[WARN] No CSV files found in {INPUT_DIR}")
        return

    for f in files:
        process_file(str(f))


if __name__ == "__main__":
    main()
