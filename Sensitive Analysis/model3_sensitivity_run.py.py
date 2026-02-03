# model3_sensitivity_run.py
# One-click sensitivity analysis (Thonny friendly, no CLI, no hard-coded paths)

import os
import importlib.util
from dataclasses import asdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk
from tkinter.filedialog import askopenfilename

NOISE_TRIALS = 60          # You can change to 120 for more stable results (slower)
DEFAULT_NOISE_SIGMA = 0.02 # Same as your paper


def pick_file(title, filetypes):
    """Open a file dialog and return selected file path."""
    root = Tk()
    root.withdraw()
    path = askopenfilename(title=title, filetypes=filetypes)
    root.destroy()
    if not path:
        raise RuntimeError(f"No file selected for: {title}")
    return path


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_engine(engine_path):
    """Load run_offline_replay.py dynamically."""
    spec = importlib.util.spec_from_file_location("offline_engine", engine_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def lineplot(df, x, y, title, xlabel, ylabel, outpath):
    plt.figure(figsize=(8.4, 4.6))
    g = df.groupby(x, as_index=False)[y].mean().sort_values(x)
    plt.plot(g[x], g[y], marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def build_baseline_scheme(engine):
    # Baseline parameters for Scheme C (match your paper’s description)
    return engine.SchemeConfig(
        name="C (Adaptive Hybrid)",
        method="percent",
        wF_early=0.65, wF_late=0.35,
        vote_gamma_early=1.0, vote_gamma_late=0.8,
        vote_cap=0.30,
        judges_save=True,
        save_trigger="threshold",
        margin_thresh=0.005,
        divergence_thresh=6
    )


def run_one(engine, df, seasons, cfg, noise_sigma):
    return engine.compute_metrics(
        df, seasons, cfg,
        noise_sigma=float(noise_sigma),
        noise_trials=int(NOISE_TRIALS),
        seed=2026
    )


def main():
    print("Select your files...")
    # 替换为你的实际路径
    data_path = r"../Part1/vote_estimates_per_week_MONTE_CARLO.csv"
    engine_path = r"../Part4/run_offline_replay.py"

    # 验证文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    if not os.path.exists(engine_path):
        raise FileNotFoundError(f"引擎文件不存在: {engine_path}")
    #data_path = pick_file(
    #    "Select vote_estimates_per_week_MONTE_CARLO.csv",
    #    [("CSV files", "*.csv"), ("All files", "*.*")]
    #)

    #engine_path = pick_file(
    #    "Select run_offline_replay.py",
    #    [("Python files", "*.py"), ("All files", "*.*")]
    #)

    outdir = os.path.join(os.path.dirname(data_path), "outputs_sensitivity")
    ensure_dir(outdir)

    print("Loading engine:", engine_path)
    engine = load_engine(engine_path)

    print("Loading data:", data_path)
    df = pd.read_csv(data_path)

    # ---- Adjust these column names if your CSV differs ----
    required_cols = {
        "season", "week", "celebrity_name",
        "judge_total", "vote_share_hat",
        "is_eliminated_observed"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            "Your CSV columns do not match expected format.\n"
            f"Missing: {missing}\n"
            f"Found columns: {list(df.columns)}\n\n"
            "If your column names differ, tell me the column list and I will adapt the script."
        )

    df["season"] = df["season"].astype(int)
    df["week"] = df["week"].astype(int)
    seasons = sorted(df["season"].unique().tolist())

    baseline = build_baseline_scheme(engine)

    scans = {
        # Vote smoothing (gamma < 1 suppresses extremes)
        "vote_gamma_late": [0.6, 0.7, 0.8, 0.9, 1.0],
        # Vote cap
        "vote_cap": [0.40, 0.35, 0.30, 0.25, 0.20],
        # Dynamic fan weight
        "wF_early": [0.55, 0.60, 0.65, 0.70, 0.75],
        # Save trigger thresholds
        "margin_thresh": [0.0, 0.002, 0.005, 0.01],
        "divergence_thresh": [4, 5, 6, 7, 8],
        # Input perturbation scale
        "noise_sigma": [0.00, 0.01, 0.02, 0.03]
    }

    rows = []

    print("\nRunning baseline...")
    base_metrics = run_one(engine, df, seasons, baseline, noise_sigma=DEFAULT_NOISE_SIGMA)
    rows.append({
        "mode": "baseline",
        "param": "none",
        "value": "baseline",
        **{f"metric_{k}": v for k, v in base_metrics.items()}
    })

    print("\nRunning OFAT scans...")
    for param, values in scans.items():
        for v in values:
            cfg = build_baseline_scheme(engine)
            noise_sigma = DEFAULT_NOISE_SIGMA

            if param == "noise_sigma":
                noise_sigma = float(v)
            else:
                setattr(cfg, param, v)

            # Clamp weights to [0, 1]
            cfg.wF_early = float(np.clip(cfg.wF_early, 0.0, 1.0))
            cfg.wF_late  = float(np.clip(cfg.wF_late,  0.0, 1.0))

            metrics = run_one(engine, df, seasons, cfg, noise_sigma=noise_sigma)

            rows.append({
                "mode": "OFAT",
                "param": param,
                "value": v,
                **{f"metric_{k}": val for k, val in metrics.items()}
            })

            print(f"  done: {param} = {v}")

    results = pd.DataFrame(rows)
    out_csv = os.path.join(outdir, "model3_sensitivity_results.csv")
    results.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\nSaved table:", out_csv)

    # Plot a few key metrics (adapt names if your compute_metrics uses different keys)
    key_metrics = [
        "metric_audience_spearman",
        "metric_flip_rate_overall",
        "metric_flip_rate_controversial",
        "metric_judge_bottom_survival_rate",
    ]

    for param in scans.keys():
        dfp = results[(results["mode"] == "OFAT") & (results["param"] == param)].copy()
        if dfp.empty:
            continue

        # ensure x numeric
        dfp["value_num"] = pd.to_numeric(dfp["value"], errors="coerce")
        dfp = dfp.dropna(subset=["value_num"])

        for m in key_metrics:
            if m not in dfp.columns:
                continue
            out_png = os.path.join(outdir, f"sens_{param}_{m.replace('metric_','')}.png")
            lineplot(
                dfp.rename(columns={"value_num": "x"}),
                x="x",
                y=m,
                title=f"Sensitivity: {m.replace('metric_','').replace('_',' ').title()} vs {param}",
                xlabel=param,
                ylabel=m.replace("metric_", "").replace("_", " ").title(),
                outpath=out_png
            )

    print("\nAll done! Outputs are in:", outdir)
    print("You can directly use the CSV + PNG figures in your paper.")


if __name__ == "__main__":
    main()
