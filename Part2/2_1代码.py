import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

# ============================================================
# CONFIG
# ============================================================
INPUT_FILE = r"../Part1/vote_estimates_per_week_MONTE_CARLO.csv"

# Weights
# Rank method: integrate ranks (smaller is better)
RANK_W_JUDGE = 0.5
RANK_W_FAN   = 0.5

# Percent method: integrate shares (larger is better)
PCT_W_JUDGE = 0.5
PCT_W_FAN   = 0.5

# Sensitivity (lightweight by default; set RUN_SENSITIVITY=False if you want speed)
RUN_SENSITIVITY = True
RANDOM_SEED = 42

# Recommended lightweight setting (fast enough for most laptops)
# (Scale on a share will NOT change anything after renormalization, so keep it 1.0)
SCALE_FACTORS       = [1.0]
RANDOM_NOISE_LEVELS = [0.0, 0.02, 0.05]
N_MONTE = 20  # increase if you want smoother estimates (slower)

# Plot style (English labels required)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# UTILITIES
# ============================================================
def safe_rank(series: pd.Series, ascending: bool = False) -> pd.Series:
    """
    Return ranks with ties handled by average method.
    Rank 1 = best.
    If ascending=False, larger values are better (e.g., judge_total, vote_share_hat).
    """
    return series.rank(ascending=ascending, method="average")

def normalize_to_share(x, eps: float = 1e-12) -> np.ndarray:
    """
    Normalize a nonnegative vector to sum to 1.
    If sum is ~0, return uniform shares to avoid NaN/div-by-zero.
    """
    x = np.clip(np.array(x, dtype=float), 0.0, None)
    s = x.sum()
    if s < eps:
        return np.ones_like(x) / len(x)
    return x / s

def ensure_week_share(df_week: pd.DataFrame, col_share: str) -> pd.DataFrame:
    """
    Ensure shares are valid per week (nonnegative, sum=1).
    """
    df_week = df_week.copy()
    df_week[col_share] = normalize_to_share(df_week[col_share].values)
    return df_week

def mad(a, b) -> float:
    """
    Mean absolute deviation between two rank arrays (always defined if arrays exist).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.mean(np.abs(a - b)))

def kendall_tau_b(a, b) -> float:
    """
    Kendall tau-b handles ties better than Spearman.
    If degenerate -> nan, return 0.0.
    """
    tau, _ = kendalltau(a, b, variant="b")
    if np.isnan(tau):
        return 0.0
    return float(tau)


# ============================================================
# ENGINES
# ============================================================
def run_rank_method(df_week: pd.DataFrame):
    """
    Rank method:
    - judge_total -> judge_rank (1 best)
    - vote_share_hat -> fan_rank (1 best)
    - integrated_rank_score = wj*judge_rank + wf*fan_rank (smaller is better)
    - integrated_rank = rank(integrated_rank_score) (1 best)
    - eliminated = worst integrated_rank (largest)
    """
    df = df_week.copy()
    df["judge_rank"] = safe_rank(df["judge_total"], ascending=False)
    df["fan_rank"]   = safe_rank(df["vote_share_hat"], ascending=False)

    df["integrated_rank_score"] = RANK_W_JUDGE * df["judge_rank"] + RANK_W_FAN * df["fan_rank"]

    # smaller score is better => to get rank 1 as best, rank ascending=True
    df["integrated_rank"] = df["integrated_rank_score"].rank(ascending=True, method="average")

    worst_idx = df["integrated_rank"].idxmax()
    eliminated_name = df.loc[worst_idx, "celebrity_name"]
    return df, eliminated_name

def run_percent_method(df_week: pd.DataFrame):
    """
    Percent method:
    - judge_total -> judge_share (sum=1)
    - vote_share_hat -> fan_share (renormalize to sum=1)
    - integrated_score = wj*judge_share + wf*fan_share (larger is better)
    - integrated_rank = rank(integrated_score) (1 best)
    - eliminated = worst integrated_rank (largest)
    """
    df = df_week.copy()

    df["judge_share"] = normalize_to_share(df["judge_total"].values)
    df = ensure_week_share(df, "vote_share_hat")
    df["fan_share"] = df["vote_share_hat"]

    df["integrated_score"] = PCT_W_JUDGE * df["judge_share"] + PCT_W_FAN * df["fan_share"]
    df["integrated_rank"]  = df["integrated_score"].rank(ascending=False, method="average")

    worst_idx = df["integrated_rank"].idxmax()
    eliminated_name = df.loc[worst_idx, "celebrity_name"]
    return df, eliminated_name


# ============================================================
# WEEKLY COMPARISON
# ============================================================
def build_weekly_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (season, week, mode): run both methods, compute:
    - elimination match
    - rank gap between two integrated rankings
    - audience-leaning metrics:
        MAD_to_fans, MAD_to_judges
        BiasScore = MAD_to_judges - MAD_to_fans  (>0 => closer to audience)
    """
    rows = []
    group_keys = ["season", "week", "mode"]

    for (s, w, m), g in df.groupby(group_keys):
        g = g.copy()
        g = g.dropna(subset=["celebrity_name", "judge_total", "vote_share_hat"])
        if len(g) < 3:
            continue

        g = ensure_week_share(g, "vote_share_hat")

        rank_df, rank_elim = run_rank_method(g)
        pct_df,  pct_elim  = run_percent_method(g)

        fan_rank   = safe_rank(g["vote_share_hat"], ascending=False).values
        judge_rank = safe_rank(g["judge_total"], ascending=False).values

        rank_integrated = rank_df["integrated_rank"].values
        pct_integrated  = pct_df["integrated_rank"].values

        rank_mad_fan   = mad(rank_integrated, fan_rank)
        rank_mad_judge = mad(rank_integrated, judge_rank)
        pct_mad_fan    = mad(pct_integrated, fan_rank)
        pct_mad_judge  = mad(pct_integrated, judge_rank)

        rank_bias = rank_mad_judge - rank_mad_fan
        pct_bias  = pct_mad_judge  - pct_mad_fan

        rank_tau_fan   = kendall_tau_b(rank_integrated, fan_rank)
        rank_tau_judge = kendall_tau_b(rank_integrated, judge_rank)
        pct_tau_fan    = kendall_tau_b(pct_integrated, fan_rank)
        pct_tau_judge  = kendall_tau_b(pct_integrated, judge_rank)

        avg_rank_gap = mad(rank_integrated, pct_integrated)

        rows.append({
            "season": int(s), "week": int(w), "mode": m,
            "n_contestants": len(g),

            "rank_eliminated": rank_elim,
            "percent_eliminated": pct_elim,
            "elimination_match": int(rank_elim == pct_elim),

            "avg_rank_gap_rank_vs_percent": avg_rank_gap,

            "rank_MAD_to_fans": rank_mad_fan,
            "rank_MAD_to_judges": rank_mad_judge,
            "rank_bias_score": rank_bias,
            "rank_tau_to_fans": rank_tau_fan,
            "rank_tau_to_judges": rank_tau_judge,

            "percent_MAD_to_fans": pct_mad_fan,
            "percent_MAD_to_judges": pct_mad_judge,
            "percent_bias_score": pct_bias,
            "percent_tau_to_fans": pct_tau_fan,
            "percent_tau_to_judges": pct_tau_judge,
        })

    weekly = pd.DataFrame(rows).sort_values(["season", "week", "mode"]).reset_index(drop=True)
    return weekly


# ============================================================
# SEASON SUMMARY + TOP DIFF WEEKS
# ============================================================
def build_season_summary(weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Season-level:
    - elimination_match_rate: mean(elimination_match)
      (Match Rate close to 1 means the two methods often eliminate the same person.)
    - diff_week_rate: 1 - match_rate
    - average bias scores and gaps
    """
    if weekly.empty:
        return weekly

    g = weekly.groupby("season").agg(
        weeks=("week", "count"),
        elimination_match_rate=("elimination_match", "mean"),
        diff_week_rate=("elimination_match", lambda x: 1.0 - float(np.mean(x))),

        rank_bias_avg=("rank_bias_score", "mean"),
        percent_bias_avg=("percent_bias_score", "mean"),

        rank_MAD_fans_avg=("rank_MAD_to_fans", "mean"),
        percent_MAD_fans_avg=("percent_MAD_to_fans", "mean"),

        avg_rank_gap_avg=("avg_rank_gap_rank_vs_percent", "mean"),
    ).reset_index()

    g["more_audience_leaning"] = np.where(
        g["rank_bias_avg"] > g["percent_bias_avg"],
        "RankMethod",
        "PercentMethod"
    )
    return g

def top_diff_weeks(weekly: pd.DataFrame, topk: int = 20) -> pd.DataFrame:
    """
    Select the most different weeks by avg_rank_gap_rank_vs_percent.
    """
    if weekly.empty:
        return weekly

    cols = [
        "season", "week", "mode", "n_contestants",
        "rank_eliminated", "percent_eliminated", "elimination_match",
        "avg_rank_gap_rank_vs_percent",
        "rank_bias_score", "percent_bias_score",
        "rank_MAD_to_fans", "percent_MAD_to_fans"
    ]
    out = weekly[cols].sort_values("avg_rank_gap_rank_vs_percent", ascending=False).head(topk)
    return out


# ============================================================
# SENSITIVITY (LIGHT)
# ============================================================
def sensitivity_analysis(df: pd.DataFrame, weekly_base: pd.DataFrame) -> pd.DataFrame:
    """
    Add relative noise to vote_share_hat and re-run both engines.
    Flip rate = how often the eliminated name changes vs base for each week group.
    """
    if weekly_base.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(RANDOM_SEED)

    base_map = {}
    for _, r in weekly_base.iterrows():
        key = (int(r["season"]), int(r["week"]), r["mode"])
        base_map[key] = (r["rank_eliminated"], r["percent_eliminated"])

    grouped = list(df.groupby(["season", "week", "mode"]))
    records = []

    for scale in SCALE_FACTORS:
        for noise in RANDOM_NOISE_LEVELS:
            flips_rank = 0
            flips_pct  = 0
            total_week_trials = 0  # count of (week group) * N_MONTE

            t0 = time.time()
            for _ in range(N_MONTE):
                for (s, w, m), g in grouped:
                    s, w = int(s), int(w)
                    key = (s, w, m)
                    if key not in base_map:
                        continue

                    g = g.copy()
                    g = g.dropna(subset=["celebrity_name", "judge_total", "vote_share_hat"])
                    if len(g) < 3:
                        continue

                    g = ensure_week_share(g, "vote_share_hat")

                    v = g["vote_share_hat"].values * scale
                    if noise > 0:
                        eps = rng.normal(0.0, noise, size=len(v))
                        v = v * (1.0 + eps)

                    v = normalize_to_share(v)
                    g["vote_share_hat"] = v

                    _, elim_rank = run_rank_method(g)
                    _, elim_pct  = run_percent_method(g)

                    base_rank, base_pct = base_map[key]
                    flips_rank += int(elim_rank != base_rank)
                    flips_pct  += int(elim_pct  != base_pct)
                    total_week_trials += 1

            if total_week_trials == 0:
                continue

            records.append({
                "scale": float(scale),
                "noise_level": float(noise),
                "rank_flip_rate": flips_rank / total_week_trials,
                "percent_flip_rate": flips_pct / total_week_trials,
                "more_sensitive_to_votes": "RankMethod" if flips_rank > flips_pct else "PercentMethod",
                "elapsed_sec": time.time() - t0
            })

    return pd.DataFrame(records)


# ============================================================
# PLOTS (PAPER-FRIENDLY)
# ============================================================
def plot_season_trends(season_summary: pd.DataFrame):
    if season_summary.empty:
        return

    # Fig A: match rate (zoom y-axis near the top if it is close to 1)
    plt.figure(figsize=(12, 4))
    plt.plot(season_summary["season"], season_summary["elimination_match_rate"], marker="o")
    plt.axhline(1.0, linestyle="--", linewidth=1)
    ymin = max(0.0, float(season_summary["elimination_match_rate"].min()) - 0.05)
    plt.ylim(ymin, 1.01)
    plt.xlim(int(season_summary["season"].min()), int(season_summary["season"].max()))
    plt.title("Elimination Match Rate by Season (Rank vs Percent)")
    plt.xlabel("Season")
    plt.ylabel("Match Rate")
    plt.tight_layout()
    plt.savefig("Trend_Elimination_Match_Rate.png", dpi=300)
    plt.close()

    # Fig B: difference rate (often more visually informative)
    diff_rate = 1.0 - season_summary["elimination_match_rate"]
    plt.figure(figsize=(12, 4))
    plt.plot(season_summary["season"], diff_rate, marker="o")
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.ylim(0.0, float(diff_rate.max()) + 0.03)
    plt.xlim(int(season_summary["season"].min()), int(season_summary["season"].max()))
    plt.title("Elimination Difference Rate by Season (1 - Match Rate)")
    plt.xlabel("Season")
    plt.ylabel("Difference Rate")
    plt.tight_layout()
    plt.savefig("Trend_Elimination_Diff_Rate.png", dpi=300)
    plt.close()

    # Fig C: BiasScore (main evidence for audience-leaning)
    plt.figure(figsize=(12, 4))
    plt.plot(season_summary["season"], season_summary["rank_bias_avg"], marker="o", label="RankMethod BiasScore")
    plt.plot(season_summary["season"], season_summary["percent_bias_avg"], marker="o", label="PercentMethod BiasScore")
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xlim(int(season_summary["season"].min()), int(season_summary["season"].max()))
    plt.title("Audience-Leaning BiasScore by Season (MAD_to_judges - MAD_to_fans)")
    plt.xlabel("Season")
    plt.ylabel("BiasScore (>0 => closer to audience)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Trend_BiasScore_By_Season.png", dpi=300)
    plt.close()

def plot_sensitivity_curve(sens: pd.DataFrame):
    """
    Paper-friendly plot: noise level vs flip rate, scale fixed at 1.0.
    """
    if sens is None or sens.empty:
        return

    sens_1 = sens[np.isclose(sens["scale"], 1.0)].sort_values("noise_level")
    if sens_1.empty:
        return

    plt.figure(figsize=(10, 4))
    plt.plot(sens_1["noise_level"], sens_1["rank_flip_rate"], marker="o", label="RankMethod")
    plt.plot(sens_1["noise_level"], sens_1["percent_flip_rate"], marker="o", label="PercentMethod")
    plt.title("Sensitivity to Vote Perturbation (scale=1.0)")
    plt.xlabel("Noise Level (relative)")
    plt.ylabel("Elimination Flip Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Trend_Sensitivity_Noise.png", dpi=300)
    plt.close()


# ============================================================
# MAIN
# ============================================================
def main():
    print("=== Running Rank vs Percent Comparison Pipeline ===")
    print("CWD:", os.getcwd())

    df = pd.read_csv(INPUT_FILE)

    needed = {"season", "week", "celebrity_name", "judge_total", "vote_share_hat"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Input missing columns: {missing}")

    # If no mode, create a default mode to keep grouping consistent
    if "mode" not in df.columns:
        df["mode"] = "default"

    # Type cleanup
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df["week"]   = pd.to_numeric(df["week"], errors="coerce")
    df["judge_total"] = pd.to_numeric(df["judge_total"], errors="coerce")
    df["vote_share_hat"] = pd.to_numeric(df["vote_share_hat"], errors="coerce")

    df = df.dropna(subset=["season", "week", "celebrity_name", "judge_total", "vote_share_hat"]).copy()
    df["season"] = df["season"].astype(int)
    df["week"]   = df["week"].astype(int)

    # 1) weekly comparison
    weekly = build_weekly_comparison_table(df)
    weekly.to_csv("Weekly_Comparison_Table.csv", index=False)
    print("Saved: Weekly_Comparison_Table.csv  (rows:", len(weekly), ")")

    # 2) season summary
    season_sum = build_season_summary(weekly)
    season_sum.to_csv("Season_Summary_Table.csv", index=False)
    print("Saved: Season_Summary_Table.csv    (rows:", len(season_sum), ")")

    # 3) top diff weeks
    topdiff = top_diff_weeks(weekly, topk=20)
    topdiff.to_csv("Top_Diff_Weeks.csv", index=False)
    print("Saved: Top_Diff_Weeks.csv          (rows:", len(topdiff), ")")

    # 4) sensitivity (optional)
    sens = pd.DataFrame()
    if RUN_SENSITIVITY:
        print("Starting sensitivity analysis (lightweight)...")
        sens = sensitivity_analysis(df, weekly)
        sens.to_csv("Sensitivity_Summary.csv", index=False)
        print("Saved: Sensitivity_Summary.csv     (rows:", len(sens), ")")
        print("Finished sensitivity analysis.")
    else:
        print("Sensitivity analysis skipped (RUN_SENSITIVITY=False).")

    # 5) plots
    plot_season_trends(season_sum)
    print("Saved: Trend_Elimination_Match_Rate.png")
    print("Saved: Trend_Elimination_Diff_Rate.png")
    print("Saved: Trend_BiasScore_By_Season.png")

    if RUN_SENSITIVITY and not sens.empty:
        plot_sensitivity_curve(sens)
        print("Saved: Trend_Sensitivity_Noise.png")

    # 6) overall conclusion
    if not season_sum.empty:
        overall_rank = float(season_sum["rank_bias_avg"].mean())
        overall_pct  = float(season_sum["percent_bias_avg"].mean())
        more = "RankMethod" if overall_rank > overall_pct else "PercentMethod"

        print("\n=== Overall Conclusion (mean across seasons) ===")
        print(f"Mean BiasScore RankMethod    = {overall_rank:.6f}")
        print(f"Mean BiasScore PercentMethod = {overall_pct:.6f}")
        print(f"More audience-leaning method = {more}")
        print("Note: vote_share_hat is an estimated audience vote share proxy.")

    # 7) show output files
    files = sorted([f for f in os.listdir() if f.endswith(".csv") or f.endswith(".png")])
    print("\n=== Files in output directory (csv/png) ===")
    for f in files:
        print(" -", f)

    print("\nDone.")


if __name__ == "__main__":
    main()
