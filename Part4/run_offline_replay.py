# run_offline_replay.py
# -*- coding: utf-8 -*-
"""
Offline replay simulator for MCM C question (weekly elimination system).
Input: a CSV file that contains per-season, per-week judge_total and vote_share_hat (estimated vote share).
Output:
- season replay results (elimination path, final ranking)
- fairness/entertainment metrics for schemes A/B/C
- plots and CSV tables in ./outputs

Usage:
  python run_offline_replay.py --data vote_estimates_per_week_MONTE_CARLO.csv
Optional:
  python run_offline_replay.py --data vote_estimates_per_week_MONTE_CARLO.csv --noise_sigma 0.02 --noise_trials 100
"""

import os
import argparse
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib.pyplot as plt


# -----------------------------
# Configurable scoring engine
# -----------------------------
@dataclass
class SchemeConfig:
    name: str
    method: str  # 'rank' or 'percent'

    # dynamic fan weight wF(t): linear interpolation early->late
    wF_early: float = 0.5
    wF_late: float = 0.5

    # vote smoothing (power transform): gamma(t) early->late
    # gamma < 1 compress extremes; gamma > 1 amplifies extremes
    vote_gamma_early: float = 1.0
    vote_gamma_late: float = 1.0

    # hard cap on vote share (after normalization), then renormalize
    vote_cap: float | None = None

    # Judges' Save option
    judges_save: bool = False
    save_trigger: str = "threshold"  # 'always' or 'threshold'
    margin_thresh: float = 0.005     # trigger if bottom2 vote margin <= this
    divergence_thresh: int = 6       # trigger if bottom2 judge-fan rank divergence >= this


def weight_by_week(week_idx: int, total_weeks: int, wF_early: float, wF_late: float) -> float:
    """Linear schedule wF(t)."""
    if total_weeks <= 1:
        return float(wF_late)
    t = (week_idx - 1) / (total_weeks - 1)
    return float(wF_early * (1 - t) + wF_late * t)


def gamma_by_week(week_idx: int, total_weeks: int, g_early: float, g_late: float) -> float:
    """Linear schedule gamma(t)."""
    if total_weeks <= 1:
        return float(g_late)
    t = (week_idx - 1) / (total_weeks - 1)
    return float(g_early * (1 - t) + g_late * t)


def adjust_votes(votes: np.ndarray, gamma: float = 1.0, cap: float | None = None) -> np.ndarray:
    """Normalize + optional cap + optional power smoothing, then renormalize."""
    v = np.array(votes, dtype=float)
    v = np.clip(v, 1e-12, None)
    v = v / v.sum()

    if cap is not None:
        v = np.minimum(v, cap)
        v = v / v.sum()

    if gamma != 1.0:
        v = v ** gamma
        v = v / v.sum()

    return v


def compute_ranks_desc(values: np.ndarray) -> np.ndarray:
    """Rank 1 is best (largest value)."""
    return rankdata(-np.array(values, dtype=float), method="average")


def eliminate_one(judge_total: np.ndarray, vote_share: np.ndarray, cfg: SchemeConfig,
                  week_idx: int, total_weeks: int):
    """
    Return:
      elim_idx: index in current active list to eliminate (before judges-save)
      bottom2_idx: list of two indices considered bottom-2 (for save)
      meta: dict for later save trigger checks
    """
    jt = np.array(judge_total, dtype=float)
    vs = np.array(vote_share, dtype=float)
    vs = np.clip(vs, 1e-12, None)
    vs = vs / vs.sum()

    if cfg.method == "rank":
        rj = compute_ranks_desc(jt)
        rf = compute_ranks_desc(vs)
        total_rank = rj + rf
        worst_idx = int(np.argmax(total_rank))
        bottom2_idx = list(np.argsort(total_rank)[-2:])
        meta = {"rj": rj, "rf": rf, "total_rank": total_rank}
        return worst_idx, bottom2_idx, meta

    # percent / share hybrid
    judge_share = jt / jt.sum()
    wF = weight_by_week(week_idx, total_weeks, cfg.wF_early, cfg.wF_late)
    wJ = 1.0 - wF
    gamma = gamma_by_week(week_idx, total_weeks, cfg.vote_gamma_early, cfg.vote_gamma_late)
    v_adj = adjust_votes(vs, gamma=gamma, cap=cfg.vote_cap)
    combined = wJ * judge_share + wF * v_adj

    bottom2_idx = list(np.argsort(combined)[:2])  # lowest two
    elim_idx = int(bottom2_idx[0])
    meta = {"judge_share": judge_share, "vote_adj": v_adj, "combined": combined,
            "wF": wF, "gamma": gamma}
    return elim_idx, bottom2_idx, meta


def apply_judges_save(elim_idx: int, bottom2_idx: list, judge_total: np.ndarray,
                      vote_share: np.ndarray, meta: dict, cfg: SchemeConfig):
    """If save triggers, eliminate the lower-judge-score one in bottom2."""
    if not cfg.judges_save:
        return int(elim_idx), False

    if cfg.save_trigger == "always":
        trigger = True
    else:
        # threshold trigger: small vote margin OR big judge-fan divergence
        v = meta.get("vote_adj", np.array(vote_share, dtype=float) / np.sum(vote_share))
        i, j = bottom2_idx
        margin = float(abs(v[i] - v[j]))

        rj = compute_ranks_desc(judge_total)
        rf = compute_ranks_desc(vote_share)
        div = int(max(abs(rj[i] - rf[i]), abs(rj[j] - rf[j])))

        trigger = (margin <= cfg.margin_thresh) or (div >= cfg.divergence_thresh)

    if not trigger:
        return int(elim_idx), False

    i, j = bottom2_idx
    chosen = i if judge_total[i] < judge_total[j] else j
    return int(chosen), True


# -----------------------------
# Data utilities & replay
# -----------------------------
def build_season_panel(df: pd.DataFrame, season: int):
    d = df[df["season"] == season].copy()
    weeks = sorted(d["week"].unique().tolist())
    contestants = sorted(d["celebrity_name"].unique().tolist())

    judge_mat = d.pivot_table(index="celebrity_name", columns="week",
                              values="judge_total", aggfunc="mean")
    vote_mat = d.pivot_table(index="celebrity_name", columns="week",
                             values="vote_share_hat", aggfunc="mean")

    elim_weeks = [w for w in weeks if d.loc[d["week"] == w, "is_eliminated_observed"].sum() > 0]
    return weeks, contestants, judge_mat, vote_mat, elim_weeks


def impute_scores(active, week, judge_mat, vote_mat,
                  week_mean_judge, base_judge, season_mean_base_judge, base_vote):
    """
    Robustly handle missing values:
    - missing judge_total: use week_mean * (contestant_mean / season_mean)
    - missing vote_share_hat: use contestant's average vote share
    """
    jt, vs = [], []
    for c in active:
        vj = judge_mat.at[c, week] if (c in judge_mat.index and week in judge_mat.columns) else np.nan
        vv = vote_mat.at[c, week] if (c in vote_mat.index and week in vote_mat.columns) else np.nan

        if np.isnan(vj):
            vj = week_mean_judge[week] * (base_judge[c] / season_mean_base_judge)

        if np.isnan(vv):
            vv = base_vote[c]

        jt.append(float(vj))
        vs.append(float(vv))

    vs = np.array(vs, dtype=float)
    vs = np.clip(vs, 1e-12, None)
    vs = vs / vs.sum()
    return np.array(jt, dtype=float), vs


def simulate_season(df: pd.DataFrame, season: int, cfg: SchemeConfig):
    weeks, contestants, judge_mat, vote_mat, elim_weeks = build_season_panel(df, season)

    base_judge = judge_mat.mean(axis=1, skipna=True).to_dict()
    base_vote = vote_mat.mean(axis=1, skipna=True).to_dict()
    season_mean_base_judge = float(np.nanmean(list(base_judge.values())))
    week_mean_judge = {w: float(np.nanmean(judge_mat[w].values)) for w in weeks}

    # initial active: those appearing in week1 vote table; else all
    week1 = weeks[0]
    active = [c for c in contestants if (c in vote_mat.index and week1 in vote_mat.columns and not np.isnan(vote_mat.at[c, week1]))]
    if len(active) == 0:
        active = contestants.copy()

    eliminations = []
    save_used = []
    total_weeks = max(elim_weeks) if elim_weeks else len(weeks)

    for w in weeks:
        jt, vs = impute_scores(active, w, judge_mat, vote_mat,
                               week_mean_judge, base_judge, season_mean_base_judge, base_vote)

        if (w in elim_weeks) and (len(active) > 1):
            elim_idx, bottom2, meta = eliminate_one(jt, vs, cfg, week_idx=w, total_weeks=total_weeks)
            elim_idx2, used = apply_judges_save(elim_idx, bottom2, jt, vs, meta, cfg)

            eliminations.append((w, active[elim_idx2], used))
            save_used.append(used)
            active = [c for i, c in enumerate(active) if i != elim_idx2]

    # final ranking among remaining (use last week info)
    final_week = weeks[-1]
    jt, vs = impute_scores(active, final_week, judge_mat, vote_mat,
                           week_mean_judge, base_judge, season_mean_base_judge, base_vote)

    if cfg.method == "rank":
        rj = compute_ranks_desc(jt)
        rf = compute_ranks_desc(vs)
        total_rank = rj + rf
        order = list(np.argsort(total_rank))  # smaller is better
    else:
        judge_share = jt / jt.sum()
        wF = weight_by_week(final_week, total_weeks, cfg.wF_early, cfg.wF_late)
        wJ = 1.0 - wF
        gamma = gamma_by_week(final_week, total_weeks, cfg.vote_gamma_early, cfg.vote_gamma_late)
        v_adj = adjust_votes(vs, gamma=gamma, cap=cfg.vote_cap)
        combined = wJ * judge_share + wF * v_adj
        order = list(np.argsort(-combined))

    final_ranking = [active[i] for i in order]

    return {
        "season": season,
        "eliminations": eliminations,       # list of (week, name, save_used)
        "final_ranking": final_ranking,     # best->worst among finalists
        "save_use_rate": float(np.mean(save_used)) if save_used else 0.0,
        "elim_weeks": elim_weeks,
    }


def placements_from_sim(res):
    """Convert elimination path + finalists into overall placement rank."""
    elim_order = [name for (_, name, _) in res["eliminations"]]          # early eliminated -> later eliminated
    finalists = res["final_ranking"]                                    # best->worst among remaining
    best_to_worst = finalists + elim_order[::-1]
    return {name: i + 1 for i, name in enumerate(best_to_worst)}


# -----------------------------
# Metrics
# -----------------------------
def compute_metrics(df: pd.DataFrame, seasons: list[int], cfg: SchemeConfig,
                    noise_sigma=0.02, noise_trials=80, seed=0):
    rng = np.random.default_rng(seed)

    flip = 0
    total = 0
    flip_cont = 0
    total_cont = 0

    surprise = 0
    weeks_total = 0

    judge_bottom_survival = 0
    judge_bottom_total = 0

    audience_corr = []
    save_use = []

    for s in seasons:
        res = simulate_season(df, s, cfg)
        save_use.append(res["save_use_rate"])
        placement = placements_from_sim(res)

        weeks, contestants, judge_mat, vote_mat, elim_weeks = build_season_panel(df, s)
        base_judge = judge_mat.mean(axis=1, skipna=True).to_dict()
        base_vote = vote_mat.mean(axis=1, skipna=True).to_dict()
        season_mean_base_judge = float(np.nanmean(list(base_judge.values())))
        week_mean_judge = {w: float(np.nanmean(judge_mat[w].values)) for w in weeks}

        active = [c for c in contestants if (c in vote_mat.index and weeks[0] in vote_mat.columns and not np.isnan(vote_mat.at[c, weeks[0]]))]
        if len(active) == 0:
            active = contestants.copy()

        vote_records = defaultdict(list)
        total_weeks = max(elim_weeks) if elim_weeks else len(weeks)

        for w in weeks:
            jt, vs = impute_scores(active, w, judge_mat, vote_mat,
                                   week_mean_judge, base_judge, season_mean_base_judge, base_vote)

            for c, v in zip(active, vs):
                vote_records[c].append(v)

            if (w in elim_weeks) and (len(active) > 1):
                elim_idx, b2, meta = eliminate_one(jt, vs, cfg, week_idx=w, total_weeks=total_weeks)
                elim_idx2, _ = apply_judges_save(elim_idx, b2, jt, vs, meta, cfg)

                rj = compute_ranks_desc(jt)
                rf = compute_ranks_desc(vs)

                # controversial weeks: large judge-fan divergence
                div_week = float(np.max(np.abs(rj - rf)))

                # surprise elimination: eliminated not in judge bottom2 and not in fan bottom2
                worst2_j = set(np.argsort(rj)[-2:])
                worst2_f = set(np.argsort(rf)[-2:])
                if (elim_idx2 not in worst2_j) and (elim_idx2 not in worst2_f):
                    surprise += 1
                weeks_total += 1

                # judge-bottom survival risk
                for idx in worst2_j:
                    judge_bottom_total += 1
                    if idx != elim_idx2:
                        judge_bottom_survival += 1

                # stability under vote noise
                base_elim = elim_idx2
                for _ in range(noise_trials):
                    noise = rng.normal(0, noise_sigma, size=len(vs))
                    v_noisy = np.clip(vs * (1 + noise), 1e-12, None)
                    v_noisy = v_noisy / v_noisy.sum()

                    ei, b2n, metan = eliminate_one(jt, v_noisy, cfg, week_idx=w, total_weeks=total_weeks)
                    ei2, _ = apply_judges_save(ei, b2n, jt, v_noisy, metan, cfg)

                    if ei2 != base_elim:
                        flip += 1
                        if div_week >= 3:
                            flip_cont += 1
                    total += 1
                    if div_week >= 3:
                        total_cont += 1

                # eliminate
                active = [c for i, c in enumerate(active) if i != elim_idx2]

        # audience influence: correlation between avg vote share and final placement
        common = [c for c in placement.keys() if c in vote_records and len(vote_records[c]) > 0]
        if len(common) >= 3:
            avg_votes = [float(np.mean(vote_records[c])) for c in common]
            ranks = [placement[c] for c in common]  # 1 is best
            rho, _ = spearmanr(avg_votes, [-r for r in ranks])  # higher vote -> better placement
            if not np.isnan(rho):
                audience_corr.append(float(rho))

    return {
        "audience_spearman": float(np.mean(audience_corr)) if audience_corr else np.nan,
        "flip_rate_overall": flip / total if total else np.nan,
        "flip_rate_controversial": flip_cont / total_cont if total_cont else np.nan,
        "judge_bottom_survival_rate": judge_bottom_survival / judge_bottom_total if judge_bottom_total else np.nan,
        "surprise_rate": surprise / weeks_total if weeks_total else np.nan,
        "save_use_rate": float(np.mean(save_use)) if save_use else 0.0,
    }


# -----------------------------
# Main
# -----------------------------
def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def barplot(series: pd.Series, title: str, ylabel: str, outpath: str):
    # English-only labels per requirement
    plt.figure(figsize=(9, 4.8))
    series.plot(kind="bar")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"../Part1/vote_estimates_per_week_MONTE_CARLO.csv")
    ap.add_argument("--outdir", default="outputs", help="Output directory (default: outputs)")
    ap.add_argument("--noise_sigma", type=float, default=0.02, help="Vote perturbation sigma (default: 0.02)")
    ap.add_argument("--noise_trials", type=int, default=80, help="Monte Carlo trials per week (default: 80)")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    df = pd.read_csv(args.data)
    required_cols = {"season", "week", "celebrity_name", "judge_total", "vote_share_hat", "is_eliminated_observed"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    df["season"] = df["season"].astype(int)
    df["week"] = df["week"].astype(int)
    df["celebrity_name"] = df["celebrity_name"].astype(str)

    seasons = sorted(df["season"].unique().tolist())

    # Define schemes
    scheme_A = SchemeConfig(name="A (Rank)", method="rank", judges_save=False)
    scheme_B = SchemeConfig(name="B (Percent)", method="percent", wF_early=0.5, wF_late=0.5, judges_save=False)

    # Proposed: early weeks more fan weight; later weeks more judge weight
    # + vote cap + smoothing + conditional judges save
    scheme_C = SchemeConfig(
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

    schemes = [scheme_A, scheme_B, scheme_C]

    # Replay per season & save details
    all_season_rows = []
    for cfg in schemes:
        for s in seasons:
            res = simulate_season(df, s, cfg)
            top3 = res["final_ranking"][:3]
            elim_path = " | ".join([f"W{w}:{name}{'(SAVE)' if used else ''}" for (w, name, used) in res["eliminations"]])
            all_season_rows.append({
                "scheme": cfg.name,
                "season": s,
                "champion": top3[0] if len(top3) > 0 else "",
                "runner_up": top3[1] if len(top3) > 1 else "",
                "third": top3[2] if len(top3) > 2 else "",
                "save_use_rate": res["save_use_rate"],
                "elimination_path": elim_path
            })

    season_df = pd.DataFrame(all_season_rows)
    season_out = os.path.join(args.outdir, "season_replay_results.csv")
    season_df.to_csv(season_out, index=False, encoding="utf-8-sig")

    # Metrics
    metric_rows = []
    for i, cfg in enumerate(schemes):
        m = compute_metrics(df, seasons, cfg,
                            noise_sigma=args.noise_sigma,
                            noise_trials=args.noise_trials,
                            seed=100 + i)
        m["scheme"] = cfg.name
        metric_rows.append(m)

    metrics_df = pd.DataFrame(metric_rows).set_index("scheme")
    metrics_out = os.path.join(args.outdir, "scoring_scheme_metrics.csv")
    metrics_df.to_csv(metrics_out, encoding="utf-8-sig")

    # Plots (English labels)
    barplot(metrics_df["audience_spearman"], "Audience Influence (Spearman)", "Spearman rho",
            os.path.join(args.outdir, "audience_influence.png"))
    barplot(metrics_df["flip_rate_overall"], f"Stability: Flip Rate (overall, sigma={args.noise_sigma:.2f})",
            "Flip probability", os.path.join(args.outdir, "flip_rate_overall.png"))
    barplot(metrics_df["flip_rate_controversial"], "Stability: Flip Rate (controversial weeks)",
            "Flip probability", os.path.join(args.outdir, "flip_rate_controversial.png"))
    barplot(metrics_df["judge_bottom_survival_rate"], "Fairness Risk: Judge-bottom Survival Rate",
            "Rate", os.path.join(args.outdir, "judge_bottom_survival.png"))
    barplot(metrics_df["surprise_rate"], "Suspense: Surprise Elimination Rate",
            "Rate", os.path.join(args.outdir, "surprise_rate.png"))
    barplot(metrics_df["save_use_rate"], "Judges' Save Activation Rate",
            "Rate", os.path.join(args.outdir, "save_activation.png"))

    # Console summary
    print("\n=== Done ===")
    print(f"Season replay saved to: {season_out}")
    print(f"Metrics saved to:       {metrics_out}")
    print(f"Plots saved to:         {args.outdir}/(png files)")
    print("\nMetrics table:")
    print(metrics_df)


if __name__ == "__main__":
    main()


