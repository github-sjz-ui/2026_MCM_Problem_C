"""
蒙特卡洛版本: 使用蒙特卡洛模拟估计每周粉丝投票份额
基于裁判评分和淘汰信息，通过大量随机采样来估计最可能的投票分布

主要改进:
1. 使用蒙特卡洛采样而非优化求解
2. 对概率单纯形进行均匀采样
3. 基于观察到的淘汰事件计算似然
4. 选择使淘汰事件似然最大的投票分布
"""

import re
import math
import numpy as np
import pandas as pd
from scipy.special import logsumexp
import os

# -------------------------
# Config
# -------------------------
DATA_PATH = r"../2026_MCM_Problem_C_Data.xlsx"
SHEET_NAME = "Sheet1"

# 可选：检查路径是否存在
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"数据文件不存在: {DATA_PATH}")

# season rule split (as per appendix)
PERCENT_SEASONS = set(range(3, 28))  # 3..27
RANK_SEASONS_EARLY = {1, 2}          # 1..2
RANK_SEASONS_LATE_MIN = 28           # >=28

# 蒙特卡洛参数
N_SAMPLES = 100000  # 每个周采样的样本数
BURN_IN = 1000     # MCMC的burn-in期（如果使用MCMC）

# MCMC参数
MCMC_SAMPLES = 50000  # MCMC采样数
MCMC_STEPSIZE = 0.1   # MCMC步长

# 似然函数温度参数
TEMPERATURE_PERCENT = 10.0    # 百分比模型温度
TEMPERATURE_RANK_EARLY = 10.0 # 早期排名模型温度
TEMPERATURE_RANK_LATE = 10.0  # 晚期排名模型温度

# 输出
OUT_CSV = "vote_estimates_per_week_MONTE_CARLO.csv"


# -------------------------
# Utilities: columns / weeks
# -------------------------
WEEK_COL_RE = re.compile(r"^week(\d+)_judge(\d+)_score$", re.IGNORECASE)

def extract_week_columns(df: pd.DataFrame):
    """Return dict week -> list of judge score columns."""
    week_cols = {}
    for c in df.columns:
        m = WEEK_COL_RE.match(str(c))
        if m:
            w = int(m.group(1))
            week_cols.setdefault(w, []).append(c)
    return {w: sorted(cols) for w, cols in sorted(week_cols.items())}

def judge_total_for_week(row: pd.Series, cols: list[str]) -> float:
    """
    IMPORTANT:
    - After elimination, the dataset records 0 scores (not NaN).
    - We treat week as ACTIVE only if total score > 0.
    """
    vals = pd.to_numeric(row[cols], errors="coerce")
    if vals.isna().all():
        return np.nan
    total = float(np.nansum(vals.values))
    if total <= 0:
        # treat as inactive (eliminated or did not compete)
        return np.nan
    return total

def build_Jtot_matrix(df: pd.DataFrame, week_cols: dict[int, list[str]]):
    """
    Build matrix Jtot[i, w-1] = judge total >0 else NaN
    """
    n = len(df)
    weeks = list(week_cols.keys())
    W = max(weeks)
    Jtot = np.full((n, W), np.nan, dtype=float)
    for w, cols in week_cols.items():
        for i in range(n):
            Jtot[i, w-1] = judge_total_for_week(df.iloc[i], cols)
    return Jtot

def infer_last_week(Jtot_row: np.ndarray) -> int | None:
    """Last week index (1-based) where judge total is not NaN (i.e., >0)."""
    idx = np.where(~np.isnan(Jtot_row))[0]
    if len(idx) == 0:
        return None
    return int(idx.max() + 1)

def season_mode(season: int) -> str:
    if season in RANK_SEASONS_EARLY:
        return "rank_early"
    if season in PERCENT_SEASONS:
        return "percent"
    if season >= RANK_SEASONS_LATE_MIN:
        return "rank_late"
    # fallback (shouldn't happen)
    return "percent"


# -------------------------
# 蒙特卡洛采样工具函数
# -------------------------
def sample_simplex_uniform(n: int, num_samples: int = N_SAMPLES) -> np.ndarray:
    """
    从(n-1)维单纯形均匀采样
    返回: (num_samples, n)的数组，每行是一个概率分布
    """
    # 方法: 从Dirichlet(1,1,...,1)分布采样
    return np.random.dirichlet(np.ones(n), size=num_samples)

def sample_simplex_mcmc(n: int, target_log_prob_func, num_samples: int = MCMC_SAMPLES, 
                       burn_in: int = BURN_IN, step_size: float = MCMC_STEPSIZE) -> np.ndarray:
    """
    使用MCMC从目标分布采样
    target_log_prob_func: 接受一个概率向量，返回对数概率
    """
    total_samples = num_samples + burn_in
    samples = np.zeros((total_samples, n))
    
    # 初始点: 均匀分布
    current = np.ones(n) / n
    current_log_prob = target_log_prob_func(current)
    
    accept_count = 0
    
    for i in range(total_samples):
        # 提议新点: 在单纯形上随机游走
        # 先生成正态分布扰动
        perturbation = np.random.normal(0, step_size, n)
        perturbation = perturbation - perturbation.mean()  # 保持和为零
        
        # 应用扰动并投影到单纯形
        proposal = current + perturbation
        proposal = np.maximum(proposal, 1e-10)  # 确保非负
        proposal = proposal / proposal.sum()
        
        # 计算接受概率
        proposal_log_prob = target_log_prob_func(proposal)
        log_accept_ratio = proposal_log_prob - current_log_prob
        
        # Metropolis-Hastings接受/拒绝
        if np.log(np.random.rand()) < log_accept_ratio:
            current = proposal
            current_log_prob = proposal_log_prob
            accept_count += 1
        
        samples[i] = current
    
    # 计算接受率
    accept_rate = accept_count / total_samples
    if accept_rate < 0.2 or accept_rate > 0.8:
        print(f"警告: MCMC接受率 {accept_rate:.3f}，可能需要调整步长")
    
    # 去掉burn-in期
    return samples[burn_in:]


# -------------------------
# 百分比模型 (Season 3-27) 的蒙特卡洛版本
# -------------------------
def monte_carlo_percent_week(J: np.ndarray, elim_idx: int | None, 
                           temperature: float = TEMPERATURE_PERCENT) -> np.ndarray:
    """
    使用蒙特卡洛采样估计百分比模型的投票份额
    
    规则: 淘汰综合分数C = 0.5*J + 0.5*p最低的选手
    如果观察到淘汰者e，我们想要找到使e的C最低的p
    
    方法: 采样p，计算每个p下e被淘汰的"似然"，选择似然最大的p
    """
    n = len(J)
    
    # 如果没有淘汰观察，返回均匀分布
    if elim_idx is None:
        return np.ones(n) / n
    
    # 标准化评委分数为概率分布
    q = J / J.sum()
    
    # 定义似然函数: 给定p，e被淘汰的概率
    def log_likelihood(p):
        # 计算综合分数
        C = 0.5 * q + 0.5 * p
        
        # 使用softmin计算e被淘汰的概率
        # softmin(x) = exp(-temperature * x) / sum(exp(-temperature * x))
        # 我们希望C[e]最小，所以使用负温度
        log_numerator = -temperature * C[elim_idx]
        log_denominator = logsumexp(-temperature * C)
        
        return log_numerator - log_denominator
    
    # 方法1: 直接均匀采样
    samples = sample_simplex_uniform(n, N_SAMPLES)
    
    # 计算每个样本的似然
    log_likelihoods = np.array([log_likelihood(p) for p in samples])
    
    # 选择似然最大的样本
    # --- 换成这个 ---
# 1. 利用 Log-Sum-Exp 技巧将 Log 似然度转为权重，防止下溢出
# 越符合历史结果的样本，权重越大
    max_log_lik = np.max(log_likelihoods)
    weights = np.exp(log_likelihoods - max_log_lik)

# 2. 归一化权重，使其和为1
    weights /= np.sum(weights)

# 3. 计算加权均值 (Expected Value) —— 这就是你的预测结果
# samples 形状是 (N, num_dancers), weights 形状是 (N,)
# 我们需要把 weights 变成 (N, 1) 来进行广播乘法
    p_mean = np.sum(samples * weights[:, None], axis=0)

# 4. (可选但推荐) 计算加权标准差 —— 用于论文画误差棒
# Variance = E[X^2] - (E[X])^2
    p_var = np.sum((samples ** 2) * weights[:, None], axis=0) - (p_mean ** 2)
    p_std = np.sqrt(np.maximum(p_var, 0)) # 加上 maximum 0 防止浮点误差导致负数

# 返回均值（如果你想在外面画图，建议把 p_std 也返回去）
    return p_mean 

    
    # 方法2: 可选使用MCMC从后验采样
    # samples_mcmc = sample_simplex_mcmc(n, log_likelihood, MCMC_SAMPLES, BURN_IN, MCMC_STEPSIZE)
    # p_best = samples_mcmc.mean(axis=0)  # 使用后验均值
    
    # 确保是有效的概率分布
    p_best = np.maximum(p_best, 0)
    p_best = p_best / p_best.sum()
    
    return p_best


# -------------------------
# 排名模型 (Season 1-2) 的蒙特卡洛版本
# -------------------------
def judge_ranks_from_J(J: np.ndarray) -> np.ndarray:
    """Higher judges score => better rank (rank 1)."""
    return pd.Series(J).rank(method="average", ascending=False).to_numpy(dtype=float)

def fan_ranks_from_p(p: np.ndarray) -> np.ndarray:
    """Higher fan vote => better rank (rank 1)."""
    return pd.Series(p).rank(method="average", ascending=False).to_numpy(dtype=float)

def monte_carlo_rank_early_week(J: np.ndarray, elim_idx: int | None,
                              temperature: float = TEMPERATURE_RANK_EARLY) -> np.ndarray:
    """
    赛季1-2的蒙特卡洛版本
    
    规则: 淘汰排名和S = rJ + rF最高的选手（最差的）
    """
    n = len(J)
    
    if elim_idx is None:
        return np.ones(n) / n
    
    # 计算评委排名
    rJ = judge_ranks_from_J(J)
    
    # 定义似然函数
    def log_likelihood(p):
        # 计算粉丝排名
        rF = fan_ranks_from_p(p)
        
        # 计算排名和
        S = rJ + rF
        
        # 我们希望S[elim_idx]最大（即淘汰者排名和最高）
        # 使用softmax: exp(temperature * S[e]) / sum(exp(temperature * S))
        log_numerator = temperature * S[elim_idx]
        log_denominator = logsumexp(temperature * S)
        
        return log_numerator - log_denominator
    
    # 采样
    samples = sample_simplex_uniform(n, N_SAMPLES)
    log_likelihoods = np.array([log_likelihood(p) for p in samples])
    
    # 选择最佳样本
    best_idx = np.argmax(log_likelihoods)
    p_best = samples[best_idx]
    
    # 确保有效性
    p_best = np.maximum(p_best, 0)
    p_best = p_best / p_best.sum()
    
    return p_best


# -------------------------
# 排名模型 (Season >=28) 的蒙特卡洛版本
# -------------------------
def monte_carlo_rank_late_week(J: np.ndarray, elim_idx: int | None,
                             temperature: float = TEMPERATURE_RANK_LATE) -> np.ndarray:
    """
    赛季>=28的蒙特卡洛版本
    
    规则: 1) 选择排名和S = rJ + rF最高的两名选手作为底部两名
          2) 在底部两名中，淘汰评委分数较低的选手
    """
    n = len(J)
    
    if elim_idx is None:
        return np.ones(n) / n
    
    # 计算评委排名
    rJ = judge_ranks_from_J(J)
    
    # 定义似然函数
    def log_likelihood(p):
        # 计算粉丝排名
        rF = fan_ranks_from_p(p)
        
        # 计算排名和
        S = rJ + rF
        
        # 我们希望淘汰者e在底部两名中，并且在底部两名中评委分数较低
        
        # 步骤1: 计算每个选手在底部两名中的概率
        # 使用softmax，温度参数控制"硬度"
        bottom2_probs = np.exp(temperature * S)
        bottom2_probs = bottom2_probs / bottom2_probs.sum()
        
        # 获取底部两名的索引（概率最高的两个）
        bottom2_indices = np.argsort(bottom2_probs)[-2:]
        
        # 步骤2: 在底部两名中，计算淘汰者e被淘汰的概率
        # 这取决于评委分数：评委分数越低，越可能被淘汰
        
        # 如果e不在底部两名中，似然为0（对数似然为负无穷）
        if elim_idx not in bottom2_indices:
            return -np.inf
        
        # 计算在底部两名中，e被淘汰的概率
        other_idx = bottom2_indices[0] if bottom2_indices[1] == elim_idx else bottom2_indices[1]
        
        # 评委save倾向: 评委分数越低，越可能被淘汰
        # 使用logistic函数
        Je = J[elim_idx]
        Jo = J[other_idx]
        
        # 概率: P(e淘汰) = 1 / (1 + exp(alpha * (Je - Jo)))
        # alpha > 0 表示评委分数差异的影响程度
        alpha = 2.0
        prob_e_elim = 1.0 / (1.0 + np.exp(alpha * (Je - Jo)))
        
        # 总概率: P(e在底部两名) * P(e被淘汰|e在底部两名)
        prob_bottom2 = bottom2_probs[elim_idx] / (bottom2_probs[bottom2_indices].sum())
        
        total_prob = prob_bottom2 * prob_e_elim
        
        return np.log(max(total_prob, 1e-10))
    
    # 采样 - 由于似然函数更复杂，使用更多样本
    samples = sample_simplex_uniform(n, N_SAMPLES * 2)
    log_likelihoods = np.array([log_likelihood(p) for p in samples])
    
    # 移除负无穷的样本（无效样本）
    valid_mask = np.isfinite(log_likelihoods)
    if valid_mask.sum() == 0:
        # 如果没有有效样本，返回均匀分布
        return np.ones(n) / n
    
    valid_samples = samples[valid_mask]
    valid_log_likelihoods = log_likelihoods[valid_mask]
    
    # 选择最佳样本
    best_idx = np.argmax(valid_log_likelihoods)
    p_best = valid_samples[best_idx]
    
    # 确保有效性
    p_best = np.maximum(p_best, 0)
    p_best = p_best / p_best.sum()
    
    return p_best


# -------------------------
# 淘汰预测函数（用于评估）
# -------------------------
def predict_elimination_percent(J: np.ndarray, p: np.ndarray) -> int:
    q = J / np.sum(J)
    C = 0.5 * q + 0.5 * p
    return int(np.argmin(C))

def predict_elimination_rank_early(J: np.ndarray, p: np.ndarray) -> int:
    rJ = judge_ranks_from_J(J)
    rF = fan_ranks_from_p(p)
    S = rJ + rF
    return int(np.argmax(S))  # 排名和最大的被淘汰

def predict_elimination_rank_late(J: np.ndarray, p: np.ndarray) -> int:
    rJ = judge_ranks_from_J(J)
    rF = fan_ranks_from_p(p)
    S = rJ + rF
    
    # 找出排名和最大的两名（底部两名）
    bottom2 = np.argsort(S)[-2:]
    
    # 在底部两名中，评委分数较低的淘汰
    b0, b1 = int(bottom2[0]), int(bottom2[1])
    return b0 if J[b0] < J[b1] else b1


# -------------------------
# 主流程
# -------------------------
def run_monte_carlo(DATA_PATH=DATA_PATH):
    print("开始蒙特卡洛模拟估计...")
    
    # 读取数据
    df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    
    for col in ["celebrity_name", "season", "placement"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # 提取周列
    week_cols = extract_week_columns(df)
    if not week_cols:
        raise ValueError("No week judge score columns found like week1_judge1_score.")
    
    # 构建评委总分矩阵
    Jtot_all = build_Jtot_matrix(df, week_cols)
    df = df.copy()
    df["last_week"] = [infer_last_week(Jtot_all[i, :]) for i in range(len(df))]
    
    # 设置随机种子以保证可重复性
    np.random.seed(42)
    
    out_rows = []
    summary_rows = []
    
    # 按赛季处理
    for season, sdf in df.groupby("season"):
        season = int(season)
        print(f"处理赛季 {season}...")
        
        sdf = sdf.copy()
        idxs = sdf.index.to_list()
        
        mode = season_mode(season)
        
        # 确定赛季实际存在的周数
        season_Jtot = Jtot_all[idxs, :]
        valid_weeks = np.where(~np.all(np.isnan(season_Jtot), axis=0))[0]
        if len(valid_weeks) == 0:
            continue
        
        max_w = int(valid_weeks.max() + 1)
        
        # 处理每一周
        for w in range(1, max_w + 1):
            print(f"  赛季 {season}, 第 {w} 周...", end="\r")
            
            # 本周活跃选手
            Jw = season_Jtot[:, w-1]
            active_mask = ~np.isnan(Jw)
            active_pos = np.where(active_mask)[0]
            
            if len(active_pos) == 0:
                continue
            
            active_global = [idxs[k] for k in active_pos]
            names = df.loc[active_global, "celebrity_name"].astype(str).tolist()
            J_active = Jw[active_pos].astype(float)
            
            # 推断淘汰者
            last_weeks_active = df.loc[active_global, "last_week"].to_numpy()
            elim_cands = []
            for local_i, gidx in enumerate(active_global):
                if (df.loc[gidx, "placement"] != 1) and (df.loc[gidx, "last_week"] == w):
                    elim_cands.append(local_i)
            
            elim_idx_local = elim_cands[0] if len(elim_cands) == 1 else None
            
            # 根据赛季规则选择蒙特卡洛方法
            if mode == "percent":
                p_hat = monte_carlo_percent_week(J_active, elim_idx_local)
                pred_elim = predict_elimination_percent(J_active, p_hat)
            elif mode == "rank_early":
                p_hat = monte_carlo_rank_early_week(J_active, elim_idx_local)
                pred_elim = predict_elimination_rank_early(J_active, p_hat)
            else:  # rank_late
                p_hat = monte_carlo_rank_late_week(J_active, elim_idx_local)
                pred_elim = predict_elimination_rank_late(J_active, p_hat)
            
            # 记录摘要信息
            summary_rows.append({
                "season": season,
                "week": w,
                "mode": mode,
                "n_active": int(len(active_global)),
                "elim_observed": (elim_idx_local is not None),
                "elim_observed_name": (names[elim_idx_local] if elim_idx_local is not None else ""),
                "elim_pred_name": names[pred_elim] if elim_idx_local is not None else "",
                "elim_match": (int(pred_elim == elim_idx_local) if elim_idx_local is not None else np.nan)
            })
            
            # 记录每位选手的估计
            for i, nm in enumerate(names):
                out_rows.append({
                    "season": season,
                    "week": w,
                    "mode": mode,
                    "celebrity_name": nm,
                    "judge_total": float(J_active[i]),
                    "vote_share_hat": float(p_hat[i]),
                    "is_eliminated_observed": int(i == elim_idx_local) if elim_idx_local is not None else 0,
                    "is_eliminated_pred": int(i == pred_elim)
                })
        
        print()  # 新行
    
    # 保存结果
    out_df = pd.DataFrame(out_rows)
    sum_df = pd.DataFrame(summary_rows)
    
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    sum_df.to_csv("weekly_summary_MONTE_CARLO.csv", index=False, encoding="utf-8-sig")
    
    print(f"\n[完成] 输出文件:")
    print(f"  - {OUT_CSV}")
    print(f"  - weekly_summary_MONTE_CARLO.csv")
    
    # 计算并显示准确率
    obs = sum_df[sum_df["elim_observed"] == True]
    if len(obs) > 0:
        match_rate = float(obs["elim_match"].mean())
        print(f"\n预测准确率: {match_rate:.3f} ({obs['elim_match'].sum()}/{len(obs)} 周)")
        
        # 按赛季模式分组显示准确率
        print("\n按赛季规则分组的准确率:")
        for mode_name in ["percent", "rank_early", "rank_late"]:
            mode_obs = obs[obs["mode"] == mode_name]
            if len(mode_obs) > 0:
                mode_rate = float(mode_obs["elim_match"].mean())
                print(f"  {mode_name}: {mode_rate:.3f} ({mode_obs['elim_match'].sum()}/{len(mode_obs)} 周)")
    else:
        print("没有观察到淘汰的周")
    
    return out_df, sum_df


if __name__ == "__main__":
    out_df, sum_df = run_monte_carlo()