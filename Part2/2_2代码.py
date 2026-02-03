import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import rankdata

# ================= 配置 =================
INPUT_FILE = r"../Part1/vote_estimates_per_week_MONTE_CARLO.csv"
OUTPUT_CONTROVERSY = "Controversy_Analysis.csv"
OUTPUT_SAVE_IMPACT = "Judges_Save_Impact.csv"

# 争议阈值：评委排名和粉丝排名相差多少算争议？
RANK_DIFF_THRESHOLD = 3 

# 重点关注的赛季 (题目提及)
TARGET_SEASONS = [2, 4, 11, 27]

# 绘图风格
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'

def load_data():
    print("1. 加载数据...")
    df = pd.read_csv(INPUT_FILE)
    # 确保列名一致
    if 'vote_share_hat' not in df.columns and 'Est_Fan_Share_Mean' in df.columns:
        df.rename(columns={'Est_Fan_Share_Mean': 'vote_share_hat', 'Judge_Score': 'judge_total'}, inplace=True)
    return df

def identify_controversy(df):
    """
    识别争议案例：计算每名选手的评委排名和粉丝排名差异
    """
    print("2. 识别争议案例...")
    df['rank_judge'] = df.groupby(['season', 'week'])['judge_total'].rank(ascending=False, method='min')
    df['rank_fan'] = df.groupby(['season', 'week'])['vote_share_hat'].rank(ascending=False, method='min')
    
    # 差异：正值表示评委排名低（数值大），粉丝排名高（数值小） -> 人气选手
    df['rank_diff'] = df['rank_judge'] - df['rank_fan']
    
    # 筛选争议案例
    # 条件1: 排名差异大
    mask_diff = df['rank_diff'].abs() >= RANK_DIFF_THRESHOLD
    # 条件2: 题目特别提到的"评委分垫底" (judge rank 是最大值)
    week_max_rank = df.groupby(['season', 'week'])['rank_judge'].transform('max')
    mask_bottom = (df['rank_judge'] == week_max_rank) & (df['is_eliminated_observed'] == 0)
    
    controversy_df = df[mask_diff | mask_bottom].copy()
    
    # 标记类型
    controversy_df['Controversy_Type'] = np.where(
        controversy_df['rank_diff'] > 0, 'Fan Favorite (Low Judge)', 'Judge Favorite (Low Fan)'
    )
    
    # 特别标记题目关注的赛季
    controversy_df['Is_Key_Season'] = controversy_df['season'].isin(TARGET_SEASONS)
    
    print(f"   共发现 {len(controversy_df)} 个争议记录。")
    return df, controversy_df

def simulate_mechanisms(df):
    """
    对每一周进行三种机制的模拟：Rank, Percent, Save
    """
    print("3. 模拟三种机制 (Rank, Percent, Save)...")
    
    results = []
    
    for (season, week), group in df.groupby(['season', 'week']):
        if len(group) < 3: continue # 至少3人才能做 Bottom 2 Save
        
        sub = group.copy()
        
        # --- 1. Rank Method ---
        sub['score_rank_mode'] = sub['rank_judge'] + sub['rank_fan']
        # 淘汰综合排名最差的 (数值最大)
        # 注意: 可能有并列，这里简化取第一个
        elim_rank_name = sub.sort_values('score_rank_mode', ascending=False).iloc[0]['celebrity_name']
        
        # --- 2. Percent Method ---
        j_sum = sub['judge_total'].sum()
        pct_j = sub['judge_total'] / j_sum if j_sum > 0 else 0
        pct_f = sub['vote_share_hat']
        sub['score_pct_mode'] = 0.5 * pct_j + 0.5 * pct_f
        # 淘汰综合分最小的
        elim_pct_name = sub.sort_values('score_pct_mode', ascending=True).iloc[0]['celebrity_name']
        
        # --- 3. Save Mechanism (基于 Percent Method + Bottom 2 Save) ---
        # 假设基础规则是 Percent (更现代的规则)，然后加 Save
        # 找出 Bottom 2
        bottom2 = sub.sort_values('score_pct_mode', ascending=True).iloc[:2]
        # 评委救人逻辑: 救 Judge Score 高的那个
        # 如果 Judge Score 一样，假设救 Percent Score 高的，或者随机 (这里按 Judge Score)
        p1 = bottom2.iloc[0] # 最差
        p2 = bottom2.iloc[1] # 次差
        
        if p1['judge_total'] > p2['judge_total']:
            elim_save_name = p2['celebrity_name'] # p1 分高被救，p2 淘汰
            saved_name = p1['celebrity_name']
        elif p2['judge_total'] > p1['judge_total']:
            elim_save_name = p1['celebrity_name'] # p2 分高被救，p1 淘汰
            saved_name = p2['celebrity_name']
        else:
            # 评委分也一样，通常看粉丝票，或者这就是死局
            # 这里简化：淘汰综合分更低的那个 (即 p1)
            elim_save_name = p1['celebrity_name']
            saved_name = "None (Tie)"
            
        # 记录结果
        results.append({
            'Season': season, 'Week': week,
            'Elim_Rank': elim_rank_name,
            'Elim_Percent': elim_pct_name,
            'Elim_Save': elim_save_name,
            'Who_Was_Saved': saved_name if elim_save_name != elim_pct_name else "No Change",
            'Is_Different': len(set([elim_rank_name, elim_pct_name, elim_save_name])) > 1
        })
        
    return pd.DataFrame(results)

def perform_perturbation_test(df, target_cases):
    """
    扰动实验：对粉丝票数施加微小噪声，看结果是否翻转
    用于回答"是否能确保获得相同结果"

    Small revisions (minimal changes):
    1) 覆盖必检季：先跑 TARGET_SEASONS 中的争议周，再补充其它争议周（按严重度排序）。
    2) Flip Rate 基准改为“无噪声”的确定性结果，而不是“第一次随机扰动”。
    """
    print("4. 执行扰动稳定性测试...")

    stability_results = []
    n_sims = 100
    noise_level = 0.02  # 2% 的波动

    # --- 选择测试周：必含四个经典季 + 自动挑选更“严重”的争议周 ---
    # severe score: max |rank_diff| within (season, week)
    severe = (target_cases
              .groupby(['season', 'week'])['rank_diff']
              .apply(lambda x: float(np.max(np.abs(x))))
              .reset_index(name='severity')
              .sort_values('severity', ascending=False))

    key_weeks = [(int(r.season), int(r.week)) for r in severe.itertuples(index=False) if int(r.season) in TARGET_SEASONS]
    ranked_weeks = [(int(r.season), int(r.week)) for r in severe.itertuples(index=False)]

    MAX_WEEKS_MC = 60  # 控制运行时间；需要更稳可调大
    selected_weeks, seen = [], set()
    for pair in key_weeks + ranked_weeks:
        if pair in seen:
            continue
        seen.add(pair)
        selected_weeks.append(pair)
        if len(selected_weeks) >= MAX_WEEKS_MC:
            break

    for s, w in selected_weeks:
        group = df[(df['season'] == s) & (df['week'] == w)].copy()
        if len(group) < 2:
            continue

        # --- baseline (NO noise): deterministic reference ---
        j_score = group['judge_total'].values.astype(float)
        f_share_base = group['vote_share_hat'].values.astype(float)

        # judges: rank & percent
        rank_j = rankdata(-j_score, method='min')
        pct_j = j_score / j_score.sum()

        # baseline rank elimination
        rank_f0 = rankdata(-f_share_base, method='min')
        total_rank0 = rank_j + rank_f0
        base_r = group.iloc[int(np.argmax(total_rank0))]['celebrity_name']  # keep same direction as your simulation

        # baseline percent elimination
        total_pct0 = 0.5 * pct_j + 0.5 * (f_share_base / f_share_base.sum())
        base_p = group.iloc[int(np.argmin(total_pct0))]['celebrity_name']

        # baseline save (bottom2 by percent, then judges decide)
        sorted_indices0 = np.argsort(total_pct0)
        idx1, idx2 = int(sorted_indices0[0]), int(sorted_indices0[1])
        if j_score[idx1] > j_score[idx2]:
            base_s = group.iloc[idx2]['celebrity_name']
        else:
            base_s = group.iloc[idx1]['celebrity_name']

        flip_count_rank = 0
        flip_count_pct = 0
        flip_count_save = 0

        for _ in range(n_sims):
            # 添加噪声并归一化
            noise = np.random.normal(0, noise_level, size=len(f_share_base))
            f_share_new = np.abs(f_share_base * (1 + noise))
            f_share_new /= f_share_new.sum()

            # --- Rank ---
            rank_f = rankdata(-f_share_new, method='min')
            total_rank = rank_j + rank_f
            elim_r = group.iloc[int(np.argmax(total_rank))]['celebrity_name']

            # --- Percent ---
            total_pct = 0.5 * pct_j + 0.5 * f_share_new
            elim_p_idx = int(np.argmin(total_pct))
            elim_p = group.iloc[elim_p_idx]['celebrity_name']

            # --- Save ---
            sorted_indices = np.argsort(total_pct)
            i1, i2 = int(sorted_indices[0]), int(sorted_indices[1])
            if j_score[i1] > j_score[i2]:
                elim_s = group.iloc[i2]['celebrity_name']
            else:
                elim_s = group.iloc[i1]['celebrity_name']

            flip_count_rank += int(elim_r != base_r)
            flip_count_pct += int(elim_p != base_p)
            flip_count_save += int(elim_s != base_s)

        stability_results.append({
            'Season': s, 'Week': w,
            'Flip_Rate_Rank': flip_count_rank / n_sims,
            'Flip_Rate_Percent': flip_count_pct / n_sims,
            'Flip_Rate_Save': flip_count_save / n_sims
        })

    return pd.DataFrame(stability_results)

def visualize_results(sim_res, stab_res):
    """绘图"""
    print("5. 生成图表...")
    
    # 图1: Save 机制的影响 (改变了多少结果?)
    # 统计每个赛季 Change 的比例
    sim_res['Changed'] = sim_res['Who_Was_Saved'] != "No Change"
    change_rate = sim_res.groupby('Season')['Changed'].mean()
    
    plt.figure(figsize=(10, 4))
    change_rate.plot(kind='bar', color='green', alpha=0.7)
    plt.title("Impact of Judges' Save: % of Weeks Where Outcome Changed")
    plt.ylabel("Change Rate")
    plt.tight_layout()
    plt.savefig("Impact_of_Save.png", dpi=300)
    
    # 图2: 稳定性对比
    if not stab_res.empty:
        plt.figure(figsize=(8, 5))
        mean_flips = stab_res[['Flip_Rate_Rank', 'Flip_Rate_Percent', 'Flip_Rate_Save']].mean()
        mean_flips.plot(kind='bar', color=['blue', 'orange', 'green'])
        plt.title("Stability Test: Sensitivity to small vote perturbations (2%)")
        plt.ylabel("Avg Probability of Outcome Flip")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig("Stability_Comparison.png", dpi=300)

# ================= 主程序 =================
if __name__ == "__main__":
    df = load_data()
    
    # 1. 识别
    df_aug, controversies = identify_controversy(df)
    controversies.to_csv(OUTPUT_CONTROVERSY, index=False)
    
    # 2. 模拟机制
    sim_results = simulate_mechanisms(df_aug)
    sim_results.to_csv(OUTPUT_SAVE_IMPACT, index=False)
    
    # 3. 稳定性测试
    stab_results = perform_perturbation_test(df_aug, controversies)
    
    # 4. 绘图
    visualize_results(sim_results, stab_results)
    
    print("\n分析完成！")
    print(f"争议案例文件: {OUTPUT_CONTROVERSY}")
    print(f"机制模拟结果: {OUTPUT_SAVE_IMPACT}")
