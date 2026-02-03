import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, kendalltau

# ================= 配置 =================
# 输入文件路径 (请确保这些文件在当前目录下)
ESTIMATES_FILE = "vote_estimates_per_week_MONTE_CARLO.csv"
SUMMARY_FILE = "weekly_summary_MONTE_CARLO.csv"
RAW_DATA_FILE = r"../2026_MCM_Problem_C_Data.xlsx"  # 需要原始文件来获取 Final Placement

# 设置绘图风格
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

def load_and_merge_data():
    """加载并合并所需的所有数据"""
    print("正在加载数据...")
    est_df = pd.read_csv(ESTIMATES_FILE)
    sum_df = pd.read_csv(SUMMARY_FILE)
    raw_df = pd.read_excel(RAW_DATA_FILE)
    
    # 从原始数据中提取 Final Placement (去除重复，每个选手一行)
    # 注意：raw_df 是每周一行，我们需要去重
    placements = raw_df[['season', 'celebrity_name', 'placement']].drop_duplicates()
    
    # 清洗 placement 列 (有些可能是字符串 "1st Place" 等)
    def clean_placement(x):
        try:
            return float(str(x).split()[0].replace('nd','').replace('rd','').replace('st','').replace('th',''))
        except:
            return np.nan
            
    placements['clean_placement'] = placements['placement'].apply(clean_placement)
    
    return est_df, sum_df, placements

def evaluate_level_1_and_2(sum_df):
    """
    层级 1 & 2: 周级和赛季级一致性
    """
    print("\n=== 层级 1 & 2: 淘汰预测准确率评估 ===")
    
    # 1. 总体准确率 (只统计发生淘汰的周)
    valid_weeks = sum_df[sum_df['elim_observed'] == True]
    total_acc = valid_weeks['elim_match'].mean()
    print(f"总体周级准确率: {total_acc:.2%}")
    
    # 2. 按规则模式准确率
    mode_acc = valid_weeks.groupby('mode')['elim_match'].mean()
    print("\n各规则模式准确率:")
    print(mode_acc)
    
    # 3. 按赛季准确率 (赛季级一致性)
    season_acc = valid_weeks.groupby('season')['elim_match'].mean().reset_index()
    season_acc.columns = ['Season', 'Accuracy']
    
    # --- 绘图: 赛季准确率热力图 ---
    plt.figure(figsize=(14, 2))
    sns.heatmap(
        season_acc.set_index('Season').T, 
        annot=True, fmt=".2f", cmap="RdYlGn", cbar=False, vmin=0, vmax=1
    )
    plt.title("Season-Level Consistency Rate (Accuracy of Elimination Prediction)")
    plt.tight_layout()
    plt.savefig("Eval_Season_Consistency.png", dpi=300)
    print("图表已保存: Eval_Season_Consistency.png")
    
    return season_acc

def evaluate_level_3(est_df, placements):
    """
    层级 3: 排名一致性 (预测人气 vs 实际名次)
    逻辑: 整个赛季平均粉丝得票率越高的选手，最终名次应该越好 (Rank数值越小)。
    """
    print("\n=== 层级 3: 排名一致性评估 (Spearman Correlation) ===")
    
    # 计算每个选手在整个赛季的“平均预测得票率”
    # 既然已经有了 vote_share_hat，直接取均值
    avg_votes = est_df.groupby(['season', 'celebrity_name'])['vote_share_hat'].mean().reset_index()
    
    # 合并实际名次
    merged = pd.merge(avg_votes, placements, on=['season', 'celebrity_name'], how='inner')
    merged = merged.dropna(subset=['clean_placement'])
    
    results = []
    
    for s in merged['season'].unique():
        s_data = merged[merged['season'] == s]
        if len(s_data) < 3: continue # 只有两人的赛季没法算相关性
        
        # 计算相关性
        # 注意：Vote越高(越好)，Placement越小(越好)。所以预期是负相关。
        # 为了方便展示，我们取负号，变成正相关 (人气越高，排名越靠前)
        corr, p_val = spearmanr(s_data['vote_share_hat'], s_data['clean_placement'])
        
        # 反转符号：我们希望看到 -1 (高票对应第1名)。
        # 但 Spearman 直接算是负数。我们在报告里可以说 "Correlation Magnitude"。
        # 或者我们把 Placement 取倒数，或者直接报告原始值。
        # 这里我们报告原始 Spearman Correlation，预期应该是 **负数** (接近 -1)。
        
        results.append({
            'Season': s,
            'Spearman_Corr': corr,
            'P_Value': p_val,
            'Num_Dancers': len(s_data)
        })
        
    res_df = pd.DataFrame(results)
    avg_corr = res_df['Spearman_Corr'].mean()
    
    print(f"平均 Spearman 相关系数: {avg_corr:.3f} (预期为负数，接近 -1 表示完全一致)")
    print("注: 负相关表示‘得票率越高’对应‘名次数值越小(第1名)’，这是理想结果。")
    
    # --- 绘图: 相关系数分布 ---
    plt.figure(figsize=(10, 5))
    # 为了直观，取绝对值表示“一致性强度”
    sns.barplot(data=res_df, x='Season', y='Spearman_Corr', palette="coolwarm")
    plt.axhline(0, color='black', linewidth=1)
    plt.title("Rank Consistency: Correlation between Predicted Fan Base & Final Placement")
    plt.ylabel("Spearman Correlation (Negative is Better)")
    plt.tight_layout()
    plt.savefig("Eval_Rank_Correlation.png", dpi=300)
    print("图表已保存: Eval_Rank_Correlation.png")
    
    return res_df

def diagnose_failures(sum_df, est_df):
    """
    诊断分析：找出预测失败的周，看看发生了什么
    """
    print("\n=== 诊断报告: 预测失效案例分析 ===")
    
    # 筛选出预测错误的周
    failures = sum_df[(sum_df['elim_observed'] == True) & (sum_df['elim_match'] == 0)].copy()
    
    if len(failures) == 0:
        print("完美！没有预测错误的周。")
        return
    
    print(f"共发现 {len(failures)} 个预测不一致的案例。Top 5 典型案例:")
    
    # 关联详细分数
    diagnostics = []
    for _, row in failures.iterrows():
        s, w = row['season'], row['week']
        
        # 获取该周所有人的数据
        week_data = est_df[(est_df['season'] == s) & (est_df['week'] == w)]
        
        # 实际淘汰者
        real_elim = row['elim_observed_name']
        real_elim_data = week_data[week_data['celebrity_name'] == real_elim].iloc[0]
        
        # 预测淘汰者
        pred_elim = row['elim_pred_name']
        pred_elim_data = week_data[week_data['celebrity_name'] == pred_elim].iloc[0]
        
        diagnostics.append({
            'Season': s,
            'Week': w,
            'Real_Elim': real_elim,
            'Real_Judge_Score': real_elim_data['judge_total'],
            'Real_Fan_Share': real_elim_data['vote_share_hat'],
            'Pred_Elim': pred_elim,
            'Pred_Judge_Score': pred_elim_data['judge_total'],
            'Pred_Fan_Share': pred_elim_data['vote_share_hat'],
            'Reason': "Shock Elimination" if real_elim_data['judge_total'] > pred_elim_data['judge_total'] else "Close Call"
        })
        
    diag_df = pd.DataFrame(diagnostics)
    print(diag_df.head(10).to_string(index=False))
    
    # 保存诊断表
    diag_df.to_csv("Evaluation_Failure_Diagnosis.csv", index=False)
    print("\n完整诊断表已保存至: Evaluation_Failure_Diagnosis.csv")

# ================= 主程序 =================
if __name__ == "__main__":
    try:
        est_df, sum_df, placements = load_and_merge_data()
        
        # 1. 一致性分析
        evaluate_level_1_and_2(sum_df)
        
        # 2. 排名相关性分析
        evaluate_level_3(est_df, placements)
        
        # 3. 失败诊断
        diagnose_failures(sum_df, est_df)
        
        print("\n所有评估完成！")
        
    except FileNotFoundError as e:
        print(f"错误: 找不到文件 {e.filename}。请确保 CSV 和 Excel 都在当前目录下。")
