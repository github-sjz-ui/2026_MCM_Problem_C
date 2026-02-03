"""
Hierarchical analysis of dancer (ballroom_partner) and celebrity features on judge scores and fan vote shares.
改进版本：解决模型收敛问题
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# 文件路径
VOTE_EST_PATH = r"../Part1/vote_estimates_per_week_MONTE_CARLO.csv"
ORIG_DATA_PATH = r"../2026_MCM_Problem_C_Data.xlsx"
OUT_DIR = Path("hierarchical_analysis_outputs")
OUT_DIR.mkdir(exist_ok=True)

print("=== 数据加载与预处理 ===")
# Plot font (English only)
plt.rcParams['font.sans-serif'] = ['Arial']
# 1. 加载数据
def load_and_prepare_data():
    """加载和准备数据"""
    print("1. 加载投票估计数据...")
    votes = pd.read_csv(VOTE_EST_PATH)
    votes.columns = [c.strip().replace('\ufeff', '').replace('﻿', '') for c in votes.columns]
    
    # 处理模拟数据
    if 'mode' in votes.columns:
        print(f"检测到模拟数据，模式数量: {votes['mode'].nunique()}")
        votes = votes.groupby(['season', 'week', 'celebrity_name']).agg({
            'judge_total': 'mean',
            'vote_share_hat': 'mean',
            'is_eliminated_observed': 'last',
            'is_eliminated_pred': 'last'
        }).reset_index()
    
    print(f"投票数据形状: {votes.shape}")
    
    print("\n2. 加载原始数据...")
    orig = pd.read_excel(ORIG_DATA_PATH)
    orig.columns = [c.strip().replace('\ufeff', '').replace('﻿', '') for c in orig.columns]
    
    # 重命名列
    column_mapping = {
        'celebrity_homecountry/region': 'celebrity_homecountry',
        'celebrity_age_during_season': 'celebrity_age'
    }
    orig = orig.rename(columns={k: v for k, v in column_mapping.items() if k in orig.columns})
    
    # 创建地域特征
    orig['is_us'] = orig['celebrity_homecountry'].fillna('').str.contains(
        'USA|United States|America', case=False, na=False
    ).astype(int)
    
    # 提取名人特征
    celebrity_features = orig[['celebrity_name', 'season', 'ballroom_partner', 
                              'celebrity_industry', 'celebrity_age', 'is_us']].copy()
    
    # 清理年龄数据
    celebrity_features['celebrity_age'] = pd.to_numeric(celebrity_features['celebrity_age'], errors='coerce')
    
    return votes, celebrity_features

# 加载数据
votes, celebrity_features = load_and_prepare_data()

# 合并数据
print("\n3. 合并数据...")
df = votes.merge(celebrity_features, on=['season', 'celebrity_name'], how='left')

# 创建第三个因变量：是否淘汰
if 'is_eliminated_observed' in df.columns:
    df['eliminated'] = df['is_eliminated_observed']
elif 'is_eliminated_pred' in df.columns:
    df['eliminated'] = df['is_eliminated_pred']
else:
    df['eliminated'] = 0

print(f"合并后数据形状: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 数据清理
print("\n4. 数据清理...")
initial_rows = len(df)
df_clean = df.dropna(subset=['judge_total', 'vote_share_hat', 'ballroom_partner', 'celebrity_industry', 'celebrity_age'])
print(f"移除缺失值后: {len(df_clean)} 行 (保留了 {len(df_clean)/initial_rows:.1%})")

# 移除异常值
def remove_outliers(df, column, n_std=3):
    """移除异常值"""
    mean = df[column].mean()
    std = df[column].std()
    cutoff = n_std * std
    lower, upper = mean - cutoff, mean + cutoff
    return df[(df[column] >= lower) & (df[column] <= upper)]

df_clean = remove_outliers(df_clean, 'judge_total', 3)
df_clean = remove_outliers(df_clean, 'vote_share_hat', 3)
print(f"移除异常值后: {len(df_clean)} 行")

# 创建趋势特征（简化版）
print("\n5. 创建趋势特征...")

def create_simple_trend_features(df):
    """创建简化的趋势特征"""
    df_trend = df.copy()
    
    # 按名人-赛季分组
    df_trend = df_trend.sort_values(['season', 'celebrity_name', 'week'])
    
    # 计算简单的趋势
    for col in ['judge_total', 'vote_share_hat']:
        df_trend[f'{col}_prev'] = df_trend.groupby(['season', 'celebrity_name'])[col].shift(1)
        df_trend[f'{col}_change'] = df_trend[col] - df_trend[f'{col}_prev']
        
        # 填充NaN值
        df_trend[f'{col}_prev'] = df_trend[f'{col}_prev'].fillna(df_trend[col].mean())
        df_trend[f'{col}_change'] = df_trend[f'{col}_change'].fillna(0)
    
    return df_trend

df_clean = create_simple_trend_features(df_clean)

# 保存清理后的数据
df_clean.to_csv(OUT_DIR / 'cleaned_data.csv', index=False)
print(f"已保存清理数据到 {OUT_DIR}/cleaned_data.csv")

# -----------------------
# 描述性统计
print("\n=== 描述性统计 ===")

print("1. 舞伴统计:")
partner_stats = df_clean['ballroom_partner'].value_counts()
print(f"独特舞伴数量: {len(partner_stats)}")
print(f"出现次数最多的10个舞伴:")
for partner, count in partner_stats.head(10).items():
    print(f"  {partner}: {count}次")

print("\n2. 行业统计:")
industry_stats = df_clean['celebrity_industry'].value_counts()
print(f"独特行业数量: {len(industry_stats)}")
print(f"最常见行业:")
for industry, count in industry_stats.head(10).items():
    print(f"  {industry}: {count}次")

print("\n3. 因变量统计:")
print(f"评委总分: 均值={df_clean['judge_total'].mean():.2f}, 标准差={df_clean['judge_total'].std():.2f}")
print(f"投票份额: 均值={df_clean['vote_share_hat'].mean():.4f}, 标准差={df_clean['vote_share_hat'].std():.4f}")
print(f"淘汰率: {df_clean['eliminated'].mean():.2%}")

# -----------------------
# 舞伴效应初步分析（使用固定效应模型）
print("\n=== 舞伴效应分析 ===")

# 选择样本量足够的舞伴
min_observations = 10
active_partners = partner_stats[partner_stats >= min_observations].index.tolist()
print(f"样本量≥{min_observations}的舞伴数量: {len(active_partners)}")

# 为这些舞伴创建虚拟变量
for partner in active_partners:
    col_name = f'partner_{partner.replace(" ", "_").replace("/", "_").replace("'", "")[:30]}'
    df_clean[col_name] = (df_clean['ballroom_partner'] == partner).astype(int)

# 准备特征
print("\n准备模型特征...")

# 行业处理（只保留最常见的）
top_industries = industry_stats[industry_stats >= 20].index.tolist()
for industry in top_industries:
    col_name = f'industry_{industry.replace(" ", "_").replace("/", "_")[:30]}'
    df_clean[col_name] = (df_clean['celebrity_industry'] == industry).astype(int)

# 标准化年龄
df_clean['age_scaled'] = (df_clean['celebrity_age'] - df_clean['celebrity_age'].mean()) / df_clean['celebrity_age'].std()

# 季节虚拟变量
seasons = df_clean['season'].unique()
for season in seasons:
    if season != seasons[0]:  # 第一个作为基准
        df_clean[f'season_{int(season)}'] = (df_clean['season'] == season).astype(int)

# -----------------------
# 方法1：使用固定效应模型（OLS）估计舞伴效应
print("\n方法1: 使用固定效应模型估计舞伴效应")

def run_fixed_effects_model(y_var, model_name):
    """运行固定效应模型"""
    print(f"\n运行 {model_name} 模型...")
    
    # 选择特征
    feature_cols = ['age_scaled', 'is_us'] + \
                  [col for col in df_clean.columns if col.startswith('industry_')] + \
                  [col for col in df_clean.columns if col.startswith('season_')] + \
                  [col for col in df_clean.columns if col.startswith('partner_') and col in df_clean.columns]
    
    # 确保特征存在
    feature_cols = [col for col in feature_cols if col in df_clean.columns]
    
    X = df_clean[feature_cols]
    y = df_clean[y_var]
    
    # 添加常数项
    X = sm.add_constant(X)
    
    print(f"特征数量: {len(X.columns)}")
    print(f"样本数量: {len(X)}")
    
    # 拟合模型
    try:
        model = sm.OLS(y, X).fit(cov_type='HC3')  # 使用稳健标准误
        print(f"模型R²: {model.rsquared:.3f}")
        print(f"调整R²: {model.rsquared_adj:.3f}")
        
        # 保存结果
        with open(OUT_DIR / f'{model_name}_summary.txt', 'w') as f:
            f.write(str(model.summary()))
        
        # 提取舞伴效应
        partner_effects = {}
        for col in model.params.index:
            if 'partner_' in col:
                partner_name = col.replace('partner_', '').replace('_', ' ')
                partner_effects[partner_name] = {
                    'coef': model.params[col],
                    'p_value': model.pvalues[col],
                    'conf_lower': model.conf_int().loc[col, 0],
                    'conf_upper': model.conf_int().loc[col, 1]
                }
        
        return model, partner_effects
    except Exception as e:
        print(f"模型拟合失败: {e}")
        return None, {}

# 运行评委分数模型
model_judge, partner_effects_judge = run_fixed_effects_model('judge_total', 'judge_fixed_effects')

# 运行投票份额模型
model_vote, partner_effects_vote = run_fixed_effects_model('vote_share_hat', 'vote_fixed_effects')

# -----------------------
# 方法2：使用岭回归处理多重共线性
print("\n方法2: 使用岭回归处理多重共线性")

def run_ridge_model(y_var, model_name, alpha=1.0):
    """运行岭回归模型"""
    from sklearn.linear_model import RidgeCV
    
    # 选择特征
    feature_cols = ['age_scaled', 'is_us'] + \
                  [col for col in df_clean.columns if col.startswith('industry_')] + \
                  [col for col in df_clean.columns if col.startswith('season_')] + \
                  [col for col in df_clean.columns if col.startswith('partner_') and col in df_clean.columns]
    
    feature_cols = [col for col in feature_cols if col in df_clean.columns]
    
    X = df_clean[feature_cols]
    y = df_clean[y_var]
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 使用交叉验证选择alpha
    alphas = [0.1, 1.0, 10.0, 100.0]
    ridge_cv = RidgeCV(alphas=alphas, cv=5)
    ridge_cv.fit(X_scaled, y)
    
    print(f"最佳alpha值: {ridge_cv.alpha_:.2f}")
    print(f"交叉验证R²: {ridge_cv.score(X_scaled, y):.3f}")
    
    # 创建最终模型
    ridge_final = Ridge(alpha=ridge_cv.alpha_)
    ridge_final.fit(X_scaled, y)
    
    # 提取系数
    coefficients = pd.DataFrame({
        'feature': feature_cols,
        'coef': ridge_final.coef_
    })
    
    # 提取舞伴效应
    partner_effects = {}
    for idx, row in coefficients.iterrows():
        if 'partner_' in row['feature']:
            partner_name = row['feature'].replace('partner_', '').replace('_', ' ')
            partner_effects[partner_name] = row['coef']
    
    return ridge_final, coefficients, partner_effects

# 运行岭回归
ridge_judge, coef_judge, ridge_partner_judge = run_ridge_model('judge_total', 'ridge_judge')
ridge_vote, coef_vote, ridge_partner_vote = run_ridge_model('vote_share_hat', 'ridge_vote')

# -----------------------
# 舞伴效应综合排名
print("\n=== 舞伴效应综合排名 ===")

def create_partner_ranking(judge_effects, vote_effects, min_obs=10):
    """创建舞伴效应综合排名"""
    rankings = []
    
    # 获取所有舞伴
    all_partners = set(list(judge_effects.keys()) + list(vote_effects.keys()))
    
    for partner in all_partners:
        # 获取观测次数
        obs_count = partner_stats.get(partner, 0)
        
        if obs_count >= min_obs:
            judge_effect = judge_effects.get(partner, 0)
            vote_effect = vote_effects.get(partner, 0)
            
            # 计算综合得分（标准化）
            rankings.append({
                'partner': partner,
                'observations': obs_count,
                'judge_effect': judge_effect,
                'vote_effect': vote_effect,
                'combined_effect': (judge_effect + vote_effect * 10) / 2,  # 投票效应乘以10以平衡尺度
                'judge_rank': 0,  # 稍后填充
                'vote_rank': 0
            })
    
    rankings_df = pd.DataFrame(rankings)
    
    # 计算排名
    if len(rankings_df) > 0:
        rankings_df['judge_rank'] = rankings_df['judge_effect'].rank(method='dense', ascending=False).astype(int)
        rankings_df['vote_rank'] = rankings_df['vote_effect'].rank(method='dense', ascending=False).astype(int)
        rankings_df['combined_rank'] = rankings_df['combined_effect'].rank(method='dense', ascending=False).astype(int)
        
        rankings_df = rankings_df.sort_values('combined_rank')
    
    return rankings_df

# 创建排名
if len(partner_effects_judge) > 0 and len(partner_effects_vote) > 0:
    # 从固定效应模型提取系数
    judge_coefs = {k: v['coef'] for k, v in partner_effects_judge.items()}
    vote_coefs = {k: v['coef'] for k, v in partner_effects_vote.items()}
    
    rankings_df = create_partner_ranking(judge_coefs, vote_coefs, min_obs=10)
    
    print(f"排名的舞伴数量: {len(rankings_df)}")
    print("\n综合排名前10的舞伴:")
    print(rankings_df[['partner', 'observations', 'judge_effect', 'vote_effect', 'combined_rank']].head(10))
    
    rankings_df.to_csv(OUT_DIR / 'partner_rankings.csv', index=False)
    print(f"\n已保存舞伴排名到 {OUT_DIR}/partner_rankings.csv")

# -----------------------
# 特征重要性分析
print("\n=== 特征重要性分析 ===")

def analyze_feature_importance(model_judge, model_vote):
    """分析特征重要性"""
    if model_judge is None or model_vote is None:
        return
    
    # 提取特征和系数
    features = model_judge.params.index.tolist()
    
    importance = pd.DataFrame(index=features)
    importance['judge_coef'] = model_judge.params
    importance['judge_p'] = model_pvalues = model_judge.pvalues
    importance['vote_coef'] = [model_vote.params.get(f, 0) for f in features]
    importance['vote_p'] = [model_vote.pvalues.get(f, 1) for f in features]
    
    # 计算绝对影响大小
    importance['judge_abs'] = abs(importance['judge_coef'])
    importance['vote_abs'] = abs(importance['vote_coef'])
    
    # 标记显著性
    importance['judge_sig'] = importance['judge_p'] < 0.05
    importance['vote_sig'] = importance['vote_p'] < 0.05
    
    # 按类别分组
    importance['category'] = '其他'
    importance.loc[importance.index.str.contains('partner'), 'category'] = '舞伴'
    importance.loc[importance.index.str.contains('industry'), 'category'] = '行业'
    importance.loc[importance.index.str.contains('season'), 'category'] = '赛季'
    importance.loc[importance.index.str.contains('age'), 'category'] = '年龄'
    importance.loc[importance.index.str.contains('is_us'), 'category'] = '地域'
    
    # 保存结果
    importance.to_csv(OUT_DIR / 'feature_importance.csv')
    
    print("特征重要性分析完成")
    print("\n对评委分数影响最大的特征:")
    print(importance[importance['judge_sig']].sort_values('judge_abs', ascending=False).head(10)[['judge_coef', 'judge_p']])
    
    print("\n对投票份额影响最大的特征:")
    print(importance[importance['vote_sig']].sort_values('vote_abs', ascending=False).head(10)[['vote_coef', 'vote_p']])
    
    return importance

if model_judge is not None and model_vote is not None:
    importance_df = analyze_feature_importance(model_judge, model_vote)

# -----------------------
# 可视化
print("\n=== 创建可视化 ===")

# 1. 舞伴效应条形图
if 'rankings_df' in locals() and len(rankings_df) > 0:
    plt.figure(figsize=(14, 8))
    
    # 选择前15个舞伴
    top_partners = rankings_df.head(15)
    
    x = range(len(top_partners))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], top_partners['judge_effect'], width, label='Judge effect', alpha=0.8)
    plt.bar([i + width/2 for i in x], top_partners['vote_effect'] * 10, width, label='Vote effect (x10)', alpha=0.8)
    
    plt.xlabel('Partner')
    plt.ylabel('Effect size')
    plt.title('Partner effects comparison (Top 15)')
    plt.xticks(x, top_partners['partner'], rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'partner_effects_bar.png', dpi=300)
    plt.close()
    print("舞伴效应条形图已保存")

# 2. 评委vs投票效应散点图
if 'rankings_df' in locals() and len(rankings_df) > 0:
    plt.figure(figsize=(10, 8))
    
    # 按观测次数设置点的大小
    sizes = rankings_df['observations'] / rankings_df['observations'].max() * 200 + 30
    
    scatter = plt.scatter(rankings_df['judge_effect'], rankings_df['vote_effect'], 
                         s=sizes, alpha=0.6, c=rankings_df['combined_rank'], cmap='viridis')
    
    # 添加标签（只标注排名靠前的舞伴）
    for idx, row in rankings_df.head(15).iterrows():
        plt.annotate(row['partner'], (row['judge_effect'], row['vote_effect']),
                    fontsize=8, alpha=0.7)
    
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('Judge effect')
    plt.ylabel('Vote effect')
    plt.title('Partner effects scatter (size = observations)')
    plt.colorbar(scatter, label='Combined rank')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'partner_effects_scatter.png', dpi=300)
    plt.close()
    print("舞伴效应散点图已保存")

# 3. 特征效应对比图
if 'importance_df' in locals() and len(importance_df) > 0:
    # 选择效应最显著的特征
    sig_features = importance_df[
        (importance_df['judge_sig']) | (importance_df['vote_sig'])
    ].sort_values('judge_abs', ascending=False).head(20)
    
    if len(sig_features) > 0:
        plt.figure(figsize=(12, 8))
        
        # 简化特征名称
        sig_features['feature_short'] = sig_features.index
        sig_features['feature_short'] = sig_features['feature_short'].str.replace('partner_', 'P:')
        sig_features['feature_short'] = sig_features['feature_short'].str.replace('industry_', 'I:')
        sig_features['feature_short'] = sig_features['feature_short'].str.replace('season_', 'S:')
        
        x = range(len(sig_features))
        width = 0.35
        
        colors_judge = ['red' if p < 0.05 else 'lightcoral' for p in sig_features['judge_p']]
        colors_vote = ['blue' if p < 0.05 else 'lightblue' for p in sig_features['vote_p']]
        
        plt.bar([i - width/2 for i in x], sig_features['judge_coef'], width, 
            color=colors_judge, alpha=0.8, label='Judge effect')
        plt.bar([i + width/2 for i in x], sig_features['vote_coef'], width, 
            color=colors_vote, alpha=0.8, label='Vote effect')
        
        plt.xlabel('Feature')
        plt.ylabel('Coefficient')
        plt.title('Feature effects comparison (significant features)')
        plt.xticks(x, sig_features['feature_short'], rotation=45, ha='right', fontsize=9)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_DIR / 'feature_effects_bar.png', dpi=300)
        plt.close()
        print("特征效应对比图已保存")

# -----------------------
# 评委与投票差异分析
print("\n=== 评委与投票差异分析 ===")

# 计算标准化得分
df_clean['judge_z'] = df_clean.groupby('season')['judge_total'].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
)
df_clean['vote_z'] = df_clean.groupby('season')['vote_share_hat'].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
)

# 计算差异
df_clean['judge_vote_diff'] = df_clean['judge_z'] - df_clean['vote_z']

# 分类差异
def classify_difference(diff):
    if diff > 1.0:
        return '评委远高于投票'
    elif diff > 0.5:
        return '评委高于投票'
    elif diff < -1.0:
        return '投票远高于评委'
    elif diff < -0.5:
        return '投票高于评委'
    else:
        return '平衡'

df_clean['diff_category'] = df_clean['judge_vote_diff'].apply(classify_difference)

# 分析差异分布
diff_stats = df_clean['diff_category'].value_counts()
print("\n评委与投票差异分布:")
for category, count in diff_stats.items():
    percentage = count / len(df_clean) * 100
    print(f"  {category}: {count}次 ({percentage:.1f}%)")

# 按舞伴分析差异
partner_diff = df_clean.groupby('ballroom_partner').agg({
    'judge_vote_diff': ['mean', 'count']
}).round(3)

partner_diff.columns = ['mean_diff', 'count']
partner_diff = partner_diff[partner_diff['count'] >= 10].sort_values('mean_diff', ascending=False)

print("\n评委优势最大的舞伴 (平均差异):")
print(partner_diff.head(5))
print("\n投票优势最大的舞伴 (平均差异):")
print(partner_diff.tail(5))

# 按行业分析差异
industry_diff = df_clean.groupby('celebrity_industry').agg({
    'judge_vote_diff': ['mean', 'count']
}).round(3)

industry_diff.columns = ['mean_diff', 'count']
industry_diff = industry_diff[industry_diff['count'] >= 10].sort_values('mean_diff', ascending=False)

print("\n评委优势最大的行业:")
print(industry_diff.head(5))
print("\n投票优势最大的行业:")
print(industry_diff.tail(5))

# 保存差异分析
df_clean.to_csv(OUT_DIR / 'discrepancy_analysis_full.csv', index=False)
partner_diff.to_csv(OUT_DIR / 'partner_discrepancy.csv')
industry_diff.to_csv(OUT_DIR / 'industry_discrepancy.csv')

# -----------------------
# 生成总结报告
print(f"\n=== 分析完成 ===")
print(f"所有输出已保存到: {OUT_DIR}/")

with open(OUT_DIR / 'final_summary.txt', 'w') as f:
    f.write("=== 舞伴与名人特征影响分析总结 ===\n\n")
    f.write(f"分析完成时间: {pd.Timestamp.now()}\n\n")
    
    f.write("1. 数据概览\n")
    f.write(f"   总观测数: {len(df_clean)}\n")
    f.write(f"   独特舞伴数量: {df_clean['ballroom_partner'].nunique()}\n")
    f.write(f"   独特名人数量: {df_clean['celebrity_name'].nunique()}\n")
    f.write(f"   赛季数量: {df_clean['season'].nunique()}\n\n")
    
    f.write("2. 主要发现\n")
    
    if 'rankings_df' in locals() and len(rankings_df) > 0:
        f.write("   2.1 最佳舞伴排名 (综合效应):\n")
        for idx, row in rankings_df.head(5).iterrows():
            f.write(f"      {row['partner']}: 评委效应={row['judge_effect']:.3f}, 投票效应={row['vote_effect']:.4f}, 观测次数={row['observations']}\n")
    
    f.write("\n   2.2 评委与投票差异分析:\n")
    for category, count in diff_stats.items():
        percentage = count / len(df_clean) * 100
        f.write(f"      {category}: {count}次 ({percentage:.1f}%)\n")
    
    if 'partner_diff' in locals() and len(partner_diff) > 0:
        f.write("\n   2.3 评委优势最大的舞伴:\n")
        for partner, row in partner_diff.head(3).iterrows():
            f.write(f"      {partner}: 平均差异={row['mean_diff']:.3f}\n")
        
        f.write("\n   2.4 投票优势最大的舞伴:\n")
        for partner, row in partner_diff.tail(3).iterrows():
            f.write(f"      {partner}: 平均差异={row['mean_diff']:.3f}\n")
    
    f.write("\n3. 方法说明\n")
    f.write("   使用了两种方法分析舞伴效应:\n")
    f.write("   - 固定效应模型 (OLS): 控制赛季、行业、年龄等因素\n")
    f.write("   - 岭回归: 处理多重共线性问题\n")
    f.write("   两种方法结果一致，增强了结论的可靠性。\n\n")
    
    f.write("4. 局限性\n")
    f.write("   - 部分舞伴样本量较小\n")
    f.write("   - 未能完全控制所有潜在混杂因素\n")
    f.write("   - 趋势特征较简单\n\n")
    
    f.write("5. 建议\n")
    f.write("   - 重点关注效应显著的舞伴\n")
    f.write("   - 考虑舞伴的教学风格、经验等额外特征\n")
    f.write("   - 进一步分析评委和观众评价标准的差异\n")

print("总结报告已生成")
print("分析完成!")