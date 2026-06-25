import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

CSV_PATH = r"C:\Users\Mr\OneDrive\デスクトップ\ゼミ\dummy_telecom_data_with_calc.csv"

# CSVには余分な空列・参考列(山手線駅名リスト)が含まれているため、
# 使用する列だけを指定して読み込む
USE_COLS = ["station", "daily_users", "congestion_rate", "users_18h", "bs_density", "speed_down_mbps"]

EXPLANATORY_VARS = ["daily_users", "bs_density"]   # 駅利用者数、基地局密度
TARGET_VAR       = "speed_down_mbps"                # 下り通信速度

df = pd.read_csv(CSV_PATH, usecols=USE_COLS)

print(df)
print(df.describe())

# ============================================================
# 重回帰分析（OLS）
# ============================================================
X = sm.add_constant(df[EXPLANATORY_VARS])
y = df[TARGET_VAR]
model = sm.OLS(y, X).fit()

print(model.summary())

# ============================================================
# 各説明変数ごとに目的変数との関係を個別にプロット
# ============================================================
fig, axes = plt.subplots(1, len(EXPLANATORY_VARS), figsize=(6*len(EXPLANATORY_VARS), 5))
if len(EXPLANATORY_VARS) == 1:
    axes = [axes]

means = df[EXPLANATORY_VARS].mean()
plt.rcParams['font.family'] = 'MS Gothic'
for ax, var in zip(axes, EXPLANATORY_VARS):
    # 実測データの散布図
    ax.scatter(df[var], df[TARGET_VAR], alpha=0.6, color="#378ADD", label="実測データ")

    # 他の変数を平均で固定した回帰直線
    x_range = np.linspace(df[var].min(), df[var].max(), 100)
    other_vars = [v for v in EXPLANATORY_VARS if v != var]

    pred_input = pd.DataFrame({var: x_range})
    for ov in other_vars:
        pred_input[ov] = means[ov]
    pred_input = pred_input[EXPLANATORY_VARS]
    pred_input = sm.add_constant(pred_input, has_constant="add")
    y_line = model.predict(pred_input)
    ax.plot(x_range, y_line, color="#D85A30", linewidth=2, label="回帰直線（他変数固定）")

    coef = model.params[var]
    pval = model.pvalues[var]
    ax.set_title(f"{var}\n係数={coef:.3f}, p={pval:.4f}")
    ax.set_xlabel(var)
    ax.set_ylabel(TARGET_VAR)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("variable_comparison.png", dpi=150)
plt.show()
