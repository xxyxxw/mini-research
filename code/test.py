import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
from pathlib import Path


# ============================================================
# ファイル設定
# ============================================================
EXCEL_PATH = r"C:\Users\wyuto\Downloads\shibaura\Lab\卒業研究1\mini\mini-research\data.xlsx"

# グラフの保存先：この test.py があるフォルダ
OUTPUT_DIR = Path(__file__).resolve().parent


# ============================================================
# Excel読み込み
# ============================================================
# header=1 は「Excelの2行目を列名として使う」という意味
# usecols="B:G" は B列〜G列だけを読み込むという意味
df = pd.read_excel(
    EXCEL_PATH,
    sheet_name=0,
    header=1,
    usecols="B:G",
    engine="openpyxl"
)

# 列名の前後に余計な空白があった場合に削除
df.columns = df.columns.astype(str).str.strip()

print("読み込んだ列名:")
print(df.columns.tolist())
print("\n先頭5行:")
print(df.head())


# ============================================================
# 列名を分析しやすい名前に変更
# ============================================================
df = df.rename(columns={
    "the 6 p.m._user": "users_18h",
    "bs_length(m)": "bs_length_m",
    "ave_speed_mbps": "speed_down_mbps"
})

# 使用する列
USE_COLS = [
    "station",
    "daily_users",
    "users_18h",
    "bs_length_m",
    "speed_down_mbps",
    "ping"
]

# 説明変数と目的変数
# 説明変数：駅利用者数、基地局間隔/基地局関連指標
# 目的変数：下り通信速度
EXPLANATORY_VARS = ["daily_users", "bs_length_m"]
TARGET_VAR = "speed_down_mbps"


# ============================================================
# 必要な列があるか確認
# ============================================================
missing_cols = [col for col in USE_COLS if col not in df.columns]

if missing_cols:
    raise ValueError(f"次の列がExcel内に見つかりません: {missing_cols}")

df = df[USE_COLS].copy()


# ============================================================
# 数値データの前処理
# ============================================================
# カンマ付き数値が文字列として読まれても対応できるようにする
NUMERIC_COLS = [
    "daily_users",
    "users_18h",
    "bs_length_m",
    "speed_down_mbps",
    "ping"
]

for col in NUMERIC_COLS:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")


print("\n整形後のデータ:")
print(df)

print("\n基本統計量:")
print(df.describe())


# ============================================================
# 欠損値チェック
# ============================================================
missing = df[EXPLANATORY_VARS + [TARGET_VAR]].isna().sum()

if missing.sum() > 0:
    print("\n[警告] 欠損値があります。以下の列に欠損があります:")
    print(missing[missing > 0])

# OLSに使うデータだけ欠損値を除外
analysis_df = df.dropna(subset=EXPLANATORY_VARS + [TARGET_VAR]).copy()

print("\n重回帰分析に使用するデータ:")
print(analysis_df)

# サンプル数チェック
if len(analysis_df) <= len(EXPLANATORY_VARS) + 1:
    raise ValueError(
        "サンプル数が少なすぎます。説明変数の数に対して、分析に使えるデータ数が不足しています。"
    )


# ============================================================
# 重回帰分析（OLS）
# ============================================================
X = sm.add_constant(analysis_df[EXPLANATORY_VARS], has_constant="add")
y = analysis_df[TARGET_VAR]

model = sm.OLS(y, X).fit()

print("\n" + "=" * 60)
print("重回帰分析 OLS 結果")
print("=" * 60)
print(model.summary())


# ============================================================
# 信頼度指標のサマリー表示
# ============================================================
print("\n" + "=" * 60)
print("信頼度指標サマリー")
print("=" * 60)

print(f"R2:             {model.rsquared:.4f}")
print(f"Adjusted R2:    {model.rsquared_adj:.4f}")
print(f"F統計量:         {model.fvalue:.4f}  (p={model.f_pvalue:.4g})")
print(f"サンプル数 n:    {int(model.nobs)}")

conf_int = model.conf_int(alpha=0.05)
conf_int.columns = ["2.5%", "97.5%"]

summary_df = pd.DataFrame({
    "係数": model.params,
    "標準誤差": model.bse,
    "t値": model.tvalues,
    "p値": model.pvalues,
}).join(conf_int)

print("\n係数と95%信頼区間:")
print(summary_df)


# ============================================================
# 多重共線性チェック（VIF）
# ============================================================
print("\n" + "=" * 60)
print("多重共線性チェック")
print("=" * 60)
print("VIFの目安: 10以上で要注意、5以上で注意")

X_vif = sm.add_constant(analysis_df[EXPLANATORY_VARS], has_constant="add")

vif_df = pd.DataFrame({
    "変数": X_vif.columns,
    "VIF": [
        variance_inflation_factor(X_vif.values, i)
        for i in range(X_vif.shape[1])
    ]
})

# const は切片なので、説明変数だけ表示
print(vif_df[vif_df["変数"] != "const"])


# ============================================================
# Durbin-Watson
# ============================================================
dw = sm.stats.durbin_watson(model.resid)

print(f"\nDurbin-Watson: {dw:.4f}")
print("目安: 2に近いほど残差の自己相関が小さい")


# ============================================================
# 残差診断プロット
# ============================================================
plt.rcParams["font.family"] = "MS Gothic"

fig_diag, axes_diag = plt.subplots(1, 2, figsize=(12, 5))

# 残差プロット
axes_diag[0].scatter(
    model.fittedvalues,
    model.resid,
    alpha=0.6,
    color="#378ADD"
)
axes_diag[0].axhline(0, color="#D85A30", linewidth=1.5)
axes_diag[0].set_xlabel("予測値")
axes_diag[0].set_ylabel("残差")
axes_diag[0].set_title("残差プロット（等分散性の確認）")

# Q-Qプロット
sm.qqplot(model.resid, line="45", fit=True, ax=axes_diag[1])
axes_diag[1].set_title("Q-Qプロット（正規性の確認）")

plt.tight_layout()

residual_path = OUTPUT_DIR / "residual_diagnostics.png"
plt.savefig(residual_path, dpi=150)
plt.show()

print(f"\n残差診断プロットを保存しました: {residual_path}")


# ============================================================
# 各説明変数ごとの関係をプロット
# ============================================================
fig, axes = plt.subplots(
    1,
    len(EXPLANATORY_VARS),
    figsize=(6 * len(EXPLANATORY_VARS), 5)
)

if len(EXPLANATORY_VARS) == 1:
    axes = [axes]

means = analysis_df[EXPLANATORY_VARS].mean()

for ax, var in zip(axes, EXPLANATORY_VARS):
    # 実測データの散布図
    ax.scatter(
        analysis_df[var],
        analysis_df[TARGET_VAR],
        alpha=0.6,
        color="#378ADD",
        label="実測データ"
    )

    # 他の説明変数を平均値で固定した回帰直線
    x_range = np.linspace(
        analysis_df[var].min(),
        analysis_df[var].max(),
        100
    )

    other_vars = [v for v in EXPLANATORY_VARS if v != var]

    pred_input = pd.DataFrame({var: x_range})

    for ov in other_vars:
        pred_input[ov] = means[ov]

    pred_input = pred_input[EXPLANATORY_VARS]
    pred_input = sm.add_constant(pred_input, has_constant="add")

    pred = model.get_prediction(pred_input)
    pred_summary = pred.summary_frame(alpha=0.05)

    ax.plot(
        x_range,
        pred_summary["mean"].to_numpy(),
        color="#D85A30",
        linewidth=2,
        label="回帰直線（他変数固定）"
    )

    ax.fill_between(
        x_range,
        pred_summary["mean_ci_lower"].to_numpy(),
        pred_summary["mean_ci_upper"].to_numpy(),
        color="#D85A30",
        alpha=0.15,
        label="95%信頼区間"
    )

    coef = model.params[var]
    pval = model.pvalues[var]
    ci_low, ci_high = conf_int.loc[var]

    ax.set_title(
        f"{var}\n係数={coef:.3f} [{ci_low:.3f}, {ci_high:.3f}], p={pval:.4f}"
    )
    ax.set_xlabel(var)
    ax.set_ylabel(TARGET_VAR)
    ax.legend(fontsize=9)

plt.tight_layout()

comparison_path = OUTPUT_DIR / "variable_comparison.png"
plt.savefig(comparison_path, dpi=150)
plt.show()

print(f"変数別比較プロットを保存しました: {comparison_path}")


# ============================================================
# 注意
# ============================================================
print("\n" + "=" * 60)
