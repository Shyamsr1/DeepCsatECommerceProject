"""
eda_deepcsat.py
---------------
DeepCSATProject (eCommerce Customer Support) - EDA + Hypothesis Testing

INPUT:
- CSV path (default): /mnt/data/eCommerce_Customer_support_data.csv

OUTPUTS:
- outputs/eda/charts/*.png
- outputs/eda/eda_report.md

REQUIREMENTS:
pip install pandas numpy matplotlib scipy

Notes:
- Uses matplotlib only (no seaborn).
- Creates 15 charts total:
  - 5 Univariate
  - 5 Bivariate
  - 5 Multivariate
- Runs 4 hypothesis tests with full interpretations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pandas.plotting import scatter_matrix, parallel_coordinates
from scipy import stats


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    csv_path: str = "data/eCommerce_Customer_support_data.csv"
    out_dir: str = os.path.join(os.path.dirname(__file__), "outputs", "eda")
    charts_subdir: str = "charts"
    alpha: float = 0.05
    top_k: int = 10
    seed: int = 42


# ----------------------------
# Helpers
# ----------------------------
def _ensure_dirs(cfg: Config) -> Tuple[str, str]:
    os.makedirs(cfg.out_dir, exist_ok=True)
    charts_dir = os.path.join(cfg.out_dir, cfg.charts_subdir)
    os.makedirs(charts_dir, exist_ok=True)
    return cfg.out_dir, charts_dir


def _savefig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def _safe_num(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    return x.dropna()


def _md_h2(t: str) -> str:
    return f"\n## {t}\n"


def _md_h3(t: str) -> str:
    return f"\n### {t}\n"


def _decision(p: float, alpha: float) -> str:
    if pd.isna(p):
        return "Decision: Not computed (insufficient/invalid data)."
    return "Decision: **Reject H0**" if p < alpha else "Decision: **Fail to reject H0**"


def _top_counts(df: pd.DataFrame, col: str, k: int = 10) -> pd.Series:
    return df[col].astype(str).value_counts().head(k)


def _coerce_datetime(df: pd.DataFrame, col: str) -> None:
    # Handles mixed formats fairly well
    df[col] = pd.to_datetime(df[col], errors="coerce")


def _csat_bucket(csat: pd.Series) -> pd.Series:
    # Low: 1-2, Mid: 3, High: 4-5
    x = pd.to_numeric(csat, errors="coerce")
    out = pd.Series(index=csat.index, dtype="object")
    out[(x <= 2)] = "Low (1-2)"
    out[(x == 3)] = "Mid (3)"
    out[(x >= 4)] = "High (4-5)"
    return out


# ----------------------------
# Main runner
# ----------------------------
def run_eda(cfg: Config = Config()) -> Dict[str, str]:
    np.random.seed(cfg.seed)

    out_dir, charts_dir = _ensure_dirs(cfg)

    df = pd.read_csv(cfg.csv_path)

    # Expected columns from your file
    # 'CSAT Score' is the key numeric target
    CSAT = "CSAT Score"
    PRICE = "Item_price"
    HTIME = "connected_handling_time"
    CHANNEL = "channel_name"
    CATEGORY = "category"
    SUBCAT = "Sub-category"
    SHIFT = "Agent Shift"
    TENURE = "Tenure Bucket"
    ORDER_DT = "order_date_time"

    # Basic cleaning
    # Ensure CSAT numeric
    df[CSAT] = pd.to_numeric(df[CSAT], errors="coerce")
    df = df.dropna(subset=[CSAT]).copy()

    # Datetime features
    if ORDER_DT in df.columns:
        _coerce_datetime(df, ORDER_DT)
        df["order_month"] = df[ORDER_DT].dt.to_period("M").astype(str)
    else:
        df["order_month"] = np.nan

    # Derived CSAT bucket (for composition / hypothesis tests)
    df["csat_bucket"] = _csat_bucket(df[CSAT])

    # Numeric cleanup
    if PRICE in df.columns:
        df[PRICE] = pd.to_numeric(df[PRICE], errors="coerce")
    if HTIME in df.columns:
        df[HTIME] = pd.to_numeric(df[HTIME], errors="coerce")

    md: List[str] = []
    md.append("# DeepCSATProject - EDA + Hypothesis Testing Report\n")
    md.append(f"- Rows (after CSAT cleanup): **{len(df):,}**\n")
    md.append(f"- Columns: **{df.shape[1]}**\n")

    # Quick CSAT stats
    cs = _safe_num(df[CSAT])
    md.append(_md_h2("CSAT Summary"))
    md.append(
        f"- CSAT mean={cs.mean():.3f}, median={cs.median():.3f}, std={cs.std(ddof=1):.3f}, "
        f"min={cs.min():.0f}, max={cs.max():.0f}\n"
    )
    md.append("- Interpretation: CSAT is ordinal (1–5). Many real-world CSAT datasets are non-normal; we validate via tests below.\n")

    # ==========================================================
    # 15 CHARTS (NO repeated chart types)
    # ==========================================================
    md.append(_md_h2("EDA Visuals (15 charts, no repeated chart types)"))

    # ----------------------------
    # 5 UNIVARIATE (unique types)
    # ----------------------------
    md.append(_md_h2("Univariate (5 charts)"))

    # U1) Histogram (CSAT distribution)
    title = "U1. Histogram – CSAT Score distribution"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Best for understanding the overall frequency shape (peaks, skew, concentration at 4–5 vs 1–2).\n")
    plt.figure()
    plt.hist(cs, bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    plt.title("CSAT Score Distribution (Histogram)")
    plt.xlabel("CSAT Score")
    plt.ylabel("Count")
    _savefig(os.path.join(charts_dir, "U1_hist_csat.png"))
    md.append(f"**Insights (from data):** Most common CSAT = **{int(cs.value_counts().idxmax())}**; "
              f"Low(1-2) share = **{(df['csat_bucket'].eq('Low (1-2)').mean()*100):.1f}%**, "
              f"High(4-5) share = **{(df['csat_bucket'].eq('High (4-5)').mean()*100):.1f}%**.\n")

    # U2) Boxplot (Item price)
    title = "U2. Box Plot – Item_price spread (outliers & IQR)"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Summarizes median + IQR quickly and highlights price outliers (common in eCommerce).\n")
    if PRICE in df.columns:
        x = _safe_num(df[PRICE])
        plt.figure()
        plt.boxplot(x, vert=True)
        plt.title("Item Price (Box Plot)")
        plt.ylabel("Item_price")
        _savefig(os.path.join(charts_dir, "U2_box_item_price.png"))
        md.append(f"**Insights (from data):** Median price ≈ **{x.median():.2f}**, "
                  f"95th percentile ≈ **{np.percentile(x, 95):.2f}** (indicates high-price outliers).\n")
    else:
        md.append("Skipped (Item_price not found).\n")

    # U3) Violin plot (Handling time)
    title = "U3. Violin Plot – connected_handling_time density"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Shows the distribution density and whether handling times are heavy-tailed.\n")
    if HTIME in df.columns:
        ht = _safe_num(df[HTIME])
        plt.figure()
        plt.violinplot(ht, showmeans=True, showmedians=True)
        plt.title("Connected Handling Time (Violin Plot)")
        plt.ylabel("connected_handling_time")
        _savefig(os.path.join(charts_dir, "U3_violin_handling_time.png"))
        md.append(f"**Insights (from data):** Median handling time ≈ **{ht.median():.2f}**; "
                  f"Long-tail indicator (p90) ≈ **{np.percentile(ht, 90):.2f}**.\n")
    else:
        md.append("Skipped (connected_handling_time not found).\n")

    # U4) Bar chart (Channel volume)
    title = "U4. Bar Chart – Ticket volume by channel_name (Top 10)"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Bar chart is ideal for ranked categorical frequencies (shows workload concentration).\n")
    if CHANNEL in df.columns:
        top_ch = _top_counts(df, CHANNEL, cfg.top_k)
        plt.figure()
        plt.bar(top_ch.index, top_ch.values)
        plt.title("Top Channels by Ticket Volume (Bar)")
        plt.xlabel("channel_name")
        plt.ylabel("Tickets")
        plt.xticks(rotation=45, ha="right")
        _savefig(os.path.join(charts_dir, "U4_bar_channel_volume.png"))
        md.append(f"**Insights (from data):** Top channel = **{top_ch.index[0]}** with **{int(top_ch.iloc[0])}** tickets.\n")
    else:
        md.append("Skipped (channel_name not found).\n")

    # U5) Pie chart (Agent Shift)
    title = "U5. Pie Chart – Agent Shift distribution"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Pie chart is useful for a quick composition view (only when categories are few).\n")
    if SHIFT in df.columns:
        sh = df[SHIFT].astype(str).value_counts().head(6)
        plt.figure()
        plt.pie(sh.values, labels=sh.index, autopct="%1.1f%%")
        plt.title("Agent Shift Composition (Pie)")
        _savefig(os.path.join(charts_dir, "U5_pie_agent_shift.png"))
        md.append(f"**Insights (from data):** Largest shift group = **{sh.index[0]}** (~**{(sh.iloc[0]/sh.sum()*100):.1f}%**).\n")
    else:
        md.append("Skipped (Agent Shift not found).\n")

    # ----------------------------
    # 5 BIVARIATE (unique types)
    # ----------------------------
    md.append(_md_h2("Bivariate (5 charts)"))

    # B1) Scatter: Item_price vs CSAT
    title = "B1. Scatter – Item_price vs CSAT Score"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Detects whether higher-priced items correlate with better/worse CSAT and reveals non-linear patterns.\n")
    if PRICE in df.columns:
        d = df[[PRICE, CSAT]].dropna()
        plt.figure()
        plt.scatter(d[PRICE], d[CSAT], alpha=0.15)
        plt.title("Item_price vs CSAT (Scatter)")
        plt.xlabel("Item_price")
        plt.ylabel("CSAT Score")
        _savefig(os.path.join(charts_dir, "B1_scatter_price_vs_csat.png"))
        md.append(f"**Insights (from data):** Pearson r ≈ **{np.corrcoef(d[PRICE], d[CSAT])[0,1]:.3f}** "
                  f"(close to 0 means weak linear association).\n")
    else:
        md.append("Skipped (Item_price not found).\n")

    # B2) Hexbin: handling_time vs CSAT
    title = "B2. Hexbin – connected_handling_time vs CSAT Score (density)"
    md.append(_md_h3(title))
    md.append("**Why chosen:** With many points, hexbin reveals density clusters better than scatter (avoids overplotting).\n")
    if HTIME in df.columns:
        d = df[[HTIME, CSAT]].dropna()
        plt.figure()
        plt.hexbin(d[HTIME], d[CSAT], gridsize=40, mincnt=1)
        plt.title("Handling Time vs CSAT (Hexbin Density)")
        plt.xlabel("connected_handling_time")
        plt.ylabel("CSAT Score")
        plt.colorbar(label="Count")
        _savefig(os.path.join(charts_dir, "B2_hexbin_handling_vs_csat.png"))
        md.append("**Insights (how to read):** Look for dense regions at low vs high CSAT; "
                  "a downward slope suggests longer handling reduces CSAT.\n")
    else:
        md.append("Skipped (connected_handling_time not found).\n")

    # B3) Line chart: monthly average CSAT
    title = "B3. Line – Monthly average CSAT trend (order_date_time)"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Time trend helps identify seasonality, policy changes, or performance drift.\n")
    if "order_month" in df.columns and df["order_month"].notna().any():
        m = df.dropna(subset=["order_month"]).groupby("order_month")[CSAT].mean()
        m = m.sort_index()
        plt.figure()
        plt.plot(m.index, m.values, marker="o")
        plt.title("Monthly Average CSAT (Line)")
        plt.xlabel("Month")
        plt.ylabel("Average CSAT")
        plt.xticks(rotation=45, ha="right")
        _savefig(os.path.join(charts_dir, "B3_line_monthly_avg_csat.png"))
        md.append(f"**Insights (from data):** Best month avg CSAT = **{m.idxmax()}** ({m.max():.3f}); "
                  f"Worst month = **{m.idxmin()}** ({m.min():.3f}).\n")
    else:
        md.append("Skipped (order_date_time not usable).\n")

    # B4) 100% stacked bar: CSAT bucket composition by channel
    title = "B4. 100% Stacked Bar – CSAT bucket composition by channel (Top 6 channels)"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Shows *composition* (quality mix) per channel, not just ticket volume.\n")
    if CHANNEL in df.columns:
        top6 = df[CHANNEL].astype(str).value_counts().head(6).index.tolist()
        sub = df[df[CHANNEL].astype(str).isin(top6)].copy()
        ct = pd.crosstab(sub[CHANNEL].astype(str), sub["csat_bucket"]).reindex(index=top6)
        pct = ct.div(ct.sum(axis=1), axis=0).fillna(0.0)

        plt.figure()
        bottom = np.zeros(len(pct))
        for col in pct.columns:
            plt.bar(pct.index, pct[col].values, bottom=bottom, label=col)
            bottom += pct[col].values

        plt.title("CSAT Bucket Mix by Channel (100% Stacked Bar)")
        plt.xlabel("channel_name")
        plt.ylabel("Proportion")
        plt.xticks(rotation=45, ha="right")
        plt.legend()
        _savefig(os.path.join(charts_dir, "B4_stackedbar_csat_bucket_by_channel.png"))

        # Insight: channel with highest low share
        low_share = pct.get("Low (1-2)", pd.Series(index=pct.index, data=0.0))
        md.append(f"**Insights (from data):** Channel with highest Low(1-2) share = **{low_share.idxmax()}** "
                  f"({low_share.max()*100:.1f}%).\n")
    else:
        md.append("Skipped (channel_name not found).\n")

    # B5) 2D Histogram: Item_price vs Handling time
    title = "B5. 2D Histogram – Item_price vs connected_handling_time"
    md.append(_md_h3(title))
    md.append("**Why chosen:** 2D histogram shows where most tickets concentrate in (price, handling) space.\n")
    if PRICE in df.columns and HTIME in df.columns:
        d = df[[PRICE, HTIME]].dropna()
        plt.figure()
        plt.hist2d(d[PRICE], d[HTIME], bins=40)
        plt.title("Item_price vs Handling Time (2D Histogram)")
        plt.xlabel("Item_price")
        plt.ylabel("connected_handling_time")
        plt.colorbar(label="Count")
        _savefig(os.path.join(charts_dir, "B5_hist2d_price_vs_handling.png"))
        md.append("**Insights (how to read):** Dense blocks indicate typical combinations; sparse areas show rare cases.\n")
    else:
        md.append("Skipped (need Item_price and connected_handling_time).\n")

    # ----------------------------
    # 5 MULTIVARIATE (unique types)
    # ----------------------------
    md.append(_md_h2("Multivariate (5 charts)"))

    # M1) Correlation heatmap (numeric)
    title = "M1. Correlation Heatmap – numeric variables"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Quickly summarizes linear relationships among numeric drivers.\n")
    num_cols = [c for c in [CSAT, PRICE, HTIME] if c in df.columns]
    if len(num_cols) >= 2:
        d = df[num_cols].dropna()
        corr = d.corr(numeric_only=True)
        plt.figure()
        plt.imshow(corr.values)
        plt.title("Correlation Heatmap (Numeric)")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
        plt.yticks(range(len(corr.index)), corr.index)
        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                plt.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center")
        plt.colorbar(label="Correlation")
        _savefig(os.path.join(charts_dir, "M1_heatmap_corr_numeric.png"))
        md.append(f"**Insights (from data):** Strongest |corr| pair = "
                  f"**{corr.abs().unstack().sort_values(ascending=False).index[1]}**.\n")
    else:
        md.append("Skipped (not enough numeric columns).\n")

    # M2) Errorbar plot – mean CSAT by Tenure Bucket (with std)
    title = "M2. Errorbar Plot – mean CSAT by Tenure Bucket (variability)"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Shows both central tendency and variability across tenure segments.\n")
    if TENURE in df.columns:
        g = df.dropna(subset=[TENURE]).groupby(df[TENURE].astype(str))[CSAT]
        mean = g.mean()
        std = g.std(ddof=1).fillna(0.0)
        # Keep an order that is stable (alphabetical) unless you have a known order
        mean = mean.sort_index()
        std = std.reindex(mean.index)

        plt.figure()
        plt.errorbar(mean.index, mean.values, yerr=std.values, fmt="o-")
        plt.title("Mean CSAT by Tenure Bucket (Error Bars = Std Dev)")
        plt.xlabel("Tenure Bucket")
        plt.ylabel("Mean CSAT")
        plt.xticks(rotation=45, ha="right")
        _savefig(os.path.join(charts_dir, "M2_errorbar_mean_csat_by_tenure.png"))

        md.append(f"**Insights (from data):** Highest mean CSAT tenure = **{mean.idxmax()}** ({mean.max():.3f}); "
                  f"Lowest = **{mean.idxmin()}** ({mean.min():.3f}).\n")
    else:
        md.append("Skipped (Tenure Bucket not found).\n")

    # M3) Parallel coordinates – standardized numeric, colored by CSAT bucket
    title = "M3. Parallel Coordinates – numeric profile by CSAT bucket"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Compares multi-feature profiles across outcome groups (Low/Mid/High CSAT).\n")
    pc_cols = [c for c in [PRICE, HTIME] if c in df.columns]
    if len(pc_cols) >= 1:
        tmp = df[pc_cols + ["csat_bucket"]].dropna()
        # sample to keep plot readable
        tmp = tmp.sample(min(1500, len(tmp)), random_state=cfg.seed).copy()
        # standardize numeric
        for c in pc_cols:
            tmp[c] = (tmp[c] - tmp[c].mean()) / (tmp[c].std(ddof=1) + 1e-9)
        plt.figure(figsize=(10, 5))
        parallel_coordinates(tmp, "csat_bucket", cols=pc_cols, alpha=0.15)
        plt.title("Parallel Coordinates (Standardized Numeric) by CSAT Bucket")
        plt.ylabel("Standardized Value (z-score)")
        _savefig(os.path.join(charts_dir, "M3_parallel_coordinates_by_csat_bucket.png"))
        md.append("**Insights (how to read):** If Low-CSAT lines sit higher on handling time, it suggests longer handling associates with lower CSAT.\n")
    else:
        md.append("Skipped (no usable numeric columns for parallel coords).\n")

    # M4) Scatter matrix – numeric relationships
    title = "M4. Scatter Matrix – pairwise numeric relationships"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Fast visual scan of all pairwise numeric relationships + distributions.\n")
    if len(num_cols) >= 2:
        tmp = df[num_cols].dropna().sample(min(4000, df[num_cols].dropna().shape[0]), random_state=cfg.seed)
        ax = scatter_matrix(tmp, alpha=0.2, figsize=(8, 8), diagonal="hist")
        plt.suptitle("Scatter Matrix (Numeric)", y=1.02)
        _savefig(os.path.join(charts_dir, "M4_scatter_matrix_numeric.png"))
        md.append("**Insights (how to read):** Look for sloped clouds (correlation) and clusters/outliers.\n")
    else:
        md.append("Skipped (not enough numeric columns).\n")

    # M5) Stacked area chart – monthly ticket volume by top channels
    title = "M5. Stacked Area – monthly ticket volume by top channels"
    md.append(_md_h3(title))
    md.append("**Why chosen:** Shows workload changes over time *and* how channels contribute (composition over time).\n")
    if CHANNEL in df.columns and df["order_month"].notna().any():
        top5 = df[CHANNEL].astype(str).value_counts().head(5).index.tolist()
        sub = df[df[CHANNEL].astype(str).isin(top5)].dropna(subset=["order_month"]).copy()
        pivot = pd.pivot_table(
            sub,
            index="order_month",
            columns=sub[CHANNEL].astype(str),
            values=CSAT,
            aggfunc="count",
            fill_value=0
        ).sort_index()
        plt.figure(figsize=(10, 5))
        plt.stackplot(pivot.index, pivot.T.values, labels=pivot.columns)
        plt.title("Monthly Ticket Volume by Channel (Stacked Area)")
        plt.xlabel("Month")
        plt.ylabel("Tickets")
        plt.xticks(rotation=45, ha="right")
        plt.legend(loc="upper left", ncol=2)
        _savefig(os.path.join(charts_dir, "M5_stacked_area_volume_by_channel.png"))
        md.append("**Insights (how to read):** Spikes indicate surges; widening band for a channel indicates it’s taking more load.\n")
    else:
        md.append("Skipped (need channel_name + order_date_time).\n")

    # ==========================================================
    # 4 HYPOTHESIS TESTS (with decisions)
    # ==========================================================
    md.append(_md_h2("Hypothesis Testing (4 tests)"))
    alpha = cfg.alpha

    # H1) Normality test for CSAT (D'Agostino's K^2) - large-n friendly
    md.append(_md_h3("H1. Normality Test – Is CSAT normally distributed? (D’Agostino K²)"))
    md.append("**Why chosen:** Many models/tests assume normality. CSAT is ordinal; we test normality to decide parametric vs non-parametric tests.\n")
    md.append("**H0:** CSAT scores come from a normal distribution.\n")
    md.append("**H1:** CSAT scores do not come from a normal distribution.\n")
    if len(cs) >= 20:
        stat, p = stats.normaltest(cs)
        md.append(f"Result: statistic={stat:.4f}, p-value={p:.6g}\n")
        md.append(f"{_decision(p, alpha)} (alpha={alpha})\n")
        md.append("**Insights:** If we reject H0, prefer non-parametric comparisons (Kruskal-Wallis) over ANOVA.\n")
    else:
        md.append("Not enough data for normaltest.\n")

    # H2) Kruskal-Wallis: CSAT differs by channel?
    md.append(_md_h3("H2. Kruskal–Wallis – Does CSAT differ across channels?"))
    md.append("**Why chosen:** Compares multiple independent groups without requiring normality (good for ordinal CSAT).\n")
    md.append("**H0:** CSAT distributions are the same across channels.\n")
    md.append("**H1:** At least one channel has a different CSAT distribution.\n")
    if CHANNEL in df.columns:
        # Use top 6 channels to keep groups meaningful
        top = df[CHANNEL].astype(str).value_counts().head(6).index.tolist()
        groups = []
        for ch in top:
            vals = df.loc[df[CHANNEL].astype(str) == ch, CSAT].dropna()
            if len(vals) >= 30:
                groups.append(vals.values)
        if len(groups) >= 2:
            stat, p = stats.kruskal(*groups)
            md.append(f"Result: statistic={stat:.4f}, p-value={p:.6g}\n")
            md.append(f"{_decision(p, alpha)} (alpha={alpha})\n")
            # Add quick descriptive insight
            means = df[df[CHANNEL].astype(str).isin(top)].groupby(df[CHANNEL].astype(str))[CSAT].mean().sort_values(ascending=False)
            md.append(f"**Insights (from data):** Highest mean CSAT channel (top-6) = **{means.index[0]}** ({means.iloc[0]:.3f}); "
                      f"Lowest = **{means.index[-1]}** ({means.iloc[-1]:.3f}).\n")
        else:
            md.append("Not enough group data (need >=2 channels with sufficient samples).\n")
    else:
        md.append("Skipped (channel_name not found).\n")

    # H3) Chi-square independence: Channel vs CSAT bucket
    md.append(_md_h3("H3. Chi-square – Is CSAT bucket independent of channel?"))
    md.append("**Why chosen:** Tests whether outcome mix (Low/Mid/High) is associated with channel.\n")
    md.append("**H0:** channel_name and CSAT bucket are independent.\n")
    md.append("**H1:** channel_name and CSAT bucket are associated.\n")
    if CHANNEL in df.columns:
        top = df[CHANNEL].astype(str).value_counts().head(6).index.tolist()
        sub = df[df[CHANNEL].astype(str).isin(top)].dropna(subset=["csat_bucket"])
        table = pd.crosstab(sub[CHANNEL].astype(str), sub["csat_bucket"])
        if table.shape[0] >= 2 and table.shape[1] >= 2:
            chi2, p, dof, expected = stats.chi2_contingency(table)
            md.append(f"Result: chi2={chi2:.4f}, dof={dof}, p-value={p:.6g}\n")
            md.append(f"{_decision(p, alpha)} (alpha={alpha})\n")
            md.append("**Insights:** If we reject H0, some channels systematically have more Low-CSAT tickets → channel-specific improvement actions.\n")
        else:
            md.append("Not enough contingency data.\n")
    else:
        md.append("Skipped (channel_name not found).\n")

    # H4) Spearman correlation: Handling time vs CSAT
    md.append(_md_h3("H4. Spearman Correlation – Does handling time relate to CSAT?"))
    md.append("**Why chosen:** Spearman is robust for non-normal / ordinal outcomes and captures monotonic relationships.\n")
    md.append("**H0:** Spearman correlation (rho) between handling time and CSAT is 0.\n")
    md.append("**H1:** Spearman correlation is not 0.\n")
    if HTIME in df.columns:
        d = df[[HTIME, CSAT]].dropna()
        if len(d) >= 50:
            rho, p = stats.spearmanr(d[HTIME].values, d[CSAT].values)
            md.append(f"Result: rho={rho:.4f}, p-value={p:.6g}\n")
            md.append(f"{_decision(p, alpha)} (alpha={alpha})\n")
            direction = "negative (longer time → lower CSAT)" if rho < 0 else "positive (longer time → higher CSAT)"
            md.append(f"**Insights:** Observed direction is **{direction}**. If significant, handling time is a controllable operational driver.\n")
        else:
            md.append("Not enough paired samples.\n")
    else:
        md.append("Skipped (connected_handling_time not found).\n")

    # ==========================================================
    # Write report
    # ==========================================================
    report_path = os.path.join(out_dir, "eda_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    return {"report_md": report_path, "charts_dir": charts_dir}


# CLI usage
if __name__ == "__main__":
    paths = run_eda()
    print("EDA complete.")
    print("Report:", paths["report_md"])
    print("Charts:", paths["charts_dir"])