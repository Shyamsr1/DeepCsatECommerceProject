# DeepCSATProject - EDA + Hypothesis Testing Report

- Rows (after CSAT cleanup): **85,907**

- Columns: **22**


## CSAT Summary

- CSAT mean=4.242, median=5.000, std=1.379, min=1, max=5

- Interpretation: CSAT is ordinal (1–5). Many real-world CSAT datasets are non-normal; we validate via tests below.


## EDA Visuals (15 charts, no repeated chart types)


## Univariate (5 charts)


### U1. Histogram – CSAT Score distribution

**Why chosen:** Best for understanding the overall frequency shape (peaks, skew, concentration at 4–5 vs 1–2).

**Insights (from data):** Most common CSAT = **5**; Low(1-2) share = **14.6%**, High(4-5) share = **82.5%**.


### U2. Box Plot – Item_price spread (outliers & IQR)

**Why chosen:** Summarizes median + IQR quickly and highlights price outliers (common in eCommerce).

**Insights (from data):** Median price ≈ **979.00**, 95th percentile ≈ **31999.00** (indicates high-price outliers).


### U3. Violin Plot – connected_handling_time density

**Why chosen:** Shows the distribution density and whether handling times are heavy-tailed.

**Insights (from data):** Median handling time ≈ **427.00**; Long-tail indicator (p90) ≈ **753.20**.


### U4. Bar Chart – Ticket volume by channel_name (Top 10)

**Why chosen:** Bar chart is ideal for ranked categorical frequencies (shows workload concentration).

**Insights (from data):** Top channel = **Inbound** with **68142** tickets.


### U5. Pie Chart – Agent Shift distribution

**Why chosen:** Pie chart is useful for a quick composition view (only when categories are few).

**Insights (from data):** Largest shift group = **Morning** (~**48.2%**).


## Bivariate (5 charts)


### B1. Scatter – Item_price vs CSAT Score

**Why chosen:** Detects whether higher-priced items correlate with better/worse CSAT and reveals non-linear patterns.

**Insights (from data):** Pearson r ≈ **-0.123** (close to 0 means weak linear association).


### B2. Hexbin – connected_handling_time vs CSAT Score (density)

**Why chosen:** With many points, hexbin reveals density clusters better than scatter (avoids overplotting).

**Insights (how to read):** Look for dense regions at low vs high CSAT; a downward slope suggests longer handling reduces CSAT.


### B3. Line – Monthly average CSAT trend (order_date_time)

**Why chosen:** Time trend helps identify seasonality, policy changes, or performance drift.

**Insights (from data):** Best month avg CSAT = **2022-04** (5.000); Worst month = **2022-02** (2.500).


### B4. 100% Stacked Bar – CSAT bucket composition by channel (Top 6 channels)

**Why chosen:** Shows *composition* (quality mix) per channel, not just ticket volume.

**Insights (from data):** Channel with highest Low(1-2) share = **Email** (23.2%).


### B5. 2D Histogram – Item_price vs connected_handling_time

**Why chosen:** 2D histogram shows where most tickets concentrate in (price, handling) space.

**Insights (how to read):** Dense blocks indicate typical combinations; sparse areas show rare cases.


## Multivariate (5 charts)


### M1. Correlation Heatmap – numeric variables

**Why chosen:** Quickly summarizes linear relationships among numeric drivers.

**Insights (from data):** Strongest |corr| pair = **('Item_price', 'Item_price')**.


### M2. Errorbar Plot – mean CSAT by Tenure Bucket (variability)

**Why chosen:** Shows both central tendency and variability across tenure segments.

**Insights (from data):** Highest mean CSAT tenure = **61-90** (4.347); Lowest = **On Job Training** (4.145).


### M3. Parallel Coordinates – numeric profile by CSAT bucket

**Why chosen:** Compares multi-feature profiles across outcome groups (Low/Mid/High CSAT).

**Insights (how to read):** If Low-CSAT lines sit higher on handling time, it suggests longer handling associates with lower CSAT.


### M4. Scatter Matrix – pairwise numeric relationships

**Why chosen:** Fast visual scan of all pairwise numeric relationships + distributions.

**Insights (how to read):** Look for sloped clouds (correlation) and clusters/outliers.


### M5. Stacked Area – monthly ticket volume by top channels

**Why chosen:** Shows workload changes over time *and* how channels contribute (composition over time).

**Insights (how to read):** Spikes indicate surges; widening band for a channel indicates it’s taking more load.


## Hypothesis Testing (4 tests)


### H1. Normality Test – Is CSAT normally distributed? (D’Agostino K²)

**Why chosen:** Many models/tests assume normality. CSAT is ordinal; we test normality to decide parametric vs non-parametric tests.

**H0:** CSAT scores come from a normal distribution.

**H1:** CSAT scores do not come from a normal distribution.

Result: statistic=22553.8940, p-value=0

Decision: **Reject H0** (alpha=0.05)

**Insights:** If we reject H0, prefer non-parametric comparisons (Kruskal-Wallis) over ANOVA.


### H2. Kruskal–Wallis – Does CSAT differ across channels?

**Why chosen:** Compares multiple independent groups without requiring normality (good for ordinal CSAT).

**H0:** CSAT distributions are the same across channels.

**H1:** At least one channel has a different CSAT distribution.

Result: statistic=151.1141, p-value=1.53462e-33

Decision: **Reject H0** (alpha=0.05)

**Insights (from data):** Highest mean CSAT channel (top-6) = **Outcall** (4.270); Lowest = **Email** (3.899).


### H3. Chi-square – Is CSAT bucket independent of channel?

**Why chosen:** Tests whether outcome mix (Low/Mid/High) is associated with channel.

**H0:** channel_name and CSAT bucket are independent.

**H1:** channel_name and CSAT bucket are associated.

Result: chi2=193.0372, dof=4, p-value=1.17921e-40

Decision: **Reject H0** (alpha=0.05)

**Insights:** If we reject H0, some channels systematically have more Low-CSAT tickets → channel-specific improvement actions.


### H4. Spearman Correlation – Does handling time relate to CSAT?

**Why chosen:** Spearman is robust for non-normal / ordinal outcomes and captures monotonic relationships.

**H0:** Spearman correlation (rho) between handling time and CSAT is 0.

**H1:** Spearman correlation is not 0.

Result: rho=0.1138, p-value=0.0773332

Decision: **Fail to reject H0** (alpha=0.05)

**Insights:** Observed direction is **positive (longer time → higher CSAT)**. If significant, handling time is a controllable operational driver.
