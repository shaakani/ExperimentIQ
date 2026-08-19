"""
ExperimentIQ - Step 2: Core A/B test analysis.

- Conversion rate per variant
- Absolute and relative lift
- Two-proportion z-test (hypothesis test)
- 95% confidence interval for the difference in proportions
- Effect size (Cohen's h)
"""
import sqlite3
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

df = pd.read_csv("experimentiq_data.csv")

control = df[df["variant"] == "control"]
treatment = df[df["variant"] == "treatment"]

n_control, n_treatment = len(control), len(treatment)
conv_control, conv_treatment = control["purchases"].sum(), treatment["purchases"].sum()

rate_control = conv_control / n_control
rate_treatment = conv_treatment / n_treatment

# --- SQL cross-check: compute the same per-variant conversion rates via a
# real SQL query (SQLite) as a sanity check against the pandas computation ---
con = sqlite3.connect(":memory:")
df.to_sql("experiment_data", con, index=False)

sql_result = pd.read_sql_query(
    """
    SELECT
        variant,
        COUNT(*) AS n,
        SUM(purchases) AS conversions,
        ROUND(1.0 * SUM(purchases) / COUNT(*), 6) AS conversion_rate
    FROM experiment_data
    GROUP BY variant
    """,
    con,
)
con.close()

sql_rate_control = sql_result.loc[sql_result["variant"] == "control", "conversion_rate"].iloc[0]
sql_rate_treatment = sql_result.loc[sql_result["variant"] == "treatment", "conversion_rate"].iloc[0]

assert abs(sql_rate_control - rate_control) < 1e-6, "SQL/pandas mismatch on control rate!"
assert abs(sql_rate_treatment - rate_treatment) < 1e-6, "SQL/pandas mismatch on treatment rate!"

print("=" * 60)
print("SQL CROSS-CHECK (SQLite)")
print("=" * 60)
print(sql_result.to_string(index=False))
print("Match confirmed - SQL and pandas produce identical conversion rates.\n")

absolute_lift = rate_treatment - rate_control
relative_lift = absolute_lift / rate_control

# Two-proportion z-test
count = np.array([conv_treatment, conv_control])
nobs = np.array([n_treatment, n_control])
z_stat, p_value = proportions_ztest(count, nobs, alternative="two-sided")

# 95% CI for each proportion (Wilson score interval)
ci_control = proportion_confint(conv_control, n_control, alpha=0.05, method="wilson")
ci_treatment = proportion_confint(conv_treatment, n_treatment, alpha=0.05, method="wilson")

# CI for the difference (normal approximation)
se_diff = np.sqrt(
    rate_control * (1 - rate_control) / n_control
    + rate_treatment * (1 - rate_treatment) / n_treatment
)
diff_ci_low = absolute_lift - 1.96 * se_diff
diff_ci_high = absolute_lift + 1.96 * se_diff

# Effect size: Cohen's h for two proportions
def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))

h = cohens_h(rate_treatment, rate_control)

print("=" * 60)
print("RAW A/B TEST RESULTS (no covariate adjustment)")
print("=" * 60)
print(f"Control:   n={n_control:,}  conversions={conv_control:,}  rate={rate_control:.4%}  95% CI={ci_control}")
print(f"Treatment: n={n_treatment:,}  conversions={conv_treatment:,}  rate={rate_treatment:.4%}  95% CI={ci_treatment}")
print(f"\nAbsolute lift: {absolute_lift:.4%}")
print(f"Relative lift: {relative_lift:.2%}")
print(f"95% CI for absolute lift: ({diff_ci_low:.4%}, {diff_ci_high:.4%})")
print(f"\nz-statistic: {z_stat:.4f}")
print(f"p-value: {p_value:.6f}")
print(f"Statistically significant at alpha=0.05: {p_value < 0.05}")
print(f"Cohen's h (effect size): {h:.4f}")

results = {
    "n_control": n_control, "n_treatment": n_treatment,
    "conv_control": int(conv_control), "conv_treatment": int(conv_treatment),
    "rate_control": rate_control, "rate_treatment": rate_treatment,
    "absolute_lift": absolute_lift, "relative_lift": relative_lift,
    "z_stat": z_stat, "p_value": p_value,
    "cohens_h": h,
}
pd.Series(results).to_csv("results_raw_ab_test.csv")
