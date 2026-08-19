"""
ExperimentIQ - Step 3: Power analysis.

Before looking at results, this determines how many users we'd actually need
to reliably detect a given minimum detectable effect (MDE), given a baseline
conversion rate, significance level, and desired power.
"""
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

df = pd.read_csv("experimentiq_data.csv")
baseline_rate = df[df["variant"] == "control"]["purchases"].mean()

power_analysis = NormalIndPower()

scenarios = [
    {"mde_abs": 0.005, "label": "0.5pp lift"},
    {"mde_abs": 0.010, "label": "1.0pp lift"},
    {"mde_abs": 0.020, "label": "2.0pp lift"},
    {"mde_abs": 0.030, "label": "3.0pp lift (roughly what we observed)"},
]

print("=" * 60)
print(f"POWER ANALYSIS (baseline conversion rate = {baseline_rate:.4%})")
print("=" * 60)

rows = []
for s in scenarios:
    p1 = baseline_rate
    p2 = baseline_rate + s["mde_abs"]
    effect_size = proportion_effectsize(p2, p1)
    n_required = power_analysis.solve_power(
        effect_size=effect_size, alpha=0.05, power=0.80, ratio=1.0, alternative="two-sided"
    )
    n_required_per_group = int(round(n_required))
    print(f"MDE = {s['label']:<35} -> effect size (h) = {effect_size:.4f} -> required n per group = {n_required_per_group:,}")
    rows.append({"mde_label": s["label"], "mde_abs": s["mde_abs"], "effect_size_h": effect_size, "n_required_per_group": n_required_per_group})

# What power did our actual experiment have, given the sample size we used?
n_per_group_actual = df[df["variant"] == "control"].shape[0]
observed_effect_size = proportion_effectsize(
    df[df["variant"] == "treatment"]["purchases"].mean(), baseline_rate
)
achieved_power = power_analysis.solve_power(
    effect_size=observed_effect_size, nobs1=n_per_group_actual, alpha=0.05, ratio=1.0, alternative="two-sided"
)
print(f"\nGiven our actual sample size (~{n_per_group_actual:,} per group) and the observed effect,")
print(f"achieved statistical power = {achieved_power:.4f}")

pd.DataFrame(rows).to_csv("results_power_analysis.csv", index=False)
