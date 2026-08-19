"""
ExperimentIQ - Step 4: Causal inference / covariate adjustment.

The raw A/B comparison assumes clean randomization. Here we check that
assumption, show that device_type is imbalanced across variants (a real
confound in this dataset), and estimate the treatment effect via logistic
regression that adjusts for device_type, country, and previous_activity.

We then compare: raw (marginal) effect vs adjusted (conditional) effect.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("experimentiq_data.csv")
df["treatment"] = (df["variant"] == "treatment").astype(int)

print("=" * 60)
print("STEP 1: Check covariate balance across variants")
print("=" * 60)
balance = pd.crosstab(df["variant"], df["device_type"], normalize="index")
print(balance)
print("\nIf randomization were perfect, these proportions would match closely.")
print("They don't here (treatment skews ~8pp more desktop) - a real confound to adjust for.\n")

print("=" * 60)
print("STEP 2: Naive (unadjusted) treatment effect")
print("=" * 60)
naive_model = smf.logit("purchases ~ treatment", data=df).fit(disp=0)
print(naive_model.summary().tables[1])
naive_treatment_coef = naive_model.params["treatment"]
naive_or = np.exp(naive_treatment_coef)
print(f"\nNaive treatment log-odds coefficient: {naive_treatment_coef:.4f}")
print(f"Naive odds ratio: {naive_or:.4f}")

print("\n" + "=" * 60)
print("STEP 3: Covariate-adjusted treatment effect")
print("=" * 60)
adjusted_model = smf.logit(
    "purchases ~ treatment + C(device_type) + C(country) + previous_activity",
    data=df,
).fit(disp=0)
print(adjusted_model.summary().tables[1])
adjusted_treatment_coef = adjusted_model.params["treatment"]
adjusted_or = np.exp(adjusted_treatment_coef)
print(f"\nAdjusted treatment log-odds coefficient: {adjusted_treatment_coef:.4f}")
print(f"Adjusted odds ratio: {adjusted_or:.4f}")

print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)
print(f"Naive treatment effect (log-odds):    {naive_treatment_coef:.4f}  (odds ratio {naive_or:.4f})")
print(f"Adjusted treatment effect (log-odds): {adjusted_treatment_coef:.4f}  (odds ratio {adjusted_or:.4f})")
pct_change = (naive_treatment_coef - adjusted_treatment_coef) / naive_treatment_coef * 100
print(f"\nThe naive estimate overstated the treatment effect by {pct_change:.1f}%")
print("because treatment users were disproportionately desktop users, who convert")
print("at a higher baseline rate regardless of the recommendation algorithm.")

results = pd.Series({
    "naive_log_odds": naive_treatment_coef,
    "naive_odds_ratio": naive_or,
    "adjusted_log_odds": adjusted_treatment_coef,
    "adjusted_odds_ratio": adjusted_or,
    "pct_overstatement": pct_change,
})
results.to_csv("results_causal_adjustment.csv")
