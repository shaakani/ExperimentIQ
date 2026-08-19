"""
ExperimentIQ - Step 5: Bayesian A/B testing.

Model each variant's conversion rate as a Beta distribution (conjugate prior
for a binomial likelihood), then use Monte Carlo sampling from the posteriors
to estimate P(treatment conversion rate > control conversion rate) - a much
more directly interpretable output for a business stakeholder than a p-value.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

df = pd.read_csv("experimentiq_data.csv")
control = df[df["variant"] == "control"]
treatment = df[df["variant"] == "treatment"]

n_control, conv_control = len(control), control["purchases"].sum()
n_treatment, conv_treatment = len(treatment), treatment["purchases"].sum()

# Weakly informative prior: Beta(1, 1) = uniform
prior_alpha, prior_beta = 1, 1

post_alpha_control = prior_alpha + conv_control
post_beta_control = prior_beta + (n_control - conv_control)

post_alpha_treatment = prior_alpha + conv_treatment
post_beta_treatment = prior_beta + (n_treatment - conv_treatment)

n_samples = 200_000
samples_control = np.random.beta(post_alpha_control, post_beta_control, n_samples)
samples_treatment = np.random.beta(post_alpha_treatment, post_beta_treatment, n_samples)

prob_treatment_better = np.mean(samples_treatment > samples_control)
expected_lift = np.mean(samples_treatment - samples_control)
lift_samples = samples_treatment - samples_control
lift_ci = np.percentile(lift_samples, [2.5, 97.5])

print("=" * 60)
print("BAYESIAN A/B TEST")
print("=" * 60)
print(f"Posterior control:   Beta({post_alpha_control}, {post_beta_control})  mean={post_alpha_control/(post_alpha_control+post_beta_control):.4%}")
print(f"Posterior treatment: Beta({post_alpha_treatment}, {post_beta_treatment})  mean={post_alpha_treatment/(post_alpha_treatment+post_beta_treatment):.4%}")
print(f"\nP(treatment conversion rate > control conversion rate) = {prob_treatment_better:.4%}")
print(f"Expected absolute lift (posterior mean): {expected_lift:.4%}")
print(f"95% credible interval for lift: ({lift_ci[0]:.4%}, {lift_ci[1]:.4%})")

# Plot posterior distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

x = np.linspace(0.09, 0.16, 500)
from scipy.stats import beta as beta_dist
axes[0].plot(x, beta_dist.pdf(x, post_alpha_control, post_beta_control), label="Control", color="#4C72B0")
axes[0].plot(x, beta_dist.pdf(x, post_alpha_treatment, post_beta_treatment), label="Treatment", color="#DD8452")
axes[0].set_title("Posterior distributions of conversion rate")
axes[0].set_xlabel("Conversion rate")
axes[0].set_ylabel("Density")
axes[0].legend()

axes[1].hist(lift_samples, bins=80, color="#55A868", alpha=0.8)
axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
axes[1].set_title("Posterior distribution of absolute lift\n(treatment - control)")
axes[1].set_xlabel("Absolute lift")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("bayesian_ab_test_posteriors.png", dpi=150)
print("\nSaved plot: bayesian_ab_test_posteriors.png")

results = pd.Series({
    "prob_treatment_better": prob_treatment_better,
    "expected_absolute_lift": expected_lift,
    "lift_ci_low": lift_ci[0],
    "lift_ci_high": lift_ci[1],
})
results.to_csv("results_bayesian_ab_test.csv")
