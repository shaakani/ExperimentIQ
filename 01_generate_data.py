"""
ExperimentIQ - Step 1: Generate a realistic simulated e-commerce A/B test dataset.

Scenario: eBay-style product-page recommendation experiment.
Control = old recommendation algorithm, Treatment = new recommendation algorithm.

We deliberately build in:
- A genuine (modest) causal treatment effect on conversion.
- A device_type confounder: device_type affects both conversion AND has a slight
  (realistic, "randomization wasn't perfectly clean") imbalance across variants,
  so naive raw comparison and covariate-adjusted comparison will differ.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

N = 40000  # total users in the experiment

countries = ["US", "UK", "DE", "IN"]
country_probs = [0.40, 0.20, 0.15, 0.25]

device_types = ["mobile", "desktop"]

# --- Assign device type with a slight imbalance across variants (the confounding mechanism) ---
# Overall device split is 65% mobile / 35% desktop, but treatment assignment leaked
# very slightly more desktop users into treatment (e.g. an imperfect randomization bucket).
device_base_prob_mobile = 0.65

user_id = np.arange(1, N + 1)
country = np.random.choice(countries, size=N, p=country_probs)

# First decide variant with a *tiny* dependency on a latent assignment-bucket noise
# to simulate imperfect randomization (not usually visible, but present in real systems).
assignment_noise = np.random.normal(0, 1, size=N)
variant = np.where(assignment_noise > 0, "treatment", "control")

# Device type: mobile probability shifted slightly for treatment group (confounding)
device_mobile_prob = np.where(
    variant == "treatment",
    device_base_prob_mobile - 0.04,  # treatment group slightly less mobile-heavy
    device_base_prob_mobile + 0.04,  # control group slightly more mobile-heavy
)
device_type = np.array([
    np.random.choice(device_types, p=[p, 1 - p]) for p in device_mobile_prob
])

# Previous activity: number of prior sessions in last 30 days (Poisson)
previous_activity = np.random.poisson(lam=3.0, size=N)

# Sessions during the experiment window
sessions = np.random.poisson(lam=2.2, size=N) + 1

# --- True underlying conversion model (this is the "ground truth" we're trying to recover) ---
# Baseline log-odds of conversion
base_logit = -2.35  # baseline conversion rate roughly ~8.7%

# Device effect: desktop converts better than mobile
device_effect = np.where(device_type == "desktop", 0.35, 0.0)

# Country effect (small, realistic variation)
country_effect_map = {"US": 0.10, "UK": 0.05, "DE": 0.00, "IN": -0.15}
country_effect = np.array([country_effect_map[c] for c in country])

# Previous activity effect (more engaged users convert more)
activity_effect = 0.05 * previous_activity

# TRUE causal treatment effect (what we want to recover): +0.20 log-odds
true_treatment_effect = 0.20
treatment_effect = np.where(variant == "treatment", true_treatment_effect, 0.0)

logit = (
    base_logit
    + device_effect
    + country_effect
    + activity_effect
    + treatment_effect
    + np.random.normal(0, 0.15, size=N)  # idiosyncratic noise
)
conv_prob = 1 / (1 + np.exp(-logit))
converted = np.random.binomial(1, conv_prob)

# Clicks: correlated with sessions and conversion propensity
clicks = np.random.poisson(lam=sessions * 0.8 + conv_prob * 2)

# Revenue: only for converters, log-normal spend
revenue = np.where(
    converted == 1,
    np.round(np.random.lognormal(mean=3.6, sigma=0.5, size=N), 2),
    0.0,
)

df = pd.DataFrame({
    "user_id": user_id,
    "variant": variant,
    "device_type": device_type,
    "country": country,
    "previous_activity": previous_activity,
    "sessions": sessions,
    "clicks": clicks,
    "purchases": converted,
    "revenue": revenue,
})

df.to_csv("experimentiq_data.csv", index=False)

print("Generated dataset:", df.shape)
print(df.head())
print("\nVariant counts:\n", df["variant"].value_counts())
print("\nDevice type by variant (this is the confound we'll investigate):")
print(pd.crosstab(df["variant"], df["device_type"], normalize="index"))
