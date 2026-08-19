# ExperimentIQ — A/B Testing & Causal Inference

A self-contained project simulating a product-page recommendation A/B test (control = old algorithm, treatment = new algorithm), analysed end-to-end: hypothesis testing, confidence intervals, power analysis, covariate-adjusted causal inference, and Bayesian A/B testing.

## Why this project

Built to demonstrate hands-on experimentation methodology — the area most directly relevant to a Data Scientist role supporting an experimentation platform (interleaving tests, sequential testing, Bayesian methods, causal inference). The dataset is simulated, not a real production experiment, but the statistical methods, code, and results below are real and reproducible by re-running the scripts.

## Structure

```
01_generate_data.py       Generates a simulated 40,000-user e-commerce A/B test dataset,
                           with a deliberate device_type confound baked in.
02_ab_test_analysis.py    Raw conversion rates, lift, two-proportion z-test, 95% CI -
                           cross-checked with an equivalent SQL query (SQLite).
03_power_analysis.py      Sample size / power calculations for different minimum
                           detectable effects (MDE).
04_causal_adjustment.py   Logistic regression adjusting for device_type, country, and
                           previous_activity — compares naive vs adjusted treatment effect.
05_bayesian_ab_test.py    Beta-Binomial Bayesian A/B test, posterior probability that
                           treatment beats control, posterior plots.
```

Run in order: `python3 01_generate_data.py`, then 02 through 05.

## Results (from the actual run — see `results_*.csv` for raw numbers)

**Raw A/B test**
- Control: 19,890 users, 2,251 conversions (11.32%)
- Treatment: 20,110 users, 2,873 conversions (14.29%)
- Absolute lift: +2.97pp (95% CI: 2.32pp to 3.62pp)
- Relative lift: +26.2%
- z = 8.88, p < 0.0001 — statistically significant
- Conversion rates per variant were independently verified with a raw SQL query (SQLite `GROUP BY`) against the pandas computation - both approaches agree exactly, see `results_raw_ab_test.csv` and the "SQL CROSS-CHECK" output in `02_ab_test_analysis.py`.

**Power analysis**
- To reliably detect a 1.0pp lift at this baseline conversion rate (80% power, α=0.05), the experiment would need ~16,350 users per group. To detect a 2.0pp lift, ~4,230 per group. Our actual sample (~19,890/20,110 per group) achieved effectively full power against the observed ~3pp effect.

**Causal adjustment (the key finding)**
- Randomization wasn't perfectly clean in this simulated run: treatment users were disproportionately desktop users (39.0% desktop vs 30.7% in control), and desktop users convert at a meaningfully higher baseline rate regardless of the recommendation algorithm.
- Naive (unadjusted) treatment effect: log-odds 0.267 (odds ratio 1.31)
- Adjusted treatment effect (controlling for device_type, country, previous_activity): log-odds 0.234 (odds ratio 1.26)
- **Covariate adjustment reduced the estimated treatment effect by ~12.3%** (log-odds 0.267 → 0.234) — demonstrating the impact of device imbalance on naive A/B estimates and how regression adjustment corrects for it.

**Bayesian A/B test**
- P(treatment conversion rate > control conversion rate) ≈ 100% given this sample size and effect
- Posterior mean lift: +2.97pp, 95% credible interval (2.31pp, 3.63pp)
- Business framing: "There is a very high posterior probability the new recommendation algorithm outperforms the old one, with an expected lift of roughly 3 percentage points."

## What this project is (and isn't)

This is a simulated dataset built to exercise real experimentation and causal-inference methodology end-to-end, not a claim of having run this exact experiment at eBay's scale or on eBay's infrastructure. The statistical techniques, code, and numeric results are genuine and reproducible.
