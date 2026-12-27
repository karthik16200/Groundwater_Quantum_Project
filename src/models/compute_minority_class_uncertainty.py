"""
compute_minority_class_uncertainty.py
-----------------------------------------
Step 10: quantifies statistical uncertainty in the RF baseline's
Dry-class recall, given only 4 Dry wells exist in each of the
validation and test sets. A single well flipping outcome changes the
point estimate by 25 percentage points - a Wilson confidence interval
makes the resulting uncertainty explicit rather than leaving the
headline recall number looking more precise than it is.

Run: python3 src/models/compute_minority_class_uncertainty.py
"""
from statsmodels.stats.proportion import proportion_confint


def main() -> None:
    # test recall_class0_dry = 1/4 (see results/metrics/rf_potential_baseline_metrics.csv)
    lo, hi = proportion_confint(count=1, nobs=4, alpha=0.05, method="wilson")
    print(f"Dry-class recall point estimate: 1/4 = 0.250")
    print(f"Wilson 95% CI: [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
