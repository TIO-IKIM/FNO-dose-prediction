from pathlib import Path
import numpy as np
import pandas as pd

# load pre calculated results of inference for all metrics
results_path = Path(__file__).parent.parent / "dota-main" / "results" / "all_data_sorted" / "per_beam_metrics.csv"
# results_path = Path(__file__).parent / "dota-main" / "results" / "original_non_RS" / "per_beam_metrics.csv"

results_df = pd.read_csv(results_path)

ssim = results_df["SSIM"]
mae = results_df["MAE_peak"]
range_error = np.abs(results_df["Range_error"])
gamma_1_1 = results_df["Gamma_1_1"]
gamma_2_2 = results_df["Gamma_2_2"]
gamma_3_3 = results_df["Gamma_3_3"]
gamma_3_1 = results_df["Gamma_3_1"]



def bootstrapping(metric, metric_name = "Metric" ,B = 10000):
    N = len(metric)
    
    # Resample with replacement (B x N matrix)
    rng = np.random.default_rng(seed=42)
    boot_samples = rng.choice(metric, size=(B, N), replace=True)

    boot_means = boot_samples.mean(axis=1)

    # Calculate point estimate and 95% confidence interval
    observed_mae = metric.mean()
    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])

    print(50*"=")
    print(f"Observed Mean with 95% Confidence Interval {metric_name}: {observed_mae:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]")

    
    return observed_mae, ci_lower, ci_upper

bootstrapping(ssim, "SSIM")
bootstrapping(mae, "MAE_peak")

bootstrapping(range_error, "Range error")
bootstrapping(gamma_1_1, "Gamma_pass_1_1")
bootstrapping(gamma_2_2, "Gamma_pass_2_2")
bootstrapping(gamma_3_3, "Gamma_pass_3_3")
bootstrapping(gamma_3_1, "Gamma_pass_3_1")