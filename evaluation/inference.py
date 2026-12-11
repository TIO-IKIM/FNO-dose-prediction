from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import functions.training_functions as train_f
from functions.dose_distribution_cut import Dose_distribution_dataset
from model.general_model import ProtonPhysicsFNO
import functions.evaluation as eval

import numpy as np
import matplotlib.pyplot as plt
import pymedphys
from torch.utils.data import DataLoader, Subset
import pandas as pd

# Setup environment flags for optimal 80GB NVIDIA Tensor Core performance
torch.backends.cudnn.benchmark = False #True
torch.backends.cuda.matmul.allow_tf32 = False #True
torch.backends.cudnn.allow_tf32 = False #True

ckpt_path = Path(__file__).parent.parent / "checkpoints" / "all_data_new" / "epoch=199.ckpt"

results_path = Path(__file__).parent.parent / "results" / "all_data"
non_RS = False

SEED = 0

# load args 
def build_args():
    pre_parser = ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        type=str,
        default="../config.yaml",
        help="Path to configuration YAML file."
    )
    temp_args, _ = pre_parser.parse_known_args()

    with open(temp_args.config, "r") as f:
        config = yaml.safe_load(f)

    parser = ArgumentParser(parents=[pre_parser])

    # Data Loading Configurations
    parser.add_argument("--num_workers", type=int, default=config["data_loading"]["num_workers"])
    parser.add_argument("--bucket_name", type=str, default=config["data_loading"]["bucket_name"])
    parser.add_argument("--access_key", type=str, default=config["data_loading"]["access_key"])
    parser.add_argument("--secret_key", type=str, default=config["data_loading"]["secret_key"])
    parser.add_argument("--endpoint", type=str, default=config["data_loading"]["endpoint"])
    parser.add_argument("--secure", type=bool, default=config["data_loading"]["secure"])
    parser.add_argument("--cal_prefix", type=str, default=config["data_loading"]["cal_prefix"])
    parser.add_argument("--txt_prefix", type=str, default=config["data_loading"]["txt_prefix"])
    parser.add_argument("--data_prefix", type=str, default=config["data_loading"]["data_prefix"])
    parser.add_argument("--num_workers_data_loading", type=int, default=config["data_loading"]["num_workers_data_loading"])
    parser.add_argument("--prefix", type=str, default=config["data_loading"]["prefix"])
    parser.add_argument("--keep_data", type=bool, default=config["data_loading"]["keep_data"])

    # Model & Evaluation Hyperparameters
    parser.add_argument("--split_ratio", type=list, default=config["hyperparameters"]["split_ratio"])
    parser.add_argument("--double_precision", type=bool, default=config["hyperparameters"]["double_precision"])
    parser.add_argument("--batch_size", type=int, default=config["hyperparameters"]["batch_size"])
    parser.add_argument("--accelerator", type=str, default=config["hyperparameters"]["accelerator"])
    parser.add_argument("--cut_area", type=train_f.parse_cut_area, default=config["model_params"]["cut_area"])
    parser.add_argument("--scale_invariant", type=bool, default=config["model_params"].get("scale_invariant", False))
    parser.add_argument("--scalar_dims", type=int, default=config["model_params"]["scalar_dims"])
    parser.add_argument("--radial_map", type=bool, default=config["model_params"]["radial_map"])
    parser.add_argument("--normalize_dose", type=bool, default=config["model_params"]["normalize_dose"])
    parser.add_argument("--small_test", type=bool, default=config["logger"]["small_test"])

    return parser.parse_args()

# load metrics from evaluation.py
range_beam = eval.RangeDetermination()
ssim = eval.MaskedSSIM3D(window_size= 7, sigma= 1.5, dose_threshold = 0.05, c1_factor= 0.01, c2_factor = 0.03)
mae_peak = eval.PeakMAE(dose_threshold=0.5)
gamma_index_3_1 = eval.TorchGammaIndex3D(dose_percent=1.0, distance_mm=3.0, voxel_spacing=1.5, dose_threshold=0.1)
gamma_index_1_1 = eval.TorchGammaIndex3D(dose_percent=1.0, distance_mm=1.0, voxel_spacing=1.5, dose_threshold=0.1)
gamma_index_2_2 = eval.TorchGammaIndex3D(dose_percent=2.0, distance_mm=2.0, voxel_spacing=1.5, dose_threshold=0.1)
gamma_index_3_3 = eval.TorchGammaIndex3D(dose_percent=3.0, distance_mm=3.0, voxel_spacing=1.5, dose_threshold=0.1)


# inference and evaluation with all wanted metrics
def run_inference(args, include_gamma=True):
    # Set seeds for deterministic data pipeline setup
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() and args.accelerator == "gpu" else "cpu")
    print(f"Executing standalone evaluation on device: {device}")

    # Resolve cut_area setup identical to main.py
    if not args.scale_invariant and args.cut_area is None:
        cut_area = [96, 96, 336]
    else:
        cut_area = args.cut_area

    # Instantiate the test cohort dataset from MinIO S3
    test_dataset = Dose_distribution_dataset(
        bucket_name=args.bucket_name,
        access_key=args.access_key,
        secret_key=args.secret_key,
        endpoint=args.endpoint,
        secure=args.secure,
        cal_prefix=args.cal_prefix,
        txt_prefix=args.txt_prefix,
        data_prefix=args.data_prefix,
        num_workers=args.num_workers_data_loading,
        prefix=args.prefix,
        partition="test",
        split_ratio=args.split_ratio,
        double_precision=args.double_precision,
        cut_area=cut_area,
        keep_data=args.keep_data,
        small_test=args.small_test,
        normalize_dose=args.normalize_dose,
        pass_mask=True,
        non_RS=non_RS
    )

    if args.small_test:
        num_samples = min(5, len(test_dataset))
        test_dataset = Subset(test_dataset, range(num_samples))

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if args.num_workers > 0 else False,
    )

    print(f"Loading model checkpoint from: {ckpt_path}")

    # Restore model architecture state directly from checkpoint file
    model = ProtonPhysicsFNO.load_from_checkpoint(ckpt_path)
    model.to(device)
    model.eval()

    print(f"Starting test evaluation over {len(test_loader)} batches...")

    # prepare lists to store metrics for all beams
    mae_peak_values = []
    ssim_values = []
    range_error_values = []
    if include_gamma:
        gamma_3_1_values = []
        gamma_1_1_values = []
        gamma_2_2_values = []
        gamma_3_3_values = []   

    # loop over test_loader and compute metrics
    with torch.inference_mode():
        for batch_idx, batch in enumerate(test_loader):
            spatial_input, scalar_input, target_dose, body_mask = [
                x.to(device, non_blocking=True) for x in batch
            ]

            # Forward pass 
            pred_dose = model(spatial_input, scalar_input)

            # Zero out all voxels outside the patient body
            clean_pred_dose = pred_dose * body_mask
            clean_target_dose = target_dose * body_mask

            # apply metrics
            ssim_value, ssim_map = ssim(clean_pred_dose, clean_target_dose)
            mae_peak_value = mae_peak(clean_pred_dose, clean_target_dose)
            range_target = range_beam(clean_target_dose)
            range_pred = range_beam(clean_pred_dose)
            range_error = range_pred - range_target

            if include_gamma:
                gamma_3_1 = gamma_index_3_1(clean_pred_dose, clean_target_dose)
                gamma_1_1 = gamma_index_1_1(clean_pred_dose, clean_target_dose)
                gamma_2_2 = gamma_index_2_2(clean_pred_dose, clean_target_dose)
                gamma_3_3 = gamma_index_3_3(clean_pred_dose, clean_target_dose)

                # append metrics to lists for later aggregation
                gamma_3_1_values.append(gamma_3_1.detach().view(-1))
                gamma_1_1_values.append(gamma_1_1.detach().view(-1))
                gamma_2_2_values.append(gamma_2_2.detach().view(-1))
                gamma_3_3_values.append(gamma_3_3.detach().view(-1))

            ssim_values.append(ssim_value.detach().view(-1))
            mae_peak_values.append(mae_peak_value.detach().view(-1))
            range_error_values.append(range_error.detach().view(-1))

            # print progress every 10 batches or at the end of the test_loader
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(test_loader):
                print(f" Batch [{batch_idx + 1}/{len(test_loader)}] processed.")

    # combine fractionated lists to single tensor
    all_ssim_list = torch.cat(ssim_values, dim=0).cpu().tolist()
    all_mae_peak_list = torch.cat(mae_peak_values, dim=0).cpu().tolist()
    all_range_error_list = torch.cat(range_error_values, dim=0).cpu().tolist()

    if include_gamma:
        all_gamma_3_1_list = torch.cat(gamma_3_1_values, dim=0).cpu().tolist()
        all_gamma_1_1_list = torch.cat(gamma_1_1_values, dim=0).cpu().tolist()
        all_gamma_2_2_list = torch.cat(gamma_2_2_values, dim=0).cpu().tolist()
        all_gamma_3_3_list = torch.cat(gamma_3_3_values, dim=0).cpu().tolist()

        # save all metrics per beam
        df = pd.DataFrame({
            "SSIM": all_ssim_list,
            "MAE_peak": all_mae_peak_list,
            "Range_error": all_range_error_list,
            "Gamma_3_1": all_gamma_3_1_list,
            "Gamma_1_1": all_gamma_1_1_list,
            "Gamma_2_2": all_gamma_2_2_list,
            "Gamma_3_3": all_gamma_3_3_list,
        })
    else:
        df = pd.DataFrame({
            "SSIM": all_ssim_list,
            "MAE_peak": all_mae_peak_list,
            "Range_error": all_range_error_list,
        })

    # Save to CSV (index=True includes the row-number column)
    results_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_path / "per_beam_metrics.csv", index=True)



    # --- Find dataset indices for worst, median, and best gamma values ---
    gamma_arr = np.array(all_gamma_1_1_list)
    sorted_indices = np.argsort(gamma_arr)

    selected_indices = {
        "worst": int(sorted_indices[0]),
        "median": int(sorted_indices[len(sorted_indices) // 2]),
        "best": int(sorted_indices[-1]),
    }

    # --- Fetch those 3 items via a mini DataLoader and run ONE batched inference ---
    rep_subset = Subset(test_loader.dataset, list(selected_indices.values()))
    rep_loader = DataLoader(
        rep_subset,
        batch_size=3,
        shuffle=False,
        num_workers=0,  # Fetches directly without spawning new S3 worker processes
        drop_last=False,
    )

    with torch.inference_mode():
        batch_3 = next(iter(rep_loader))
        spatial_in, scalar_in, target_dose_3, body_mask_3 = [
            x.to(device, non_blocking=True) for x in batch_3
        ]
        pred_dose_3 = model(spatial_in, scalar_in)

        clean_pred_3 = (pred_dose_3 * body_mask_3).cpu()
        clean_target_3 = (target_dose_3 * body_mask_3).cpu()

    # --- 3. Unpack into a clean dictionary ---
    representative_samples = {}
    for i, (label, ds_idx) in enumerate(selected_indices.items()):
        representative_samples[label] = {
            "dataset_idx": ds_idx,
            "gamma": float(gamma_arr[ds_idx]),
            "target": clean_target_3[i],
            "pred": clean_pred_3[i],
            "spatial_input": spatial_in[i].cpu(),
        }

    # save representative samples to npz file
    torch.save(representative_samples, results_path / "representative_samples.pt")



def run_test(args, include_gamma=True):

    # ---------------------------------------------------------------------------
    # Load data 
    # ---------------------------------------------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() and args.accelerator == "gpu" else "cpu")

    # load best, median, worst samples from saved file
    representative_samples = torch.load(results_path / "representative_samples.pt", map_location="cpu", weights_only=False)

    # load beam data from csv
    metrics_df = pd.read_csv(results_path / "per_beam_metrics.csv")

    # convert to lists for easier processing
    all_ssim_list = metrics_df["SSIM"].tolist()
    all_mae_peak_list = metrics_df["MAE_peak"].tolist()
    all_range_error_list = metrics_df["Range_error"].tolist()
    # convert to absolute error
    all_range_error_list_abs = np.abs(all_range_error_list)

    mean_ssim = np.mean(all_ssim_list)
    mean_mae_peak = np.mean(all_mae_peak_list)
    mean_range_error = np.mean(all_range_error_list_abs)

    print("Mean SSIM:", mean_ssim, "Mean MAE Peak:", mean_mae_peak, "Mean Absolute range error:", mean_range_error, )


    if include_gamma:
        all_gamma_3_1_list = metrics_df["Gamma_3_1"].tolist()
        all_gamma_1_1_list = metrics_df["Gamma_1_1"].tolist()
        all_gamma_2_2_list = metrics_df["Gamma_2_2"].tolist()
        all_gamma_3_3_list = metrics_df["Gamma_3_3"].tolist()

        mean_gamma_3_1 = np.mean(all_gamma_3_1_list)
        mean_gamma_1_1 = np.mean(all_gamma_1_1_list)
        mean_gamma_2_2 = np.mean(all_gamma_2_2_list)
        mean_gamma_3_3 = np.mean(all_gamma_3_3_list)

        print("Mean Gamma 3%/1mm:", mean_gamma_3_1, "Mean Gamma 1%/1mm:", mean_gamma_1_1, "Mean Gamma 2%/2mm:", mean_gamma_2_2, "Mean Gamma 3%/3mm:", mean_gamma_3_3)




    # =========================================================================
    # PLOTTING METRICS as Histograms
    # =========================================================================

    # collect metrics to plot
    if include_gamma:
        metrics_to_plot = [
            (all_ssim_list, "SSIM", "SSIM", "#ef6c00", "hist_ssim.pdf"),
            (all_mae_peak_list, "Peak MAE (>50% Dmax)", "MAE", "#c62828", "hist_mae_peak.pdf"),
            (all_range_error_list, "Range Error", "Range Error / mm", "#2e7d32", "hist_range_error.pdf"),
            (all_gamma_1_1_list, r"$\Gamma (1\,\%/1\,\text{mm})$", r"$\Gamma (1\,\%/1\,\text{mm})$ / %", "#757575", "hist_gamma_1_1.pdf"),
            (all_gamma_2_2_list, r"$\Gamma (2\,\%/2\,\text{mm})$", r"$\Gamma (2\,\%/2\,\text{mm})$ / %", "#616161", "hist_gamma_2_2.pdf"),
            (all_gamma_3_3_list, r"$\Gamma (3\,\%/3\,\text{mm})$", r"$\Gamma (3\,\%/3\,\text{mm})$ / %", "#424242", "hist_gamma_3_3.pdf"),
            (all_gamma_3_1_list, r"$\Gamma (3\,\%/1\,\text{mm})$", r"$\Gamma (3\,\%/1\,\text{mm})$ / %", "#9e9e9e", "hist_gamma_3_1.pdf"),
        ]
    else:
        metrics_to_plot = [
            (all_ssim_list, "SSIM", "SSIM", "#ef6c00", "hist_ssim.pdf"),
            (all_mae_peak_list, "Peak MAE (>50% Dmax)", "MAE", "#c62828", "hist_mae_peak.pdf"),
            (all_range_error_list, "Range Error", "Range Error / mm", "#2e7d32", "hist_range_error.pfd"),
        ]

    # --- Individual Histogram Figures ---
    for data, title, xlabel, color, filename in metrics_to_plot:
        fig, ax = plt.subplots(figsize=(7, 5))

        mean_val = np.mean(data)
        median_val = np.median(data)

        ax.hist(data, bins=30, color="blue", alpha=0.75, edgecolor="black", linewidth=0.8)
        ax.axvline(mean_val, color="black", linestyle="--", linewidth=1.6, label=f"Mean: {mean_val:.4f}")
        ax.axvline(median_val, color="#d32f2f", linestyle=":", linewidth=1.6, label=f"Median: {median_val:.4f}")

        ax.set_title(title, fontsize=13)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Number of Beams", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=10, frameon=True)

        fig.tight_layout()
        fig.savefig(results_path / filename, dpi=300)
        plt.close(fig)


    # =========================================================================
    # PLOTTING Box Plots
    # =========================================================================

    # --- Side-by-Side Boxplots for the First Entries in metrics_to_plot ---
    selected_metrics = metrics_to_plot[:4]
    n_metrics = len(selected_metrics)

    if n_metrics > 0:
        fig_box, axes_box = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))

        if n_metrics == 1:
            axes_box = [axes_box]

        for idx, (values, title, xlabel, color, _) in enumerate(selected_metrics):
            ax = axes_box[idx]
            arr = np.asarray(values, dtype=float)
            arr = arr[~np.isnan(arr)]

            bp = ax.boxplot(
                arr,
                patch_artist=True,
                widths=0.45,
                showmeans=True,
                meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=6),
                medianprops=dict(color="black", linewidth=2),
                flierprops=dict(marker="o", markersize=4, alpha=0.5),
            )
            bp["boxes"][0].set_facecolor("blue")
            bp["boxes"][0].set_alpha(0.75)

            med_val = np.median(arr)
            mean_val = np.mean(arr)
            ax.set_title(f"{title}\n(med: {med_val:.3f} | mean: {mean_val:.3f})", fontsize=11)
            ax.set_ylabel(xlabel, fontsize=10)
            ax.set_xticks([])
            ax.grid(True, axis="y", linestyle=":", alpha=0.7)

        fig_box.tight_layout(rect=[0, 0.02, 1, 0.93])
        fig_box.savefig(results_path / "boxplots.pdf", dpi=300)
        plt.close(fig_box)

    # =========================================================================
    # PLOTTING best, median, worst dose distributions
    # =========================================================================

    # --- Single Combined Figure for Best, Median & Worst 2D Center Y-Slices (3x3 = 9 Subfigures) ---
    if len(representative_samples) == 3:
        samples_info = [
            ("Best", representative_samples["best"]),
            ("Median", representative_samples["median"]),
            ("Worst", representative_samples["worst"]),
        ]

        # 1. Pre-extract slices and compute global symmetric difference limit across all 3 rows
        prepared_rows = []
        global_vmax_diff = 1e-8

        for label, sample in samples_info:
            target_3d = sample["target"].squeeze(0) if sample["target"].ndim == 4 else sample["target"]
            pred_3d = sample["pred"].squeeze(0) if sample["pred"].ndim == 4 else sample["pred"]
            ct_3d = sample["spatial_input"][0] if sample["spatial_input"].ndim == 4 else sample["spatial_input"]

            y_center = target_3d.shape[1] // 2
            target_slice = target_3d[:, y_center, :].numpy()
            pred_slice = pred_3d[:, y_center, :].numpy()
            ct_slice = ct_3d[:, y_center, :].numpy()
            diff_slice = pred_slice - target_slice

            global_vmax_diff = max(global_vmax_diff, float(np.abs(diff_slice).max()))

            prepared_rows.append((label, sample, ct_slice, target_slice, pred_slice, diff_slice, y_center))

        # 2. Plot with 9 individual colorbars and shared scales across rows
        fig_dose, axes_dose = plt.subplots(3, 3, figsize=(13, 14))

        dose_vmin, dose_vmax = 0.0, 1.5
        dose_thresh = 0.01 * dose_vmax

        voxel_size_mm = 1.5

        for row_idx, (label, sample, ct_slice, target_slice, pred_slice, diff_slice, y_center) in enumerate(prepared_rows):
            gamma_value = sample.get("gamma")

            target_masked = np.ma.masked_where(target_slice < dose_thresh, target_slice)
            pred_masked = np.ma.masked_where(pred_slice < dose_thresh, pred_slice)

            # Physical extent in mm: [x_min, x_max, z_min, z_max]
            # Slice shape is (Z, X) -> shape[1] is X, shape[0] is Z
            x_max_mm = target_slice.shape[1] * voxel_size_mm
            z_max_mm = target_slice.shape[0] * voxel_size_mm
            extent_mm = [0, x_max_mm, 0, z_max_mm]

            # Column 0: Target
            axes_dose[row_idx, 0].imshow(
                ct_slice, cmap="gray", origin="lower", aspect="equal", extent=extent_mm, alpha=1.0
            )
            im0 = axes_dose[row_idx, 0].imshow(
                target_masked, cmap="jet", origin="lower", aspect="equal", extent=extent_mm,
                vmin=dose_vmin, vmax=dose_vmax, alpha=0.6
            )
            axes_dose[row_idx, 0].set_title(f"{label} Target", fontsize=11)
            axes_dose[row_idx, 0].set_ylabel(r"$z$ / mm", fontsize=10)
            cbar0 = fig_dose.colorbar(im0, ax=axes_dose[row_idx, 0], fraction=0.046, pad=0.04, label="Relative Dose")
            cbar0.solids.set_alpha(1.0)

            # Column 1: Prediction
            axes_dose[row_idx, 1].imshow(
                ct_slice, cmap="gray", origin="lower", aspect="equal", extent=extent_mm, alpha=1.0
            )
            im1 = axes_dose[row_idx, 1].imshow(
                pred_masked, cmap="jet", origin="lower", aspect="equal", extent=extent_mm,
                vmin=dose_vmin, vmax=dose_vmax, alpha=0.6
            )
            axes_dose[row_idx, 1].set_title(
                rf"{label} Prediction ($\Gamma(1\%, 1\,\text{{mm}})$: {gamma_value:.2f}$\,\%$)",
                fontsize=11,
            )
            cbar1 = fig_dose.colorbar(im1, ax=axes_dose[row_idx, 1], fraction=0.046, pad=0.04, label="Relative Dose")
            cbar1.solids.set_alpha(1.0)

            # Column 2: Difference (Pred - Target)
            im2 = axes_dose[row_idx, 2].imshow(
                diff_slice, cmap="RdBu_r", origin="lower", aspect="equal", extent=extent_mm,
                vmin=-global_vmax_diff, vmax=global_vmax_diff
            )
            axes_dose[row_idx, 2].set_title(
                f"{label} Difference (Pred - Target)", fontsize=11
            )
            fig_dose.colorbar(im2, ax=axes_dose[row_idx, 2], fraction=0.046, pad=0.04, label="Δ Dose")

            for col_idx in range(3):
                axes_dose[row_idx, col_idx].set_xlabel(r"$x$ / mm", fontsize=10)


        fig_dose.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig_dose.savefig(results_path / "best_median_worst_dose_comparison.pdf", dpi=300)
        plt.close(fig_dose)


    # =========================================================================
    # PLOTTING Depth-Dose Curves
    # =========================================================================

        # --- 3. Integrated Depth-Dose Curves (IDD) for Best, Median & Worst (3x1) ---
        fig, axes = plt.subplots(3, 1, figsize=(12, 11))

        for row_idx, (label, sample) in enumerate(samples_info):
            # Ensure batch dim (1, C, Z, Y, X) and match device of range_beam if needed
            target_in = sample["target"].unsqueeze(0).to(device)
            pred_in = sample["pred"].unsqueeze(0).to(device)

            gamma_value = sample.get("gamma")

            range_target, idd_target = range_beam(target_in, return_idd=True)
            range_pred, idd_pred = range_beam(pred_in, return_idd=True)

            # Normalize both IDDs regarding target max value
            max_value = idd_target.max().clamp(min=1e-8)
            idd_target = idd_target / max_value
            idd_pred = idd_pred / max_value

            dose_profile_target = idd_target[0].detach().cpu().numpy()
            dose_profile_pred = idd_pred[0].detach().cpu().numpy()

            range_example_target = float(range_target[0].detach().cpu().item())
            range_example_pred = float(range_pred[0].detach().cpu().item())

            voxel_size_mm = 1.5
            depth_mm = np.arange(dose_profile_target.shape[0]) * voxel_size_mm

            axes[row_idx].plot(depth_mm, dose_profile_target, linewidth=2, label="MC")
            axes[row_idx].plot(depth_mm, dose_profile_pred, linewidth=2, label="FNO")
            axes[row_idx].axvline(
                range_example_target, color="tab:blue", linestyle="--", linewidth=1.5,
                label=f"R80 Range MC = {range_example_target:.2f} mm"
            )
            axes[row_idx].axvline(
                range_example_pred, color="tab:orange", linestyle="--", linewidth=1.5,
                label=f"R80 Range FNO = {range_example_pred:.2f} mm"
            )

            axes[row_idx].set_title(
                rf"{label} Depth-Dose Profile ($\Gamma(1\%, 1\,\text{{mm}})$: {gamma_value:.2f}$\,\%$)"
            )
            axes[row_idx].set_xlabel(r"$z$ / mm")
            axes[row_idx].set_ylabel("Relative Dose")
            axes[row_idx].set_xlim(0, depth_mm[-1])
            axes[row_idx].set_ylim(bottom=0)
            axes[row_idx].grid(True, linestyle=":", alpha=0.7)
            axes[row_idx].legend()

        fig.tight_layout()
        fig.savefig(results_path / "depth_dose.pdf", dpi=300)
        plt.close(fig)

    # =========================================================================
    # PLOTTING lateral dose profiles at Bragg peak
    # =========================================================================

        # also add lateral penumbra version
        # --- Lateral Dose Profiles along X-Axis at Bragg Peak (Best, Median & Worst) ---
        fig, axes = plt.subplots(3, 1, figsize=(12, 11))

        for row_idx, (label, sample) in enumerate(samples_info):
            # Shape: (Z, Y, X)
            target_3d = sample["target"].squeeze(0) if sample["target"].ndim == 4 else sample["target"]
            pred_3d = sample["pred"].squeeze(0) if sample["pred"].ndim == 4 else sample["pred"]

            gamma_value = sample.get("gamma")

            # Find Bragg peak depth (Z) from target integrated depth-dose, and center Y
            idd_z = target_3d.sum(dim=(1, 2))
            z_peak = int(torch.argmax(idd_z).item())
            y_center = target_3d.shape[1] // 2

            # Extract 1D lateral profile along X at (z_peak, y_center)
            x_profile_target = target_3d[z_peak, y_center, :].cpu().numpy()
            x_profile_pred = pred_3d[z_peak, y_center, :].cpu().numpy()

            # Normalize both profiles to target peak value
            max_value = max(float(x_profile_target.max()), 1e-8)
            x_profile_target = x_profile_target / max_value
            x_profile_pred = x_profile_pred / max_value

            voxel_size_mm = 1.5
            x_mm = np.arange(x_profile_target.shape[0]) * voxel_size_mm

            axes[row_idx].plot(x_mm, x_profile_target, linewidth=2, label="MC")
            axes[row_idx].plot(x_mm, x_profile_pred, linewidth=2, label="FNO")

            axes[row_idx].set_title(
                rf"Lateral X-Profile at Bragg Peak — {label} ($\Gamma(1\%, 1\,\text{{mm}})$: {gamma_value:.2f}$\,\%$)")
            axes[row_idx].set_xlabel(r"$x$ / mm")
            axes[row_idx].set_ylabel("Relative Dose")
            axes[row_idx].set_xlim(0, x_mm[-1])
            axes[row_idx].set_ylim(bottom=0)
            axes[row_idx].grid(True, linestyle=":", alpha=0.7)
            axes[row_idx].legend()

        fig.tight_layout()
        fig.savefig(results_path / "lateral_dose_x.pdf", dpi=300)
        plt.close(fig)


    print(f"Saved metric histograms and best/median/worst slice plots to {results_path}")


if __name__ == "__main__":
    include_gamma = True
    inference_needed = True
    args = build_args()
    if inference_needed:
        run_inference(args, include_gamma=include_gamma)

    run_test(args, include_gamma=include_gamma)
