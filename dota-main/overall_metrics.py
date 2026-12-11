import os
import sys
import json
import h5py
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import pandas as pd

# Set TensorFlow legacy Keras flag prior to TensorFlow initialization
os.environ["TF_USE_LEGACY_KERAS"] = "1"

sys.path.append('./src')
sys.path.append('.')

from models import dota_energies
from preprocessing import DataRescaler
from generators import DataGenerator


from functions import evaluation as eval
import torch
import torch.nn.functional as F

path_dota = 'converted_data/'
filename_dota = path_dota + "all_data_test.h5"
weights_path_dota = './weights/finetuned_all_data/weights.ckpt'  # Or './weights/ckpt/weights.ckpt' for best checkpoint
hyperparam_path_dota = './hyperparam.json'
results_path = Path("../results/combined")
results_path.mkdir(parents=True, exist_ok=True)


SEED = 0

gamma_index_3_1 = eval.TorchGammaIndex3D(dose_percent=1.0, distance_mm=3.0, voxel_spacing=1.5, dose_threshold=0.1)
range_beam = eval.RangeDetermination()

def resample_dota_to_fno_grid(dota_pred_3d: torch.Tensor, fno_target_3d: torch.Tensor) -> torch.Tensor:
    """
    Inverts the DoTA conversion crop & trilinear resampling so DoTA's prediction
    aligns voxel-for-voxel with the FNO grid (D, H, W).
    """
    D, H, W = fno_target_3d.shape
    c_h, c_w = H // 2, W // 2

    # Exact crop bounds used in the HDF5 conversion script
    d_start, d_end = 0, min(200, D)
    h_start, h_end = c_h - 16, c_h + 16
    w_start, w_end = c_w - 16, c_w + 16

    crop_shape = (d_end - d_start, h_end - h_start, w_end - w_start)  # (200, 32, 32)

    # 1. Resample DoTA (150, 24, 24) back to the cropped FNO grid (200, 32, 32)
    dota_5d = dota_pred_3d.float().unsqueeze(0).unsqueeze(0)  # (1, 1, 150, 24, 24)
    dota_unresampled = F.interpolate(
        dota_5d, size=crop_shape, mode="trilinear", align_corners=False
    ).squeeze(0).squeeze(0)  # (200, 32, 32)

    # 2. Match relative dose scale to FNO target inside the cropped window
    fno_crop_max = float(fno_target_3d[d_start:d_end, h_start:h_end, w_start:w_end].max())
    if fno_crop_max > 0:
        dota_unresampled = dota_unresampled * fno_crop_max

    # 3. Embed back into the full FNO grid (D, H, W)
    dota_on_fno_grid = torch.zeros_like(fno_target_3d, dtype=torch.float32)
    dota_on_fno_grid[d_start:d_end, h_start:h_end, w_start:w_end] = dota_unresampled

    return dota_on_fno_grid

def inference_dota(indices, device) -> dict[str, dict]:
    with open(hyperparam_path_dota, 'r') as hfile:
        param = json.load(hfile)

    transformer = dota_energies(
        num_tokens=param['num_tokens'],
        input_shape=param['data_shape'],
        projection_dim=param['projection_dim'],
        num_heads=param['num_heads'],
        num_transformers=param['num_transformers'],
        kernel_size=param['kernel_size'],
        causal=True
    )

    print(f"Loading model weights from {weights_path_dota}...")
    status = transformer.load_weights(weights_path_dota)
    status.expect_partial()

    # 3. Load normalization constants & setup validation generator
    scaler = DataRescaler(path_dota, filename=filename_dota)
    scaler.load(inputs=True, outputs=True)
    scale = {
        'y_min': scaler.y_min,
        'y_max': scaler.y_max,
        'x_min': scaler.x_min,
        'x_max': scaler.x_max,
        'e_min': 70,
        'e_max': 220
    }

    with h5py.File(filename_dota, 'r') as fh:
        listIDs = [*range(fh['geometry'].shape[-1])]


    test_gen = DataGenerator(listIDs, 1, filename_dota, scale, num_energies=1, shuffle=False)


    # Ensure consistent ordering: ["worst", "median", "best"]
    ordered_keys = ["worst", "median", "best"]

    # 1. Fetch the 3 items directly from test_gen using the provided indices
    spatial_list = []
    energy_list = []
    y_true_list = []

    for label in ordered_keys:
        ds_idx = indices[label]
        x_single, y_single = test_gen[ds_idx]

        # x_single is [spatial_tensor, energy_tensor] with leading batch dim = 1
        spatial_list.append(x_single[0])  # shape: (1, 150, 24, 24, 1)
        energy_list.append(x_single[1])   # shape: (1, ...)
        y_true_list.append(y_single)      # shape: (1, 150, 24, 24, 1)

    # Concatenate along batch axis -> shapes become (3, 150, 24, 24, 1) and (3, ...)
    spatial_in_3 = np.concatenate(spatial_list, axis=0)
    energy_in_3 = np.concatenate(energy_list, axis=0)
    y_true_norm_3 = np.concatenate(y_true_list, axis=0)

    # 2. Run batched inference
    y_pred_norm_3 = transformer.predict(
        [spatial_in_3, energy_in_3], batch_size=len(ordered_keys), verbose=0
    )

    # 3. Unscale predictions and targets to physical dose values (Gy)
    dose_range = scale["y_max"] - scale["y_min"]
    pred_dose_3 = y_pred_norm_3 * dose_range + scale["y_min"]
    target_dose_3 = y_true_norm_3 * dose_range + scale["y_min"]

    body_mask = (target_dose_3 > 0.001).astype(np.float32)
    clean_pred_3 = pred_dose_3 * body_mask
    clean_target_3 = target_dose_3 * body_mask

    # 4. Unpack into a clean dictionary and compute per-sample metrics
    representative_samples = {}
    for i, label in enumerate(ordered_keys):
        ds_idx = indices[label]

        # Squeeze trailing channel dim if gamma_index_3_1 expects 3D (150, 24, 24),
        # or pass clean_pred_3[i] directly if it expects 4D (150, 24, 24, 1)
        #pred_vol = clean_pred_3[i, ..., 0]
        #target_vol = clean_target_3[i, ..., 0]
        pred_vol = torch.from_numpy(clean_pred_3[i, ..., 0]).float()
        target_vol = torch.from_numpy(clean_target_3[i, ..., 0]).float()
        gamma_3_1 = float(gamma_index_3_1(pred_vol, target_vol))

        #gamma_3_1 = float(gamma_index_3_1(pred_vol, target_vol))

        representative_samples[label] = {
            "dataset_idx": ds_idx,
            "target": torch.from_numpy(np.transpose(clean_target_3[i], (3, 0, 1, 2))).float(),
            "pred": torch.from_numpy(np.transpose(clean_pred_3[i], (3, 0, 1, 2))).float(),
            "spatial_input": torch.from_numpy(np.transpose(spatial_in_3[i], (3, 0, 1, 2))).float(),
            "Gamma_3_1": gamma_3_1,
        }

    return representative_samples


def plot(fno_samples, dota_samples, device):
    if len(fno_samples) == 3 and len(dota_samples) == 3:
        sample_keys = [("Best", "best"), ("Median", "median"), ("Worst", "worst")]

        # 1. Pre-extract slices and compute global symmetric difference limit across both models
        prepared_rows = []
        global_vmax_diff = 1e-8

        for label, key in sample_keys:
            fno_s = fno_samples[key]
            dota_s = dota_samples[key]

            fno_target_3d = fno_s["target"].squeeze(0) if fno_s["target"].ndim == 4 else fno_s["target"]
            fno_pred_3d = fno_s["pred"].squeeze(0) if fno_s["pred"].ndim == 4 else fno_s["pred"]
            fno_ct_3d = fno_s["spatial_input"][0] if fno_s["spatial_input"].ndim == 4 else fno_s["spatial_input"]

            dota_pred_3d = dota_s["pred"].squeeze(0) if dota_s["pred"].ndim == 4 else dota_s["pred"]

            # Resample & place DoTA prediction onto FNO's exact (D, H, W) grid
            dota_aligned_3d = resample_dota_to_fno_grid(dota_pred_3d.cpu(), fno_target_3d.cpu())

            fno_y_center = fno_target_3d.shape[1] // 2
            target_slice = fno_target_3d[:, fno_y_center, :].cpu().numpy()
            fno_pred_slice = fno_pred_3d[:, fno_y_center, :].cpu().numpy()
            fno_ct_slice = fno_ct_3d[:, fno_y_center, :].cpu().numpy()
            dota_pred_slice = dota_aligned_3d[:, fno_y_center, :].cpu().numpy()

            fno_diff_slice = fno_pred_slice - target_slice
            dota_diff_slice = dota_pred_slice - target_slice

            # Shared symmetric scale across both FNO Diff and DoTA Diff
            global_vmax_diff = max(
                global_vmax_diff,
                float(np.abs(fno_diff_slice).max()),
                float(np.abs(dota_diff_slice).max()),
            )

            prepared_rows.append(
                (
                    label,
                    fno_s,
                    dota_s,
                    fno_ct_slice,
                    target_slice,
                    fno_pred_slice,
                    fno_diff_slice,
                    dota_pred_slice,
                    dota_diff_slice,
                )
            )



        # 2. Plot 3x5 table-style grid (Target | FNO | FNO Diff | DoTA | DoTA Diff)
        fig_dose, axes_dose = plt.subplots(3, 5, figsize=(17, 14))

        dose_vmin, dose_vmax = 0.0, 1.5
        dose_thresh = 0.01
        voxel_size_mm = 1.5

        col_headers = [
            "MC",
            "FiLM-FNO",
            r"FiLM-FNO $-$ MC",
            "DoTA",
            r"DoTA $-$ MC",
        ]

        for row_idx, (
            label,
            fno_s,
            dota_s,
            fno_ct_slice,
            target_slice,
            fno_pred_slice,
            fno_diff_slice,
            dota_pred_slice,
            dota_diff_slice,
        ) in enumerate(prepared_rows):
            fno_gamma = fno_s.get("gamma", fno_s.get("Gamma_3_1", 0.0))
            dota_gamma = dota_s.get("Gamma_3_1", dota_s.get("gamma", 0.0))

            target_masked = np.ma.masked_where(target_slice < dose_thresh, target_slice)
            fno_pred_masked = np.ma.masked_where(fno_pred_slice < dose_thresh, fno_pred_slice)
            dota_pred_masked = np.ma.masked_where(dota_pred_slice < dose_thresh, dota_pred_slice)

            extent_mm = [
                0,
                target_slice.shape[1] * voxel_size_mm,
                0,
                target_slice.shape[0] * voxel_size_mm,
            ]

            # Column 0: Ground Truth Target
            axes_dose[row_idx, 0].imshow(
                fno_ct_slice, cmap="gray", origin="lower", aspect="equal", extent=extent_mm, alpha=1.0
            )
            im0 = axes_dose[row_idx, 0].imshow(
                target_masked, cmap="jet", origin="lower", aspect="equal", extent=extent_mm,
                vmin=dose_vmin, vmax=dose_vmax, alpha=0.6
            )
            cbar0 = fig_dose.colorbar(im0, ax=axes_dose[row_idx, 0], fraction=0.046, pad=0.02)
            cbar0.set_label("Relative Dose", fontsize=13)
            cbar0.ax.tick_params(labelsize=12)
            cbar0.solids.set_alpha(1.0)

            # Column 1: FNO Prediction (Gamma with criteria as subplot title)
            axes_dose[row_idx, 1].imshow(
                fno_ct_slice, cmap="gray", origin="lower", aspect="equal", extent=extent_mm, alpha=1.0
            )
            im1 = axes_dose[row_idx, 1].imshow(
                fno_pred_masked, cmap="jet", origin="lower", aspect="equal", extent=extent_mm,
                vmin=dose_vmin, vmax=dose_vmax, alpha=0.6
            )
            axes_dose[row_idx, 1].set_title(
                rf"$\Gamma(1\%, 3\,\mathrm{{mm}}) = {fno_gamma:.2f}\,\%$",
                fontsize=14,
                fontweight="bold",
                pad=6,
            )
            cbar1 = fig_dose.colorbar(im1, ax=axes_dose[row_idx, 1], fraction=0.046, pad=0.02)
            cbar1.set_label("Relative Dose", fontsize=13)
            cbar1.ax.tick_params(labelsize=12)
            cbar1.solids.set_alpha(1.0)

            # Column 2: FNO Difference (FNO - Target)
            im2 = axes_dose[row_idx, 2].imshow(
                fno_diff_slice, cmap="RdBu_r", origin="lower", aspect="equal", extent=extent_mm,
                vmin=-global_vmax_diff, vmax=global_vmax_diff
            )
            cbar2 = fig_dose.colorbar(im2, ax=axes_dose[row_idx, 2], fraction=0.046, pad=0.02)
            cbar2.set_label("Δ Dose", fontsize=13)
            cbar2.ax.tick_params(labelsize=12)

            # Column 3: DoTA Prediction overlaid on FNO CT (Gamma with criteria as subplot title)
            axes_dose[row_idx, 3].imshow(
                fno_ct_slice, cmap="gray", origin="lower", aspect="equal", extent=extent_mm, alpha=1.0
            )
            im3 = axes_dose[row_idx, 3].imshow(
                dota_pred_masked, cmap="jet", origin="lower", aspect="equal", extent=extent_mm,
                vmin=dose_vmin, vmax=dose_vmax, alpha=0.6
            )
            axes_dose[row_idx, 3].set_title(
                rf"$\Gamma(1\%, 3\,\mathrm{{mm}}) = {dota_gamma:.2f}\,\%$",
                fontsize=14,
                fontweight="bold",
                pad=6,
            )
            cbar3 = fig_dose.colorbar(im3, ax=axes_dose[row_idx, 3], fraction=0.046, pad=0.02)
            cbar3.set_label("Relative Dose", fontsize=13)
            cbar3.ax.tick_params(labelsize=12)
            cbar3.solids.set_alpha(1.0)

            # Column 4: DoTA Difference (DoTA - Target)
            im4 = axes_dose[row_idx, 4].imshow(
                dota_diff_slice, cmap="RdBu_r", origin="lower", aspect="equal", extent=extent_mm,
                vmin=-global_vmax_diff, vmax=global_vmax_diff
            )
            cbar4 = fig_dose.colorbar(im4, ax=axes_dose[row_idx, 4], fraction=0.046, pad=0.02)
            cbar4.set_label("Δ Dose", fontsize=13)
            cbar4.ax.tick_params(labelsize=12)

            # --- Table Formatting: Column Headers, Row Labels, and Axes ---
            axes_dose[row_idx, 0].annotate(
                label,
                xy=(-0.82, 0.5),
                xycoords="axes fraction",
                fontsize=17,
                fontweight="bold",
                ha="right",
                va="center",
                rotation=90,
            )

            for col_idx in range(5):
                # Column headers placed cleanly above the top row (above Gamma titles)
                if row_idx == 0:
                    axes_dose[row_idx, col_idx].annotate(
                        col_headers[col_idx],
                        xy=(0.5, 1.14),
                        xycoords="axes fraction",
                        fontsize=16,
                        fontweight="bold",
                        ha="center",
                        va="bottom",
                    )

                # Y-axis label on every plot
                axes_dose[row_idx, col_idx].set_ylabel(r"$z$ / mm", fontsize=15)

                # X-axis labels on bottom row only
                if row_idx == 2:
                    axes_dose[row_idx, col_idx].set_xlabel(r"$x$ / mm", fontsize=15)

                axes_dose[row_idx, col_idx].tick_params(axis="both", labelsize=13)

        # Tighten horizontal spacing between columns while keeping y-labels clear of neighboring colorbars
        fig_dose.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.06, wspace=0.01, hspace=0.22)
        fig_dose.savefig(results_path / "best_median_worst_dose_comparison.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig_dose)

        # =====================================================================
        # PLOTTING Depth-Dose Curves (MC vs. FNO vs. DoTA)
        # =====================================================================
        fno_dz_mm, fno_dx_mm = 1.5, 1.5
        dota_dz_mm, dota_dx_mm = 2.0, 2.0  

        fig, axes = plt.subplots(3, 1, figsize=(12, 11))

        for row_idx, (label, key) in enumerate(sample_keys):
            fno_s = fno_samples[key]
            dota_s = dota_samples[key]

            fno_gamma = fno_s.get("gamma", fno_s.get("Gamma_3_1", 0.0))
            dota_gamma = dota_s.get("Gamma_3_1", dota_s.get("gamma", 0.0))

            # --- FNO & MC IDD ---
            target_in = fno_s["target"].unsqueeze(0).to(device)
            pred_in = fno_s["pred"].unsqueeze(0).to(device)

            range_target, idd_target = range_beam(target_in, return_idd=True)
            range_pred, idd_pred = range_beam(pred_in, return_idd=True)

            max_value = idd_target.max().clamp(min=1e-8)
            dose_profile_target = (idd_target / max_value)[0].detach().cpu().numpy()
            dose_profile_pred = (idd_pred / max_value)[0].detach().cpu().numpy()

            range_example_target = float(range_target[0].detach().cpu().item())
            range_example_pred = float(range_pred[0].detach().cpu().item())
            depth_mm_fno = np.arange(dose_profile_target.shape[0]) * fno_dz_mm

            # --- DoTA IDD & R80 (computed directly on DoTA's physical grid) ---
            dota_target_3d = dota_s["target"].squeeze(0) if dota_s["target"].ndim == 4 else dota_s["target"]
            dota_pred_3d = dota_s["pred"].squeeze(0) if dota_s["pred"].ndim == 4 else dota_s["pred"]

            # DoTA shape is (Z=150, X=24, Y=24) -> sum over transverse (X, Y)
            idd_dota_target = dota_target_3d.sum(dim=(1, 2)).cpu().numpy()
            idd_dota_pred = dota_pred_3d.sum(dim=(1, 2)).cpu().numpy()

            dota_max = max(float(idd_dota_target.max()), 1e-8)
            dose_profile_dota = idd_dota_pred / dota_max
            depth_mm_dota = np.arange(dose_profile_dota.shape[0]) * dota_dz_mm

            # Compute distal R80 for DoTA in mm
            peak_idx_dota = int(np.argmax(dose_profile_dota))
            r80_thresh_dota = 0.8 * dose_profile_dota[peak_idx_dota]
            distal_dota = dose_profile_dota[peak_idx_dota:]
            below_80 = np.where(distal_dota <= r80_thresh_dota)[0]
            if len(below_80) > 0 and below_80[0] > 0:
                idx2 = peak_idx_dota + int(below_80[0])
                idx1 = idx2 - 1
                d1, d2 = dose_profile_dota[idx1], dose_profile_dota[idx2]
                frac = (d1 - r80_thresh_dota) / max(d1 - d2, 1e-8)
                range_example_dota = (idx1 + frac) * dota_dz_mm
            else:
                range_example_dota = peak_idx_dota * dota_dz_mm

            # --- Plot Depth-Dose Curves ---
            axes[row_idx].plot(depth_mm_fno, dose_profile_target, color="tab:green", linewidth=2, label="MC")
            axes[row_idx].plot(depth_mm_fno, dose_profile_pred, color="tab:blue", linewidth=2, label="FiLM-FNO")
            axes[row_idx].plot(depth_mm_dota, dose_profile_dota, color="tab:orange", linewidth=2, label="DoTA")

            axes[row_idx].axvline(
                range_example_target, color="tab:green", linestyle="--", linewidth=1.5,
                label=rf"$R_{{80}}$ = {range_example_target:.2f} mm"
            )
            axes[row_idx].axvline(
                range_example_pred, color="tab:blue", linestyle="--", linewidth=1.5,
                label=rf"$R_{{80}}$ = {range_example_pred:.2f} mm"
            )
            axes[row_idx].axvline(
                range_example_dota, color="tab:orange", linestyle="--", linewidth=1.5,
                label=rf"$R_{{80}}$ = {range_example_dota:.2f} mm"
            )

            axes[row_idx].set_title(
                rf"{label} Depth-Dose Profile (FiLM-FNO $\Gamma$: {fno_gamma:.2f}$\,\%$, DoTA $\Gamma$: {dota_gamma:.2f}$\,\%$)",
                fontsize=14,
            )

            axes[row_idx].set_xlabel(r"$z$ / mm", fontsize=13)
            axes[row_idx].set_ylabel("Relative Dose", fontsize=13)
            axes[row_idx].tick_params(axis="both", labelsize=12)
            axes[row_idx].set_xlim(0, max(depth_mm_fno[-1], depth_mm_dota[-1]))
            axes[row_idx].set_ylim(bottom=0)
            axes[row_idx].grid(True, linestyle=":", alpha=0.7)
            axes[row_idx].legend(ncol=2, fontsize=11.5)


        fig.tight_layout()
        fig.savefig(results_path / "depth_dose.pdf", dpi=300)
        plt.close(fig)

        # =====================================================================
        # PLOTTING Lateral Dose Profiles at Bragg Peak (MC vs. FNO vs. DoTA)
        # =====================================================================
        fig, axes = plt.subplots(3, 1, figsize=(12, 11))

        for row_idx, (label, key) in enumerate(sample_keys):
            fno_s = fno_samples[key]
            dota_s = dota_samples[key]

            fno_gamma = fno_s.get("gamma", fno_s.get("Gamma_3_1", 0.0))
            dota_gamma = dota_s.get("Gamma_3_1", dota_s.get("gamma", 0.0))

            # --- FNO & MC Lateral Profile (shape: [Z, Y, X]) ---
            fno_target_3d = fno_s["target"].squeeze(0) if fno_s["target"].ndim == 4 else fno_s["target"]
            fno_pred_3d = fno_s["pred"].squeeze(0) if fno_s["pred"].ndim == 4 else fno_s["pred"]

            fno_idd_z = fno_target_3d.sum(dim=(1, 2))
            fno_z_peak = int(torch.argmax(fno_idd_z).item())
            fno_y_center = fno_target_3d.shape[1] // 2

            x_profile_target = fno_target_3d[fno_z_peak, fno_y_center, :].cpu().numpy()
            x_profile_fno = fno_pred_3d[fno_z_peak, fno_y_center, :].cpu().numpy()

            fno_max = max(float(x_profile_target.max()), 1e-8)
            x_profile_target = x_profile_target / fno_max
            x_profile_fno = x_profile_fno / fno_max

            # Center lateral axis around 0 mm so FNO and DoTA align at the beam center
            x_mm_fno = (np.arange(x_profile_target.shape[0]) - x_profile_target.shape[0] / 2.0) * fno_dx_mm

            # --- DoTA Lateral Profile (shape: [Z=150, X=24, Y=24]) ---
            dota_target_3d = dota_s["target"].squeeze(0) if dota_s["target"].ndim == 4 else dota_s["target"]
            dota_pred_3d = dota_s["pred"].squeeze(0) if dota_s["pred"].ndim == 4 else dota_s["pred"]

            dota_idd_z = dota_target_3d.sum(dim=(1, 2))
            dota_z_peak = int(torch.argmax(dota_idd_z).item())
            dota_y_center = dota_target_3d.shape[2] // 2

            x_profile_dota_target = dota_target_3d[dota_z_peak, :, dota_y_center].cpu().numpy()
            x_profile_dota = dota_pred_3d[dota_z_peak, :, dota_y_center].cpu().numpy()

            dota_max = max(float(x_profile_dota_target.max()), 1e-8)
            x_profile_dota = x_profile_dota / dota_max

            x_mm_dota = (np.arange(x_profile_dota.shape[0]) - x_profile_dota.shape[0] / 2.0) * dota_dx_mm

            # --- Plot Lateral Profiles ---
            axes[row_idx].plot(x_mm_fno, x_profile_target, color="tab:green", linewidth=2, label="MC")
            axes[row_idx].plot(x_mm_fno, x_profile_fno, color="tab:blue", linewidth=2, label="FiLM-FNO")
            axes[row_idx].plot(x_mm_dota, x_profile_dota, color="tab:orange", linewidth=2, label="DoTA")

            axes[row_idx].set_title(
                rf"Lateral X-Profile at Bragg Peak — {label} (FiLM-FNO $\Gamma$: {fno_gamma:.2f}$\,\%$, DoTA $\Gamma$: {dota_gamma:.2f}$\,\%$)", 
                fontsize=14,
            )
            axes[row_idx].set_xlabel(r"$x$ / mm", fontsize=13)
            axes[row_idx].set_ylabel("Relative Dose", fontsize=13)
            axes[row_idx].tick_params(axis="both", labelsize=12)
            axes[row_idx].set_xlim(x_mm_fno[0], x_mm_fno[-1])
            axes[row_idx].set_ylim(bottom=0)
            axes[row_idx].grid(True, linestyle=":", alpha=0.7)
            axes[row_idx].legend(fontsize=12)

        fig.tight_layout()
        fig.savefig(results_path / "lateral_dose_x.pdf", dpi=300)
        plt.close(fig)

    print(f"Saved metric histograms and best/median/worst slice plots to {results_path}")



if __name__ == "__main__":


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tensors onto CPU safely
    fno_samples = torch.load(results_path / "fno_representative_samples.pt", map_location="cpu", weights_only=True)

    # Load indices
    with open(results_path / "selected_indices.json", "r") as f:
        indices = json.load(f)

    
    print(indices)

    dota_samples = inference_dota(indices, device)
    print(len(dota_samples), "dota array<<<")

    plot(fno_samples, dota_samples, device)

    