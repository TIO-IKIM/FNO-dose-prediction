import sys
from pathlib import Path

# Resolve repository root (use parents[1] if evaluation/ is directly in repo root,
# or parents[2] if it is nested one level deeper like scripts/evaluation/)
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
import json
from matplotlib.patches import Patch

fontsize = 20

def box_plots():
    results_path = Path(__file__).parent.parent / "results" / "combined"
    # results_path.mkdir(parents=True, exist_ok=True)

    load_path_fno_all = Path(__file__).parent.parent / "results" / "all_data"
    load_path_dota_all = Path(__file__).parent.parent / "dota-main" / "results" / "all_data_sorted"  # later all data
    load_path_fno_non_rs = Path(__file__).parent.parent / "results" / "non_RS"
    load_path_dota_non_rs = Path(__file__).parent.parent / "dota-main" / "results" / "original_non_RS"

    # Define the 4 data origins (label, DataFrame, box color)
    datasets = [
        ("FNO\n(All)", pd.read_csv(load_path_fno_all / "per_beam_metrics.csv"), "tab:blue"),
        ("DoTA\n(All)", pd.read_csv(load_path_dota_all / "per_beam_metrics.csv"), "tab:orange"),
        ("FNO\n(Non-RS)", pd.read_csv(load_path_fno_non_rs / "per_beam_metrics.csv"), "tab:cyan"),
        ("DoTA\n(Non-RS)", pd.read_csv(load_path_dota_non_rs / "per_beam_metrics.csv"), "tab:red"),
    ]

    # Define the 4 metrics: (column_name, subplot_title, y_axis_label)
    metrics_config = [
        ("SSIM", "SSIM", "SSIM / %"),
        ("MAE_peak", r"$\text{MAE}_{>50\%}$", r"$\text{MAE}_{>50\%}$"),
        ("Range_error", r"$\Delta R_{80}$", r"$\Delta R_{80}$ / mm"),
        ("Gamma_3_1", r"$\Gamma(1\%, 3\,\mathrm{mm})$", r"$\Gamma(1\%, 3\,\mathrm{mm})$ / %"),
    ]

    fig_box, axes_box = plt.subplots(1, len(metrics_config), figsize=(5.2 * len(metrics_config), 6.2))

    for idx, (col_name, title, ylabel) in enumerate(metrics_config):
        ax = axes_box[idx]

        # Extract valid (non-NaN) 1D arrays for each of the 4 origins
        box_data = []
        colors = []
        labels = []
        for label, df, color in datasets:
            arr = df[col_name].dropna().to_numpy(dtype=float)
            if col_name == "SSIM":
                arr = arr * 100
            box_data.append(arr)
            colors.append(color)
            labels.append(label)

        bp = ax.boxplot(
            box_data,
            patch_artist=True,
            widths=0.55,
            showfliers=False,
            showmeans=True,
            meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=6.5),
            medianprops=dict(color="black", linewidth=2.2),
        )

        # Color each of the 4 boxes by its data origin
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        # Reference zero-line for Range_error
        if col_name == "Range_error":
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.2, alpha=0.8)

        ax.set_title(title, fontsize=fontsize, pad=10)
        ax.set_ylabel(ylabel, fontsize=fontsize)
        ax.set_xticks([])
        #ax.set_xticks(range(1, len(labels) + 1))
        #ax.set_xticklabels(labels, fontsize=fontsize)
        ax.tick_params(axis="y", labelsize=fontsize)
        ax.grid(True, axis="y", linestyle=":", alpha=0.7)

    # Shared figure-level legend explaining visual markers & model groups
    legend_handles = [
        Patch(facecolor=color, edgecolor="black", alpha=0.75, label=label.replace("\n", " "))
        for label, _, color in datasets
    ]
    fig_box.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=fontsize,
        bbox_to_anchor=(0.5, 0.99),
    )

    fig_box.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig_box.savefig(results_path / "boxplots.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig_box)
    
if __name__ == "__main__":
    box_plots()