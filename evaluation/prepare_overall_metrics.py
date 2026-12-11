from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
from argparse import ArgumentParser

import torch
from torch.utils.data import DataLoader

import functions.training_functions as train_f
from functions.dose_distribution_cut import Dose_distribution_dataset
from model.general_model import ProtonPhysicsFNO
import functions.evaluation as eval

from torch.utils.data import DataLoader, Subset
import pandas as pd
import json


# Setup environment flags for optimal 80GB NVIDIA Tensor Core performance
torch.backends.cudnn.benchmark = False #True
torch.backends.cuda.matmul.allow_tf32 = False #True
torch.backends.cudnn.allow_tf32 = False #True

ckpt_path_fno = Path(__file__).parent.parent / "checkpoints" / "all_data_new" / "epoch=199.ckpt"
load_path_fno  = Path(__file__).parent.parent / "results" / "all_data"
non_RS = False


results_path = Path(__file__).parent.parent / "results" / "combined"

SEED = 0

gamma_index_3_1 = eval.TorchGammaIndex3D(dose_percent=1.0, distance_mm=3.0, voxel_spacing=1.5, dose_threshold=0.1)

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


def find_idx() -> dict[str, int]:
    fno_results_path = Path(__file__).parent.parent / "results" / "all_data"
    metrics_df = pd.read_csv(fno_results_path / "per_beam_metrics.csv")

    # Drop NaNs so they don't get sorted to the end as the "best" value
    valid_gamma = metrics_df["Gamma_3_1"].dropna()
    sorted_indices = valid_gamma.sort_values().index.to_numpy()

    return {
        "worst": int(sorted_indices[1]),
        "median": int(sorted_indices[len(sorted_indices) // 2]),
        "best": int(sorted_indices[-1]),
    }, metrics_df



def inference_fno(indices: dict[str, int], metrics_df, args, device):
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

    print(f"Loading model checkpoint from: {ckpt_path_fno}")

    # Restore model architecture state directly from checkpoint file
    model = ProtonPhysicsFNO.load_from_checkpoint(ckpt_path_fno)
    model.to(device)
    model.eval()


    # Ensure consistent ordering: ["worst", "median", "best"]
    ordered_keys = ["worst", "median", "best"]
    ordered_indices = [indices[k] for k in ordered_keys]

    # --- Fetch those 3 items via a mini DataLoader and run ONE batched inference ---
    rep_subset = Subset(test_dataset, ordered_indices)
    rep_loader = DataLoader(
        rep_subset,
        batch_size=len(ordered_indices),
        shuffle=False,
        num_workers=0,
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

    # --- Unpack into a clean dictionary ---
    representative_samples = {}
    for i, label in enumerate(ordered_keys):
        ds_idx = indices[label]
        sample_data = {
            "dataset_idx": ds_idx,
            "target": clean_target_3[i],
            "pred": clean_pred_3[i],
            "spatial_input": spatial_in[i].cpu(),
        }
        if metrics_df is not None:
            sample_data["gamma"] = float(metrics_df.loc[ds_idx, "Gamma_3_1"])

        representative_samples[label] = sample_data

    # save representative samples and indices in resultrs. path

    # 1. Save representative samples (tensors + metadata) as a PyTorch file
    samples_file = results_path / "fno_representative_samples.pt"
    torch.save(representative_samples, samples_file)

    # 2. Save indices as human-readable JSON
    indices_file = results_path / "selected_indices.json"
    with open(indices_file, "w") as f:
        json.dump(indices, f, indent=4)


    return representative_samples




if __name__ == "__main__":

    indices, metrics_df = find_idx()
    args = build_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.accelerator == "gpu" else "cpu")

    fno_arrays = inference_fno(indices, metrics_df, args, device)




    