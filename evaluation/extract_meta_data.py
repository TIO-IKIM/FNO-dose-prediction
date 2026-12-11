from minio import Minio
import os
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import sys
from pathlib import Path

# Resolve repository root (two levels up from this file)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import functions.data_loading as dload
import zipfile
# import threading, time
from collections import defaultdict
import numpy as np
import torch
import random
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from pathlib import Path
import re
from tqdm import tqdm
import pydicom
from typing import List, Tuple, Dict, Optional
import shutil
import SimpleITK as sitk
import matplotlib.pyplot as plt
from argparse import ArgumentParser
import yaml


class Dose_distribution_dataset():

    def __init__(self, 
        bucket_name: str,
        access_key: str,
        secret_key: str,
        endpoint: str,
        secure: bool = True,
        cal_prefix: str = "../data/CT_calibration",
        txt_prefix: str = "../data/patient_data",
        data_prefix: str = "data",
        num_workers: int = 5,
        prefix: str = "DICOM_single_spots/",
        partition: str = "all", # choose from "test", "train", "val", "all"
        split_ratio: [int, int] = [0.7, 0.1], # for training and validation
        cut_area: [float, float, float] = [96,96,336], # height, width, length in mm (x,y,z)
        double_precision: bool = False,
        keep_data = True,
        small_test = False,
        normalize_dose = True,
        pass_mask = False,
        split_seed: int = 0
        ):

        super().__init__()

        self.bucket_name = bucket_name
        self.prefix = prefix if prefix.endswith('/') else prefix + '/'
        self.data_prefix = Path(data_prefix).resolve()
        self.small_test = small_test
        
        # Local layout paths
        self.raw_dir = self.data_prefix / "raw"
        self.cache_dir = self.data_prefix / "cache"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.master_csv_path = self.data_prefix / "patient_beam_index.csv"
        self.split_ratio = split_ratio
        self.partition = partition
        print(self.partition)
        self.num_workers = num_workers
        self.keep_data = keep_data
        self.dtype = torch.float64 if double_precision else torch.float32
        self.cal_prefix = Path(cal_prefix).resolve()
        self.txt_prefix = Path(txt_prefix).resolve()
        self.cut_area = cut_area
        self.normalize_dose = normalize_dose
        self.pass_mask = pass_mask
        self.split_seed = split_seed

        self.data_dist = []
        self.all_energies = []

        # Initialize MinIO client
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure
        )

        # 2. Sync raw datasets from MinIO conditionally
        self._sync_minio_data()

        self.client = None


    def _extract_patient_name(self, object_name: str) -> str:
        """
        Extracts the patient folder name from the MinIO object key.
        Example: 'DICOM_single_spots/WP12aNO_01/WP12aNO_01.zip' -> 'WP12aNO_01'
        """
        parts = Path(object_name).parts
        for part in parts:
            if part.startswith("WP12aNO_"):
                return part.replace(".zip", "")
        # Fallback if key structure differs
        return Path(object_name).parent.name or Path(object_name).stem

    def _sync_minio_data(self):
        """
        Discovers remote patient zip files on MinIO.
        Downloads and unzips archives ONLY if missing locally OR if keep_data is False.
        """

        zip_files = [
            obj.object_name
            for obj in self.client.list_objects(self.bucket_name, prefix=self.prefix, recursive=True)
            if obj.object_name.lower().endswith(".zip") and not obj.object_name.lower().endswith("topas.zip")
        ]

        # Build a mapping of patient names to their corresponding MinIO object keys
        patient_map = {}
        for obj_name in zip_files:
            patient_name = self._extract_patient_name(obj_name)
            patient_map[patient_name] = obj_name

        excluded_patients = {"WP12aNO_332"} # not all data is available for this patient, so we exclude it from the dataset

        # sort patient names for consistent train/val/test splits across runs
        sorted_patient_names = sorted(
            p for p in patient_map
            if p.startswith("WP12aNO_") and p not in excluded_patients
        )

        # test: ['WP12aNO_337', 'WP12aNO_321', 'WP12aNO_319', 'WP12aNO_309', 'WP12aNO_341', 'WP12aNO_349', 'WP12aNO_302', 'WP12aNO_10', 'WP12aNO_350', 'WP12aNO_346']
        # train: ['WP12aNO_333', 'WP12aNO_315', 'WP12aNO_320', 'WP12aNO_300', 'WP12aNO_334', 'WP12aNO_307', 'WP12aNO_313', 'WP12aNO_336', 'WP12aNO_5', 'WP12aNO_325', 'WP12aNO_308', 'WP12aNO_312', 'WP12aNO_324', 'WP12aNO_310', 'WP12aNO_323', 'WP12aNO_305', 'WP12aNO_12', 'WP12aNO_314', 'WP12aNO_339', 'WP12aNO_322', 'WP12aNO_335', 'WP12aNO_327', 'WP12aNO_347', 'WP12aNO_318', 'WP12aNO_92', 'WP12aNO_331', 'WP12aNO_342', 'WP12aNO_311', 'WP12aNO_345', 'WP12aNO_326', 'WP12aNO_317', 'WP12aNO_344', 'WP12aNO_340', 'WP12aNO_316', 'WP12aNO_330']
        # val: ['WP12aNO_329', 'WP12aNO_303', 'WP12aNO_306', 'WP12aNO_343', 'WP12aNO_328']

        # Partition patient list before checking local cache or downloading
        train_patients, val_patients, test_patients = dload.three_way_split(
            patient_paths=sorted_patient_names,
            split_ratio=self.split_ratio,
            seed = self.split_seed
        )

        # Filter selected partition based on dataset initialization
        if self.partition == "train":
            if self.small_test:
                target_patients = [sorted_patient_names[4], sorted_patient_names[6]]
            else:
                target_patients = train_patients
        elif self.partition == "val":
            if self.small_test:
                target_patients = [sorted_patient_names[4], sorted_patient_names[6]]
            else:
                target_patients = val_patients 
        elif self.partition == "test":
            if self.small_test:
                target_patients = [sorted_patient_names[0], sorted_patient_names[1]]
            else:
                target_patients = test_patients 
        elif self.partition == "all":
            target_patients = sorted_patient_names
        elif self.partition == "train_val_pool":
            target_patients = train_patients + val_patients
        else:
            raise ValueError(
                f"Invalid partition '{self.partition}'. Expected 'train', 'val', 'test', or 'all'."
            )

        print("The target", len(target_patients), "patients for the", self.partition, "partition are:", target_patients)


        tasks = [(p_name, patient_map[p_name]) for p_name in target_patients]

        patient_dfs = []

        # 5. Parallel Execution with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all worker tasks
            future_to_patient = {
                executor.submit(self._sync_single_patient, task): task[0] 
                for task in tasks
            }

            # Gather completed tasks with real-time thread-safe tqdm progress bar
            for future in tqdm(as_completed(future_to_patient), total=len(tasks), desc=f"Syncing {self.partition.upper()} Patients"):
                patient_name = future_to_patient[future]
                df_patient = future.result()
                if df_patient is not None and not df_patient.empty:
                    patient_dfs.append(df_patient)


        # 3. Concatenate all patient DataFrames into a single master index table in RAM
        if patient_dfs:
            self.master_table_df = pd.concat(patient_dfs, ignore_index=True)
        else:
            self.master_table_df = pd.DataFrame()


    def _sync_single_patient(self, patient_info: Tuple[str, str]) -> pd.DataFrame:
        """
        Worker function executed per thread:
        Checks local cache, hits disk on cache match, or triggers load_from_minio on cache miss.
        """
        patient_name, object_name = patient_info
        patient_csv_path = self.cache_dir / f"{patient_name}.csv"

        # Thread-safe Cache Hit Evaluation
        is_cached = patient_csv_path.exists() and self.keep_data

        if is_cached:
            # Cache Hit: Read CSV directly from SSD/Disk
            df_patient = pd.read_csv(patient_csv_path)
        else:
            # Cache Miss: Stream from MinIO using persistent client connection
            df_patient = self.load_from_minio(patient_name, object_name)

        energies = df_patient["energy_mev"].tolist()
        # print(energies)
        #self.all_energies.append(energies)
        self.all_energies.extend(energies)

        print(f"Patient '{patient_name}' processed. Records: {len(df_patient)}")
        self.data_dist.append(len(df_patient))

        return df_patient

    
    def load_from_minio(self, patient_name: str, object_name: str) -> pd.DataFrame:

        # 1. Fetch object stream from MinIO using persistent client
        response = self.client.get_object(self.bucket_name, object_name)

        try:
            # Read stream directly into RAM memory buffer (no intermediate disk writes)
            zip_bytes = io.BytesIO(response.read())

            with zipfile.ZipFile(zip_bytes, 'r') as archive:
                # Get list of all file paths inside the ZIP archive
                file_list = archive.namelist()

                # Categorize files by DICOM modality prefix / substring
                rp_paths = [n for n in file_list if "RP" in Path(n).name]
                ct_files         = [n for n in file_list if "CT" in Path(n).name]
                rd_paths       = [n for n in file_list if "RD" in Path(n).name]
                structure_files  = [n for n in file_list if "RS" in Path(n).name]

                # reduce size for faster testing
                if self.small_test:
                    rd_paths = rd_paths[30:35]

                # Validation check
                if not ct_files or not rp_paths or not rd_paths:
                    raise FileNotFoundError(
                        f"Incomplete DICOM set for patient '{patient_name}'. "
                        f"Found CT={len(ct_files)}, RP={len(rp_paths)}, RD={len(rd_paths)}"
                    )

                # =========================================================================
                # PHASE 1: Parse RP Files ONCE to build Master Spot Lookup Table
                # =========================================================================

                df_spots= dload.load_beam_params(files=rp_paths, contents=archive, prefix=self.cal_prefix)

                # =========================================================================
                # PHASE 2: Index RD Headers using sequence hierarchy lookup
                # =========================================================================
                rd_records = []
                for rd_path in rd_paths:
                    rd_bytes = archive.read(rd_path)
                    # stop_before_pixels=True parses headers instantly without memory overhead
                    rd_dcm = pydicom.dcmread(io.BytesIO(rd_bytes), stop_before_pixels=True)

                    # 1. Extract referenced RP SOP Instance UID from ReferencedRTPlanSequence
                    ref_plan_uid = None
                    if "ReferencedRTPlanSequence" in rd_dcm and len(rd_dcm.ReferencedRTPlanSequence) > 0:
                        ref_plan_uid = getattr(
                            rd_dcm.ReferencedRTPlanSequence[0], "ReferencedSOPInstanceUID", None
                        )

                    # 2. Extract referenced beam number via nested sequence inspection
                    beam_nums = dload.get_referenced_beam_number(rd_dcm)
                    referenced_beam_num = beam_nums[0] if beam_nums else None

                    # 3. Fallback: Parse DoseComment string if sequence lookup returns None
                    if referenced_beam_num is None and "DoseComment" in rd_dcm:
                        match = re.search(r"Beam\s*(\d+)", rd_dcm.DoseComment, re.IGNORECASE)
                        if match:
                            referenced_beam_num = int(match.group(1))

                    rd_records.append({
                        "rd_path": rd_path,
                        "referenced_plan_uid": str(ref_plan_uid) if ref_plan_uid else None,
                        "beam_number": referenced_beam_num,
                        "rd_sop_uid": getattr(rd_dcm, "SOPInstanceUID", None),
                    })

                df_rd = pd.DataFrame(rd_records)

                # Ensure numeric type casting before Phase 3 merge
                df_rd["beam_number"] = pd.to_numeric(df_rd["beam_number"], errors="coerce")


                # =========================================================================
                # PHASE 3: Merge RD Metadata with RP Master Spot Table
                # =========================================================================

                # 1. Clean & Coerce Join Key ('beam_number') to Uniform int64
                # Convert both to numeric. Any non-numeric or missing values become NaN.
                df_spots["beam_number"] = pd.to_numeric(df_spots["beam_number"], errors="coerce")
                df_rd["beam_number"]    = pd.to_numeric(df_rd["beam_number"], errors="coerce")

                # Drop any unmatchable rows with missing beam_numbers before join
                df_spots = df_spots.dropna(subset=["beam_number"])
                df_rd    = df_rd.dropna(subset=["beam_number"])

                # Cast to int64 to guarantee identical memory types for the join key
                df_spots["beam_number"] = df_spots["beam_number"].astype("int64")
                df_rd["beam_number"]    = df_rd["beam_number"].astype("int64")

                # 2. Perform Relational Join (Safe against Type Mismatch)
                if "plan_uid" in df_spots.columns and "referenced_plan_uid" in df_rd.columns and df_rd["referenced_plan_uid"].notna().any():
                    # Coerce plan UIDs to string to ensure matching type representations
                    df_spots["plan_uid"] = df_spots["plan_uid"].astype(str)
                    df_rd["referenced_plan_uid"] = df_rd["referenced_plan_uid"].astype(str)

                    df_matched = pd.merge(
                        df_rd,
                        df_spots,
                        left_on=["referenced_plan_uid", "beam_number"],
                        right_on=["plan_uid", "beam_number"],
                        how="inner"
                    )
                else:
                    df_matched = pd.merge(
                        df_rd,
                        df_spots,
                        on="beam_number",
                        how="inner"
                    )

                df_matched["patient_name"] = patient_name

                # =========================================================================
                # PHASE 4:load ct and body mask
                # =========================================================================

                sitk_ct = dload.load_ct_as_sitk(
                    zip_archive=archive,
                    patient_name=patient_name,
                    ct_filenames=ct_files,
                    txt_prefix=self.txt_prefix,
                    cal_prefix=self.cal_prefix
                )

                if structure_files:
                    rs_filename = structure_files[0]
                    sitk_body_contour_mask = dload.load_structure_file(
                        zip_archive=archive,
                        rs_filename=rs_filename,
                        sitk_ct=sitk_ct
                    )
                else:
                    print(f"Warning: No RS file found for {patient_name}. Generating empty body mask.")
                    sitk_body_contour_mask = sitk.Image(sitk_ct.GetSize(), sitk.sitkUInt8)
                    sitk_body_contour_mask.CopyInformation(sitk_ct)

                
                # =========================================================================
                # PHASE 5: Iterative Processing over df_matched
                # =========================================================================
                df_matched["origin_iso_dist"] = np.nan

                for idx, row in df_matched.iterrows():
                    rd_path = row["rd_path"]
                    beam_num = row["beam_number"]

                    # 1. Read byte buffer from open ZIP archive
                    rd_bytes = archive.read(rd_path)

                    # 2. Load into SimpleITK with absolute dose scaling & spatial attributes
                    sitk_dose = dload.load_single_rd_as_sitk(rd_bytes)

                    ct_cropped, dose_cropped, origin_iso_dist, mask_cropped = dload.crop_ct_and_dose_around_beam(
                        sitk_ct=sitk_ct,      # Passing SPR volume for physics dose calculation
                        sitk_dose=sitk_dose,
                        sitk_body_contour_mask=sitk_body_contour_mask,
                        beam_params=row.to_dict(),
                        cut_size_mm=self.cut_area
                    )

                    df_matched.at[idx, "origin_iso_dist"] = float(origin_iso_dist)

                    if isinstance(ct_cropped, sitk.Image):
                        # Extract C++ memory buffer as float32 NumPy array (D, H, W)
                        ct_np = sitk.GetArrayFromImage(ct_cropped).astype(np.float32)
                        # Convert to PyTorch Tensor and ensure contiguous memory
                        ct_cropped = torch.from_numpy(ct_np).contiguous()

                    if isinstance(dose_cropped, sitk.Image):
                        dose_np = sitk.GetArrayFromImage(dose_cropped).astype(np.float32)
                        dose_cropped = torch.from_numpy(dose_np).contiguous()


                    mask_np = sitk.GetArrayViewFromImage(mask_cropped)
                    mask_tensor = torch.from_numpy(mask_np)
                    mask_bool = mask_tensor.to(dtype=torch.bool)
                    mask_bool = mask_bool.unsqueeze(0)

                    # Ensure 4D Tensor shape: (C, H, W, D) or (C, D, H, W) depending on your convention
                    # Standard PyTorch 3D Convention is (C, D, H, W) or (C, H, W, D)
                    if ct_cropped.ndim == 3:
                        ct_cropped = ct_cropped.unsqueeze(0)  # Shape: (1, D, H, W)

                    if dose_cropped.ndim == 3:
                        dose_cropped = dose_cropped.unsqueeze(0)  # Shape: (1, D, H, W)

                    # -------------------------------------------------------------------------
                    # Build Cache Payload Dictionary
                    # -------------------------------------------------------------------------
                    cache_payload = {
                        "patient_name": patient_name,
                        "beam_number": beam_num,
                        "ct": ct_cropped,      # Shape: (1, D, H, W) or (1, H, W, D)
                        "dose": dose_cropped,  # Shape: (1, D, H, W) or (1, H, W, D)
                        "body_mask": mask_bool,  # Optional: store body mask if needed
                    }

                    # 6. Save directly to disk via PyTorch serialized format
                    cache_filename = f"{patient_name}_beam_{beam_num:03d}.pt"
                    cache_filepath = os.path.join(self.cache_dir, cache_filename)

                    torch.save(cache_payload, cache_filepath)

                    # 7. Explicit cleanup to force CPU memory release on every iteration
                    del sitk_dose, ct_cropped, dose_cropped, cache_payload

                # Construct cache directory and filename for matched dataframe
                os.makedirs(self.cache_dir, exist_ok=True)
                csv_filename = f"{patient_name}.csv"
                csv_filepath = os.path.join(self.cache_dir, csv_filename)

                # Save dataframe without pandas auto-generated integer index
                df_matched.to_csv(csv_filepath, index=False)

                return df_matched
        

        finally:
            # Guarantee HTTP connection is released back to urllib3 pool
            response.close()
            response.release_conn()

        # Placeholder return while we implement the full DICOM parsing
        return pd.DataFrame()

    def normalize_r80(self, dose_volume: torch.Tensor, percentile: float = 99.9, eps: float = 1e-8,) -> torch.Tensor:
        """Normalizes dose volume using robust peak dose estimation (D_max or D_99).

        Using the 99th percentile (D99) avoids single-voxel noise/artefact spikes
        distorting the scale.

        Args:
            dose_volume: Raw dose tensor of shape (B, 1, D, H, W)
            percentile: Percentile to represent peak dose (e.g., 99.0 or 98.0)

        Returns:
            tuple of (normalized_dose, peak_dose_value)
        """
        # Flatten spatial dimensions to find percentile per item in batch
        flat_dose = dose_volume.view(dose_volume.shape[0], -1)

        # Calculate robust peak dose (D99 or max)
        # Using torch.quantile to get peak scale
        d_peak = torch.quantile(flat_dose, percentile / 100.0, dim=1, keepdim=True)
        d_peak = torch.clamp(d_peak, min=eps)

        # Reshape for spatial broadcasting: (B, 1, 1, 1, 1)
        d_peak_5d = d_peak.view(-1, 1, 1, 1)

        # Normalized dose in range [0, ~1.0+]
        normalized_dose = dose_volume / d_peak_5d
        return normalized_dose


    def __len__(self):
        return len(self.master_table_df)


    def __getitem__(self, idx: int):
        row = self.master_table_df.iloc[idx]
        
        # 1. Extract scalar beam parameters into a float tensor
        energy_norm = 250
        snout_pos_norm = 450
        spot_size_norm = 10
        origin_iso_dist_norm = 150
        RS_pos_norm = 200
        RS_thickness_norm = 70
        

        scalars = [
            row["energy_mev"]/energy_norm, 
            row["rs_thickness"]/RS_thickness_norm, 
            row["iso_rs_distance"]/RS_pos_norm, 
            row["spot_size_x"]/spot_size_norm, 
            row["snout_position"]/snout_pos_norm, 
            row["origin_iso_dist"]/origin_iso_dist_norm]

        if not self.normalize_dose:
            weight_norm = 10.0
            scalars.append(row["meterset_weight"]/weight_norm)

        beam_params = torch.tensor(scalars, dtype=self.dtype)

        # 2. Load the unified .pt dictionary payload in a SINGLE disk I/O read
        cache_path = self.cache_dir / f"{row['patient_name']}_beam_{int(row['beam_number']):03d}.pt" 
        
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)

        # 3. Extract 3D CT and Dose Tensors from dictionary payload
        ct_tensor = payload["ct"].to(dtype=self.dtype)
        dose_tensor = payload["dose"].to(dtype=self.dtype)

        if self.normalize_dose:
            # normalize to R80 range
            dose_tensor = self.normalize_r80(dose_tensor)  # Normalize dose to [0, 1] range

        # Ensure memory is contiguous before DataLoader batching
        ct_tensor = ct_tensor.contiguous()
        dose_tensor = dose_tensor.contiguous()

        if self.pass_mask:
            if "body_mask" in payload:
                mask_tensor = payload["body_mask"].to(dtype=self.dtype)
            else:
                # Handle missing body mask (e.g., generate full mask or set to None)
                mask_tensor = torch.ones_like(payload["ct"]).to(dtype=self.dtype)

            # mask_tensor = payload["body_mask"].to(dtype=self.dtype)
            return ct_tensor, beam_params, dose_tensor, mask_tensor

        return ct_tensor, beam_params, dose_tensor
    

def build_args():
    pre_parser = ArgumentParser(add_help=False)
    # load config file as default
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
    
    # start of real configurations
    parser.add_argument(
        "--num_workers",
        type=int,
        default=config["data_loading"]["num_workers"],
        help="how many workers are used during training",
    )

    parser.add_argument(
        "--bucket_name",
        type=str,
        default=config["data_loading"]["bucket_name"],
        help="bucket name for minio",
    )
    
    parser.add_argument(
        "--access_key",
        type=str,
        default=config["data_loading"]["access_key"],
        help="access key for minio",
    )

    parser.add_argument(
        "--secret_key",
        type=str,
        default=config["data_loading"]["secret_key"],
        help="secret key for minio",
    )

    parser.add_argument(
        "--endpoint",
        type=str,
        default=config["data_loading"]["endpoint"],
        help="endpoint for minio",
    )

    parser.add_argument(
        "--secure",
        type=bool,
        default=config["data_loading"]["secure"],
        help="secure modus in minio or not",
    )

    parser.add_argument(
        "--cal_prefix",
        type=str,
        default=config["data_loading"]["cal_prefix"],
        help="prefix with path to calibration curve of CT",
    )

    parser.add_argument(
        "--txt_prefix",
        type=str,
        default=config["data_loading"]["txt_prefix"],
        help="prefix with path to txt files where the calibration curve of a patient is saved",
    )

    parser.add_argument(
        "--data_prefix",
        type=str,
        default=config["data_loading"]["data_prefix"],
        help="prefix with path to general data files like beam parameters",
    )

    parser.add_argument(
        "--num_workers_data_loading",
        type=int,
        default=config["data_loading"]["num_workers_data_loading"],
        help="number of workers for data loading, maximum should be number of patients looked at",
    )

    parser.add_argument(
        "--prefix",
        type=str,
        default=config["data_loading"]["prefix"],
        help="<prefix path to general patients in minio folder structure",
    )

    parser.add_argument(
        "--num_nodes",
        type=int,
        default=config["data_loading"]["num_nodes"],
        help="number of nodes during training",
    )

    parser.add_argument(
        "--devices",
        type=int,
        default=config["data_loading"]["devices"],
        help="how many devices used for training",
    )

    parser.add_argument(
        "--augmentation",
        type=bool,
        default=config["data_loading"]["augmentation"],
        help="activate augmentation of flipping and changing pixel size",
    )

    parser.add_argument(
        "--keep_data",
        type=bool,
        default=config["data_loading"]["keep_data"],
        help="if possible keep data, which was extracted before",
    )

    parser.add_argument(
        "--name",
        type=str,
        default=config["hyperparameters"]["name"],
        help="Name of this training",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices= ["train", "val"],
        default=config["hyperparameters"]["mode"],
        help="mode if training or validating",
    )

    parser.add_argument(
        "--split_ratio",
        type=list,
        default=config["hyperparameters"]["split_ratio"],
        help="ratio of training (first) and validation (second) data, test ratio is implicit given, later it is ensured that at least one patient is in every group",
    )

    parser.add_argument(
        "--num_epochs",
        type=int,
        default=config["hyperparameters"]["num_epochs"],
        help="number of maximum epochs",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=config["hyperparameters"]["learning_rate"],
        help="learning rate of NO",
    )

    parser.add_argument(
        "--double_precision",
        type=bool,
        default=config["hyperparameters"]["double_precision"],
        help="precision of float values, for local this has to be False",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=config["hyperparameters"]["batch_size"],
        help="Batch size used",
    )

    parser.add_argument(
        "--accelerator",
        type=str,
        default=config["hyperparameters"]["accelerator"],
        help="cpu or gpu",
    )

    parser.add_argument(
        "--variable_input_size",
        type=bool,
        default=config["hyperparameters"]["variable_input_size"],
        help="use variable input size or not. if variable batches are lists, which are slower, but also gpu is ot limited anymore for high batch sizes",
    )
    
    parser.add_argument(
        "--accumulated_grad_patches",
        type=int,
        default=config["hyperparameters"]["accumulated_grad_patches"],
        help="number of batch size accumulated: total batch size is batch_size * accumulated_grad_patches",
    )

    parser.add_argument(
        "--base_filters",
        type=int,
        default=config["model_params"]["base_filters"],
        help="Base number of filters in the network",
    )


    parser.add_argument(
        "--include_wet",
        type=bool,
        default=config["model_params"]["include_wet"],
        help="is a second channel added, which contains the went through stopping power, ",
    )

    parser.add_argument(
        "--include_scale",
        type=bool,
        default=config["model_params"]["include_scale"],
        help="3 more channels in ct which represent spatial location",
    )

    parser.add_argument(
        "--scalar_dims",
        type=int,
        default=config["model_params"]["scalar_dims"],
        help="how many scalars are used in film to predict beam shape",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=config["model_params"]["width"],
        help="width of FNO and hybrid layers",
    )

    parser.add_argument(
        "--NO_modes",
        type=list,
        default=config["model_params"]["NO_modes"],
        help="modes used in FNO layer",
    )

    parser.add_argument(
        "--num_hybrid_layers",
        type=int,
        default=config["model_params"]["num_hybrid_layers"],
        help="number of hybrid layers",
    )

    parser.add_argument(
        "--num_FNO_layers",
        type=int,
        default=config["model_params"]["num_FNO_layers"],
        help="number of FNO layers",
    )

    parser.add_argument(
        "--drop_prob",
        type=float,
        default=config["model_params"]["drop_prob"],
        help="monte carlo drop probability",
    )

    parser.add_argument(
        "--projector_width",
        type=list,
        default=config["model_params"]["projector_width"],
        help="number of channels used in step in projector",
    )

    parser.add_argument(
        "--scale_invariant",
        type=list,
        default=config["model_params"]["scale_invariant"],
        help="is scale_invariant. if yes disco own code, input scale, cut area variable",
    )

    parser.add_argument(
        "--film_hidden_dim",
        type=int,
        default=config["model_params"]["film_hidden_dim"],
        help="hidden dimension for film layer in FNO",
    )

    parser.add_argument(
            "--radial_map",
            type=bool,
            default=config["model_params"]["radial_map"],
            help="use radial map in the model",
        )
    
    parser.add_argument(
        "--normalize_dose",
        type=bool,
        default=config["model_params"]["normalize_dose"],
        help="Is dose noramlized or not",
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=config["logger"]["checkpoint_path"],
        help="path for saved checkpoints",
    )

    parser.add_argument(
        "--log_path",
        type=str,
        default=config["logger"]["log_path"],
        help="path for saved logs",
    )

    parser.add_argument(
        "--no_logs",
        type=bool,
        default=config["logger"]["no_logs"],
        help="save logs or not",
    )

    parser.add_argument(
        "--wandb_tags",
        type=str,
        default=config["logger"]["wandb_tags"],
        help="tags for wandb, makes it easier to find it later again",
    )
    
    parser.add_argument(
        "--log_every_n_epochs",
        type=int,
        default=config["logger"]["log_every_n_epochs"],
        help="how many epochs are saved",
    )

    parser.add_argument(
        "--small_test",
        type=bool,
        default=config["logger"]["small_test"],
        help="if True only 2 volumes are used for training and validation, just for testing",
    )

    parser.add_argument(
            "--wandb_entity",
            type=str,
            default=config["logger"]["wandb_entity"],
            help="entity for wandb, connect to your own wandb account, if you want to use wandb",
        )

    args = parser.parse_args()
    if sum(args.split_ratio) > 1:
        raise ValueError(
            f"Invalid split ratio {args.split_ratio}: sum must be ≤ 1 "
            "(train + val ≤ 1; test ratio is implicit remaining part)."
        )

    return args


if __name__ == "__main__":
    args = build_args()
    dataset_test = Dose_distribution_dataset(
        bucket_name=args.bucket_name,
        access_key=args.access_key,
        secret_key=args.secret_key,
        endpoint=args.endpoint,
        secure=args.secure,
        partition="test",
    )
    dataset_train = Dose_distribution_dataset(
        bucket_name=args.bucket_name,
        access_key=args.access_key,
        secret_key=args.secret_key,
        endpoint=args.endpoint,
        secure=args.secure,
        partition="train",
    )
    dataset_val = Dose_distribution_dataset(
        bucket_name=args.bucket_name,
        access_key=args.access_key,
        secret_key=args.secret_key,
        endpoint=args.endpoint,
        secure=args.secure,
        partition="val",
    )
    print("test", len(dataset_test), "train", len(dataset_train), "val", len(dataset_val))

    # Select which partition to plot (or concatenate train/val/test lists)
    dataset = dataset_train

    energy_data = dataset.all_energies
    dist_data = dataset.data_dist

    plt.rcParams.update(
        {
            "font.family": "serif",  # Use 'serif' or 'sans-serif' depending on target journal
            "font.size": 10,  # Standard paper font size (8–10 pt)
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 12,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,  # Ensures text remains editable in vector editors (Illustrator/Inkscape)
            "ps.fonttype": 42,
        }
    )

    # Figure setup: full two-column width (~7.0 inches) for 2 side-by-side subplots
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=300)

    # --- Subplot 1: Energy Distribution ---
    min_e, max_e = int(np.floor(min(energy_data))), int(np.ceil(max(energy_data)))
    bins_energy = np.arange(min_e - 0.5, max_e + 15, 10)

    axes[0].hist(
        energy_data,
        bins=bins_energy,
        color="#1f77b4",  # Muted publication blue
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
        rwidth=0.85,
    )
    axes[0].set_xlabel("Energy / MeV")
    axes[0].set_ylabel("Number of PB")

    # --- Subplot 2: data_dist Distribution ---
    # Using 30 bins by default; replace with discrete np.arange(...) if data_dist is integer-valued
    axes[1].hist(
        dist_data,
        bins=30,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
        rwidth=0.85,
    )
    axes[1].set_xlabel("Number of PB")  # Update unit/label as appropriate
    axes[1].set_ylabel("Number of Patients")

    # Apply shared publication styling to both subplots
    for ax in axes:
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Adjust layout tightly to prevent cropped or overlapping labels in LaTeX
    plt.tight_layout()

    print("Energy:", min(energy_data), max(energy_data), sum(energy_data), len(energy_data))
    print("Dist:", min(dist_data), max(dist_data), sum(dist_data), len(dist_data))

    plt.savefig("results/meta/combined_distributions.pdf", format="pdf", bbox_inches="tight")

# --- Standalone Plot 1: Energy Distribution ---
    fig_energy, ax_energy = plt.subplots(1, 1, figsize=(3.5, 2.8), dpi=300)
    ax_energy.hist(
        energy_data,
        bins=bins_energy,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
        rwidth=0.85,
    )
    ax_energy.set_xlabel("Energy / MeV")
    ax_energy.set_ylabel("Number of PB")
    ax_energy.yaxis.grid(True, linestyle="--", alpha=0.5, linewidth=0.5)
    ax_energy.set_axisbelow(True)
    ax_energy.spines["top"].set_visible(False)
    ax_energy.spines["right"].set_visible(False)
    fig_energy.tight_layout()
    fig_energy.savefig("results/meta/energy_distribution.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig_energy)

    # --- Standalone Plot 2: data_dist Distribution ---
    fig_dist, ax_dist = plt.subplots(1, 1, figsize=(3.5, 2.8), dpi=300)
    ax_dist.hist(
        dist_data,
        bins=30,
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
        rwidth=0.85,
    )
    ax_dist.set_xlabel("Number of PB")
    ax_dist.set_ylabel("Number of Patients")
    ax_dist.yaxis.grid(True, linestyle="--", alpha=0.5, linewidth=0.5)
    ax_dist.set_axisbelow(True)
    ax_dist.spines["top"].set_visible(False)
    ax_dist.spines["right"].set_visible(False)
    fig_dist.tight_layout()
    fig_dist.savefig("results/meta/pb_per_patient_distribution.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig_dist)