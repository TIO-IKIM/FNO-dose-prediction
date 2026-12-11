from minio import Minio
import os
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
import functions.data_loading as dload
import zipfile
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import re
from tqdm import tqdm
import pydicom
from typing import Tuple
import SimpleITK as sitk


# Define Dataloader class
class Dose_distribution_dataset():
    def __init__(self, 
        bucket_name: str,
        access_key: str,
        secret_key: str,
        endpoint: str,
        secure: bool = True,
        cal_prefix: str = "../data/CT_calibration",
        txt_prefix: str = "../data/patient_data",
        data_prefix: str = "../data",
        num_workers: int = 5, # how many patients loaded in parallel
        prefix: str = "DICOM_single_spots/",
        partition: str = "all", # choose from "test", "train", "val", "all"
        split_ratio: [int, int] = [0.7, 0.15], # training and validation in that order, test is the rest
        cut_area: [float, float, float] = [96,96,336], # height, width, length in mm (x,y,z)
        double_precision: bool = False,
        keep_data = True, # if data in cache, do not download again
        small_test = False, # if True, only a few patients are loaded for testing
        normalize_dose = True,
        pass_mask = False,
        split_seed: int = 0, # seed for reproducible train/val split, test will still be the same regardless of seed
        non_RS: bool = False
        ):

        super().__init__()

        self.bucket_name = bucket_name
        self.prefix = prefix if prefix.endswith('/') else prefix + '/'
        self.data_prefix = Path(data_prefix).resolve()
        self.small_test = small_test
        self.raw_dir = self.data_prefix / "raw"
        self.cache_dir = self.data_prefix / "cache"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.master_csv_path = self.data_prefix / "patient_beam_index.csv"
        self.split_ratio = split_ratio
        self.partition = partition
        self.num_workers = num_workers
        self.keep_data = keep_data
        self.dtype = torch.float64 if double_precision else torch.float32
        self.cal_prefix = Path(cal_prefix).resolve()
        self.txt_prefix = Path(txt_prefix).resolve()
        self.cut_area = cut_area
        self.normalize_dose = normalize_dose
        self.pass_mask = pass_mask
        self.split_seed = split_seed
        self.non_RS = non_RS

        # Initialize MinIO client
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure
        )

        # Sync raw datasets from MinIO conditionally
        self._sync_minio_data()

        # release MinIO client after data sync to free resources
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
        Searches for patient zip files on MinIO.
        Downloads and unzips archives ONLY if missing locally OR if keep_data is False.
        """

        # looking for all zip files in the specified prefix, excluding "topas.zip"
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

        # non-RS data
        # test: ['WP12aNO_326', 'WP12aNO_349']
        # train: ['WP12aNO_315', 'WP12aNO_324', 'WP12aNO_327', 'WP12aNO_341', 'WP12aNO_343', 'WP12aNO_346',  'WP12aNO_347', 'WP12aNO_350']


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
                if self.non_RS:
                    target_patients = [sorted_patient_names[15], sorted_patient_names[24], sorted_patient_names[27], sorted_patient_names[39], sorted_patient_names[41], sorted_patient_names[44], sorted_patient_names[45]] 
                else:
                    target_patients = train_patients
        elif self.partition == "val":
            if self.small_test:
                target_patients = [sorted_patient_names[4], sorted_patient_names[6]]
            else:
                if self.non_RS:
                    target_patients = [sorted_patient_names[47]] 
                else:
                    target_patients = val_patients 
        elif self.partition == "test":
            if self.small_test:
                target_patients = [sorted_patient_names[0], sorted_patient_names[1]]
            else:
                if self.non_RS:
                    target_patients = [sorted_patient_names[26], sorted_patient_names[46]]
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

        # preperation of tasks for parallel execution: each task is a tuple of (patient_name, object_name)
        tasks = [(p_name, patient_map[p_name]) for p_name in target_patients]


        results_by_patient = {}

        # Parallel Execution
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_patient = {
                executor.submit(self._sync_single_patient, task): task[0] 
                for task in tasks
            }

            for future in tqdm(as_completed(future_to_patient), total=len(tasks), desc=f"Syncing {self.partition.upper()} Patients"):
                patient_name = future_to_patient[future]
                df_patient = future.result()
                if df_patient is not None and not df_patient.empty:
                    results_by_patient[patient_name] = df_patient

        # Reconstruct list in the exact sorted order of target_patients
        patient_dfs = [
            results_by_patient[p_name] 
            for p_name in target_patients 
            if p_name in results_by_patient
        ]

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

        # check if the patient CSV already exists in the cache and if we want to keep cached data
        keep_cached_data = patient_csv_path.exists() and self.keep_data

        if keep_cached_data:
            # Cache Hit: Read CSV directly from Disk
            df_patient = pd.read_csv(patient_csv_path)
        else:
            # Cache Miss: Stream from MinIO using persistent client connection
            df_patient = self.load_from_minio(patient_name, object_name)

        return df_patient

    
    def load_from_minio(self, patient_name: str, object_name: str) -> pd.DataFrame:

        # Fetch object stream from MinIO using persistent client
        response = self.client.get_object(self.bucket_name, object_name)

        try:
            # Read stream directly into RAM memory buffer (no intermediate disk writes)
            zip_bytes = io.BytesIO(response.read())

            with zipfile.ZipFile(zip_bytes, 'r') as archive:
                # Get list of all file paths inside the ZIP archive
                file_list = archive.namelist()

                # Categorize files by DICOM modality prefix / substring
                rp_paths = [n for n in file_list if "RP" in Path(n).name] # plan data
                ct_files         = [n for n in file_list if "CT" in Path(n).name] # CT data
                rd_paths       = [n for n in file_list if "RD" in Path(n).name] # dose data
                structure_files  = [n for n in file_list if "RS" in Path(n).name] # structure data (PTV, OAR)

                # reduce size for faster testing
                if self.small_test:
                    rd_paths = rd_paths[30:35]

                # Validation check
                if not ct_files or not rp_paths or not rd_paths:
                    raise FileNotFoundError(
                        f"Incomplete DICOM set for patient '{patient_name}'. "
                        f"Found CT={len(ct_files)}, RP={len(rp_paths)}, RD={len(rd_paths)}"
                    )

                # Load beam parameters from RP files ad pandas df
                df_spots= dload.load_beam_params(files=rp_paths, contents=archive, prefix=self.cal_prefix)

                # Index RD Headers using sequence hierarchy lookup
                rd_records = []
                for rd_path in rd_paths:
                    rd_bytes = archive.read(rd_path)
                    # parses headers instantly without memory overhead
                    rd_dcm = pydicom.dcmread(io.BytesIO(rd_bytes), stop_before_pixels=True)

                    # Extract referenced RP SOP Instance UID from ReferencedRTPlanSequence
                    ref_plan_uid = None
                    if "ReferencedRTPlanSequence" in rd_dcm and len(rd_dcm.ReferencedRTPlanSequence) > 0:
                        ref_plan_uid = getattr(
                            rd_dcm.ReferencedRTPlanSequence[0], "ReferencedSOPInstanceUID", None
                        )

                    # Extract referenced beam number via nested sequence inspection
                    beam_nums = dload.get_referenced_beam_number(rd_dcm)
                    referenced_beam_num = beam_nums[0] if beam_nums else None

                    # Fallback: Parse DoseComment string if sequence lookup returns None
                    if referenced_beam_num is None and "DoseComment" in rd_dcm:
                        match = re.search(r"Beam\s*(\d+)", rd_dcm.DoseComment, re.IGNORECASE)
                        if match:
                            referenced_beam_num = int(match.group(1))

                    # Append RD metadata record to list for DataFrame construction
                    rd_records.append({
                        "rd_path": rd_path,
                        "referenced_plan_uid": str(ref_plan_uid) if ref_plan_uid else None,
                        "beam_number": referenced_beam_num,
                        "rd_sop_uid": getattr(rd_dcm, "SOPInstanceUID", None),
                    })

                # convert to pandas DataFrame for easier merging and processing
                df_rd = pd.DataFrame(rd_records)

                # Merge RD Metadata with RP Master Spot Table
                # Convert both to numeric. Any non-numeric or missing values become NaN.
                df_spots["beam_number"] = pd.to_numeric(df_spots["beam_number"], errors="coerce")
                df_rd["beam_number"]    = pd.to_numeric(df_rd["beam_number"], errors="coerce")

                # Drop any unmatchable rows with missing beam_numbers before join
                df_spots = df_spots.dropna(subset=["beam_number"])
                df_rd    = df_rd.dropna(subset=["beam_number"])

                # Cast to int64 to guarantee identical memory types for the join key
                df_spots["beam_number"] = df_spots["beam_number"].astype("int64")
                df_rd["beam_number"]    = df_rd["beam_number"].astype("int64")

                # Perform Relational Join (Safe against Type Mismatch)
                if "plan_uid" in df_spots.columns and "referenced_plan_uid" in df_rd.columns and df_rd["referenced_plan_uid"].notna().any():
                    # Coerce plan UIDs to string to ensure matching type representations
                    df_spots["plan_uid"] = df_spots["plan_uid"].astype(str)
                    df_rd["referenced_plan_uid"] = df_rd["referenced_plan_uid"].astype(str)

                    # ensure that we only merge on rows where both plan_uid and beam_number match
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

                # add patient_name column to the matched dataframe for traceability
                df_matched["patient_name"] = patient_name

                # load ct
                sitk_ct = dload.load_ct_as_sitk(
                    zip_archive=archive,
                    patient_name=patient_name,
                    ct_filenames=ct_files,
                    txt_prefix=self.txt_prefix,
                    cal_prefix=self.cal_prefix
                )

                # load body contour mask if RS file exists, otherwise create an empty mask
                if structure_files:
                    # just take the first RS file found, assuming it contains the body contour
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

                # Iterative Processing over df_matched
                # add a new column to store the origin_iso_dist values
                df_matched["origin_iso_dist"] = np.nan

                for idx, row in df_matched.iterrows():
                    rd_path = row["rd_path"]
                    beam_num = row["beam_number"]

                    # Read byte buffer from open ZIP archive
                    rd_bytes = archive.read(rd_path)

                    # Load into SimpleITK with absolute dose scaling & spatial attributes
                    sitk_dose = dload.load_single_rd_as_sitk(rd_bytes)

                    # crop CT and Dose, so beam is expected to shhot exactly towards +z direction, and the beam should be centered in the cropped volume
                    ct_cropped, dose_cropped, origin_iso_dist, mask_cropped = dload.crop_ct_and_dose_around_beam(
                        sitk_ct=sitk_ct,      
                        sitk_dose=sitk_dose,
                        sitk_body_contour_mask=sitk_body_contour_mask, # needed for start in z-direction
                        beam_params=row.to_dict(),
                        cut_size_mm=self.cut_area
                    )

                    # add the origin_iso_dist value to the dataframe for this beam
                    df_matched.at[idx, "origin_iso_dist"] = float(origin_iso_dist)

                    # covert sitk image to pytorch tensor
                    if isinstance(ct_cropped, sitk.Image):
                        # Extract C++ memory buffer as float32 NumPy array (D, H, W)
                        ct_np = sitk.GetArrayFromImage(ct_cropped).astype(np.float32)
                        # Convert to PyTorch Tensor and ensure contiguous memory
                        ct_cropped = torch.from_numpy(ct_np).contiguous()
                        ct_cropped = ct_cropped.unsqueeze(0)  # Shape: (1, D, H, W)

                    # same for dose
                    if isinstance(dose_cropped, sitk.Image):
                        dose_np = sitk.GetArrayFromImage(dose_cropped).astype(np.float32)
                        dose_cropped = torch.from_numpy(dose_np).contiguous()
                        dose_cropped = dose_cropped.unsqueeze(0)  # Shape: (1, D, H, W)

                    # same for mask
                    if isinstance(mask_cropped, sitk.Image):
                        mask_np = sitk.GetArrayViewFromImage(mask_cropped)
                        mask_tensor = torch.from_numpy(mask_np)
                        mask_bool = mask_tensor.to(dtype=torch.bool)
                        mask_bool = mask_bool.unsqueeze(0)

                    # Build Cache Payload Dictionary
                    cache_payload = {
                        "patient_name": patient_name,
                        "beam_number": beam_num,
                        "ct": ct_cropped,      # Shape: (1, D, H, W) 
                        "dose": dose_cropped,  # Shape: (1, D, H, W) 
                        "body_mask": mask_bool, # Shape: (1, D, H, W) 
                    }

                    # Save directly to disk via PyTorch serialized format
                    cache_filename = f"{patient_name}_beam_{beam_num:03d}.pt"
                    cache_filepath = os.path.join(self.cache_dir, cache_filename)
                    torch.save(cache_payload, cache_filepath)

                    # Explicit cleanup to force CPU memory release on every iteration
                    del sitk_dose, ct_cropped, dose_cropped, cache_payload

                # Construct cache directory and filename for matched dataframe
                csv_filename = f"{patient_name}.csv"
                csv_filepath = os.path.join(self.cache_dir, csv_filename)

                # Ensure deterministic intra-patient ordering before caching
                sort_cols = ["plan_uid", "beam_number"] if "plan_uid" in df_matched.columns else ["beam_number"]
                df_matched = df_matched.sort_values(by=sort_cols).reset_index(drop=True)

                # Save dataframe for cache in future runs
                df_matched.to_csv(csv_filepath, index=False)

                # return df which contains all information needed in getitem
                return df_matched
        
        # in case of any exception, ensure the HTTP connection is released back to the pool
        finally:
            # Guarantee HTTP connection is released back to urllib3 pool
            response.close()
            response.release_conn()


    def normalize(self, dose_volume: torch.Tensor, percentile: float = 99.9, eps: float = 1e-8,) -> torch.Tensor:
        """Normalizes dose volume using robust peak dose estimation (D_max or D_99).

        Using the 99th percentile (D99) avoids single-voxel noise/artefact spikes
        distorting the scale.

        Args:
            dose_volume: Raw dose tensor of shape (B, 1, D, H, W)
            percentile: Percentile to represent peak dose (e.g., 99.0 or 98.0)

        Returns:
            normalized_dose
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
        # extract the row corresponding to the given index from the master table
        row = self.master_table_df.iloc[idx]
        
        # Define normalization constants for beam parameters based on typical clinical ranges
        energy_norm = 250
        snout_pos_norm = 450
        spot_size_norm = 10
        origin_iso_dist_norm = 150
        RS_pos_norm = 200
        RS_thickness_norm = 70
        
        # Create a list of normalized beam parameters for the current row
        scalars = [
            row["energy_mev"]/energy_norm, 
            row["rs_thickness"]/RS_thickness_norm, 
            row["iso_rs_distance"]/RS_pos_norm, 
            row["spot_size_x"]/spot_size_norm, 
            row["snout_position"]/snout_pos_norm, 
            row["origin_iso_dist"]/origin_iso_dist_norm]

        # add weight of PB as Scalar if dose is not normalized
        if not self.normalize_dose:
            weight_norm = 10.0
            scalars.append(row["meterset_weight"]/weight_norm)

        # Convert the list of scalars to a PyTorch tensor with the appropriate data type
        beam_params = torch.tensor(scalars, dtype=self.dtype)

        # Load the unified .pt dictionary payload
        cache_path = self.cache_dir / f"{row['patient_name']}_beam_{int(row['beam_number']):03d}.pt" 
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)

        # Extract 3D CT and Dose Tensors from dictionary payload
        ct_tensor = payload["ct"].to(dtype=self.dtype)
        dose_tensor = payload["dose"].to(dtype=self.dtype)

        # Normalize dose tensor if the flag is set
        if self.normalize_dose:
            dose_tensor = self.normalize(dose_tensor)  # Normalize dose to [0, ~1.0+] range

        # Ensure memory is contiguous before DataLoader batching
        ct_tensor = ct_tensor.contiguous()
        dose_tensor = dose_tensor.contiguous()

        # if mask is requested, extract it from the payload, than return it along with the other tensors
        if self.pass_mask:
            if "body_mask" in payload:
                mask_tensor = payload["body_mask"].to(dtype=self.dtype)
            else:
                # Handle missing body mask (e.g., generate full mask or set to None)
                # print("Warning, no mask available, setting to 1")
                mask_tensor = torch.ones_like(payload["ct"]).to(dtype=self.dtype)

            # mask_tensor = payload["body_mask"].to(dtype=self.dtype)
            return ct_tensor, beam_params, dose_tensor, mask_tensor

        return ct_tensor, beam_params, dose_tensor
    
