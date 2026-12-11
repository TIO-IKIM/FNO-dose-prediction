import glob
import os
import re
import h5py
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd


# Configuration
cache_dir = "../data/cache"
output_path = "converted_data/all_data_test.h5"
target_size = (150, 24, 24)  # (Z, X, Y) resampling target

# ALL DATA
# patients used for random training
# used_patients = ['WP12aNO_333', 'WP12aNO_315', 'WP12aNO_320', 'WP12aNO_300', 'WP12aNO_334', 'WP12aNO_307', 'WP12aNO_313', 'WP12aNO_336', 'WP12aNO_5', 'WP12aNO_325', 'WP12aNO_308', 'WP12aNO_312', 'WP12aNO_324', 'WP12aNO_310', 'WP12aNO_323', 'WP12aNO_305', 'WP12aNO_12', 'WP12aNO_314', 'WP12aNO_339', 'WP12aNO_322', 'WP12aNO_335', 'WP12aNO_327', 'WP12aNO_347', 'WP12aNO_318', 'WP12aNO_92', 'WP12aNO_331', 'WP12aNO_342', 'WP12aNO_311', 'WP12aNO_345', 'WP12aNO_326', 'WP12aNO_317', 'WP12aNO_344', 'WP12aNO_340', 'WP12aNO_316', 'WP12aNO_330', 'WP12aNO_329', 'WP12aNO_303', 'WP12aNO_306', 'WP12aNO_343', 'WP12aNO_328']
# random test patients:
used_patients = ['WP12aNO_337', 'WP12aNO_321', 'WP12aNO_319', 'WP12aNO_309', 'WP12aNO_341', 'WP12aNO_349', 'WP12aNO_302', 'WP12aNO_10', 'WP12aNO_350', 'WP12aNO_346']

# NON-RS DATA
# patients for training
# used_patients = ['WP12aNO_315', 'WP12aNO_324', 'WP12aNO_327', 'WP12aNO_341', 'WP12aNO_343', 'WP12aNO_346',  'WP12aNO_347', 'WP12aNO_350']
# patients for testing
# used_patients = ['WP12aNO_326', 'WP12aNO_349']


def extract_beam_idx(filepath: str) -> int:
    match = re.search(r"_beam_(\d+)\.pt$", os.path.basename(filepath))
    return int(match.group(1)) if match else -1


# Collect beam files preserving the exact patient order in `used_patients`
# and numerical beam order within each patient
pt_files = []
for patient in used_patients:
    patient_pattern = os.path.join(cache_dir, f"{patient}_beam_*.pt")
    patient_beams = sorted(glob.glob(patient_pattern), key=extract_beam_idx)
    pt_files.extend(patient_beams)

if not pt_files:
    raise FileNotFoundError(f"No beam files found in {cache_dir} for the specified patients.")

print(f"Found {len(pt_files)} beam files across {len(used_patients)} patients:")

geometry_list = []
dose_list = []
energies_list = []

# Cache loaded CSVs so we don't re-read the same patient CSV for every beam
csv_cache = {}

for i, file_path in enumerate(pt_files):
    if i % 100 == 0:
        print(i, "from", len(pt_files))

    payload = torch.load(file_path, map_location="cpu", weights_only=True)

    # Extract clean 3D volume (Z, X, Y)
    ct_3d = payload["ct"].detach().cpu().squeeze().float()
    dose_3d = payload["dose"].detach().cpu().squeeze().float()

    # Add Batch (N=1) and Channel (C=1) dims -> (1, 1, Z, X, Y)
    ct_5d = ct_3d.unsqueeze(0).unsqueeze(0)
    dose_5d = dose_3d.unsqueeze(0).unsqueeze(0)

    _, _, D, H, W = ct_5d.shape
    c_d, c_h, c_w = D // 2, H // 2, W // 2

    # Calculate slice bounds for cropping
    d_start, d_end = 0, 200
    h_start, h_end = c_h - 16, c_h + 16
    w_start, w_end = c_w - 16, c_w + 16

    ct_cropped = ct_5d[:, :, d_start:d_end, h_start:h_end, w_start:w_end]
    dose_cropped = dose_5d[:, :, d_start:d_end, h_start:h_end, w_start:w_end]

    # Resample to target size (150, 24, 24)
    ct_interp = F.interpolate(
        ct_cropped, size=target_size, mode="trilinear", align_corners=False
    )
    dose_interp = F.interpolate(
        dose_cropped, size=target_size, mode="trilinear", align_corners=False
    )

    # Convert to NumPy (150, 24, 24) = (Z, X, Y)
    ct_np = ct_interp.view(*target_size).numpy()
    dose_np = dose_interp.view(*target_size).numpy()

    # Transpose axes (Z, X, Y) -> (Y, X, Z) -> shape (24, 24, 150)
    ct_yxz = ct_np.transpose(2, 1, 0)
    dose_yxz = dose_np.transpose(2, 1, 0)

    # Pad first two axes +1 -> shape (25, 25, 150)
    ct_padded = np.pad(ct_yxz, ((0, 1), (0, 1), (0, 0)))
    dose_padded = np.pad(dose_yxz, ((0, 1), (0, 1), (0, 0)))

    # Min-max normalization per volume
    max_ct = np.max(ct_padded)
    max_dose = np.max(dose_padded)

    ct_norm = ct_padded / max_ct if max_ct > 0 else ct_padded
    dose_norm = dose_padded / max_dose if max_dose > 0 else dose_padded

    geometry_list.append(ct_norm)
    dose_list.append(dose_norm)

    # Extract patient ID ("WP12aNO_5") and beam index (7 from "007")
    filename = os.path.basename(file_path)
    beam_energy = np.nan
    match = re.search(r"^(.*?)(?:_beam_(\d+))?\.pt$", filename)
    if match:
        patient_id, beam_str = match.groups()
        if patient_id not in csv_cache:
            csv_path = os.path.join(cache_dir, f"{patient_id}.csv")
            csv_cache[patient_id] = pd.read_csv(csv_path) if os.path.exists(csv_path) else None

        df = csv_cache[patient_id]
        if df is not None and beam_str is not None and "energy_mev" in df.columns and "beam_number" in df.columns:
            beam_idx = int(beam_str)
            matched_row = df[df["beam_number"] == beam_idx]
            if not matched_row.empty:
                beam_energy = float(matched_row["energy_mev"].iloc[0])

    energies_list.append(beam_energy)

# Stack all beams along the last axis -> (25, 25, 150, N_beams)
geometry_4d = np.stack(geometry_list, axis=-1)
dose_4d = np.stack(dose_list, axis=-1)
energies = np.array(energies_list, dtype=np.float32)

# Ensure output directory exists before saving txt and h5 files
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Calculate and save min/max values
min_dose, max_dose = float(dose_4d.min()), float(dose_4d.max())
min_geometry, max_geometry = float(geometry_4d.min()), float(geometry_4d.max())

with open("converted_data/minmax_dose.txt", "w") as f:
    f.write(f"{min_dose},{max_dose}")

with open("converted_data/minmax_geometry.txt", "w") as f:
    f.write(f"{min_geometry},{max_geometry}")

# Save to HDF5
with h5py.File(output_path, "w") as hf:
    hf.create_dataset("geometry", data=geometry_4d, compression="gzip")
    hf.create_dataset("dose0", data=dose_4d, compression="gzip")
    hf.create_dataset("energy0", data=energies, dtype="float32")

print(f"\nSuccessfully converted {len(pt_files)} beams and saved to {output_path}")
print(f"Final HDF5 Geometry shape: {geometry_4d.shape}")
print(f"Final HDF5 Dose0 shape:    {dose_4d.shape}")
print(f"Final HDF5 Energy0 shape:  {energies.shape}")