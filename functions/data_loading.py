from sklearn.model_selection import train_test_split
import io
import pandas as pd
import pydicom
import numpy as np
import io
import zipfile
import os
import SimpleITK as sitk
import io
import zipfile
import numpy as np
import pydicom
import SimpleITK as sitk
from skimage.draw import polygon
from scipy.interpolate import interp1d


# def build_master_rp_spot_table(archive, rp_paths: list[str]) -> pd.DataFrame:
#     """
#     Parses RP DICOM files once and builds a master lookup DataFrame
#     containing all individual pencil beam spot scalar parameters.
#     """
#     spot_records = []

#     for rp_path in rp_paths:
#         # load the RP DICOM file from the zip archive
#         rp_bytes = archive.read(rp_path)
#         rp_dcm = pydicom.dcmread(io.BytesIO(rp_bytes))
#         plan_uid = rp_dcm.SOPInstanceUID

#         # Iterate over Ion Beams
#         if "IonBeamSequence" in rp_dcm:
#             for beam in rp_dcm.IonBeamSequence:
#                 # extract all beam-level attributes safely using getattr with defaults
#                 beam_num = getattr(beam, "BeamNumber", 1)
#                 gantry_angle = getattr(beam, "GantryAngle", 0.0)
#                 couch_angle = getattr(beam, "PatientSupportAngle", 0.0)

#                 # Iterate Control Points / Scan Spots
#                 if "IonControlPointSequence" in beam:
#                     for cp_idx, cp in enumerate(beam.IonControlPointSequence):
#                         energy = getattr(cp, "NominalBeamEnergy", None)
                        
#                         if "ScanSpotPositionData" in cp:
#                             positions = cp.ScanSpotPositionData # [x0, y0, x1, y1, ...]
#                             weights = cp.ScanSpotMetersetWeights
                            
#                             num_spots = len(weights)
#                             for spot_idx in range(num_spots):
#                                 spot_records.append({
#                                     "plan_uid": plan_uid,
#                                     "beam_number": beam_num,
#                                     "control_point_idx": cp_idx,
#                                     "spot_idx": spot_idx,
#                                     "energy_mev": energy,
#                                     "spot_x_mm": positions[2 * spot_idx],
#                                     "spot_y_mm": positions[2 * spot_idx + 1],
#                                     "meterset_weight": weights[spot_idx],
#                                     "gantry_angle": gantry_angle,
#                                     "couch_angle": couch_angle,
#                                 })

#     return pd.DataFrame(spot_records)



def load_beam_params(files: list[str], contents: zipfile.ZipFile, prefix: str = "") -> pd.DataFrame:
    """
    Parses RTPLAN DICOM files directly from an open ZipFile buffer.
    
    Why this fix works:
    - Replaces 'in' operator string attribute checks with hasattr() to eliminate pydicom UserWarnings.
    - Standardizes output column names to lowercase snake_case (e.g., 'beam_number', 'plan_uid')
      to enable seamless Pandas DataFrame joining with RD metadata.
    """
    rows = []

    for fname in files:
        # load the DICOM file from the zip archive
        dicom_bytes = io.BytesIO(contents.read(fname))
        dicom_file = pydicom.dcmread(dicom_bytes)
        plan_uid = getattr(dicom_file, "SOPInstanceUID", None)

        # Iterate through ion beams
        for beam in getattr(dicom_file, "IonBeamSequence", []):
            beam_number = int(getattr(beam, "BeamNumber", -1))
            beam_name = getattr(beam, "BeamName", None)
            virtual_source_axis_dist = np.array(getattr(beam, "VirtualSourceAxisDistances", [np.nan, np.nan]))

            # Iterate through control points
            for cp in getattr(beam, "IonControlPointSequence", []):
                # Process Control Point 0 for spot geometry and beam setup
                if int(getattr(cp, "ControlPointIndex", 0)) != 0:
                    continue

                energy = float(getattr(cp, "NominalBeamEnergy", np.nan))
                gantry_angle = float(getattr(cp, "GantryAngle", np.nan))
                patient_support_angle = float(getattr(cp, "PatientSupportAngle", np.nan))
                meterset_weight = getattr(cp, "ScanSpotMetersetWeights", None)

                # Range Shifter logic
                rs_settings_seq = getattr(cp, "RangeShifterSettingsSequence", [])
                if len(rs_settings_seq) > 0:
                    rs_setting = rs_settings_seq[0]
                    rs_status = getattr(rs_setting, "RangeShifterSetting", "OUT")
                    iso_rs_dist = float(getattr(rs_setting, "IsocenterToRangeShifterDistance", np.nan))
                    rs_ref_idx = int(getattr(rs_setting, "ReferencedRangeShifterNumber", 0))
                    rs_definition_seq = getattr(beam, "RangeShifterSequence", [])

                    if len(rs_definition_seq) > rs_ref_idx and rs_status == "IN":
                        rs_id = getattr(rs_definition_seq[rs_ref_idx], "RangeShifterID", "Unknown")
 
                        csv_path = os.path.join(prefix, "RS_thickness.csv")
                        rs_info = pd.read_csv(csv_path)
                        # Sanitize CSV 'ID' column (strip hidden spaces / carriage returns)
                        rs_info["ID_clean"] = rs_info["ID"].astype(str).str.strip()
                        matched_row = rs_info[rs_info["ID_clean"] == rs_id]
                        if not matched_row.empty:
                            rs_thickness = float(matched_row["Value"].values[0])
                        else:
                            rs_thickness = 0.0
                            print(f"[RS Warning] RS ID '{rs_id}' not found in '{csv_path}'. Available IDs: {rs_info['ID_clean'].tolist()}")
                    else:
                        rs_thickness = 0.0
                else:
                    # No Range Shifter present so default to 0.0 thickness and 350 mm distance
                    rs_thickness = 0.0
                    iso_rs_dist = 350.0

                isocenter = np.array(getattr(cp, "IsocenterPosition", [np.nan, np.nan, np.nan]))
                snout_pos = float(getattr(cp, "SnoutPosition", np.nan))

                # Extract spot coordinates and spot sizes safely using hasattr
                pos_list = list(zip(*[iter(cp.ScanSpotPositionMap)] * 2)) if hasattr(cp, "ScanSpotPositionMap") else []
                size_list = list(zip(*[iter(cp.ScanningSpotSize)] * 2)) if hasattr(cp, "ScanningSpotSize") else [(np.nan, np.nan)] * len(pos_list)

                # Collect spot attributes
                for spot_idx, (pos, size) in enumerate(zip(pos_list, size_list)):
                    if not isinstance(meterset_weight, (float, int, np.floating, np.integer)):
                        continue  # Skip if meterset_weight is not a single numeric value
                    else:
                        rows.append({
                            "plan_filename": fname,
                            "plan_uid": plan_uid,
                            "beam_number": beam_number,
                            "beam_name": beam_name,
                            "spot_idx": spot_idx,
                            "energy_mev": energy,
                            "gantry_angle": gantry_angle,
                            "patient_angle": patient_support_angle,
                            "isocenter_x": isocenter[0],
                            "isocenter_y": isocenter[1],
                            "isocenter_z": isocenter[2],
                            "snout_position": snout_pos,
                            "spot_pos_x": float(pos[0]),
                            "spot_pos_y": float(pos[1]),
                            "spot_size_x": float(size[0]),
                            "spot_size_y": float(size[1]),
                            "vsad_x": float(virtual_source_axis_dist[0]),
                            "vsad_y": float(virtual_source_axis_dist[1]),
                            "iso_rs_distance": iso_rs_dist,
                            "rs_thickness": rs_thickness,
                            "meterset_weight": meterset_weight,
                        })

    return pd.DataFrame(rows)


def three_way_split(patient_paths, split_ratio, seed=0):
    """
    Splits a list into train/val/test ensuring each group has at least one patient.
    """
    n_total = len(patient_paths)
    if n_total < 3:
        raise ValueError(f"Not enough samples ({n_total}) to perform three-way split.")

    # Compute desired sizes of groups based on split_ratio
    n_train = int(split_ratio[0] * n_total)
    n_val   = int(split_ratio[1] * n_total)
    
    # Ensure each has at least one item
    n_train = max(1, n_train)
    n_val   = max(1, n_val)

    # Remaining goes to test
    n_test = max(1,n_total-n_train-n_val)

    # because of max it is possible that n_train+n_val+n_test > n_total, so we need to adjust
    while(n_train+n_val+n_test)>n_total:
       # reduce largest set until total fits
       if n_train>1:
           n_train-=1
       elif n_val>1:
           n_val-=1
       else:
           n_test-=1

    # Split the data into train, val, and test sets
    temp_size =n_train + n_val         # number of items in temp (val+train)
    temp_size_frac =temp_size/n_total

    # split between test data and temp (train+val)
    test_paths,temp_data=train_test_split(patient_paths,test_size=temp_size_frac,random_state=0)

    relative_val_ratio = n_val/(n_val+n_train)
    # split temp into val + test, with changeable seed
    val_paths,train_paths=train_test_split(temp_data,test_size=(1 - relative_val_ratio),random_state=seed)

    return train_paths, val_paths, test_paths


def get_referenced_beam_number(dicom_file) -> list:
    """Safely extract Referenced Beam Number(s) from an RT Dose dataset hierarchy."""
    beam_numbers = []

    if "ReferencedRTPlanSequence" in dicom_file:
        for plan in dicom_file.ReferencedRTPlanSequence:
            if "ReferencedFractionGroupSequence" in plan:
                for frac_group in plan.ReferencedFractionGroupSequence:
                    if "ReferencedBeamSequence" in frac_group:
                        for beam in frac_group.ReferencedBeamSequence:
                            if hasattr(beam, "ReferencedBeamNumber"):
                                beam_numbers.append(int(beam.ReferencedBeamNumber))
            elif "ReferencedBeamSequence" in plan:
                for beam in plan.ReferencedBeamSequence:
                    if hasattr(beam, "ReferencedBeamNumber"):
                        beam_numbers.append(int(beam.ReferencedBeamNumber))

    return beam_numbers or [None]


# def convert_hu_to_spr(CT_volume, patient_path, txt_prefix: str = "data/patient_data", cal_prefix:str = "data/CT_calibration"):
#     # extract patient name from path
#     patient_name = os.path.basename(patient_path).removesuffix(".zip")

#     # file which saves the name of the calibration curve for specific patient
#     txt_file = txt_prefix + "/" + patient_name + ".txt"

#     # open txt file to extract calibration curve name
#     with open(txt_file, "r") as f:
#         for line in f:
#             if line.startswith("cal_curve"):
#                 cal_curve = line.split()[1].strip()

#     # open cal curve csv file
#     cal_file = cal_prefix + "/" + cal_curve + ".csv"

#     try:
#         data = np.loadtxt(cal_file, delimiter=",", skiprows=1)
#     except Exception as e:
#         # fallback to default calibration curve if specific one is not found
#         print(f"Error loading {cal_file}: {e}. Loaded default curve instead.")
#         cal_file = cal_prefix + "/" + "100B_H_EG_EPTN2025" + ".csv"
#         data = np.loadtxt(cal_file, delimiter=",", skiprows=1)

#     hu_values = data[:,0]
#     spr_values = data[:, 1]
    
#     # linear interpolation function for HU to SPR conversion
#     interp_func = interp1d(hu_values, spr_values,
#                        kind="linear",
#                        bounds_error=False,
#                        fill_value=(spr_values[0], spr_values[-1]))

#     # cnovert entire CT volume from HU to SPR using vectorized interpolation
#     spr_volume = interp_func(CT_volume)

#     return spr_volume


def load_ct_as_sitk(
    zip_archive: zipfile.ZipFile,
    patient_name: str,
    ct_filenames: list[str],
    txt_prefix: str = "data/patient_data",
    cal_prefix: str = "data/CT_calibration"
) -> sitk.Image:
    """
    Reads 2D CT DICOM slices from an open ZipFile, sorts them by physical spatial position,
    applies HU rescaling, converts HU to SPR via calibration curves, and returns
    SPR volumes as SimpleITK Images with exact LPS physical metadata.

    Parameters
    ----------
    zip_archive : zipfile.ZipFile
        Open zip archive handle.
    patient_name : str
        Patient identifier (e.g., 'WP12aNO_337').
    ct_filenames : list[str]
        List of filenames within the zip corresponding to CT slices.
    txt_prefix : str
        Directory path containing patient text metadata files.
    cal_prefix : str
        Directory path containing CT calibration CSV files.

    Returns
    -------
        sitk_ct_spr - Standardized SimpleITK 3D volume.
    """
    slice_data = []

    # Read Headers & Calculate Physical Slice Positions
    # load all cr slices
    for fname in ct_filenames:
        # Read DICOM slice bytes from zip and parse with pydicom
        slice_bytes = zip_archive.read(fname)
        dcm = pydicom.dcmread(io.BytesIO(slice_bytes))

        # Extract spatial orientation tags
        pos = np.array(dcm.ImagePositionPatient, dtype=np.float64)  # (x, y, z)
        orient = np.array(dcm.ImageOrientationPatient, dtype=np.float64)  # (rx, ry, rz, cx, cy, cz)

        # Slice normal direction = row_dir x col_dir
        row_vec = orient[:3]
        col_vec = orient[3:]
        normal_vec = np.cross(row_vec, col_vec)

        # Project 3D origin onto slice normal to compute scalar distance
        dist_along_normal = np.dot(pos, normal_vec)

        # Extract HU rescaling factors
        slope = float(getattr(dcm, "RescaleSlope", 1.0))
        intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
        pixel_spacing = [float(p) for p in dcm.PixelSpacing]  # [row_spacing, col_spacing]

        slice_data.append({
            "filename": fname,
            "dist": dist_along_normal,
            "pos": pos,
            "orient": orient,
            "pixel_spacing": pixel_spacing,
            "slope": slope,
            "intercept": intercept,
            "bytes": slice_bytes
        })

    # Sort slices chronologically along the physical slice normal vector
    slice_data.sort(key=lambda s: s["dist"])

    # Build 3D HU Volume Array
    # take position of first slice as reference
    num_slices = len(slice_data)
    first_slice_dcm = pydicom.dcmread(io.BytesIO(slice_data[0]["bytes"]))
    raw_array = first_slice_dcm.pixel_array
    height, width = raw_array.shape

    # Pre-allocate 3D array: Axis 0 = Z (Depth), Axis 1 = Y (Height), Axis 2 = X (Width)
    hu_volume = np.empty((num_slices, height, width), dtype=np.float32)

    # fill the 3D volume with HU values using slope/intercept for each slice
    for z_idx, s_info in enumerate(slice_data):
        dcm = pydicom.dcmread(io.BytesIO(s_info["bytes"]))
        img = dcm.pixel_array.astype(np.float32)
        hu_volume[z_idx, :, :] = img * s_info["slope"] + s_info["intercept"]

    # Vectorized HU to SPR Conversion
    # load the calibration curve name for this patient
    txt_file = os.path.join(txt_prefix, f"{patient_name}.txt")
    cal_curve = "100B_H_EG_EPTN2025"  # Fallback default

    # laod the specific calibration curve name
    if os.path.exists(txt_file):
        with open(txt_file, "r") as f:
            for line in f:
                if line.startswith("cal_curve"):
                    cal_curve = line.split()[1].strip()
                    break

    # load the calibration curve CSV file
    cal_file = os.path.join(cal_prefix, f"{cal_curve}.csv")
    if not os.path.exists(cal_file):
        cal_file = os.path.join(cal_prefix, "100B_H_EG_EPTN2025.csv")
        print(f"Warning: Calibration curve '{cal_curve}' not found. Using default '100B_H_EG_EPTN2025.csv'.")

    cal_data = np.loadtxt(cal_file, delimiter=",", skiprows=1)
    hu_nodes = cal_data[:, 0]
    spr_nodes = cal_data[:, 1]

    # np.interp performs efficient vectorized C-level linear interpolation
    # left/right parameters handle boundary extrapolation (fill_value)
    spr_volume = np.interp(
        hu_volume,
        hu_nodes,
        spr_nodes,
        left=spr_nodes[0],
        right=spr_nodes[-1]
    ).astype(np.float32)

    # SimpleITK expects array shaped (Z, Y, X) -> converts to Image (X, Y, Z)
    sitk_ct = sitk.GetImageFromArray(spr_volume)

    # collect all slice distances to compute Z-spacing
    all_dists = np.array([s["dist"] for s in slice_data], dtype=np.float64)
    unique_dists = np.unique(all_dists)
    num_unique = len(unique_dists)

    # fall back
    slice_spacing_z = 0.0

    if num_unique > 1:
        # Compute mean spacing across the entire physical volume extent
        slice_spacing_z = float(abs(unique_dists[-1] - unique_dists[0]) / (num_unique - 1))
    else:
        # Fallback for 1 unique slice or single 2D volume
        for tag in ["SpacingBetweenSlices", "SliceThickness"]:
            tag_val = getattr(first_slice_dcm, tag, None)
            if tag_val is not None:
                try:
                    parsed_val = float(tag_val)
                    if parsed_val > 1e-4:
                        slice_spacing_z = parsed_val
                        print(f"Only 1 unique slice position found. Using {tag}: {slice_spacing_z:.3f} mm.")
                        break
                except (ValueError, TypeError):
                    continue

    # Absolute Safety Guard: SimpleITK strictly requires all spacing values > 0.0
    SAFE_SPACING_MM = 1.0
    if slice_spacing_z <= 1e-4 or np.isnan(slice_spacing_z):
        print(f"[WARNING] Invalid Z-spacing calculated ({slice_spacing_z}). Defaulting to {SAFE_SPACING_MM} mm.")
        slice_spacing_z = SAFE_SPACING_MM

    # Spacing in SimpleITK: (spacing_x, spacing_y, spacing_z)
    spacing_x = slice_data[0]["pixel_spacing"][1]
    spacing_y = slice_data[0]["pixel_spacing"][0]
    spacing = (spacing_x, spacing_y, slice_spacing_z)

    # Physical origin of the first sorted slice (x, y, z)
    origin = tuple(slice_data[0]["pos"])

    # 3x3 Direction Matrix from ImageOrientationPatient (row_x, row_y, row_z, col_x, col_y, col_z)
    orient = slice_data[0]["orient"]
    row_vec = orient[:3]
    col_vec = orient[3:]
    normal_vec = np.cross(row_vec, col_vec)

    # Direction Matrix format in SimpleITK: (d00, d01, d02, d10, d11, d12, d20, d21, d22)
    direction = (
        row_vec[0], col_vec[0], normal_vec[0],
        row_vec[1], col_vec[1], normal_vec[1],
        row_vec[2], col_vec[2], normal_vec[2]
    )

    # input all physical metadata into the SimpleITK Image
    sitk_ct.SetSpacing(spacing)
    sitk_ct.SetOrigin(origin)
    sitk_ct.SetDirection(direction)

    # norm value, 2.7 is arbitrary chosen norm constant close to max SPR value
    sitk_ct = sitk_ct / 2.7

    return sitk_ct


def load_single_rd_as_sitk(rd_bytes: bytes) -> sitk.Image:
    """
    Parses an RT Dose DICOM byte buffer, applies DoseGridScaling to convert 
    pixel intensities to Gray (Gy), extracts physical metadata, and builds 
    a 3D SimpleITK Image in LPS physical coordinate space.

    Parameters
    ----------
    rd_bytes : bytes
        Raw DICOM bytes for a single RD file read from ZipFile.

    Returns
    -------
    sitk.Image
        3D Dose volume with absolute physical unit (Gy) and spatial metadata.
    """
    dcm = pydicom.dcmread(io.BytesIO(rd_bytes))

    # Intensity Rescaling: Conversion to Absolute Dose (Gy)
    dose_scaling = float(getattr(dcm, "DoseGridScaling", 1.0))
    raw_array = dcm.pixel_array.astype(np.float32)  # Shape: (Z, Y, X) / (Frames, Rows, Cols)
    dose_array_gy = raw_array * dose_scaling

    # Physical Spacing Extraction (X, Y, Z)
    pixel_spacing = [float(x) for x in getattr(dcm, "PixelSpacing", [1.0, 1.0])]
    spacing_y, spacing_x = pixel_spacing[0], pixel_spacing[1]

    # Z-spacing must be derived from GridFrameOffsetVector for multi-frame RD
    if "GridFrameOffsetVector" in dcm and len(dcm.GridFrameOffsetVector) > 1:
        offsets = dcm.GridFrameOffsetVector
        spacing_z = float(abs(offsets[1] - offsets[0]))
    else:
        # Fallback to SliceThickness if GridFrameOffsetVector is missing
        spacing_z = float(getattr(dcm, "SliceThickness", 1.0))

    spacing = (spacing_x, spacing_y, spacing_z)

    # Physical Origin & Direction Cosines Matrix
    origin = tuple(float(x) for x in getattr(dcm, "ImagePositionPatient", [0.0, 0.0, 0.0]))

    iop = [float(x) for x in getattr(dcm, "ImageOrientationPatient", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])]
    row_vec = np.array(iop[:3], dtype=np.float64)
    col_vec = np.array(iop[3:], dtype=np.float64)
    normal_vec = np.cross(row_vec, col_vec)

    # SimpleITK 3x3 Direction Matrix serialized in row-major order:
    # (d00, d01, d02, d10, d11, d12, d20, d21, d22)
    direction = (
        row_vec[0], col_vec[0], normal_vec[0],
        row_vec[1], col_vec[1], normal_vec[1],
        row_vec[2], col_vec[2], normal_vec[2]
    )

    # Construct SimpleITK Image
    # GetImageFromArray expects numpy array in (Z, Y, X) order
    sitk_dose = sitk.GetImageFromArray(dose_array_gy)
    sitk_dose.SetSpacing(spacing)
    sitk_dose.SetOrigin(origin)
    sitk_dose.SetDirection(direction)

    return sitk_dose



def crop_ct_and_dose_around_beam(sitk_ct, sitk_dose, sitk_body_contour_mask, beam_params, output_spacing=(1.5, 1.5, 1.5), cut_size_mm=(96,96,336)):
    # Extract beam parameters
    isocenter_mm = np.array([beam_params["isocenter_x"], beam_params["isocenter_y"], beam_params["isocenter_z"]])
    gantry_angle_deg = beam_params["gantry_angle"]
    patient_angle_deg = beam_params["patient_angle"]
    spot_offset_mm = np.array([beam_params["spot_pos_x"], beam_params["spot_pos_y"]])
    vsad = np.array([beam_params["vsad_x"], beam_params["vsad_y"]])
    # define scout spacing and cut area for initial scout view and searching starting z position
    scout_spacing = [10.0, 10.0, output_spacing[2]] 
    scout_cut_area_mm = [cut_size_mm[0], cut_size_mm[1], 800]

    direction_tuple = sitk_ct.GetDirection()
    is_prone = (direction_tuple[0] < 0.0) and (direction_tuple[4] < 0.0)

    # Get a scout view of the area around the beam
    mask_scout = get_steered_bev_cut(
            sitk_body_contour_mask, isocenter_mm, gantry_angle_deg, patient_angle_deg, spot_offset_mm, vsad, scout_cut_area_mm, scout_spacing, image_type="dose",
            forced_z_start=None, is_prone=is_prone
        )

    # find skin location along z axis, if max voxel in interpolated space is above threshold, then use that z location as the starting point for cropping
    skin_z_location = find_skin_depth_sitk(mask_scout, threshold=0.5)

    if skin_z_location is not None:
        final_z_start = skin_z_location - 5.0 # 5 mm margin before skin
    else:
        print("No skin detected. Using default bounding box.")
        final_z_start = mask_scout.GetOrigin()[2]

    # Crop the CT, Dose, and Mask volumes around the beam using the final_z_start
    sitk_cut_ct, origin_iso_dist = get_steered_bev_cut(sitk_ct, isocenter_mm, gantry_angle_deg, patient_angle_deg, spot_offset_mm, vsad, cut_size_mm, output_spacing, image_type="ct",forced_z_start=final_z_start,get_origin_iso_dist=True, is_prone=is_prone)
    sitk_cut_dose = get_steered_bev_cut(sitk_dose, isocenter_mm, gantry_angle_deg, patient_angle_deg, spot_offset_mm, vsad, cut_size_mm, output_spacing, image_type="dose",forced_z_start=final_z_start,get_origin_iso_dist=False, is_prone=is_prone)
    sitk_cut_mask = get_steered_bev_cut(sitk_body_contour_mask, isocenter_mm, gantry_angle_deg, patient_angle_deg, spot_offset_mm, vsad, cut_size_mm, output_spacing, image_type="mask",forced_z_start=final_z_start,get_origin_iso_dist=False, is_prone=is_prone)

    return sitk_cut_ct, sitk_cut_dose, origin_iso_dist, sitk_cut_mask  # Placeholder return; implement actual cropping logic as needed



def get_steered_bev_cut(
    original_img, 
    isocenter_mm, 
    gantry_angle_deg, 
    patient_angle_deg, 
    spot_offset_mm, 
    vsad,                # [offset_x, offset_y] on isocenter plane
    cut_size_mm,        # [width, height, depth]
    output_spacing, 
    image_type="ct",
    forced_z_start=None,
    get_origin_iso_dist=False,
    is_prone=False
    ) -> sitk.Image:

    # manual rotation of patients lying prone 
    if is_prone:
        gantry_rad = np.deg2rad(gantry_angle_deg +180)
    else:
        gantry_rad = np.deg2rad(gantry_angle_deg)

    # convert to rad
    patient_rad = np.deg2rad(patient_angle_deg)

    # set uo transform for gantry, patient, and view rotations
    gantry_transform = sitk.Euler3DTransform()
    gantry_transform.SetCenter(isocenter_mm)
    gantry_transform.SetRotation(0, 0, -gantry_rad)

    view_transform = sitk.Euler3DTransform()
    view_transform.SetCenter(isocenter_mm)
    view_transform.SetRotation(np.deg2rad(90), 0, 0)

    patient_transform = sitk.Euler3DTransform()
    patient_transform.SetCenter(isocenter_mm)
    patient_transform.SetRotation(0, -patient_rad, 0)

    # set up Steering Transform 
    dx, dy = spot_offset_mm[0], spot_offset_mm[1]

    # get steering angles based on spot offsets and virtual source to axis distances (vsad)
    steering_angle_x = -np.arctan2(dy, vsad[1]) 
    steering_angle_y = -np.arctan2(dx, vsad[0])

    steer_transform = sitk.Euler3DTransform()
    steer_transform.SetCenter(isocenter_mm)
    steer_transform.SetRotation(steering_angle_x, steering_angle_y, 0)

    # Combine: Steer -> View -> Gantry -> Patient
    transform = sitk.CompositeTransform(steer_transform)
    transform.AddTransform(view_transform)
    transform.AddTransform(gantry_transform)
    transform.AddTransform(patient_transform)

    # take inputed z_start if provided, otherwise compute the minimum z value of the transformed volume
    if forced_z_start is not None:
        z_start_bev = forced_z_start
    else:
        w, h, d = original_img.GetSize()
        corners_idx = [
            (0,0,0), (w,0,0), (0,h,0), (w,h,0),
            (0,0,d), (w,0,d), (0,h,d), (w,h,d)
        ]
        
        transformed_z_values = []
        for idx in corners_idx:
            phys_pt = original_img.TransformIndexToPhysicalPoint(idx)
            rotated_pt = transform.TransformPoint(phys_pt)
            transformed_z_values.append(rotated_pt[2])

        z_start_bev = min(transformed_z_values)

    # Output Geometry
    half_size_x = cut_size_mm[0] / 2.0
    half_size_y = cut_size_mm[1] / 2.0
    
    origin_x = isocenter_mm[0] + spot_offset_mm[0] - half_size_x
    origin_y = isocenter_mm[1] - spot_offset_mm[1] - half_size_y
    origin_z = z_start_bev 

    new_origin = [origin_x, origin_y, origin_z]
    new_size_pixels = np.ceil(np.array(cut_size_mm) / np.array(output_spacing)).astype(int).tolist()

    # Resample
    resampler = sitk.ResampleImageFilter()
    resampler.SetTransform(transform.GetInverse())
    resampler.SetSize(new_size_pixels)
    resampler.SetOutputSpacing(output_spacing)
    resampler.SetOutputOrigin(new_origin)
    resampler.SetOutputDirection([1, 0, 0, 0, 1, 0, 0, 0, 1]) 

    # interpolation method based on image type for resampling
    if image_type == "dose":
        resampler.SetInterpolator(sitk.sitkLinear) 
    elif image_type == "ct":
        resampler.SetInterpolator(sitk.sitkBSpline)
    elif image_type == "mask":
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)

    resampler.SetDefaultPixelValue(0.0)

    if get_origin_iso_dist:
        iso_in_bev_space = transform.TransformPoint(isocenter_mm)
        dist_along_z = iso_in_bev_space[2] - new_origin[2]
        return resampler.Execute(original_img), dist_along_z
    else:
        return resampler.Execute(original_img)



def find_skin_depth_sitk(scout_img: sitk.Image, threshold: float = 0.5) -> float | None:
    """
    Finds the physical Z-coordinate of the first slice along the BEV Z-axis
    containing voxels above the specified threshold, operating strictly
    within SimpleITK C++ spatial structures.

    Parameters
    ----------
    scout_img : sitk.Image
        BEV-aligned scout image (sitk_body_contour_mask or sitk_ct).
    threshold : float, default=0.5
        Voxel intensity threshold to trigger body/skin detection.

    Returns
    -------
    float | None
        Physical Z-coordinate (in mm) of the detected skin entry surface,
        or None if no voxels exceed threshold.
    """
    # Get total number of slices along Z (SimpleITK size order: [X, Y, Z])
    num_slices_z = scout_img.GetSize()[2]

    stats_filter = sitk.StatisticsImageFilter()

    for z_idx in range(num_slices_z):
        # Extract 2D slice at z_idx: Size becomes [X, Y, 0] -> flattened to 2D [X, Y]
        # Slice(start, stop, step)
        slice_2d = scout_img[:, :, z_idx]

        # Compute max intensity on 2D slice
        stats_filter.Execute(slice_2d)
        max_val = stats_filter.GetMaximum()

        if max_val > threshold:
            # Transform voxel index (0, 0, z_idx) directly to physical 3D point (X, Y, Z) in mm
            physical_point = scout_img.TransformIndexToPhysicalPoint((0, 0, int(z_idx)))
            skin_z_location = physical_point[2]
            return skin_z_location

    return None


def load_structure_file(
    zip_archive: zipfile.ZipFile,
    rs_filename: str,
    sitk_ct: sitk.Image
) -> sitk.Image:
    """
    Parses a DICOM RT Structure Set (RS) file, identifies the BODY/EXTERNAL/SKIN ROI,
    rasterizes the 3D physical polygons onto the reference CT grid using skimage.draw.polygon,
    and returns a binary SimpleITK Image (1 inside body, 0 outside) matching sitk_ct.

    Parameters
    ----------
    zip_archive : zipfile.ZipFile
        Open ZipFile handle containing the DICOM files.
    rs_filename : str
        Relative path of the RTSTRUCT file inside the zip archive (e.g., 'RS...dcm').
    sitk_ct : sitk.Image
        Reference CT volume defining the target spatial grid (Origin, Spacing, Size, Direction).

    Returns
    -------
    sitk.Image
        Binary body mask image (uint8) perfectly aligned in physical space with sitk_ct.
    """
    # Read DICOM RS file from ZIP byte buffer
    rs_bytes = zip_archive.read(rs_filename)
    rs_dcm = pydicom.dcmread(io.BytesIO(rs_bytes))

    # Identify the BODY/EXTERNAL/SKIN ROI Number
    body_roi_number = None
    if "StructureSetROISequence" in rs_dcm:
        for roi in rs_dcm.StructureSetROISequence:
            name = roi.ROIName.lower()
            if any(keyword in name for keyword in ["body", "external", "skin"]):
                body_roi_number = int(roi.ROINumber)
                break

    # fallback if no BODY/EXTERNAL/SKIN ROI is found
    if body_roi_number is None:
        print(f"Warning: No BODY/EXTERNAL/SKIN ROI found in {rs_filename}. Returning empty mask.")
        empty_mask = sitk.Image(sitk_ct.GetSize(), sitk.sitkUInt8)
        empty_mask.CopyInformation(sitk_ct)
        return empty_mask

    # Locate corresponding contour data sequence
    target_contour_seq = None
    if "ROIContourSequence" in rs_dcm:
        for roi_contour in rs_dcm.ROIContourSequence:
            if int(getattr(roi_contour, "ReferencedROINumber", -1)) == body_roi_number:
                target_contour_seq = getattr(roi_contour, "ContourSequence", [])
                break

    # Initialize zero-filled 3D mask in NumPy (Z, Y, X order)
    # sitk_ct.GetSize() returns (Width_X, Height_Y, Depth_Z)
    ct_size = sitk_ct.GetSize()
    mask_array = np.zeros((ct_size[2], ct_size[1], ct_size[0]), dtype=np.uint8)

    # fallback if no contour data is found for the BODY/EXTERNAL/SKIN ROI
    if not target_contour_seq:
        print(f"Warning: ROI {body_roi_number} has no contour points. Returning empty mask.")
        sitk_mask = sitk.GetImageFromArray(mask_array)
        sitk_mask.CopyInformation(sitk_ct)
        return sitk_mask

    # Extract Spatial Grid Inversion Matrices from sitk_ct
    origin = np.array(sitk_ct.GetOrigin(), dtype=np.float64)       # (x, y, z)
    spacing = np.array(sitk_ct.GetSpacing(), dtype=np.float64)     # (sx, sy, sz)
    direction = np.array(sitk_ct.GetDirection(), dtype=np.float64).reshape(3, 3) # (3x3 matrix)
    inv_direction = np.linalg.inv(direction)

    # Rasterize Physical Contour Polygons onto CT Grid
    for contour in target_contour_seq:
        if "ContourData" not in contour:
            continue

        # ContourData is a 1D list of coordinates: [x1, y1, z1, x2, y2, z2, ...]
        pts_world = np.array(contour.ContourData, dtype=np.float64).reshape(-1, 3)

        # Transform 3D Physical Points (LPS mm) -> Voxel Coordinates (x, y, z)
        # i_continuous = S^(-1) * D^(-1) * (p_world - Origin)
        centered_pts = pts_world - origin
        aligned_pts = centered_pts @ inv_direction.T
        voxel_coords = aligned_pts / spacing  # Yields continuous float coordinates (x, y, z)

        # Average z-index for this contour slice
        z_idx = int(round(np.mean(voxel_coords[:, 2])))

        # Bounds guard for Z-depth
        if 0 <= z_idx < ct_size[2]:
            # Extract row (Y) and column (X) indices for polygon rasterization
            cols = voxel_coords[:, 0]  # X coordinates -> Columns
            rows = voxel_coords[:, 1]  # Y coordinates -> Rows

            # Rasterize polygon into binary mask for this slice using skimage.draw.polygon
            rr, cc = polygon(rows, cols, shape=(ct_size[1], ct_size[0]))
            mask_array[z_idx, rr, cc] = 1

    # Build SimpleITK Image and Copy Complete Spatial Metadata
    sitk_mask = sitk.GetImageFromArray(mask_array)
    sitk_mask.CopyInformation(sitk_ct)  # Automatically copies Origin, Spacing, and Direction

    return sitk_mask

