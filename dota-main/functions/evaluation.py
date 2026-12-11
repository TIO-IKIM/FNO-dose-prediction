from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import pymedphys
import numpy as np


class RangeDetermination(nn.Module):
    """
    Computes the distal R80 range (mm) along the central axis of 3D proton pencil beams.
    """
    def __init__(self, relative_dose_range: float = 0.8, voxel_size_z: float = 1.5):
        super().__init__()
        self.relative_dose_range = relative_dose_range
        self.voxel_size_z = voxel_size_z

    def forward(self, dose: torch.Tensor, return_idd: bool = False) -> torch.Tensor:
        B, C, Z, Y, X = dose.shape
        device = dose.device
        dtype = dose.dtype

        # Integrate across the transverse plane (Y, X) to get the 1D depth-dose profile
        # Shape: (B, Z)
        idd = dose.squeeze(1).sum(dim=(-2, -1))

        # Find the maximum dose (Bragg peak) and its index along the Z-axis for each batch
        # Shapes: (B,), (B,)
        max_dose, peak_idx = torch.max(idd, dim=1)
        target_dose = max_dose * self.relative_dose_range

        # Mask out the proximal region (indices <= Bragg peak) so we only search the distal fall-off
        z_indices = torch.arange(Z, device=device).unsqueeze(0).expand(B, Z)
        is_distal = z_indices > peak_idx.unsqueeze(1)

        # Find the first voxel strictly past the peak where dose drops below target_dose
        below_target = (idd <= target_dose.unsqueeze(1)) & is_distal

        # torch.argmax returns the index of the first `True` value along dim=1
        upper_idx = torch.argmax(below_target.to(torch.int64), dim=1)
        
        # Clamp indices safely within [1, Z - 1] to prevent out-of-bounds gathering
        upper_idx = torch.clamp(upper_idx, min=1, max=Z - 1)
        lower_idx = upper_idx - 1

        # Linear interpolation between lower_idx and upper_idx for sub-voxel accuracy
        d_lower = idd.gather(1, lower_idx.unsqueeze(1)).squeeze(1)
        d_upper = idd.gather(1, upper_idx.unsqueeze(1)).squeeze(1)

        # Avoid division by zero if profile is flat
        denom = torch.where(
            (d_lower - d_upper).abs() > 1e-8,
            d_lower - d_upper,
            torch.ones_like(d_lower)
        )
        
        # Fractional distance past lower_idx where dose equals target_dose
        fraction = torch.clamp((d_lower - target_dose) / denom, min=0.0, max=1.0)
        exact_z_idx = lower_idx.to(dtype) + fraction

        # Convert voxel index to physical depth in mm
        r80_mm = exact_z_idx * self.voxel_size_z

        if return_idd:
            return r80_mm, idd
        else:
            return r80_mm



class TorchGammaIndex3D(nn.Module):
    """
    3D Gamma Index Evaluator using PyMedPhys.
    
    Args:
        dose_percent (float): Dose tolerance percentage (e.g., 3.0 for 3%).
        distance_mm (float): Distance-to-Agreement tolerance in mm (e.g., 3.0 mm).
        voxel_spacing (float or tuple): Voxel spacing in mm. 
                                         Can be a float for isotropic spacing (e.g., 1.5)
                                         or a tuple/list (dz, dy, dx).
        dose_threshold (float): Lower dose threshold in percent of Dmax (e.g., 10.0 for 10%).
        local_gamma (bool): If True, computes local gamma; if False, uses global Dmax.
        max_gamma (float): Optimization cap. Halts candidate search when gamma > max_gamma.
    """
    def __init__(
        self,
        dose_percent: float = 3.0,
        distance_mm: float = 3.0,
        voxel_spacing: float | tuple[float, float, float] = 1.5,
        dose_threshold: float = 10.0,
        local_gamma: bool = False,
        max_gamma: float = 1.01,
        pass_map = False
    ):
        super().__init__()
        self.dose_percent = dose_percent
        self.distance_mm = distance_mm
        self.dose_threshold = dose_threshold
        self.local_gamma = local_gamma
        self.max_gamma = max_gamma
        self.pass_map = pass_map

        if isinstance(voxel_spacing, (int, float)):
            self.spacing = (float(voxel_spacing), float(voxel_spacing), float(voxel_spacing))
        else:
            self.spacing = tuple(voxel_spacing)  # (dz, dy, dx)

    def _compute_single_volume(
        self, 
        pred_np: np.ndarray, 
        target_np: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Calculates 3D Gamma Index for one single 3D volume numpy array."""
        z_dim, y_dim, x_dim = target_np.shape

        # Generate physical coordinate axes in mm
        coords_z = np.arange(z_dim, dtype=np.float64) * self.spacing[0]
        coords_y = np.arange(y_dim, dtype=np.float64) * self.spacing[1]
        coords_x = np.arange(x_dim, dtype=np.float64) * self.spacing[2]

        axes = (coords_z, coords_y, coords_x)

        # PyMedPhys Gamma Calculation
        gamma_map = pymedphys.gamma(
            axes_reference=axes,
            dose_reference=target_np,
            axes_evaluation=axes,
            dose_evaluation=pred_np,
            dose_percent_threshold=self.dose_percent,
            distance_mm_threshold=self.distance_mm,
            lower_percent_dose_cutoff=self.dose_threshold,
            local_gamma=self.local_gamma,
            max_gamma=self.max_gamma,
        )

        # Calculate pass rate (%)
        # pymedphys.gamma_pass_rate ignores NaNs (voxels below lower_percent_dose_cutoff)
        try:
            valid_mask = ~np.isnan(gamma_map)
            if np.any(valid_mask):
                pass_rate = (np.count_nonzero(gamma_map[valid_mask] <= 1.0) / np.count_nonzero(valid_mask)) * 100.0
            else:
                pass_rate = 100.0
        except ValueError:
            # Handle empty mask case (e.g. all values below threshold)
            pass_rate = 100.0
            print("Warning: No valid voxels for gamma evaluation. Returning 100% pass rate by default.")

        if self.pass_map:
            # Replace NaNs (un-evaluated background voxels) with 0.0 for clean PyTorch conversion
            gamma_map_clean = np.nan_to_num(gamma_map, nan=0.0)

            return pass_rate, gamma_map_clean
        else:
            return pass_rate

    @torch.no_grad()
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pred (torch.Tensor): Predicted dose of shape (B, 1, Z, Y, X) or (Z, Y, X)
            target (torch.Tensor): Ground truth dose of shape (B, 1, Z, Y, X) or (Z, Y, X)

        Returns:
            pass_rates (torch.Tensor): 1D tensor of pass rates (%) per batch item.
            gamma_maps (torch.Tensor): Tensor containing local gamma maps matching input shape.
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"

        device = target.device
        dtype = target.dtype

        # Add batch/channel dims if passed a 3D tensor
        is_3d = pred.ndim == 3
        if is_3d:
            pred = pred.unsqueeze(0).unsqueeze(0)
            target = target.unsqueeze(0).unsqueeze(0)

        B, C, Z, Y, X = target.shape

        # Convert PyTorch Tensors to NumPy arrays
        pred_np = pred.detach().cpu().numpy().astype(np.float64)
        target_np = target.detach().cpu().numpy().astype(np.float64)

        pass_rates_list = []
        if self.pass_map:
            gamma_maps_list = []

        # Process each volume in the batch
        for b in range(B):
            if self.pass_map:
                pass_rate, gamma_map = self._compute_single_volume(
                    pred_np=pred_np[b, 0], 
                    target_np=target_np[b, 0]
                )
                gamma_maps_list.append(gamma_map)
            else:
                pass_rate = self._compute_single_volume(
                    pred_np=pred_np[b, 0], 
                    target_np=target_np[b, 0]
                )

            pass_rates_list.append(pass_rate)

        # Convert back to PyTorch Tensors on original device
        pass_rates_tensor = torch.tensor(pass_rates_list, device=device, dtype=dtype)
        if self.pass_map:
            gamma_maps_tensor = torch.tensor(
                np.array(gamma_maps_list), device=device, dtype=dtype
            ).unsqueeze(1)  # Restore channel dim -> (B, 1, Z, Y, X)

            if is_3d:
                return pass_rates_tensor.squeeze(0), gamma_maps_tensor.squeeze(0).squeeze(0)

            return pass_rates_tensor, gamma_maps_tensor
        
        else:
            if is_3d:
                return pass_rates_tensor.squeeze(0)
            else:
                return pass_rates_tensor
    
    

class PeakMAE(nn.Module):
    def __init__(self, dose_threshold: float = 0.5):
        super().__init__()
        self.dose_threshold = dose_threshold

    @torch.no_grad()
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B = target.shape[0]
        pred_flat = pred.reshape(B, -1)
        target_flat = target.reshape(B, -1)

        # 1. Per-map maximum: shape (B, 1)
        max_values = target_flat.amax(dim=1, keepdim=True)

        mask = (target_flat > (self.dose_threshold * max_values)) & (max_values > 0)

        diff = torch.abs(pred_flat - target_flat) * mask

        voxel_counts = mask.sum(dim=1)  # shape (B,)
        per_map_mae = diff.sum(dim=1) / voxel_counts  # 0/0 automatically becomes NaN
        
        return per_map_mae



class ProtonR80RangeMetric(nn.Module):
    """
    Computes sub-voxel distal R80 range (mm) and absolute range error (mm)
    along the central axis of 3D proton pencil beams.
    
    Optimized for PyTorch tensors of shape (B, 1, H, W, D) on CUDA:
      - Beam Propagation Axis: D (last spatial dimension)
      - Transverse Plane: H, W
      - Voxel Spacing: Isotropic 1.5mm
    """
    def __init__(self, voxel_spacing: float = 1.5, roi_kernel_size: int = 1):
        super().__init__()
        self.voxel_spacing = voxel_spacing
        self.roi_kernel_size = roi_kernel_size

    @torch.no_grad()
    def _extract_r80_depth_central_axis(self, dose_5d: torch.Tensor) -> torch.Tensor:
        """
        Extracts sub-voxel distal R80 depth (in mm) along the central axis ray.
        
        Args:
            dose_5d (torch.Tensor): Tensor of shape (B, 1, H, W, D)
            
        Returns:
            r80_mm (torch.Tensor): 1D tensor of shape (B,) with R80 range in mm.
        """
        B, C, H, W, D = dose_5d.shape
        device = dose_5d.device
        dtype = dose_5d.dtype

        # 1. Locate central beamlet axis (H_center, W_center) per batch item
        # Collapse depth dimension to find transverse maximum spot coordinates
        transverse_max = dose_5d.squeeze(1).amax(dim=-1)  # Shape: (B, H, W)
        flat_idx = transverse_max.view(B, -1).argmax(dim=-1)  # Shape: (B,)
        
        h_center = flat_idx // W
        w_center = flat_idx % W

        # 2. Extract 1D depth profile along central axis ray
        batch_indices = torch.arange(B, device=device)
        
        if self.roi_kernel_size == 1:
            # Single central ray extraction
            depth_profile = dose_5d[batch_indices, 0, h_center, w_center, :]  # Shape: (B, D)
        else:
            # Optional 3x3 local transverse ROI averaging around central ray
            k = self.roi_kernel_size // 2
            profiles = []
            for dh in range(-k, k + 1):
                for dw in range(-k, k + 1):
                    h_idx = torch.clamp(h_center + dh, 0, H - 1)
                    w_idx = torch.clamp(w_center + dw, 0, W - 1)
                    profiles.append(dose_5d[batch_indices, 0, h_idx, w_idx, :])
            depth_profile = torch.stack(profiles, dim=0).mean(dim=0)  # Shape: (B, D)

        # 3. Find Bragg Peak value and location along depth axis D
        d_max, peak_idx = torch.max(depth_profile, dim=-1)  # Shapes: (B,), (B,)
        target_r80_dose = 0.80 * d_max                       # 80% of Dmax

        # 4. Identify distal falloff region (depth > peak_idx AND dose <= 80% Dmax)
        depth_indices = torch.arange(D, device=device, dtype=dtype).unsqueeze(0)  # Shape: (1, D)
        distal_mask = depth_indices > peak_idx.unsqueeze(-1)                      # Shape: (B, D)
        r80_mask = distal_mask & (depth_profile <= target_r80_dose.unsqueeze(-1)) # Shape: (B, D)

        # 5. Extract first voxel index crossing the <= 80% threshold on distal side
        inf_indices = torch.where(
            r80_mask, 
            depth_indices, 
            torch.tensor(float('inf'), device=device, dtype=dtype)
        )
        idx_high = torch.argmin(inf_indices, dim=-1)  # First index where dose <= 80% Dmax
        idx_low = torch.clamp(idx_high - 1, min=0)    # Preceding index where dose > 80% Dmax

        # 6. Gather doses at crossing boundary for linear sub-voxel interpolation
        dose_high = depth_profile[batch_indices, idx_high]
        dose_low = depth_profile[batch_indices, idx_low]

        # Calculate fractional offset: fraction = (D_80 - D_low) / (D_high - D_low)
        dose_diff = dose_high - dose_low
        dose_diff_safe = torch.where(
            dose_diff.abs() < 1e-6, 
            torch.tensor(1.0, device=device, dtype=dtype), 
            dose_diff
        )
        
        fraction = (target_r80_dose - dose_low) / dose_diff_safe
        fraction = torch.clamp(fraction, min=0.0, max=1.0)

        # Total range in physical millimeters (mm)
        r80_voxels = idx_low.to(dtype) + fraction
        r80_mm = r80_voxels * self.voxel_spacing

        return r80_mm

    @torch.no_grad()
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pred (torch.Tensor): Predicted dose volume of shape (B, 1, H, W, D)
            target (torch.Tensor): Target Monte Carlo dose volume of shape (B, 1, H, W, D)
            
        Returns:
            r80_diff_mm (torch.Tensor): Absolute R80 range error in mm per batch item: shape (B,)
            r80_pred_mm (torch.Tensor): Predicted R80 range in mm: shape (B,)
            r80_target_mm (torch.Tensor): Target R80 range in mm: shape (B,)
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
        assert pred.ndim == 5, f"Expected 5D tensor (B, 1, H, W, D), got {pred.shape}"

        r80_pred_mm = self._extract_r80_depth_central_axis(pred)
        r80_target_mm = self._extract_r80_depth_central_axis(target)

        # Absolute range difference in mm
        r80_diff_mm = torch.abs(r80_pred_mm - r80_target_mm)

        return r80_diff_mm


import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedSSIM3D(nn.Module):
    """
    3D Structural Similarity Index (SSIM) evaluated strictly within 
    the region receiving at least `dose_threshold_pct` of Dmax.
    
    Optimized for PyTorch 5D tensors (B, 1, H, W, D) on CUDA 
    using 3D separable Gaussian filtering.
    """
    def __init__(
        self,
        window_size: int = 7,
        sigma: float = 1.5,
        dose_threshold: float = 0.05,
        c1_factor: float = 0.01,
        c2_factor: float = 0.03
    ):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.dose_threshold = dose_threshold
        self.c1_factor = c1_factor
        self.c2_factor = c2_factor

        # Create 1D Gaussian kernel for separable 3D convolution
        kernel_1d = self._create_gaussian_1d(window_size, sigma)
        self.register_buffer("kernel_1d", kernel_1d)

    def _create_gaussian_1d(self, window_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
        gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        return gauss / gauss.sum()

    def _gaussian_filter_3d(self, img: torch.Tensor) -> torch.Tensor:
        """
        Applies separable 3D Gaussian blur using three 1D depth/height/width passes.
        img shape: (B, 1, H, W, D)
        """
        # Dynamically match kernel device and dtype to the input tensor
        kernel = self.kernel_1d.to(device=img.device, dtype=img.dtype)

        w_h = kernel.view(1, 1, -1, 1, 1)  # Blur H
        pad_h = self.window_size // 2
        out = F.conv3d(img, w_h, padding=(pad_h, 0, 0))

        w_w = kernel.view(1, 1, 1, -1, 1)  # Blur W
        pad_w = self.window_size // 2
        out = F.conv3d(out, w_w, padding=(0, pad_w, 0))

        w_d = kernel.view(1, 1, 1, 1, -1)  # Blur D
        pad_d = self.window_size // 2
        out = F.conv3d(out, w_d, padding=(0, 0, pad_d))

        return out

    @torch.no_grad()
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pred (torch.Tensor): Predicted dose tensor of shape (B, 1, H, W, D)
            target (torch.Tensor): Target Monte Carlo dose tensor of shape (B, 1, H, W, D)
            
        Returns:
            masked_ssim (torch.Tensor): 1D tensor of shape (B,) with mean SSIM in high-dose region.
            ssim_map (torch.Tensor): 5D local SSIM map of shape (B, 1, H, W, D).
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
        assert pred.ndim == 5, f"Expected 5D tensor (B, 1, H, W, D), got {pred.shape}"

        B, C, H, W, D = target.shape
        device = target.device
        dtype = target.dtype

        # 1. Compute dynamic range (L) per batch item based on target Dmax
        t_max = torch.amax(target, dim=(-3, -2, -1), keepdim=True)  # (B, 1, 1, 1, 1)
        
        # Stability constants C1 and C2 scaling with dynamic range L
        C1 = (self.c1_factor * t_max) ** 2
        C2 = (self.c2_factor * t_max) ** 2

        # 2. Compute means via 3D Gaussian blur
        mu_pred = self._gaussian_filter_3d(pred)
        mu_target = self._gaussian_filter_3d(target)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target

        # 3. Compute variances and covariances
        sigma_pred_sq = self._gaussian_filter_3d(pred ** 2) - mu_pred_sq
        sigma_target_sq = self._gaussian_filter_3d(target ** 2) - mu_target_sq
        sigma_pred_target = self._gaussian_filter_3d(pred * target) - mu_pred_target

        # 4. Local SSIM map calculation
        numerator = (2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)
        denominator = (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
        ssim_map = numerator / torch.clamp(denominator, min=1e-7)

        # 5. Create 5% Dmax threshold mask on target dose
        mask = target >= ((self.dose_threshold / 100.0) * t_max)  # (B, 1, H, W, D)

        # Apply mask and aggregate average SSIM per volume in batch
        ssim_masked_map = torch.where(mask, ssim_map, torch.zeros_like(ssim_map))

        num_valid_voxels = mask.sum(dim=(-4, -3, -2, -1)).to(dtype)
        ssim_sum = ssim_masked_map.sum(dim=(-4, -3, -2, -1)).to(dtype)

        masked_ssim = torch.where(
            num_valid_voxels > 0,
            ssim_sum / num_valid_voxels,
            torch.tensor(1.0, device=device, dtype=dtype)
        )

        return masked_ssim, ssim_map



class LateralFWHMMetric(nn.Module):
    """
    Computes sub-voxel Lateral FWHM (Full Width at Half Maximum) in mm 
    along H and W axes at the Bragg Peak depth slice.
    
    Optimized for PyTorch 5D tensors (B, 1, H, W, D) on CUDA:
      - Transverse Plane: H (Height), W (Width)
      - Depth/Beam Axis: D (Depth)
      - Isotropic Voxel Spacing: 1.5mm
    """
    def __init__(self, voxel_spacing: float = 1.5):
        super().__init__()
        self.voxel_spacing = voxel_spacing

    @torch.no_grad()
    def _extract_1d_fwhm(self, profile_1d: torch.Tensor) -> torch.Tensor:
        """
        Computes sub-voxel FWHM in mm for a batch of 1D profiles centered around their peak.
        
        Args:
            profile_1d (Tensor): Tensor of shape (B, N) where N is H or W size.
            
        Returns:
            fwhm_mm (Tensor): 1D tensor of shape (B,) with FWHM in mm.
        """
        B, N = profile_1d.shape
        device = profile_1d.device
        dtype = profile_1d.dtype

        # 1. Find max intensity and half-maximum value per profile
        p_max, peak_idx = torch.max(profile_1d, dim=-1)  # Shapes: (B,), (B,)
        half_max = 0.50 * p_max                            # Shape: (B,)

        indices = torch.arange(N, device=device, dtype=dtype).unsqueeze(0)  # (1, N)

        # 2. Left side crossing (<= peak_idx and profile >= half_max)
        left_mask = (indices <= peak_idx.unsqueeze(-1)) & (profile_1d >= half_max.unsqueeze(-1))
        left_inf = torch.where(left_mask, indices, torch.tensor(float('inf'), device=device, dtype=dtype))
        idx_left_high = torch.argmin(left_inf, dim=-1)
        idx_left_low = torch.clamp(idx_left_high - 1, min=0)

        # 3. Right side crossing (>= peak_idx and profile <= half_max)
        right_mask = (indices >= peak_idx.unsqueeze(-1)) & (profile_1d <= half_max.unsqueeze(-1))
        right_inf = torch.where(right_mask, indices, torch.tensor(float('inf'), device=device, dtype=dtype))
        idx_right_high = torch.argmin(right_inf, dim=-1)
        idx_right_low = torch.clamp(idx_right_high - 1, min=0)

        batch_idx = torch.arange(B, device=device)

        # 4. Interpolate Left Boundary
        val_l_low, val_l_high = profile_1d[batch_idx, idx_left_low], profile_1d[batch_idx, idx_left_high]
        diff_l = val_l_high - val_l_low
        diff_l_safe = torch.where(diff_l.abs() < 1e-6, torch.tensor(1.0, device=device, dtype=dtype), diff_l)
        frac_left = (half_max - val_l_low) / diff_l_safe
        frac_left = torch.clamp(frac_left, 0.0, 1.0)
        x_left = idx_left_low.to(dtype) + frac_left

        # 5. Interpolate Right Boundary
        val_r_low, val_r_high = profile_1d[batch_idx, idx_right_low], profile_1d[batch_idx, idx_right_high]
        diff_r = val_r_high - val_r_low
        diff_r_safe = torch.where(diff_r.abs() < 1e-6, torch.tensor(1.0, device=device, dtype=dtype), diff_r)
        frac_right = (half_max - val_r_low) / diff_r_safe
        frac_right = torch.clamp(frac_right, 0.0, 1.0)
        x_right = idx_right_low.to(dtype) + frac_right

        # FWHM distance in mm
        fwhm_mm = (x_right - x_left) * self.voxel_spacing
        return fwhm_mm

    @torch.no_grad()
    def _get_transverse_fwhm(self, dose_5d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts FWHM along H and W dimensions at the Bragg Peak depth slice.
        Assumes tensor shape (B, 1, H, W, D).
        """
        B, C, H, W, D = dose_5d.shape
        device = dose_5d.device

        fwhm_h_list = []
        fwhm_w_list = []

        for b in range(B):
            volume_3d = dose_5d[b, 0]  # (H, W, D)

            # 1. Locate 3D Bragg Peak indices (h_peak, w_peak, d_peak) robustly
            flat_max_idx = torch.argmax(volume_3d)
            coords = torch.unravel_index(flat_max_idx, volume_3d.shape)
            h_peak, w_peak, d_peak = coords[0], coords[1], coords[2]

            # 2. Extract 1D transverse profiles passing through the Bragg Peak
            # Profile along H axis at (w_peak, d_peak) -> Shape: (1, H)
            profile_h = volume_3d[:, w_peak, d_peak].unsqueeze(0)

            # Profile along W axis at (h_peak, d_peak) -> Shape: (1, W)
            profile_w = volume_3d[h_peak, :, d_peak].unsqueeze(0)

            # 3. Compute 1D sub-voxel FWHM in mm
            fwhm_h_list.append(self._extract_1d_fwhm(profile_h))
            fwhm_w_list.append(self._extract_1d_fwhm(profile_w))

        fwhm_h_mm = torch.cat(fwhm_h_list, dim=0)  # (B,)
        fwhm_w_mm = torch.cat(fwhm_w_list, dim=0)  # (B,)

        return fwhm_h_mm, fwhm_w_mm

    @torch.no_grad()
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pred (Tensor): Predicted dose tensor of shape (B, 1, H, W, D)
            target (Tensor): Target Monte Carlo dose tensor of shape (B, 1, H, W, D)
            
        Returns:
            fwhm_err_mm (Tensor): Mean absolute lateral FWHM error in mm: shape (B,)
            fwhm_pred_mean (Tensor): Average predicted lateral FWHM (H & W) in mm: shape (B,)
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
        assert pred.ndim == 5, f"Expected 5D tensor (B, 1, H, W, D), got {pred.shape}"

        pred_h, pred_w = self._get_transverse_fwhm(pred)
        target_h, target_w = self._get_transverse_fwhm(target)

        # Calculate absolute errors along H and W
        err_h = torch.abs(pred_h - target_h)
        err_w = torch.abs(pred_w - target_w)

        # Average lateral FWHM error across both transverse directions
        fwhm_err_mm = 0.5 * (err_h + err_w)
        # fwhm_pred_mean = 0.5 * (pred_h + pred_w)

        return fwhm_err_mm


class DistalPenumbraMetric(nn.Module):
    """
    Computes sub-voxel Distal Penumbra (80% to 20% falloff distance in mm)
    along the central axis of 3D proton pencil beams.
    
    Optimized for PyTorch 5D tensors (B, 1, H, W, D) on CUDA:
      - Beam Propagation Axis: D (last spatial dimension)
      - Transverse Plane: H, W
      - Voxel Spacing: Isotropic 1.5mm
    """
    def __init__(self, voxel_spacing: float = 1.5):
        super().__init__()
        self.voxel_spacing = voxel_spacing

    @torch.no_grad()
    def _extract_distal_crossing_depth_mm(
        self, 
        depth_profile: torch.Tensor, 
        peak_idx: torch.Tensor, 
        target_dose: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates sub-voxel distal depth (in mm) where dose falls to target_dose on distal side.
        
        Args:
            depth_profile: (B, D) Tensor of 1D central axis dose profiles
            peak_idx: (B,) Tensor of Bragg peak indices along D
            target_dose: (B,) Tensor of target dose values (e.g., 0.80 * Dmax or 0.20 * Dmax)
            
        Returns:
            depth_mm: (B,) Tensor of distal crossing depths in mm
        """
        B, D = depth_profile.shape
        device = depth_profile.device
        dtype = depth_profile.dtype

        depth_indices = torch.arange(D, device=device, dtype=dtype).unsqueeze(0)  # (1, D)
        distal_mask = depth_indices > peak_idx.unsqueeze(-1)                      # (B, D)
        
        # Identify first voxel on distal side where dose falls <= target_dose
        threshold_mask = distal_mask & (depth_profile <= target_dose.unsqueeze(-1))
        
        inf_indices = torch.where(
            threshold_mask, 
            depth_indices, 
            torch.tensor(float('inf'), device=device, dtype=dtype)
        )
        
        idx_high = torch.argmin(inf_indices, dim=-1) # First voxel <= target_dose
        idx_low = torch.clamp(idx_high - 1, min=0)   # Preceding voxel > target_dose

        batch_indices = torch.arange(B, device=device)
        dose_high = depth_profile[batch_indices, idx_high]
        dose_low = depth_profile[batch_indices, idx_low]

        # Linear sub-voxel interpolation
        dose_diff = dose_high - dose_low
        dose_diff_safe = torch.where(
            dose_diff.abs() < 1e-6, 
            torch.tensor(1.0, device=device, dtype=dtype), 
            dose_diff
        )
        
        fraction = (target_dose - dose_low) / dose_diff_safe
        fraction = torch.clamp(fraction, min=0.0, max=1.0)

        depth_voxels = idx_low.to(dtype) + fraction
        return depth_voxels * self.voxel_spacing

    @torch.no_grad()
    def _compute_distal_penumbra_mm(self, dose_5d: torch.Tensor) -> torch.Tensor:
        """
        Extracts central axis profile and measures 80%-20% distal penumbra in mm.
        """
        B, C, H, W, D = dose_5d.shape
        device = dose_5d.device

        # 1. Locate central axis (H_center, W_center) per batch item
        transverse_max = dose_5d.squeeze(1).amax(dim=-1)       # (B, H, W)
        flat_idx = transverse_max.view(B, -1).argmax(dim=-1)   # (B,)
        
        h_center = flat_idx // W
        w_center = flat_idx % W

        # 2. Extract 1D depth profile along central axis ray
        batch_indices = torch.arange(B, device=device)
        depth_profile = dose_5d[batch_indices, 0, h_center, w_center, :]  # (B, D)

        # 3. Locate Bragg Peak
        d_max, peak_idx = torch.max(depth_profile, dim=-1)     # (B,), (B,)
        
        target_80 = 0.80 * d_max
        target_20 = 0.20 * d_max

        # 4. Compute sub-voxel distal depths for 80% and 20% thresholds
        z_80_mm = self._extract_distal_crossing_depth_mm(depth_profile, peak_idx, target_80)
        z_20_mm = self._extract_distal_crossing_depth_mm(depth_profile, peak_idx, target_20)

        # Distal penumbra is distance from 80% to 20% point
        penumbra_mm = z_20_mm - z_80_mm
        return penumbra_mm

    @torch.no_grad()
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pred (torch.Tensor): Predicted dose volume of shape (B, 1, H, W, D)
            target (torch.Tensor): Target Monte Carlo dose volume of shape (B, 1, H, W, D)
            
        Returns:
            penumbra_err_mm (torch.Tensor): Absolute distal penumbra error in mm per batch item: shape (B,)
            penumbra_pred_mm (torch.Tensor): Predicted distal penumbra in mm: shape (B,)
            penumbra_target_mm (torch.Tensor): Target distal penumbra in mm: shape (B,)
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
        assert pred.ndim == 5, f"Expected 5D tensor (B, 1, H, W, D), got {pred.shape}"

        penumbra_pred_mm = self._compute_distal_penumbra_mm(pred)
        penumbra_target_mm = self._compute_distal_penumbra_mm(target)

        penumbra_err_mm = torch.abs(penumbra_pred_mm - penumbra_target_mm)

        return penumbra_err_mm



class PeakDoseErrorMetric(nn.Module):
    """
    Computes Peak Dose Error (Dmax error) between predicted and target 3D dose volumes.
    
    Optimized for PyTorch 5D tensors (B, 1, H, W, D) on CUDA:
      - Global 3D Peak Extraction: Maximum voxel value across (H, W, D)
      - Returns relative percentage error (%) and absolute dose difference.
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    @torch.no_grad()
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pred (torch.Tensor): Predicted dose tensor of shape (B, 1, H, W, D)
            target (torch.Tensor): Target Monte Carlo dose tensor of shape (B, 1, H, W, D)
            
        Returns:
            rel_peak_err_pct (torch.Tensor): Relative peak dose error in % per batch item: shape (B,)
            abs_peak_err (torch.Tensor): Absolute peak dose difference per batch item: shape (B,)
            dmax_pred (torch.Tensor): Maximum dose in prediction per batch item: shape (B,)
            dmax_target (torch.Tensor): Maximum dose in target per batch item: shape (B,)
        """
        assert pred.shape == target.shape, f"Shape mismatch: {pred.shape} vs {target.shape}"
        assert pred.ndim == 5, f"Expected 5D tensor (B, 1, H, W, D), got {pred.shape}"

        # 1. Extract maximum voxel dose (Dmax) per volume in batch B
        # Flatten spatial dims (H, W, D) for fast reduction across CUDA threads
        dmax_pred = torch.amax(pred, dim=(-3, -2, -1)).squeeze(1)     # Shape: (B,)
        dmax_target = torch.amax(target, dim=(-3, -2, -1)).squeeze(1) # Shape: (B,)

        # 2. Compute absolute peak dose difference
        abs_peak_err = torch.abs(dmax_pred - dmax_target)            # Shape: (B,)

        # 3. Compute relative peak dose error percentage (%)
        # rel_err = (|Dmax_pred - Dmax_target| / Dmax_target) * 100
        safe_target_max = torch.clamp(dmax_target.abs(), min=self.eps)
        rel_peak_err_pct = (abs_peak_err / safe_target_max) * 100.0   # Shape: (B,)

        return rel_peak_err_pct