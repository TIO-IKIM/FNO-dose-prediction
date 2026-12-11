import torch
import torch.nn as nn
import lightning.pytorch as pl
from neuralop.layers.spectral_convolution import SpectralConv
import torch.nn.functional as F
import numpy as np
import functions.evaluation as eval
import wandb
import io
import matplotlib.pyplot as plt
from PIL import Image

# --- U-net ---
class ClassicalUNet3D(nn.Module):
    def __init__(self, in_chans, out_chans, base_filters=32):
        super().__init__()
        # Encoder (Downsampling)
        self.enc1 = self.conv_block(in_chans, base_filters)
        self.enc2 = self.conv_block(base_filters, base_filters * 2)
        self.enc3 = self.conv_block(base_filters * 2, base_filters * 4)
        
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = self.conv_block(base_filters * 4, base_filters * 8)

        # Decoder (Upsampling)
        self.up3 = nn.ConvTranspose3d(base_filters * 8, base_filters * 4, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(base_filters * 8, base_filters * 4) # 8 because of skip connection
        
        self.up2 = nn.ConvTranspose3d(base_filters * 4, base_filters * 2, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(base_filters * 4, base_filters * 2)
        
        self.up1 = nn.ConvTranspose3d(base_filters * 2, base_filters, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(base_filters * 2, base_filters)

        # Final Projection
        self.final_conv = nn.Conv3d(base_filters, out_chans, kernel_size=1)

    def conv_block(self, in_f, out_f):
        return nn.Sequential(
            nn.Conv3d(in_f, out_f, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_f),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_f, out_f, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_f),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Decoder + Skip Connections
        d3 = self.up3(b)
        d3 = torch.cat([self.match_size(d3, e3), e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([self.match_size(d2, e2), e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([self.match_size(d1, e1), e1], dim=1)
        d1 = self.dec1(d1)

        return self.final_conv(d1)

    def match_size(self, source, target):
        """Helper to handle odd-numbered dimensions"""
        if source.shape == target.shape:
            return source
        return F.interpolate(source, size=target.shape[2:], mode='trilinear', align_corners=False)
    

# --- FiLM Generator ---
# Idea from Perez, Ethan, Florian Strub, Harm de Vries, Vincent Dumoulin, and Aaron Courville. “FiLM: Visual Reasoning with a General Conditioning Layer.” Version 2. Preprint, arXiv, 2017. https://doi.org/10.48550/ARXIV.1709.07871.
class FiLMGenerator(nn.Module):
    def __init__(self, scalar_dim, feature_dim, film_hidden_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(scalar_dim, film_hidden_dim),
            nn.GELU(),
            nn.Linear(film_hidden_dim, feature_dim * 2) # Output gamma and beta
        )
        
    def forward(self, scalars):
        # scalars: [B, num_scalars] -> [B, 2*C]
        stats = self.mlp(scalars)
        stats = stats.view(stats.shape[0], -1, 1, 1, 1) # Broadcast

        return torch.chunk(stats, 2, dim=1) # Returns (gamma, beta)

# --- The Hybrid Layer ---
class HybridBlock(nn.Module):
    def __init__(self, width, modes, scalar_dim, film_hidden_dim, base_filters):
        super().__init__()
        # A. Global Branch (FNO)
        self.global_op = SpectralConv(width, width, modes)
        
        # B. Local Branch (UNet)
        self.local_op = ClassicalUNet3D(
            in_chans=width, 
            out_chans=width, 
            base_filters=base_filters # You can adjust this based on GPU memory
        )

        # C. Skip Connection (1x1 Conv)
        self.skip = nn.Conv3d(width, width, kernel_size=1, stride= 1)

        # FiLM Conditioning
        self.film = FiLMGenerator(scalar_dim, width, film_hidden_dim)

        self.act = nn.GELU()
        self.norm = nn.GroupNorm(width, width)

        self.fusion_mixer = nn.Conv3d(in_channels=3 * width, 
                              out_channels=width, 
                              kernel_size=1)
        
        self.local_scale = nn.Parameter(torch.tensor(1000.0))
        

    def forward(self, x, scalars):

        # Parallel Branches 
        x_global = self.global_op(x) # FNO branch
        x_local  = self.local_op(x) * self.local_scale # UNet branch
        x_skip = self.skip(x) # Skip connection
 
        x_combined = torch.cat([x_global, x_local, x_skip], dim=1)

        # Mix them back down to 'width' channels
        x_out = self.fusion_mixer(x_combined)
                          
        # Apply FiLM
        gamma, beta = self.film(scalars)
        x_out = (1 + gamma) * x_out + beta

        x_out = self.norm(x_out)  
        return self.act(x_out)


# --- The FNO Layer ---
class FNO_layer(nn.Module):
    def __init__(self, width, modes, scalar_dim, film_hidden_dim, drop_prob = 0.1):
        super().__init__()
        self.drop_prob = drop_prob

        self.layer = SpectralConv(width, width, modes)
        self.skip = nn.Conv3d(width, width, 1)
        self.film = FiLMGenerator(scalar_dim, width, film_hidden_dim=film_hidden_dim)

        self.act = nn.GELU()
        self.norm = nn.GroupNorm(width, width)


    def forward(self, x, scalars):
        x_out = self.layer(x)
        if self.drop_prob > 0:
            # We use Dropout3d which zeros out entire channels
            x_out = F.dropout3d(x_out, p=self.drop_prob)

        x_skip = self.skip(x)
        x = x_out + x_skip

        gamma, beta = self.film(scalars)
        x = (1 + gamma) * x+ beta

        x = self.norm(x)  
        return self.act(x)


# --- The Physics-Informed Loss Function ---
class physics_loss(nn.Module):
    def __init__(self, alpha=10.0, beta=1.0, mse_weight = 1, axial_smooth_weight= 1, axial_shape_weight = 0.5, distal_weight = 0.1):
 
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.mse_weight = mse_weight 
        self.axial_smooth_weight = axial_smooth_weight
        self.axial_shape_weight = axial_shape_weight
        self.distal_weight = distal_weight

        
    def forward(self, pred, target, CT, log = False):
        # 1. Standard Weighted MSE
        weights = (target * self.alpha) + self.beta
        loss_mse = torch.mean(weights * (pred - target)**2)

        # 2. Distal loss
        # Cut WET map so that only voxels with WET > 0.001 are considered for distal loss (equivalent to regions behind peak)
        modified_wet = torch.relu(CT[:, 1:2] - 0.001) ** 2 # squared to emphasize distal regions
        distal_map = pred * modified_wet

        # sum up all distal voxels
        mask = modified_wet > 0
        distal_sum = torch.sum(distal_map[mask])

        # Count valid voxels (add 1e-8 epsilon to prevent 0 / 0 = NaN)
        valid_voxel_count = torch.sum(mask.float()) + 1e-8

        # Masked distal loss
        loss_distal = distal_sum / valid_voxel_count

        # 3. Mean for Integrated Curves (B, C, Z)
        int_target = torch.mean(target, dim=(3, 4)) 
        int_pred = torch.mean(pred, dim=(3, 4))

        # Peak index along the Z-axis: shape (B, C)
        peak_idx = torch.argmax(int_target, dim=2)

        B, C, Z, H, W = pred.shape

        # Axial Gradients (Sharpening)
        z_diffs_pred = int_pred[:, :, 1:] - int_pred[:, :, :-1]
        z_diffs_target = int_target[:, :, 1:] - int_target[:, :, :-1]
        loss_grad = F.mse_loss(z_diffs_pred, z_diffs_target)

        # 4. Monotonicity Pre-Peak
        # Create pre_peak_mask matching z_diffs shape (Z-1)
        z_indices_4d = torch.arange(Z - 1, device=pred.device).view(1, 1, Z - 1)
        pre_peak_mask = (z_indices_4d < peak_idx.unsqueeze(-1)).float()
        loss_mono = torch.mean(torch.relu(-z_diffs_pred - 1e-4) * pre_peak_mask)

        # add up all the losses with their respective weights
        total_loss = (self.mse_weight * loss_mse + 
                      self.axial_smooth_weight * loss_grad + 
                      self.axial_shape_weight * loss_mono +
                      self.distal_weight * loss_distal )

        if log:
            return total_loss, loss_mse, loss_grad, loss_mono, loss_distal
        else:
            return total_loss


    def update_weights(self, mse, axial_smooth, axial_shape, distal):
        self.mse_weight = mse
        self.axial_smooth_weight = axial_smooth
        self.axial_shape_weight = axial_shape
        # self.lateral_weight = lateral
        self.distal_weight = distal
    


    

# --- The Master Model ---
# close to  the logic of Abdellatif, Alhasan, Hannah P. Menke, Florian Doster, Kamaljit Singh, and Ahmed H. Elsheikh. “Feature-Modulated UFNO for Improved Prediction of Multiphase Flow in Porous Media.” Version 2. Preprint, arXiv, 2025. https://doi.org/10.48550/ARXIV.2511.20543.
class ProtonPhysicsFNO(pl.LightningModule):
    def __init__(self, 
                 input_channels=3,   # spatial maps (CT, WET, Radial)
                 scalar_dims=6,      
                 width=64,           # Hidden feature size
                 modes=(16, 16, 32),  # Fourier modes
                 num_hybrid_layers=4, 
                 num_FNO_layers = 0, 
                 drop_prob = 0.0, # just applied in FNO layers, not in hybrid layers
                 projector_width = 128,
                 learning_rate = 0.001,
                 num_epochs = 200,
                 radial_map = True,
                 film_hidden_dim = 64,
                 base_filters = 32
                 ):
        
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.num_FNO_layers = num_FNO_layers
        self.radial_map = radial_map
 
        # Lifter: Projects physical maps to abstract features
        self.lifter = nn.Sequential(
            nn.Conv3d(input_channels, width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(width, width, kernel_size=1),
            nn.GELU()
        )

        # initialization of weights for the lifter
        for m in self.lifter.modules():
            if isinstance(m, nn.Conv3d):
                # Kaiming Normal adapted for GELU activations (gain ~ 1.41)
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                
        # FNO Layers
        self.FNO_layers = nn.ModuleList([
            FNO_layer(width, modes, scalar_dim=scalar_dims, drop_prob=drop_prob, film_hidden_dim=film_hidden_dim) for _ in range(num_FNO_layers)
        ])

        # Hybrid Layers
        self.hybrid_layers = nn.ModuleList([
            HybridBlock(width= width, 
                        modes= modes, 
                        scalar_dim=scalar_dims, 
                        film_hidden_dim=film_hidden_dim,
                        base_filters=base_filters
                        ) for _ in range(num_hybrid_layers)
        ])

        # Projector: Decodes features to Dose
        self.projector = nn.Sequential(
            nn.Conv3d(width, projector_width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(projector_width, 1, kernel_size=1),
            nn.ReLU() # dose bigger than 0, physically dose cannot be negative
        )

        # Initialize weights for the projector layers
        nn.init.kaiming_normal_(self.projector[0].weight, mode='fan_in', nonlinearity='relu')
        if self.projector[0].bias is not None:
            nn.init.zeros_(self.projector[0].bias)

        nn.init.normal_(self.projector[2].weight, mean=0.0, std=1e-3)
        if self.projector[2].bias is not None:
            nn.init.constant_(self.projector[2].bias, 0.01)

        # Loss function
        self.loss_fn = physics_loss() 

        # evaluation metrics
        self.ssim_metric = eval.MaskedSSIM3D(
            window_size = 7,
            sigma = 1.5,
            dose_threshold = 5.0,
            c1_factor = 0.01,
            c2_factor = 0.03
        )
        self.gamma_metric = eval.TorchGammaIndex3D(
            dose_percent = 1.0,
            distance_mm = 3.0,
            voxel_spacing = 1.5,
            dose_threshold = 10.0
            )
        self.range_metric = eval.ProtonR80RangeMetric(
            voxel_spacing = 1.5,
            roi_kernel_size =1
        )
        self.FWHM_metric = eval.LateralFWHMMetric(
            voxel_spacing = 1.5,
        )
        self.penumbra_metric = eval.DistalPenumbraMetric(
            voxel_spacing = 1.5,
        )
        self.peakdose_metric = eval.PeakDoseErrorMetric()

        # initialize radial map if enabled
        if self.radial_map:
            H, W = 64, 64
            
            #normalized spatial coordinates in [-1.0, 1.0]
            y_range = torch.linspace(-1.0, 1.0, H)
            x_range = torch.linspace(-1.0, 1.0, W)

            # Grid creation with matrix-indexing convention
            Y, X = torch.meshgrid(y_range, x_range, indexing='ij')
            
            # Euclidean distance using hypot (max value at corners ~1.414)
            radial_dist = torch.hypot(Y, X)

            # Reshape to 5D view (1, 1, 1, H, W)
            radial_grid = radial_dist.view(1, 1, 1, H, W)

            # Register non-persistent buffer (synced to GPU/DDP without state_dict overhead)
            self.register_buffer("radial_grid", radial_grid, persistent=False)

    def _compute_physics_channels(self, CT, scalars):

        B, _, Z, H, W = CT.shape

        # cumsum of CT along Z-axis to get WET map in mm (assuming 1.5 mm voxel spacing and 2.7 normalization factor)
        wet_map_mm = torch.cumsum(CT * 2.7, dim=2) * 1.5
        # calculate Bragg-Kleemann estimation for the range in mm based on energy (MeV) and range shifter (mm)
        energy = scalars[:, 0] * 250
        wet_range = 0.022 * (energy ** 1.77)
        rs_mm = scalars[:, 1] * 70

        # add WET of range shifter to the WET map and subtract teh expected beam range (normalize with constant arbitrarily chosen constant to scale the peak map to ~1.0)
        peak_map = (wet_map_mm + rs_mm.view(B, 1, 1, 1, 1) - wet_range.view(B, 1, 1, 1, 1)) / 250.0

        # combine the CT and peak map into a list of tensors
        output_tensors = [CT, peak_map]

        # append the radial map if enabled
        if self.radial_map:
            output_tensors.append(self.radial_grid.expand(B, 1, Z, H, W))

        # Concatenate along channel dimension
        return torch.cat(output_tensors, dim=1)


    def forward(self, CT, scalars):
        """
        Input are:
        CT: [B, 1, X, Y, Z] 
        scalars: [B, num_scalars] (Physics params)
        """
        # add spacial maps (WET, Radial) to the CT input
        spatial_maps = self._compute_physics_channels(CT, scalars)

        # Lift 
        x = self.lifter(spatial_maps)
        
        # Process FNO Layers
        for layer in self.FNO_layers:
            x = layer(x, scalars)
        
        # Process Hybrid Layers
        for layer in self.hybrid_layers:
            x = layer(x, scalars)

        # Project to dose
        x = self.projector(x)

        return x


    def on_train_epoch_start(self):
        # Access the current epoch
        epoch = self.trainer.current_epoch

        if self.trainer.optimizers:
            current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
            self.log("stats/lr", current_lr, on_step=False, on_epoch=True, sync_dist=True)
        
        # --- Scheduling Logic ---
        if epoch == 0:
            mse = 1.0                
            axial_shape = 0
            axial_smooth = 0
            distal = 0
            self.loss_fn.update_weights(mse, axial_smooth, axial_shape, distal)

    def training_step(self, batch, batch_idx):
        # Unpack the batch
        CT, beam_params, target_patient =batch 

        # Forward pass
        preds=self.forward(CT, beam_params)

        # Compute the physics-informed loss
        loss=self.loss_fn(preds,target_patient, CT)

        # Ensure that the loss is finite and not NaN
        if torch.isinf(loss) or torch.isnan(loss):
            print(f"!!! CRITICAL: Loss is {loss} at step {batch_idx}")

        # Log extreme prediction values to WandB
        self.log("stats/max_pred", preds.detach().max(), on_epoch=True, on_step =False)
        self.log("stats/min_pred", preds.detach().min(), on_epoch=True, on_step =False)  

        # if FNO layers used log the ratio of reconstruction to bypass for each layer
        for i, layer in enumerate(self.FNO_layers):
            if hasattr(layer, "ratio"):
                self.log(
                    f"stats/ratio_recon_bypass_layer_{i}",
                    layer.ratio,
                    on_epoch=True,
                    on_step=False,
                    sync_dist=True,
                )

        # Log train loss to WandB
        self.log("train_loss", loss, on_step=False, on_epoch=True)

        return loss
    
    
    def validation_step(self, batch, batch_idx):
        # Unpack the batch
        CT, beam_params, target_patient = batch 

        # Forward pass
        preds = self.forward(CT, beam_params)

        # Compute the physics-informed loss and its components
        loss, loss_mse, loss_grad, loss_mono, loss_distal = self.loss_fn(preds, target_patient, CT, log=True)

        # Full Physics Evaluation Metrics (Run only during validation)
        # pass_rates, gamma_map = self.gamma_metric(preds, target_patient)
        ssim_masked, _ = self.ssim_metric(preds, target_patient)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_loss_mse", loss_mse, on_step=False, on_epoch=True)
        self.log("val_loss_grad", loss_grad, on_step=False, on_epoch=True)
        self.log("val_loss_mono", loss_mono, on_step=False, on_epoch=True)
        self.log("val_loss_distal", loss_distal, on_step=False, on_epoch=True)  

        # self.log("stats/gamma_index_val", pass_rates.mean(), on_epoch=True)
        self.log("stats/r80_range_error_val", self.range_metric(preds, target_patient).mean(), on_epoch=True)
        self.log("stats/fwhm_error_val", self.FWHM_metric(preds, target_patient).mean(), on_epoch=True)
        self.log("stats/penumbra_error_val", self.penumbra_metric(preds, target_patient).mean(), on_epoch=True)
        self.log("stats/peak_dose_error_val", self.peakdose_metric(preds, target_patient).mean(), on_epoch=True)  
        self.log("stats/masked_ssim_val", ssim_masked.mean(), on_epoch=True) 

        # log one visual example of predictions
        if (
            batch_idx == 0
            and self.trainer.is_global_zero
            and not self.trainer.sanity_checking
        ):
            self._log_dose_visuals(preds[0, 0], target_patient[0, 0])

        return loss

    def _log_dose_visuals(self, pred_3d: torch.Tensor, target_3d: torch.Tensor):
        """Renders colormapped dose and difference slices safely without GPU-CPU blocking."""
        # Select central slice along the coronal plane (or dynamically along max dose plane)
        coronal_idx = pred_3d.shape[1] // 2

        # Extract 2D slices as float NumPy arrays
        target_slice = target_3d[:, coronal_idx, :].detach().cpu().to(torch.float32).numpy()
        pred_slice = pred_3d[:, coronal_idx, :].detach().cpu().to(torch.float32).numpy()
        diff_slice = np.abs(pred_slice - target_slice)

        # Normalize difference map relative to the peak ground-truth dose
        max_dose = np.max(target_slice) + 1e-8
        diff_relative_percent = (diff_slice / max_dose) * 100.0  # Scale in % dose

        # Render thermal plot with Matplotlib to apply explicit colormap & colorbar
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Ground Truth Dose
        im0 = axes[0].imshow(target_slice, cmap="jet", vmin=0, vmax=max_dose)
        axes[0].set_title("Target Dose (Gy)")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        # Predicted Dose
        im1 = axes[1].imshow(pred_slice, cmap="jet", vmin=0, vmax=max_dose)
        axes[1].set_title("Predicted Dose (Gy)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # Relative Absolute Difference (%)
        im2 = axes[2].imshow(
            diff_relative_percent, cmap="inferno", vmin=0
        )  # Caps at 100% error
        axes[2].set_title("Abs Difference (% Peak Dose)")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        plt.tight_layout()

        # Convert Matplotlib figure to PIL Image via memory buffer to avoid saving to disk
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        buf.seek(0)
        pil_image = Image.open(buf)

        # Log to WandB as a single composite image tied to current epoch
        if self.logger and hasattr(self.logger.experiment, "log"):
            self.logger.experiment.log(
                {"Visuals/dose_comparison": wandb.Image(pil_image)},
                step=self.global_step,
            )

        plt.close(fig)
        buf.close()


    def configure_optimizers(self):
        # Use AdamW optimizer with weight decay for regularization
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.learning_rate, 
            weight_decay=0.01
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.num_epochs,
            eta_min=1e-6
        )

        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def on_after_backward(self):
        # Calculate gradient norm across all parameters in your FNO layers
        total_norm = 0.0
        for p in self.FNO_layers.parameters():
            if p.grad is not None:
                total_norm += p.grad.detach().data.norm(2).item() ** 2

        fno_norm = total_norm ** 0.5
        self.log("grad_norm/fno_total", fno_norm, on_step=True, on_epoch=False)