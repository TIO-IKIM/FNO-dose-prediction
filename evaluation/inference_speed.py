import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

# Ignore legacy setuptools warnings coming from third-party wavelet packages
warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_wavelets")

# Resolve repository root (one level up from this script's folder)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import functions.training_functions as train_f
from model.general_model import ProtonPhysicsFNO


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone Inference Benchmarking for ProtonPhysicsFNO")
    parser.add_argument("--config", type=str, default="../config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--warmup_steps", type=int, default=10, help="Number of discarded warm-up passes")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of benchmark passes per accuracy mode")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size from config")
    return parser.parse_args()


def select_device():
    """Dynamically resolves the best available hardware accelerator."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    #     return torch.device("mps")
    else:
        return torch.device("cpu")


def setup_environment(device):
    """Configures device-specific performance flags."""
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # Optimizes internal 3D Conv kernels for fixed grid sizes
        torch.backends.cuda.matmul.allow_tf32 = True  # Enables TF32 on Ampere/Hopper Tensor Cores
        torch.backends.cudnn.allow_tf32 = True


def synchronize_device(device):
    """Enforces explicit synchronization based on active hardware execution queue."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def create_synthetic_inputs(batch_size, input_channels, cut_area, scalar_dim, device):
    """
    Generates dummy contiguous tensors directly on the active device to isolate pure 
    model latency from host-to-device transfers or S3 MinIO storage reads.
    """
    H, W, D = cut_area
    spatial_tensor = torch.randn(
        batch_size, input_channels, H, W, D, 
        device=device, dtype=torch.float32
    ).contiguous()
    
    scalar_tensor = torch.randn(
        batch_size, scalar_dim, 
        device=device, dtype=torch.float32
    ).contiguous()
    
    return spatial_tensor, scalar_tensor


def measure_execution_time(model, spatial_input, scalar_input, warmup_steps, num_samples, device, amp_dtype=None):
    """
    Measures exact execution latency using CUDA Events on NVIDIA hardware 
    or synchronized perf_counter timers on MPS/CPU.
    """

    model = model.to(device)

    use_cuda_events = (device.type == "cuda")
    
    if use_cuda_events:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

    # Warm-up phase: populates execution graph and allocates internal memory pools
    with torch.inference_mode():
        for _ in range(warmup_steps):
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    _ = model(spatial_input, scalar_input)
            else:
                _ = model(spatial_input, scalar_input)
                
    synchronize_device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    
    latencies = []
    
    # Benchmark loop
    with torch.inference_mode():
        for _ in range(num_samples):
            if use_cuda_events:
                start_event.record()
            else:
                synchronize_device(device)
                t_start = time.perf_counter()
            
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    _ = model(spatial_input, scalar_input)
            else:
                _ = model(spatial_input, scalar_input)
                
            if use_cuda_events:
                end_event.record()
                torch.cuda.synchronize(device)
                latencies.append(start_event.elapsed_time(end_event))  # Latency in ms
            else:
                synchronize_device(device)
                t_end = time.perf_counter()
                latencies.append((t_end - t_start) * 1000.0)  # Convert seconds to ms
            
    if device.type == "cuda":
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    else:
        peak_vram_gb = 0.0  # VRAM tracking unavailable via PyTorch API for MPS/CPU
    
    return np.array(latencies), peak_vram_gb


def run_benchmark():
    args = parse_args()
    device = select_device()
    setup_environment(device)
    
    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        
    # Extract 3D dimensions
    # cut_area = config["model_params"]["cut_area"]
    # if cut_area is None or isinstance(cut_area, str):
    #     cut_area = train_f.parse_cut_area(cut_area)
    # if cut_area is None:
    #     cut_area = [336, 96, 96]

    # # cahnge to voxel
    # for i in range(len(cut_area)):
    #     cut_area[i] = int(cut_area[i]/1.5)

    cut_area = [224, 64, 64]


    print(f"Resolved Cut Area (H,W,D): {cut_area}")
        
    batch_size = 8 #args.batch_size if args.batch_size is not None else config["hyperparameters"]["batch_size"]
    radial_map = config["model_params"].get("radial_map", False)
    normalize_dose = config["model_params"].get("normalize_dose", False)
    
    input_channels = 1 #3 if radial_map else 2
    scalar_dim = 6 if normalize_dose else 7
    if config["model_params"].get("scale_invariant", False):
        scalar_dim += 3
        
    # Query device metadata
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(0)
    elif device.type == "mps":
        device_name = "Apple Silicon (MPS)"
    else:
        device_name = "System CPU"

    print("=" * 65)
    print(" 3D NEURAL OPERATOR INFERENCE SPEED BENCHMARK ")
    print("=" * 65)
    print(f" Active Device          : {device_name} [{device.type}]")
    print(f" Grid Dimensions (H,W,D): {cut_area}")
    print(f" Spatial Tensor Shape   : ({batch_size}, {input_channels}, {cut_area[0]}, {cut_area[1]}, {cut_area[2]})")
    print(f" Scalar Tensor Shape    : ({batch_size}, {scalar_dim})")
    print(f" Warm-up Steps          : {args.warmup_steps}")
    print(f" Measurement Steps      : {args.num_samples}")
    print("-" * 65)
    
    # Instantiate Model and move to resolved device
    # model = ProtonPhysicsFNO(
    #     input_channels= 3, #input_channels,
    #     scalar_dims=scalar_dim,
    #     width=config["model_params"]["width"],
    #     num_WNO_layers=config["model_params"]["num_WNO_layers"],
    #     projector_width=config["model_params"]["projector_width"],
    #     learning_rate=config["hyperparameters"]["learning_rate"],
    #     num_epochs=config["hyperparameters"]["num_epochs"],
    #     level=config["model_params"]["level_WNO"],
    #     skipped_levels=config["model_params"]["skipped_levels"],
    #     wavelet=config["model_params"]["wavelet"],
    #     film_hidden_dim=config["model_params"]["film_hidden_dim"],
    #     radial_map=radial_map
    # ).to(device)

    model = ProtonPhysicsFNO(input_channels=3, 
                                scalar_dims=scalar_dim, 
                                width=config["model_params"]["width"], 
                                modes= config["model_params"]["NO_modes"],
                                num_hybrid_layers=config["model_params"]["num_hybrid_layers"],
                                num_FNO_layers = config["model_params"]["num_FNO_layers"], 
                                drop_prob = config["model_params"]["drop_prob"],
                                projector_width=config["model_params"]["projector_width"],
                                learning_rate = config["hyperparameters"]["learning_rate"],
                                num_epochs=config["hyperparameters"]["num_epochs"],
                                radial_map = config["model_params"]["radial_map"],  
                                film_hidden_dim = config["model_params"]["film_hidden_dim"],
                                base_filters = config["model_params"]["base_filters"]
                                )
    
    model.eval()
    
    # Pre-allocate Synthetic Inputs directly on hardware memory
    spatial_input, scalar_input = create_synthetic_inputs(
        batch_size=batch_size,
        input_channels=input_channels,
        cut_area=cut_area,
        scalar_dim=scalar_dim,
        device=device
    )
    
    # Dynamically structure benchmark modes according to target platform capabilities
    modes_to_test = [("Standard Float32", None, False)]
    
    if device.type == "cuda":
        # modes_to_test.append(("AMP BFloat16", torch.bfloat16, False))
        # modes_to_test.append(("AMP Float16", torch.float16, False))
        if hasattr(torch, "compile"):
            modes_to_test.append(("Torch Compile (Float32)", None, True))

    for mode_name, amp_dtype, use_compile in modes_to_test:
        print(f"\nEvaluating Mode: [{mode_name}]...")
        
        test_model = model
        if use_compile:
            try:
                print(" Compiling model via torch.compile(mode='max-autotune')...")
                test_model = torch.compile(model, mode="max-autotune")
            except Exception as e:
                print(f" Could not compile model: {e}")
                continue
                
        # try:
        latencies_ms, peak_vram = measure_execution_time(
            model=test_model,
            spatial_input=spatial_input,
            scalar_input=scalar_input,
            warmup_steps=args.warmup_steps,
            num_samples=args.num_samples,
            device=device,
            amp_dtype=amp_dtype
        )
        
        mean_ms = np.mean(latencies_ms)
        std_ms = np.std(latencies_ms)
        p95_ms = np.percentile(latencies_ms, 95)
        throughput = (batch_size * 1000.0) / mean_ms
        
        print(f" Mean Latency    : {mean_ms:.2f} ms ± {std_ms:.2f} ms")
        print(f" 95th Percentile : {p95_ms:.2f} ms")
        print(f" Throughput      : {throughput:.2f} volumes/sec")
        if device.type == "cuda":
            print(f" Peak VRAM Usage : {peak_vram:.2f} GB")
            
        # except RuntimeError as e:
        #     if "out of memory" in str(e).lower():
        #         print(" OUT OF MEMORY ERROR: Batch size is too large for this hardware configuration.")
        #         if device.type == "cuda":
        #             torch.cuda.empty_cache()
        #     else:
        #         print(f" Execution Error: {e}")

    print("\n" + "=" * 65)
    print(" BENCHMARK COMPLETE ")
    print("=" * 65)


if __name__ == "__main__":
    run_benchmark()
