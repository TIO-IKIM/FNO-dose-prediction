#!/usr/bin/env python
# coding: utf-8

import os
import sys
import json
import time
import argparse
import numpy as np

# Must be set BEFORE importing tensorflow
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

# Ensure local modules are discoverable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(CURRENT_DIR, "src"))
sys.path.append(CURRENT_DIR)

from models import dota_energies


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone Inference Benchmarking for Keras DoTA Model")
    parser.add_argument("--hyperparam", type=str, default="./hyperparam.json", help="Path to hyperparam.json")
    parser.add_argument("--weights", type=str, default=None, help="Optional path to checkpoint weights (e.g. ./weights/all_data/weights.ckpt)")
    parser.add_argument("--warmup_steps", type=int, default=10, help="Number of discarded warm-up passes")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of benchmark passes per mode")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    return parser.parse_args()


def select_device():
    """Dynamically resolves the best available TensorFlow hardware device."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        return "/GPU:0", "gpu", gpus[0]
    return "/CPU:0", "cpu", None


def setup_environment(device_type, physical_gpu):
    """Configures device-specific performance flags."""
    if device_type == "gpu" and physical_gpu is not None:
        try:
            tf.config.experimental.set_memory_growth(physical_gpu, True)
        except RuntimeError:
            pass
        tf.config.experimental.enable_tensor_float_32_execution(True)


def synchronize_device(output_tensor, device_type):
    """
    Enforces explicit GPU queue synchronization.
    Pulling a single scalar element via .numpy() forces CUDA stream completion
    without transferring the entire 3D output volume back to host RAM.
    """
    if device_type == "gpu":
        _ = tf.reshape(output_tensor, [-1])[0].numpy()


def create_synthetic_inputs(batch_size, transformer, tf_device):
    """
    Generates dummy tensors directly on the active device matching the model's
    exact built input_shape specification.
    """
    # transformer.input_shape is a list of tuples:
    # [(None, 150, 24, 24, 1), (None, 1)] (or [(None, 150, 24, 24, 1), (None, 150, 1)])
    spatial_spec, energy_spec = transformer.input_shape
    
    spatial_shape = (batch_size, *spatial_spec[1:])
    energy_shape = (batch_size, *energy_spec[1:])
    
    with tf.device(tf_device):
        spatial_tensor = tf.random.normal(shape=spatial_shape, dtype=tf.float32)
        energy_tensor = tf.random.normal(shape=energy_shape, dtype=tf.float32)
        
    return spatial_tensor, energy_tensor
    

def measure_execution_time(forward_fn, spatial_input, energy_input, warmup_steps, num_samples, tf_device, device_type):
    """
    Measures exact execution latency using synchronized high-resolution timers
    and tracks peak GPU VRAM via TensorFlow's memory stats API.
    """
    with tf.device(tf_device):
        # Warm-up phase: builds graph / XLA kernels and populates internal memory pools
        for _ in range(warmup_steps):
            out = forward_fn(spatial_input, energy_input)
        synchronize_device(out, device_type)

        if device_type == "gpu":
            tf.config.experimental.reset_memory_stats("GPU:0")

        latencies = []

        # Benchmark loop
        for _ in range(num_samples):
            t_start = time.perf_counter()
            out = forward_fn(spatial_input, energy_input)
            synchronize_device(out, device_type)
            t_end = time.perf_counter()
            latencies.append((t_end - t_start) * 1000.0)  # Convert seconds to ms

    if device_type == "gpu":
        mem_info = tf.config.experimental.get_memory_info("GPU:0")
        peak_vram_gb = mem_info["peak"] / (1024 ** 3)
    else:
        peak_vram_gb = 0.0

    return np.array(latencies), peak_vram_gb


def run_benchmark():
    args = parse_args()
    tf_device, device_type, physical_gpu = select_device()
    setup_environment(device_type, physical_gpu)

    # 1. Load model hyperparameters from hyperparam.json
    with open(args.hyperparam, "r") as hfile:
        param = json.load(hfile)

    batch_size = 8

    # 2. Instantiate DoTA Transformer on the resolved device
    with tf.device(tf_device):
        transformer = dota_energies(
            num_tokens=param["num_tokens"],
            input_shape=param["data_shape"],
            projection_dim=param["projection_dim"],
            num_heads=param["num_heads"],
            num_transformers=param["num_transformers"],
            kernel_size=param["kernel_size"],
            causal=True
        )
        if args.weights is not None:
            transformer.load_weights(args.weights)

    # 3. Pre-allocate Synthetic Inputs directly from the built model's exact input_shape
    spatial_input, energy_input = create_synthetic_inputs(
        batch_size=batch_size,
        transformer=transformer,
        tf_device=tf_device
    )

    # 4. Print verified shapes and metadata
    if device_type == "gpu":
        details = tf.config.experimental.get_device_details(physical_gpu)
        device_name = details.get("device_name", "NVIDIA GPU")
    else:
        device_name = "System CPU"

    print("=" * 65)
    print(" 3D KERAS DOTA TRANSFORMER INFERENCE SPEED BENCHMARK ")
    print("=" * 65)
    print(f" Active Device          : {device_name} [{device_type}]")
    print(f" Slice Shape (H,W,C)    : {tuple(param['data_shape'])} x {param['num_tokens']} depth tokens")
    print(f" Spatial Tensor Shape   : {tuple(spatial_input.shape)}")
    print(f" Energy Tensor Shape    : {tuple(energy_input.shape)}")
    print(f" Total Parameters       : {transformer.count_params():,}")
    print(f" Warm-up Steps          : {args.warmup_steps}")
    print(f" Measurement Steps      : {args.num_samples}")
    print("-" * 65)



    total_params = transformer.count_params()
    print(f" Total Parameters       : {total_params:,}")
    print("-" * 65)

    # Pre-allocate Synthetic Inputs directly on hardware memory
    # Pre-allocate Synthetic Inputs directly on hardware memory
    spatial_input, energy_input = create_synthetic_inputs(
        batch_size=batch_size,
        transformer=transformer,
        tf_device=tf_device
    )


    # Define benchmark execution modes (mirrors PyTorch Standard vs. Compiled)
    modes_to_test = [
        ("Standard Graph (Float32)", tf.function(lambda x, e: transformer([x, e], training=False), jit_compile=False)),
    ]

    if device_type == "gpu":
        modes_to_test.append(
            ("XLA Compiled (Float32)", tf.function(lambda x, e: transformer([x, e], training=False), jit_compile=True))
        )

    for mode_name, forward_fn in modes_to_test:
        print(f"\nEvaluating Mode: [{mode_name}]...")
        try:
            latencies_ms, peak_vram = measure_execution_time(
                forward_fn=forward_fn,
                spatial_input=spatial_input,
                energy_input=energy_input,
                warmup_steps=args.warmup_steps,
                num_samples=args.num_samples,
                tf_device=tf_device,
                device_type=device_type
            )

            mean_ms = np.mean(latencies_ms)
            std_ms = np.std(latencies_ms)
            p95_ms = np.percentile(latencies_ms, 95)
            throughput = (batch_size * 1000.0) / mean_ms

            print(f" Mean Latency    : {mean_ms:.2f} ms ± {std_ms:.2f} ms")
            print(f" 95th Percentile : {p95_ms:.2f} ms")
            print(f" Throughput      : {throughput:.2f} volumes/sec")
            if device_type == "gpu":
                print(f" Peak VRAM Usage : {peak_vram:.2f} GB")

        except tf.errors.ResourceExhaustedError:
            print(" OUT OF MEMORY ERROR: Batch size is too large for this hardware configuration.")
        except Exception as e:
            print(f" Execution Error: {e}")

    print("\n" + "=" * 65)
    print(" BENCHMARK COMPLETE ")
    print("=" * 65)


if __name__ == "__main__":
    run_benchmark()