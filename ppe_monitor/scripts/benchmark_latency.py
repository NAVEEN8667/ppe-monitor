"""
scripts/benchmark_latency.py
----------------------------
Stage-by-stage latency and throughput profiling of the entire pipeline:
  1. Video Decode & Resize
  2. YOLOv11s Detection / Track Inference
  3. ByteTrack State Update
  4. Hungarian Bipartite Assignment
  5. Debounce / Hysteresis State Machine
  6. Annotation Drawing & JPEG Compression

Evaluates CPU and GPU separately (if CUDA is available).
Outputs: results/latency_breakdown.csv and results/latency_comparison.png.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

import sys
BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))

from utils.compliance_tracker import ComplianceTracker
from utils.hungarian_assoc import associate_hungarian

DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
RESULTS_DIR = BASE_DIR / "results"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def benchmark_device(model_path: str, device: str = "cpu", warmup: int = 15, runs: int = 80) -> Dict[str, float]:
    logging.info("Benchmarking pipeline on device: %s (warmup=%d, runs=%d)...", device.upper(), warmup, runs)
    model = YOLO(model_path)

    # Dummy sample frame (640x640x3)
    frame = np.random.randint(0, 256, (640, 640, 3), dtype=np.uint8)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 80]

    # Pre-configure dummy detection results for downstream stage testing
    sample_persons = [{"box": [100.0, 100.0, 300.0, 500.0], "conf": 0.9, "track_id": 1},
                      {"box": [350.0, 120.0, 520.0, 480.0], "conf": 0.85, "track_id": 2}]
    sample_ppes = [{"box": [120.0, 105.0, 280.0, 180.0], "conf": 0.88, "ppe_key": "helmet"},
                   {"box": [120.0, 200.0, 290.0, 380.0], "conf": 0.82, "ppe_key": "vest"}]

    tracker = ComplianceTracker(onset_seconds=2.0, clear_seconds=1.5)

    # Warmup
    for _ in range(warmup):
        _ = model.track(frame, device=device, tracker="bytetrack.yaml", persist=True, verbose=False)

    latencies_decode: List[float] = []
    latencies_infer: List[float] = []
    latencies_assoc: List[float] = []
    latencies_debounce: List[float] = []
    latencies_draw: List[float] = []

    for i in range(runs):
        # 1. Video decode simulation (OpenCV encode/decode)
        t0 = time.perf_counter()
        _ = cv2.resize(frame, (640, 640))
        t1 = time.perf_counter()
        latencies_decode.append((t1 - t0) * 1000.0)

        # 2. YOLO + ByteTrack inference
        t0 = time.perf_counter()
        res = model.track(frame, device=device, tracker="bytetrack.yaml", persist=True, verbose=False)
        t1 = time.perf_counter()
        latencies_infer.append((t1 - t0) * 1000.0)

        # 3. Hungarian association
        t0 = time.perf_counter()
        workers = associate_hungarian(sample_persons, sample_ppes)
        t1 = time.perf_counter()
        latencies_assoc.append((t1 - t0) * 1000.0)

        # 4. Debounce update
        t0 = time.perf_counter()
        for w in workers:
            for itm in ["helmet", "vest"]:
                tracker.update(w["id"], itm, "ok" if w[itm] else "violation", float(i), 0.066)
        t1 = time.perf_counter()
        latencies_debounce.append((t1 - t0) * 1000.0)

        # 5. Drawing & JPEG compression
        t0 = time.perf_counter()
        out = frame.copy()
        cv2.rectangle(out, (100, 100), (300, 500), (0, 255, 0), 2)
        cv2.putText(out, "Worker 1: OK", (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        _, _ = cv2.imencode(".jpg", out, encode_params)
        t1 = time.perf_counter()
        latencies_draw.append((t1 - t0) * 1000.0)

    mean_decode = float(np.mean(latencies_decode))
    mean_infer = float(np.mean(latencies_infer))
    mean_assoc = float(np.mean(latencies_assoc))
    mean_debounce = float(np.mean(latencies_debounce))
    mean_draw = float(np.mean(latencies_draw))
    total_latency = mean_decode + mean_infer + mean_assoc + mean_debounce + mean_draw
    fps = 1000.0 / total_latency if total_latency > 0 else 0.0

    return {
        "device": device.upper(),
        "decode_ms": round(mean_decode, 2),
        "yolo_track_ms": round(mean_infer, 2),
        "hungarian_ms": round(mean_assoc, 2),
        "debounce_ms": round(mean_debounce, 2),
        "render_jpeg_ms": round(mean_draw, 2),
        "total_latency_ms": round(total_latency, 2),
        "throughput_fps": round(fps, 1),
    }


def run_latency_benchmark(model_path: str, output_dir: Path = RESULTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # CPU benchmark (always available)
    logging.info("--- Benchmarking CPU Execution ---")
    cpu_res = benchmark_device(model_path, device="cpu", warmup=10, runs=30)
    rows.append(cpu_res)

    # GPU benchmark (if CUDA is available)
    cuda_avail = torch.cuda.is_available()
    if cuda_avail:
        logging.info("--- Benchmarking GPU Execution (CUDA: %s) ---", torch.cuda.get_device_name(0))
        gpu_res = benchmark_device(model_path, device="cuda", warmup=20, runs=100)
        rows.append(gpu_res)
    else:
        logging.warning("CUDA is not available in current environment. GPU row marked pending / CPU-only.")
        rows.append({
            "device": "GPU (RTX 3050 6GB) [PENDING CUDA VENV]",
            "decode_ms": 0.0,
            "yolo_track_ms": 0.0,
            "hungarian_ms": 0.0,
            "debounce_ms": 0.0,
            "render_jpeg_ms": 0.0,
            "total_latency_ms": 0.0,
            "throughput_fps": 0.0,
        })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "latency_breakdown.csv"
    df.to_csv(csv_path, index=False)
    logging.info("Saved latency breakdown to %s", csv_path)

    # Plot stage breakdown bar chart (CPU vs GPU grouped comparison)
    stages = ["Decode", "YOLO+Track", "Hungarian", "Debounce", "Render"]
    cpu_vals = [cpu_res["decode_ms"], cpu_res["yolo_track_ms"], cpu_res["hungarian_ms"],
                cpu_res["debounce_ms"], cpu_res["render_jpeg_ms"]]

    if cuda_avail and "gpu_res" in locals():
        gpu_vals = [gpu_res["decode_ms"], gpu_res["yolo_track_ms"], gpu_res["hungarian_ms"],
                    gpu_res["debounce_ms"], gpu_res["render_jpeg_ms"]]
        x = np.arange(len(stages))
        width = 0.35

        plt.figure(figsize=(8.5, 4.8))
        bars1 = plt.bar(x - width/2, cpu_vals, width, label=f"CPU (Total: {cpu_res['total_latency_ms']:.1f}ms | {cpu_res['throughput_fps']:.1f} FPS)", color="#94a3b8", edgecolor="#475569")
        bars2 = plt.bar(x + width/2, gpu_vals, width, label=f"RTX 3050 GPU (Total: {gpu_res['total_latency_ms']:.1f}ms | {gpu_res['throughput_fps']:.1f} FPS)", color="#2563eb", edgecolor="#1d4ed8")

        plt.title("Pipeline Stage Latency: CPU vs. NVIDIA RTX 3050 Laptop GPU (ms)", fontsize=11, fontweight="bold")
        plt.ylabel("Execution Time (ms)", fontsize=10)
        plt.xticks(x, stages, fontsize=10)
        plt.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1")
        plt.grid(axis="y", linestyle="--", alpha=0.5)

        for b in list(bars1) + list(bars2):
            h = b.get_height()
            if h > 0:
                plt.text(b.get_x() + b.get_width() / 2.0, h + 0.8, f"{h:.2f}" if h < 1 else f"{h:.1f}",
                         ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        comp_path = output_dir / "latency_comparison.png"
        plt.savefig(comp_path, dpi=300)
        plt.close()
        logging.info("Saved side-by-side latency comparison plot to %s", comp_path)
    else:
        plt.figure(figsize=(7, 4.5))
        bars = plt.bar(stages, cpu_vals, color="#3b82f6", edgecolor="#1d4ed8")
        plt.title(f"Per-Stage Latency Breakdown (CPU: {cpu_res['total_latency_ms']:.1f} ms | {cpu_res['throughput_fps']:.1f} FPS)")
        plt.ylabel("Execution Time (milliseconds)")
        for b in bars:
            h = b.get_height()
            plt.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=9)
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        plt.tight_layout()
        plot_path = output_dir / "latency_breakdown_cpu.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()
        logging.info("Saved latency plot to %s", plot_path)

    print("\n" + "=" * 75)
    print("STAGE-BY-STAGE LATENCY & THROUGHPUT BREAKDOWN")
    print("=" * 75)
    print(df.to_string(index=False))
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    run_latency_benchmark(args.model)
