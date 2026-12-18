
from pathlib import Path
import time
import numpy as np
import torch

from predict_vibration import (
    load_detector,
    calculate_anomaly_scores
)

PROJECT = Path(__file__).resolve().parents[1]

BUNDLE_PATH = (
    PROJECT / "data" / "models"
    / "paderborn_deployment_bundle.pth"
)

OUTPUT_PATH = (
    PROJECT / "results"
    / "deployment_model_benchmark.txt"
)

torch.set_num_threads(1)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

detector = load_detector()

model = detector["model"]
model.eval()

# --------------------------------------------------
# MODEL SIZE
# --------------------------------------------------

bundle_size_bytes = BUNDLE_PATH.stat().st_size
bundle_size_mb = bundle_size_bytes / (1024 * 1024)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

# --------------------------------------------------
# PREPARE ONE NORMALIZED WINDOW
# --------------------------------------------------

rng = np.random.default_rng(42)

window = rng.normal(
    0,
    1,
    size=2048
).astype(np.float32)

batch = torch.tensor(
    window
).reshape(1, 1, 2048)

# --------------------------------------------------
# WARMUP
# --------------------------------------------------

print("\nWarming up model...")

with torch.no_grad():

    for _ in range(30):
        features = model.features(batch).flatten(1)

# --------------------------------------------------
# BENCHMARK CNN FEATURE EXTRACTION
# --------------------------------------------------

print("Benchmarking single-window inference...")

iterations = 200
times_ms = []

with torch.no_grad():

    for _ in range(iterations):

        start = time.perf_counter()

        features = model.features(
            batch
        ).flatten(1)

        elapsed = time.perf_counter() - start

        times_ms.append(elapsed * 1000)

times_ms = np.asarray(times_ms)

# --------------------------------------------------
# BENCHMARK ANOMALY SCORING
# --------------------------------------------------

feature_array = features.cpu().numpy()

score_times_ms = []

for _ in range(iterations):

    start = time.perf_counter()

    scores = calculate_anomaly_scores(
        feature_array,
        detector["healthy_mean"],
        detector["precision"]
    )

    elapsed = time.perf_counter() - start

    score_times_ms.append(elapsed * 1000)

score_times_ms = np.asarray(score_times_ms)

# --------------------------------------------------
# COMBINED SINGLE-WINDOW LATENCY
# --------------------------------------------------

combined_times_ms = times_ms + score_times_ms

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results = f"""
DEPLOYMENT MODEL BENCHMARK
========================================

Device: CPU
Benchmark iterations: {iterations}

MODEL SIZE
----------------------------------------
Bundle size: {bundle_size_mb:.4f} MB
Bundle size: {bundle_size_bytes:,} bytes

CNN PARAMETERS
----------------------------------------
Total parameters: {parameter_count:,}
Trainable parameters: {trainable_parameters:,}

SINGLE-WINDOW CNN INFERENCE
----------------------------------------
Mean: {np.mean(times_ms):.4f} ms
Median: {np.median(times_ms):.4f} ms
95th percentile: {np.percentile(times_ms, 95):.4f} ms

ANOMALY SCORING
----------------------------------------
Mean: {np.mean(score_times_ms):.4f} ms
Median: {np.median(score_times_ms):.4f} ms

COMBINED FEATURE + SCORING LATENCY
----------------------------------------
Mean: {np.mean(combined_times_ms):.4f} ms
Median: {np.median(combined_times_ms):.4f} ms
95th percentile: {np.percentile(combined_times_ms, 95):.4f} ms

========================================
BENCHMARK COMPLETED
"""

print(results)

OUTPUT_PATH.write_text(
    results,
    encoding="utf-8"
)

print("Saved benchmark:", OUTPUT_PATH)
