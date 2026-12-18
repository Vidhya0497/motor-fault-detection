
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
RESULTS_DIR = "results"
FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(FIGURE_DIR, exist_ok=True)

# Load existing experiment results
comparison = pd.read_csv(
    os.path.join(RESULTS_DIR, "final_model_comparison.csv")
)

sensitivity = pd.read_csv(
    os.path.join(RESULTS_DIR, "threshold_sensitivity_runs.csv")
)

robustness = pd.read_csv(
    os.path.join(RESULTS_DIR, "adaptation_robustness_runs.csv")
)


def save_plot(filename):
    path = os.path.join(FIGURE_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


# --------------------------------------------------
# PLOT 1: Window accuracy comparison
# --------------------------------------------------

plt.figure(figsize=(12, 6))

plt.bar(
    comparison["method"],
    comparison["window_accuracy"] * 100
)

plt.ylabel("Window Accuracy (%)")
plt.title("Comparison of Cross-Domain Fault Detection Methods")
plt.xticks(rotation=25, ha="right")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)

save_plot("01_window_accuracy_comparison.png")


# --------------------------------------------------
# PLOT 2: Balanced accuracy comparison
# --------------------------------------------------

plt.figure(figsize=(12, 6))

plt.bar(
    comparison["method"],
    comparison["balanced_accuracy"] * 100
)

plt.ylabel("Balanced Accuracy (%)")
plt.title("Balanced Accuracy Across Detection Methods")
plt.xticks(rotation=25, ha="right")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)

save_plot("02_balanced_accuracy_comparison.png")


# --------------------------------------------------
# PLOT 3: Healthy false alarm rate comparison
# --------------------------------------------------

plt.figure(figsize=(12, 6))

plt.bar(
    comparison["method"],
    comparison["healthy_false_alarm_rate"] * 100
)

plt.ylabel("Healthy False Alarm Rate (%)")
plt.title("False Alarm Rate Across Detection Methods")
plt.xticks(rotation=25, ha="right")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)

save_plot("03_false_alarm_comparison.png")


# --------------------------------------------------
# PLOT 4: Threshold percentile vs accuracy
# --------------------------------------------------

summary = (
    sensitivity.groupby("percentile")
    .agg(
        mean_accuracy=("window_accuracy", "mean"),
        std_accuracy=("window_accuracy", "std")
    )
    .reset_index()
)

plt.figure(figsize=(8, 5))

plt.errorbar(
    summary["percentile"],
    summary["mean_accuracy"] * 100,
    yerr=summary["std_accuracy"] * 100,
    marker="o",
    capsize=5
)

plt.xlabel("Threshold Percentile")
plt.ylabel("Mean Window Accuracy (%)")
plt.title("Threshold Sensitivity: Accuracy")
plt.xticks(summary["percentile"])
plt.grid(alpha=0.3)

save_plot("04_threshold_accuracy.png")


# --------------------------------------------------
# PLOT 5: Threshold percentile vs false alarm rate
# --------------------------------------------------

far_summary = (
    sensitivity.groupby("percentile")
    .agg(
        mean_far=("healthy_false_alarm_rate", "mean"),
        std_far=("healthy_false_alarm_rate", "std")
    )
    .reset_index()
)

plt.figure(figsize=(8, 5))

plt.errorbar(
    far_summary["percentile"],
    far_summary["mean_far"] * 100,
    yerr=far_summary["std_far"] * 100,
    marker="o",
    capsize=5
)

plt.xlabel("Threshold Percentile")
plt.ylabel("Mean Healthy False Alarm Rate (%)")
plt.title("Threshold Sensitivity: Healthy False Alarms")
plt.xticks(far_summary["percentile"])
plt.grid(alpha=0.3)

save_plot("05_threshold_false_alarm.png")


# --------------------------------------------------
# PLOT 6: Robustness across 10 random runs
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    robustness["run"],
    robustness["window_accuracy"] * 100,
    marker="o",
    label="Window accuracy"
)

plt.plot(
    robustness["run"],
    robustness["balanced_accuracy"] * 100,
    marker="s",
    label="Balanced accuracy"
)

plt.xlabel("Experiment Run")
plt.ylabel("Performance (%)")
plt.title("Stability Across 10 Target Calibration Runs")
plt.ylim(0, 105)
plt.legend()
plt.grid(alpha=0.3)

save_plot("06_robustness_across_runs.png")


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\nFINAL PLOTTING COMPLETED")
print("=" * 55)

print("Number of model comparison methods:", len(comparison))
print("Threshold percentiles:", sorted(sensitivity["percentile"].unique()))
print("Robustness runs:", len(robustness))

print("\nAll figures saved in:")
print(FIGURE_DIR)
