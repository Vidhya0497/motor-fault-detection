
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

# Load original CNN comparison
cnn = pd.read_csv(
    RESULTS / "unseen_bearing_model_comparison.csv"
)

# Load original healthy-reference evaluation
healthy = pd.read_csv(
    RESULTS / "unseen_healthy_reference_summary.csv"
)

# Load target-adapted threshold evaluation
adapted = pd.read_csv(
    RESULTS / "target_adapted_threshold_summary.csv"
)

rows = []

# Three CNN approaches
for _, r in cnn.iterrows():

    rows.append({
        "method": r["model"],
        "window_accuracy": r["window_accuracy"],
        "balanced_accuracy": r["window_balanced_accuracy"],
        "healthy_recall": r["healthy_recall"],
        "faulty_recall": r["faulty_recall"],
        "healthy_false_alarm_rate": r[
            "healthy_window_false_alarm_rate"
        ],
        "macro_f1": r["macro_f1"],
        "roc_auc": None,
        "recording_accuracy": r["recording_accuracy"],
        "recording_balanced_accuracy": r[
            "recording_balanced_accuracy"
        ]
    })

# K002-only healthy reference
r = healthy.iloc[0]

rows.append({
    "method": "Healthy reference - K002 calibration",
    "window_accuracy": r["window_accuracy"],
    "balanced_accuracy": r["balanced_accuracy"],
    "healthy_recall": r["healthy_recall"],
    "faulty_recall": r["faulty_recall"],
    "healthy_false_alarm_rate": r["healthy_false_alarm_rate"],
    "macro_f1": r["macro_f1"],
    "roc_auc": r["roc_auc"],
    "recording_accuracy": r["recording_accuracy"],
    "recording_balanced_accuracy": r[
        "recording_balanced_accuracy"
    ]
})

# K002 + K003 target-domain calibration
r = adapted.iloc[0]

rows.append({
    "method": "Healthy reference - target-adapted calibration",
    "window_accuracy": r["window_accuracy"],
    "balanced_accuracy": r["balanced_accuracy"],
    "healthy_recall": r["healthy_recall"],
    "faulty_recall": r["faulty_recall"],
    "healthy_false_alarm_rate": r["healthy_false_alarm_rate"],
    "macro_f1": r["macro_f1"],
    "roc_auc": r["roc_auc"],
    "recording_accuracy": r["recording_accuracy"],
    "recording_balanced_accuracy": r[
        "recording_balanced_accuracy"
    ]
})

comparison = pd.DataFrame(rows)

output = RESULTS / "final_model_comparison.csv"

comparison.to_csv(output, index=False)

print("\nFINAL MODEL COMPARISON")
print("=" * 100)

print(comparison.round(4).to_string(index=False))

print("\nSaved:", output)
print("\nFINAL COMPARISON COMPLETED")
