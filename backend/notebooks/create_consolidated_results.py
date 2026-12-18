
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def get_value(row, *names, default=None):
    """Return the first available value from a row."""
    for name in names:
        if name in row.index and pd.notna(row[name]):
            return row[name]
    return default


def mean_value(data, *names):
    """Calculate the mean of the first available numeric column."""
    for name in names:
        if name in data.columns:
            values = pd.to_numeric(data[name], errors="coerce")
            if values.notna().any():
                return values.mean()
    return None


def mfpt_mean(metrics, *names):
    """Get a mean value from the MFPT metric-summary file."""
    for name in names:
        key = name.lower()
        if key in metrics:
            return metrics[key]
    return None


# ---------------------------------------------------------
# LOAD EXPERIMENT RESULTS
# ---------------------------------------------------------

comparison = pd.read_csv(
    RESULTS / "final_model_comparison.csv"
)

operating = pd.read_csv(
    RESULTS / "operating_condition_summary.csv"
)

mfpt_external = pd.read_csv(
    RESULTS / "mfpt_external_summary.csv"
)

n09_self = pd.read_csv(
    RESULTS / "n09_self_adapted_summary.csv"
)

n09_runs = pd.read_csv(
    RESULTS / "n09_self_adapted_robustness_runs.csv"
)

mfpt_self_summary = pd.read_csv(
    RESULTS / "mfpt_self_adapted_summary.csv"
)

rows = []


def add_row(
    dataset,
    evaluation,
    condition,
    method,
    threshold,
    window_accuracy,
    balanced_accuracy,
    healthy_recall,
    fault_recall,
    healthy_far,
    macro_f1,
    roc_auc,
    recording_accuracy,
    recording_balanced_accuracy
):
    rows.append({
        "dataset": dataset,
        "evaluation": evaluation,
        "operating_condition": condition,
        "method": method,
        "threshold": threshold,
        "window_accuracy": window_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "healthy_recall": healthy_recall,
        "fault_recall": fault_recall,
        "healthy_false_alarm_rate": healthy_far,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "recording_accuracy": recording_accuracy,
        "recording_balanced_accuracy": recording_balanced_accuracy,
    })


# ---------------------------------------------------------
# 1. PADERBORN TARGET-ADAPTED EVALUATION
# ---------------------------------------------------------

target = comparison[
    comparison["method"]
    == "Healthy reference - target-adapted calibration"
]

if len(target) != 1:
    raise ValueError(
        "Could not find exactly one Paderborn target-adapted result."
    )

r = target.iloc[0]

add_row(
    "Paderborn",
    "Target-adapted held-out evaluation",
    "Combined",
    r["method"],
    155.2152557373047,
    r["window_accuracy"],
    r["balanced_accuracy"],
    r["healthy_recall"],
    r["faulty_recall"],
    r["healthy_false_alarm_rate"],
    r["macro_f1"],
    r["roc_auc"],
    r["recording_accuracy"],
    r["recording_balanced_accuracy"]
)


# ---------------------------------------------------------
# 2. PADERBORN OPERATING-CONDITION EVALUATION
# ---------------------------------------------------------

for _, r in operating.iterrows():

    add_row(
        "Paderborn",
        "Held-out operating-condition evaluation",
        r["heldout_condition"],
        "Healthy reference with condition-specific calibration",
        r["threshold"],
        r["accuracy"],
        r["balanced_accuracy"],
        1 - r["healthy_far"],
        r["fault_recall"],
        r["healthy_far"],
        r["macro_f1"],
        r["roc_auc"],
        r["recording_accuracy"],
        r["recording_balanced_accuracy"]
    )


# ---------------------------------------------------------
# 3. N09 SELF-ADAPTED SINGLE-SPLIT EVALUATION
# ---------------------------------------------------------

if len(n09_self) != 1:
    raise ValueError(
        "Expected exactly one row in n09_self_adapted_summary.csv."
    )

r = n09_self.iloc[0]

add_row(
    "Paderborn",
    "N09 self-adapted single-split evaluation",
    get_value(r, "operating_condition", default="N09_M07_F10"),
    "Frozen CWRU CNN with N09-specific healthy reference",
    get_value(r, "threshold"),
    get_value(r, "window_accuracy"),
    get_value(r, "window_balanced_accuracy"),
    get_value(r, "window_healthy_recall"),
    get_value(r, "window_fault_recall"),
    get_value(r, "window_healthy_far"),
    get_value(r, "window_macro_f1"),
    get_value(r, "window_roc_auc"),
    get_value(r, "recording_accuracy"),
    get_value(r, "recording_balanced_accuracy")
)


# ---------------------------------------------------------
# 4. N09 SELF-ADAPTED 10-SEED ROBUSTNESS
# ---------------------------------------------------------

if len(n09_runs) != 10:
    raise ValueError(
        f"Expected 10 N09 robustness runs, found {len(n09_runs)}."
    )

add_row(
    "Paderborn",
    "N09 self-adapted 10-seed robustness (mean)",
    "N09_M07_F10",
    "Frozen CWRU CNN with N09-specific reference (10-seed mean)",
    mean_value(n09_runs, "threshold"),
    mean_value(n09_runs, "window_accuracy"),
    mean_value(n09_runs, "window_balanced_accuracy"),
    mean_value(n09_runs, "window_healthy_recall"),
    mean_value(n09_runs, "window_fault_recall"),
    mean_value(n09_runs, "window_healthy_far"),
    mean_value(n09_runs, "window_macro_f1"),
    mean_value(n09_runs, "window_roc_auc"),
    mean_value(n09_runs, "recording_accuracy"),
    mean_value(n09_runs, "recording_balanced_accuracy")
)


# ---------------------------------------------------------
# 5. MFPT FROZEN-REFERENCE EXTERNAL EVALUATION
# ---------------------------------------------------------

if len(mfpt_external) != 1:
    raise ValueError(
        "Expected exactly one overall MFPT external summary row."
    )

r = mfpt_external.iloc[0]

add_row(
    "MFPT",
    "External cross-rig evaluation",
    "Multiple conditions",
    r["model"] + " with frozen Paderborn reference",
    r["fixed_threshold"],
    r["window_accuracy"],
    r["balanced_accuracy"],
    r["healthy_recall"],
    r["fault_recall"],
    r["healthy_false_alarm_rate"],
    r["macro_f1"],
    r["roc_auc"],
    r["recording_accuracy"],
    r["recording_balanced_accuracy"]
)


# ---------------------------------------------------------
# 6. MFPT SELF-ADAPTED THREE-FOLD EVALUATION
# ---------------------------------------------------------

if not {"metric", "mean"}.issubset(mfpt_self_summary.columns):
    raise ValueError(
        "Unexpected format in mfpt_self_adapted_summary.csv."
    )

mfpt_metrics = {}

for _, r in mfpt_self_summary.iterrows():
    mfpt_metrics[str(r["metric"]).strip().lower()] = r["mean"]

add_row(
    "MFPT",
    "Self-adapted three-fold evaluation (mean)",
    "Multiple conditions",
    "Frozen CWRU CNN with MFPT-specific healthy reference",
    mfpt_mean(mfpt_metrics, "threshold"),
    mfpt_mean(mfpt_metrics, "window_accuracy"),
    mfpt_mean(mfpt_metrics, "window_balanced_accuracy", "balanced_accuracy"),
    mfpt_mean(mfpt_metrics, "window_healthy_recall", "healthy_recall"),
    mfpt_mean(mfpt_metrics, "window_fault_recall", "fault_recall"),
    mfpt_mean(mfpt_metrics, "window_healthy_far", "healthy_far"),
    mfpt_mean(mfpt_metrics, "window_macro_f1", "macro_f1"),
    mfpt_mean(mfpt_metrics, "window_roc_auc", "roc_auc"),
    mfpt_mean(mfpt_metrics, "recording_accuracy"),
    mfpt_mean(mfpt_metrics, "recording_balanced_accuracy")
)


# ---------------------------------------------------------
# SAVE CONSOLIDATED RESULTS
# ---------------------------------------------------------

final = pd.DataFrame(rows)

output_file = RESULTS / "consolidated_results.csv"

final.to_csv(output_file, index=False)


# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)

print("\nCONSOLIDATED EXPERIMENT RESULTS")
print("=" * 120)

print(final.round(4).to_string(index=False))


print("\nRESULT COUNTS BY DATASET")
print("=" * 60)

print(final["dataset"].value_counts())


print("\nPADERBORN OPERATING-CONDITION CHECK")
print("=" * 60)

condition_rows = final[
    final["evaluation"] == "Held-out operating-condition evaluation"
]

print("Conditions evaluated:", len(condition_rows))

print(
    "Conditions with 100% fault recall:",
    int((condition_rows["fault_recall"] == 1.0).sum()),
    "out of",
    len(condition_rows)
)


print("\nN09 SELF-ADAPTATION CHECK")
print("=" * 60)

n09_rows = final[
    final["operating_condition"] == "N09_M07_F10"
]

print(
    n09_rows[
        [
            "evaluation",
            "window_accuracy",
            "balanced_accuracy",
            "fault_recall",
            "healthy_false_alarm_rate"
        ]
    ].round(4).to_string(index=False)
)


print("\nMFPT COMPARISON")
print("=" * 60)

mfpt_rows = final[final["dataset"] == "MFPT"]

print(
    mfpt_rows[
        [
            "evaluation",
            "window_accuracy",
            "balanced_accuracy",
            "healthy_false_alarm_rate",
            "fault_recall"
        ]
    ].round(4).to_string(index=False)
)


print("\nSAVED CONSOLIDATED RESULTS:")
print(output_file)

print("\nCONSOLIDATION COMPLETED")
