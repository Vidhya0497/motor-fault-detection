
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score
)

# Load recording-level results
df = pd.read_csv(
    "results/target_adapted_threshold_recording_results.csv"
)

y_true = df["label"]
y_pred = df["predicted_label"]

# Calculate confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nRECORDING-LEVEL CONFUSION MATRIX")
print("=" * 50)
print(cm)

print("\nRECORDING-LEVEL CLASSIFICATION REPORT")
print("=" * 50)

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Healthy", "Faulty"],
        zero_division=0
    )
)

print("Recording-level accuracy:",
      round(accuracy_score(y_true, y_pred), 4))

print("Recording-level balanced accuracy:",
      round(balanced_accuracy_score(y_true, y_pred), 4))

print("\nRECORDING COUNTS BY CONDITION")
print(df.groupby(["condition", "label"]).size())

# Plot confusion matrix
os.makedirs("results/figures", exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Faulty"]
)

display.plot(values_format="d")

plt.title("Recording-Level Fault Detection")
plt.tight_layout()

output_path = (
    "results/figures/08_recording_confusion_matrix.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved:", output_path)
