
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Load final target-adapted results
file_path = "results/target_adapted_threshold_window_results.csv"
df = pd.read_csv(file_path)

print("COLUMNS:")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(df.head())

# Identify actual and predicted label columns
actual_candidates = ["true_label", "actual_label", "label", "y_true"]
predicted_candidates = ["predicted_label", "prediction", "y_pred"]

actual_col = next(
    (c for c in actual_candidates if c in df.columns), None
)
predicted_col = next(
    (c for c in predicted_candidates if c in df.columns), None
)

if actual_col is None or predicted_col is None:
    raise ValueError(
        "Could not identify label columns. "
        "Check the printed column names."
    )

y_true = df[actual_col]
y_pred = df[predicted_col]

# Calculate confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Healthy", "Faulty"],
        zero_division=0
    )
)

# Save visualization
os.makedirs("results/figures", exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Faulty"]
)

display.plot(values_format="d")
plt.title("Final Target-Adapted Fault Detection")
plt.tight_layout()

output_path = "results/figures/07_final_confusion_matrix.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nSaved:", output_path)
