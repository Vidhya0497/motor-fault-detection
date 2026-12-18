
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/combined/processed/combined_windows.npz"
SPLIT_PATH = ROOT / "data/combined/processed/window_splits.csv"
MODEL_PATH = ROOT / "models/cwru_source_model.pth"

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

# ============================================================
# 2. CNN ARCHITECTURE
# ============================================================

class BearingCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    def extract_features(self, x):
        return self.features(x).flatten(1)


# ============================================================
# 3. LOAD ORIGINAL CWRU MODEL
# ============================================================

print("\nCNN FEATURE SPACE ANALYSIS")
print("=" * 65)

model = BearingCNN().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state = checkpoint["model_state_dict"]
else:
    state = checkpoint

model.load_state_dict(state)
model.eval()

print("Original CWRU model loaded successfully.")


# ============================================================
# 4. LOAD SIGNALS AND METADATA
# ============================================================

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(SPLIT_PATH)

if len(X) != len(metadata):
    raise ValueError(
        f"Signal count ({len(X)}) does not match "
        f"metadata count ({len(metadata)})."
    )

required_columns = [
    "window_id",
    "recording_id",
    "domain",
    "condition",
    "label",
    "split"
]

missing = [
    col for col in required_columns
    if col not in metadata.columns
]

if missing:
    raise ValueError(f"Missing metadata columns: {missing}")

print("Total windows:", len(X))


# ============================================================
# 5. SELECT EXPERIMENTAL GROUPS
# ============================================================

groups = {
    "CWRU source train":
        (metadata["domain"] == "cwru") &
        (metadata["split"] == "source_train"),

    "Paderborn healthy adaptation":
        (metadata["domain"] == "paderborn") &
        (metadata["split"] == "target_adaptation"),

    "Paderborn healthy test":
        (metadata["domain"] == "paderborn") &
        (metadata["split"] == "target_test") &
        (metadata["label"] == 0),

    "Paderborn faulty test":
        (metadata["domain"] == "paderborn") &
        (metadata["split"] == "target_test") &
        (metadata["label"] == 1)
}

# Combine selected masks
selected_mask = np.zeros(len(metadata), dtype=bool)

for mask in groups.values():
    selected_mask |= mask.to_numpy()

selected_indices = np.where(selected_mask)[0]

print("\nSelected windows:", len(selected_indices))


# ============================================================
# 6. EXTRACT FEATURES IN ORIGINAL WINDOW ORDER
# ============================================================

print("\nExtracting CNN features...")

all_features = []

with torch.no_grad():

    for start in range(0, len(selected_indices), 256):

        batch_indices = selected_indices[start:start + 256]

        batch = torch.tensor(
            X[batch_indices],
            dtype=torch.float32
        ).unsqueeze(1)

        batch_features = model.extract_features(batch)

        all_features.append(batch_features.cpu().numpy())

features = np.concatenate(all_features, axis=0)

print("Feature matrix shape:", features.shape)


# ============================================================
# 7. CREATE FEATURE TABLE WITH MATCHING METADATA
# ============================================================

feature_columns = [
    f"feature_{i}" for i in range(features.shape[1])
]

feature_df = pd.DataFrame(
    features,
    columns=feature_columns
)

# Preserve the exact metadata row for every extracted feature
selected_metadata = (
    metadata.iloc[selected_indices]
    .reset_index(drop=True)
)

feature_df = pd.concat(
    [
        selected_metadata[
            required_columns
        ],
        feature_df
    ],
    axis=1
)

# Add descriptive group names
feature_df["group"] = "Other"

for group_name, mask in groups.items():

    group_indices = np.where(
        mask.to_numpy()[selected_indices]
    )[0]

    feature_df.loc[group_indices, "group"] = group_name

# Save complete feature table
feature_path = OUTPUT_DIR / "cnn_feature_vectors.csv"

feature_df.to_csv(
    feature_path,
    index=False
)

print("\nFeature vectors and metadata saved.")
print("File:", feature_path)


# ============================================================
# 8. VERIFY METADATA ALIGNMENT
# ============================================================

if not np.array_equal(
    feature_df["window_id"].to_numpy(),
    selected_metadata["window_id"].to_numpy()
):
    raise ValueError("Window ID alignment check failed.")

print("Window ID alignment: PASSED")

print("\nGROUP COUNTS")
print(feature_df["group"].value_counts().to_string())


# ============================================================
# 9. PCA VISUALIZATION
# ============================================================

scaler = StandardScaler()

features_scaled = scaler.fit_transform(features)

pca = PCA(n_components=2)

features_2d = pca.fit_transform(features_scaled)

print("\nPCA explained variance:")
print(pca.explained_variance_ratio_)

print(
    "Total explained variance:",
    pca.explained_variance_ratio_.sum()
)

plt.figure(figsize=(11, 8))

for group_name in groups.keys():

    mask = feature_df["group"].to_numpy() == group_name

    plt.scatter(
        features_2d[mask, 0],
        features_2d[mask, 1],
        alpha=0.35,
        s=12,
        label=group_name
    )

plt.title("CNN Feature Space: CWRU and Paderborn")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cnn_feature_space_pca.png",
    dpi=200
)

plt.close()


# ============================================================
# 10. FEATURE DISTRIBUTION SUMMARY
# ============================================================

print("\nFEATURE MEAN BY GROUP")
print("=" * 65)

summary = feature_df.groupby("group")[
    feature_columns
].mean()

print(summary.iloc[:, :10].round(4).to_string())

summary.to_csv(
    OUTPUT_DIR / "cnn_feature_group_summary.csv"
)


# ============================================================
# 11. FINAL STATUS
# ============================================================

print("\nGenerated files:")
print("1. results/cnn_feature_vectors.csv")
print("2. results/cnn_feature_space_pca.png")
print("3. results/cnn_feature_group_summary.csv")

print("\nCNN FEATURE SPACE ANALYSIS COMPLETED.")
