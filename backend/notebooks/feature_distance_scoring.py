import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results" / "cnn_feature_vectors.csv")   # adjust path if saved elsewhere
cols = [c for c in df.columns if c.startswith("feature_")]

adapt = df[df["group"] == "Paderborn healthy adaptation"][cols].values
htest = df[df["group"] == "Paderborn healthy test"][cols].values
ftest = df[df["group"] == "Paderborn faulty test"][cols].values

# Score 1: Mahalanobis distance from the healthy adaptation features
lw = LedoitWolf().fit(adapt)
maha = lambda X: lw.mahalanobis(X)

# Score 2: plain Euclidean distance from the healthy mean (simple baseline)
mu = adapt.mean(axis=0)
euc = lambda X: np.linalg.norm(X - mu, axis=1)

y = np.r_[np.zeros(len(htest)), np.ones(len(ftest))]

for name, f in [("Mahalanobis", maha), ("Euclidean", euc)]:
    s_h, s_f = f(htest), f(ftest)
    auc = roc_auc_score(y, np.r_[s_h, s_f])
    thr = np.percentile(f(adapt), 99)          # threshold from healthy adaptation data only
    far = (s_h > thr).mean()                   # false alarm rate on healthy test
    det = (s_f > thr).mean()                   # fault detection rate
    print(f"{name:12s} AUC={auc:.3f}  threshold={thr:.3f}  "
          f"false alarm={far:.1%}  detection={det:.1%}")