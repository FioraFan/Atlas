#!/usr/bin/env python3
"""
Merge K-Q CSVs, add time features, and train a SimpleRouter to
distinguish baseline (0) vs blizzard (1) from macroscopic features.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

# ── 1. Load & merge ──────────────────────────────────────────────
baseline = pd.read_csv(os.path.join(OUTPUT_DIR, "baseline_kq.csv"))
baseline["label"] = 0

blizzard = pd.read_csv(os.path.join(OUTPUT_DIR, "blizzard_kq.csv"))
blizzard["label"] = 1

df = pd.concat([baseline, blizzard], ignore_index=True)

# ── 2. Time features ─────────────────────────────────────────────
seconds_in_day = 86400
t = df["time_bin_start"].values
df["hour_sin"] = np.sin(2 * np.pi * t / seconds_in_day)
df["hour_cos"] = np.cos(2 * np.pi * t / seconds_in_day)

# ── 3. Feature matrix ────────────────────────────────────────────
feature_cols = ["K", "Q", "hour_sin", "hour_cos"]
X = df[feature_cols].values
y = df["label"].values

# Normalize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.15, random_state=42, stratify=y
)

# ── 4. SimpleRouter (small MLP) ──────────────────────────────────
class SimpleRouter:
    def __init__(self, input_dim, hidden=16):
        rng = np.random.RandomState(42)
        self.W1 = rng.randn(input_dim, hidden) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = rng.randn(hidden, 1) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(1)

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return self._sigmoid(self.z2)

    def train(self, X, y, lr=0.01, epochs=2000):
        y = y.reshape(-1, 1)
        for e in range(epochs):
            prob = self.forward(X)
            loss = -np.mean(y * np.log(prob + 1e-8) + (1 - y) * np.log(1 - prob + 1e-8))

            dz2 = prob - y
            dW2 = self.a1.T @ dz2 / X.shape[0]
            db2 = np.mean(dz2, axis=0)
            da1 = dz2 @ self.W2.T
            dz1 = da1 * (1 - self.a1 ** 2)
            dW1 = X.T @ dz1 / X.shape[0]
            db1 = np.mean(dz1, axis=0)

            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

            if e % 500 == 0:
                print(f"  epoch {e:4d}  loss={loss:.4f}")

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int).ravel()


# ── 5. Train & evaluate ──────────────────────────────────────────
print("Training SimpleRouter...")
model = SimpleRouter(input_dim=len(feature_cols), hidden=32)
model.train(X_train, y_train, lr=0.01, epochs=8000)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=["baseline", "blizzard"]))

# ── 6. Feature importance (simple permutation) ───────────────────
print("Feature importance (drop-one accuracy drop):")
base_acc = accuracy_score(y_test, model.predict(X_test))
for i, col in enumerate(feature_cols):
    X_test_perm = X_test.copy()
    np.random.shuffle(X_test_perm[:, i])
    perm_acc = accuracy_score(y_test, model.predict(X_test_perm))
    print(f"  {col:12s}: Δ = {base_acc - perm_acc:.4f}")

# ── 7. Save merged dataset ───────────────────────────────────────
merged_path = os.path.join(OUTPUT_DIR, "merged_kq.csv")
df.to_csv(merged_path, index=False)
print(f"\nMerged dataset saved to {merged_path}")
