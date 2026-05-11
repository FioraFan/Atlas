#!/usr/bin/env python3
"""
Fit cubic MFD curves Q = aK³ + bK² + cK to baseline and blizzard clusters.
Compute critical points and plot comparison (traditional vs Atlas).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

# ── 1. Load ──────────────────────────────────────────────────────
merged = pd.read_csv(os.path.join(OUTPUT_DIR, "merged_kq.csv"))
baseline = merged[merged["label"] == 0]
blizzard = merged[merged["label"] == 1]

K_A = baseline["K"].values
Q_A = baseline["Q"].values
K_B = blizzard["K"].values
Q_B = blizzard["Q"].values
K_all = merged["K"].values
Q_all = merged["Q"].values


# ── 2. Constrained cubic fit ─────────────────────────────────────
def fit_cubic_constrained(K, Q):
    """
    Fit Q = a*K³ + b*K² + c*K  with constraints:
      a < -epsilon  (curve opens downward — flow drops at high density)
      c >  epsilon  (free-flow speed positive)
    Uses scipy.optimize.minimize with bound constraints.
    Falls back to quadratic if cubic can't converge.
    """
    # Initial guess: quadratic fit's b, c scaled to cubic
    X_quad = np.column_stack([K**2, K])
    bc_init, _, _, _ = np.linalg.lstsq(X_quad, Q, rcond=None)
    a0 = -1e-3
    b0, c0 = bc_init[0], bc_init[1]
    if c0 <= 1e-6:
        c0 = 1.0  # fallback if quadratic gives bad c

    def mse(params):
        a, b, c = params
        pred = a * K**3 + b * K**2 + c * K
        return np.mean((Q - pred) ** 2)

    bounds = [(-np.inf, -1e-6), (None, None), (1e-6, None)]
    res = minimize(mse, x0=[a0, b0, c0], bounds=bounds, method="L-BFGS-B")

    if not res.success:
        print(f"    WARNING: constrained fit did not converge ({res.message}), using quadratic fallback")
        a = -1e-6
        b, c = bc_init
        if c <= 0:
            c = 1e-6
        # adjust b so discriminant > 0
        disc = 4 * b**2 - 12 * a * c
        if disc <= 0:
            b = np.sqrt(3 * a * c + 1e-4) if b >= 0 else -np.sqrt(3 * a * c + 1e-4)
        return a, b, c

    a, b, c = res.x
    # Verify discriminant > 0
    disc = 4 * b**2 - 12 * a * c
    if disc <= 1e-8:
        # nudge b outward slightly
        b = np.sign(b) * np.sqrt(3 * a * c + 1e-4) if abs(b) > 0 else np.sqrt(3 * a * c + 1e-4)
    return a, b, c


# ── 3. Critical point ────────────────────────────────────────────
def critical_point(a, b, c):
    """dQ/dK = 3aK² + 2bK + c = 0 → Kc (positive root), Qmax"""
    disc = 4 * b**2 - 12 * a * c
    Kc = (-2 * b - np.sqrt(max(disc, 0))) / (6 * a)  # a < 0
    Qmax = a * Kc**3 + b * Kc**2 + c * Kc
    return Kc, Qmax


# ── 4. Fit all scenarios ─────────────────────────────────────────
print("Constrained cubic fits (a < 0, c > 0):")
a_A, b_A, c_A = fit_cubic_constrained(K_A, Q_A)
print(f"  Baseline:  a={a_A:.6f}  b={b_A:.6f}  c={c_A:.6f}")

a_B, b_B, c_B = fit_cubic_constrained(K_B, Q_B)
print(f"  Blizzard:  a={a_B:.6f}  b={b_B:.6f}  c={c_B:.6f}")

a_all, b_all, c_all = fit_cubic_constrained(K_all, Q_all)
print(f"  Combined:  a={a_all:.6f}  b={b_all:.6f}  c={c_all:.6f}")

Kc_A, Qmax_A = critical_point(a_A, b_A, c_A)
Kc_B, Qmax_B = critical_point(a_B, b_B, c_B)
Kc_all, Qmax_all = critical_point(a_all, b_all, c_all)

print("\nCritical points:")
print(f"  Baseline:  Kc = {Kc_A:.4f}  Qmax = {Qmax_A:.4f}")
print(f"  Blizzard:  Kc = {Kc_B:.4f}  Qmax = {Qmax_B:.4f}")
print(f"  Combined:  Kc = {Kc_all:.4f}  Qmax = {Qmax_all:.4f}")
print(f"\n  ΔKc   = {abs(Kc_A - Kc_B) / max(Kc_A, 1e-9) * 100:.1f}%")
print(f"  ΔQmax = {abs(Qmax_A - Qmax_B) / max(Qmax_A, 1e-9) * 100:.1f}%")


# ── 6. Plot ──────────────────────────────────────────────────────
K_range = np.linspace(0, max(K_all.max(), Kc_A, Kc_B) * 1.1, 200)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: traditional — single curve
axes[0].scatter(K_all, Q_all, s=8, alpha=0.3, c="gray")
Q_single = a_all * K_range**3 + b_all * K_range**2 + c_all * K_range
axes[0].plot(K_range, Q_single, "k-", linewidth=2)
axes[0].scatter(Kc_all, Qmax_all, marker="*", s=200, c="black", edgecolors="black")
axes[0].set_title("Traditional: single MFD curve")
axes[0].set_xlabel("Density K (veh/km/lane)")
axes[0].set_ylabel("Flow Q (veh/h/lane)")

# Right: Atlas — per-scenario curves
axes[1].scatter(K_A, Q_A, s=8, alpha=0.3, c="blue", label="Baseline")
axes[1].scatter(K_B, Q_B, s=8, alpha=0.3, c="red", label="Blizzard")
Q_A_curve = a_A * K_range**3 + b_A * K_range**2 + c_A * K_range
Q_B_curve = a_B * K_range**3 + b_B * K_range**2 + c_B * K_range
axes[1].plot(K_range, Q_A_curve, "b-", linewidth=2)
axes[1].plot(K_range, Q_B_curve, "r-", linewidth=2)
axes[1].scatter(Kc_A, Qmax_A, marker="*", s=200, c="blue", edgecolors="black", zorder=5)
axes[1].scatter(Kc_B, Qmax_B, marker="*", s=200, c="red", edgecolors="black", zorder=5)
axes[1].set_title("Atlas: per-scenario MFD curves")
axes[1].set_xlabel("Density K (veh/km/lane)")
axes[1].set_ylabel("Flow Q (veh/h/lane)")
axes[1].legend()

plt.tight_layout()
output_path = os.path.join(OUTPUT_DIR, "mfd_comparison.png")
plt.savefig(output_path, dpi=150)
print(f"\nPlot saved to {output_path}")