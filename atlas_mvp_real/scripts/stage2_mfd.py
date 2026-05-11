"""
阶段2: 对阶段1输出的簇A和簇B分别执行3.3节拟合

Step 1: 无约束 lstsq 拟合 Q = aK³ + bK² + cK
Step 2: project_physical 物理修正
Step 3: compute_critical_point 求 Kc, Qmax
"""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_real")
EPSILON = 1e-6


def project_physical(a, b, c):
    """修正不满足物理约束的参数"""
    if a >= 0:
        a = -EPSILON
    if c <= 0:
        c = EPSILON
    discriminant = 4 * b**2 - 12 * a * c
    if discriminant <= 0:
        b = np.sign(b) * np.sqrt(3 * a * c + EPSILON)
    return a, b, c


def compute_critical_point(a, b, c):
    """解 dQ/dK = 3aK² + 2bK + c = 0，求临界密度和最大流量"""
    discriminant = 4 * b**2 - 12 * a * c
    Kc = (-2 * b - np.sqrt(discriminant)) / (6 * a)
    Qmax = a * Kc**3 + b * Kc**2 + c * Kc
    return Kc, Qmax


def fit_cluster(K, Q, name):
    """对单个簇执行完整的3.3节拟合流程"""
    print(f"\n{'='*50}")
    print(f"  簇: {name}")
    print(f"  数据点: {len(K)}, K:[{K.min():.0f},{K.max():.0f}], Q:[{Q.min():.0f},{Q.max():.0f}]")

    # Step 1
    X = np.column_stack([K**3, K**2, K])
    c0 = np.linalg.lstsq(X, Q, rcond=None)[0]
    a0, b0, c0 = c0
    print(f"\n  [Step 1] 无约束 lstsq:")
    print(f"    Q = {a0:.6f}K^3 + {b0:.4f}K^2 + {c0:.4f}K")

    # Step 2
    a, b, c = project_physical(a0, b0, c0)
    print(f"\n  [Step 2] 物理修正后:")
    if a != a0:
        print(f"    a: {a0:.6f} -> {a:.6f}  (开口向下)")
    if b != b0:
        print(f"    b: {b0:.4f} -> {b:.4f}")
    if c != c0:
        print(f"    c: {c0:.4f} -> {c:.4f}  (自由流速为正)")
    print(f"    Q = {a:.6f}K^3 + {b:.4f}K^2 + {c:.4f}K")

    # Step 3
    Kc, Qmax = compute_critical_point(a, b, c)
    print(f"\n  [Step 3] 临界点:")
    print(f"    Kc  = {Kc:.1f} veh/km/lane")
    print(f"    Qmax = {Qmax:.0f} veh/h/lane")

    return a, b, c, Kc, Qmax


def main():
    kq_normal = pd.read_csv(PROJ / "output" / "kq_normal.csv")
    kq_bliz = pd.read_csv(PROJ / "output" / "kq_blizzard.csv")

    K_A = kq_normal[kq_normal["K"] < 500]["K"].values
    Q_A = kq_normal[kq_normal["K"] < 500]["Q"].values
    K_B = kq_bliz[kq_bliz["K"] < 500]["K"].values
    Q_B = kq_bliz[kq_bliz["K"] < 500]["Q"].values

    a_A, b_A, c_A, Kc_A, Qmax_A = fit_cluster(K_A, Q_A, "A (普通工作日)")
    a_B, b_B, c_B, Kc_B, Qmax_B = fit_cluster(K_B, Q_B, "B (暴风雪天)")

    dQ = (Qmax_A - Qmax_B) / Qmax_A * 100
    dK = (Kc_A - Kc_B) / Kc_A * 100

    print(f"\n{'='*50}")
    print(f"  普通: Kc={Kc_A:.1f}, Qmax={Qmax_A:.0f}")
    print(f"  暴雪: Kc={Kc_B:.1f}, Qmax={Qmax_B:.0f}")
    print(f"  DKc={dK:.1f}%, DQmax={dQ:.1f}%")
    print(f"  结果: {'PASS' if dQ >= 20 else 'FAIL'}")
    print(f"{'='*50}")

    pd.DataFrame({
        "cluster": ["A (normal)", "B (blizzard)"],
        "a": [a_A, a_B], "b": [b_A, b_B], "c": [c_A, c_B],
        "Kc": [Kc_A, Kc_B], "Qmax": [Qmax_A, Qmax_B],
    }).to_csv(PROJ / "output" / "mfd_params_final.csv", index=False)

    # 图
    def cubic(K, a, b, c):
        return a*K**3 + b*K**2 + c*K

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (title, K, Q, a, b, c, Kc, Qmax) in zip(axes, [
        ("Cluster A (Normal Workday)", K_A, Q_A, a_A, b_A, c_A, Kc_A, Qmax_A),
        ("Cluster B (Blizzard)", K_B, Q_B, a_B, b_B, c_B, Kc_B, Qmax_B),
    ]):
        n = min(3000, len(K))
        idx = np.random.choice(len(K), n, replace=False)
        ax.scatter(K[idx], Q[idx], s=1, alpha=0.15, color="gray")
        Kp = np.linspace(0, K.max(), 150)
        Qp = cubic(Kp, a, b, c)
        ax.plot(Kp, Qp, "r-", lw=2)
        ax.plot(Kc, Qmax, "r*", ms=12)
        ax.set_xlabel("K (veh/km/lane)"); ax.set_ylabel("Q (veh/h/lane)")
        ax.set_title(title); ax.grid(alpha=.3)

    plt.suptitle(f"MFD Comparison — Qmax Drop = {dQ:.1f}%", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PROJ / "output" / "stage2_mfd.png", dpi=150)
    print("Saved: output/stage2_mfd.png")


if __name__ == "__main__":
    main()