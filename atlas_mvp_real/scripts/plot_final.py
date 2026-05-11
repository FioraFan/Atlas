"""5.1 必做: 对比图（外推区用虚线标注）"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PROJ = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_real")

kq_normal = pd.read_csv(PROJ / "output" / "kq_normal.csv")
kq_bliz = pd.read_csv(PROJ / "output" / "kq_blizzard.csv")
params = pd.read_csv(PROJ / "output" / "mfd_params_final.csv")

K_A = kq_normal[kq_normal["K"] < 500]["K"].values
Q_A = kq_normal[kq_normal["K"] < 500]["Q"].values
K_B = kq_bliz[kq_bliz["K"] < 500]["K"].values
Q_B = kq_bliz[kq_bliz["K"] < 500]["Q"].values

K_all = np.concatenate([K_A, K_B])
Q_all = np.concatenate([Q_A, Q_B])

# 获取参数
row_A = params[params["cluster"] == "A (normal)"].iloc[0]
row_B = params[params["cluster"] == "B (blizzard)"].iloc[0]
a_A, b_A, c_A = row_A["a"], row_A["b"], row_A["c"]
a_B, b_B, c_B = row_B["a"], row_B["b"], row_B["c"]
Kc_A, Qmax_A = row_A["Kc"], row_A["Qmax"]
Kc_B, Qmax_B = row_B["Kc"], row_B["Qmax"]

# 传统方法
X_all = np.column_stack([K_all**3, K_all**2, K_all])
coeff_all = np.linalg.lstsq(X_all, Q_all, rcond=None)[0]
a_all, b_all, c_all = coeff_all
if a_all >= 0:
    a_all = -1e-6

def cubic(K, a, b, c):
    return a*K**3 + b*K**2 + c*K

def find_zero_crossing(a, b, c, K_max):
    """找曲线过零点（Q<0 的分界线），从右侧找第一个 Q>=0 的点"""
    Ks = np.linspace(0, K_max, 1000)
    Qs = cubic(Ks, a, b, c)
    # 从右侧往左找第一个非负值
    for i in range(len(Ks)-1, -1, -1):
        if Qs[i] >= 0:
            # 过零点在这个点和下一个点之间
            return Ks[min(i+1, len(Ks)-1)]
    return K_max

# 画图
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图: 传统方法
axes[0].scatter(K_all, Q_all, s=1, alpha=0.2, c='gray')
K_range = np.linspace(0, K_all.max(), 100)
Q_single = cubic(K_range, a_all, b_all, c_all)
axes[0].plot(K_range, Q_single, 'k-', linewidth=2)
axes[0].set_title('Traditional: Single Curve')
axes[0].set_xlabel('Density K (veh/km/lane)')
axes[0].set_ylabel('Flow Q (veh/h/lane)')

# 右图: Atlas 方法
axes[1].scatter(K_A, Q_A, s=1, alpha=0.3, c='blue', label='Normal Workday')
axes[1].scatter(K_B, Q_B, s=1, alpha=0.3, c='red', label='Blizzard')

K_range_all = np.linspace(0, K_all.max(), 200)

# 普通日曲线: Q>0段实线, Q<=0段虚线
Q_A_curve = cubic(K_range_all, a_A, b_A, c_A)
zero_A = find_zero_crossing(a_A, b_A, c_A, K_all.max())
mask_A_valid = K_range_all <= zero_A
axes[1].plot(K_range_all[mask_A_valid], Q_A_curve[mask_A_valid], 'b-', linewidth=2)
axes[1].plot(K_range_all[~mask_A_valid], np.clip(Q_A_curve[~mask_A_valid], None, 0), 'b--', linewidth=1, alpha=0.5)

# 暴风雪天曲线: Q>0段实线, Q<=0段虚线
Q_B_curve = cubic(K_range_all, a_B, b_B, c_B)
zero_B = find_zero_crossing(a_B, b_B, c_B, K_all.max())
mask_B_valid = K_range_all <= zero_B
axes[1].plot(K_range_all[mask_B_valid], Q_B_curve[mask_B_valid], 'r-', linewidth=2)
axes[1].plot(K_range_all[~mask_B_valid], np.clip(Q_B_curve[~mask_B_valid], None, 0), 'r--', linewidth=1, alpha=0.5)

# 标注外推区
ymin, ymax = axes[1].get_ylim()
if zero_B < K_all.max():
    axes[1].fill_between([zero_B, K_all.max()], ymin, ymax, alpha=0.05, color='gray')
    axes[1].text(zero_B*1.02, ymax*0.05, 'extrapolation', fontsize=7, color='gray', rotation=90)

axes[1].scatter(Kc_A, Qmax_A, marker='*', s=200, c='blue', edgecolors='black')
axes[1].scatter(Kc_B, Qmax_B, marker='*', s=200, c='red', edgecolors='black')
axes[1].set_title('Atlas: Separated by Scenario')
axes[1].legend()

plt.tight_layout()
plt.savefig(PROJ / "output" / "mfd_comparison.png", dpi=150)
print(f"Saved: output/mfd_comparison.png")

delta_Qmax = (Qmax_A - Qmax_B) / Qmax_A * 100
print(f"Normal:  Kc={Kc_A:.1f}, Qmax={Qmax_A:.0f}, zero_K={zero_A:.0f}")
print(f"Blizzard: Kc={Kc_B:.1f}, Qmax={Qmax_B:.0f}, zero_K={zero_B:.0f}")
print(f"Qmax drop: {delta_Qmax:.1f}%")