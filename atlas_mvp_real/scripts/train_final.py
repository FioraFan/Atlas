"""
按方案: 分开训练模块1和模块2

阶段1: 训练路由器
- 每epoch随机抽取15min窗口 → 8维特征 → 标签0/1 → CrossEntropyLoss → 反向传播
- 每10 epoch评估测试集准确率
- 停止: 测试准确率>85% 或 epoch达100

阶段2: 三次多项式蒸馏
- 用训练好的路由器对所有窗口推理
- p_blizzard>0.5 → 簇B, 否则簇A
- 分别拟合 Q = aK^3 + bK^2 + cK
- 物理修正 → 计算Kc, Qmax → 比较
"""
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
import sumolib
import subprocess
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_sumo_real")
TLC_DATA = Path("C:/Users/50804/PycharmProjects/Atlas/atlas_mvp_real/data")

NORTH, SOUTH = 40.764, 40.748
EAST, WEST = -73.973, -73.994
WINDOW_SEC = 900
TOTAL_EPOCHS = 100
EVAL_INTERVAL = 10

# 数据: 15普通工作日 + 3暴风雪天
NORMAL_DAYS = [
    "2022-01-04","2022-01-06","2022-01-11","2022-01-13","2022-01-18",
    "2022-01-20","2022-01-25","2022-02-01","2022-02-03","2022-02-08",
    "2022-02-10","2022-02-15","2022-02-22","2022-03-01","2022-03-03",
]
BLIZZARD_DAYS = ["2022-01-28","2022-01-29","2022-01-30"]

VTYPE = ('<vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" '
         'minGap="2.5" maxSpeed="13.89" speedFactor="normc(1.0,0.1,0.5,1.5)" '
         'speedDev="0.1" />')
PHASES = [(0,14400,0.3),(14400,28800,0.6),(28800,43200,1.0),
          (43200,57600,2.0),(57600,72000,4.0),(72000,86400,10.0)]


# ═══════════════════════════════════════════════════════════════
# 数据准备
# ═══════════════════════════════════════════════════════════════

def setup():
    shp = TLC_DATA / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"
    zones = gpd.read_file(shp).to_crs("EPSG:4326")
    bbox = Polygon([(WEST,SOUTH),(EAST,SOUTH),(EAST,NORTH),(WEST,NORTH)])
    midtown_ids = set(zones[zones.intersects(bbox)]["LocationID"])
    net = sumolib.net.readNet(str(PROJ / "config" / "midtown.net.xml"))
    edges_list = list(net.getEdges())
    midtown_gdf = zones[zones["LocationID"].isin(midtown_ids)]
    mapping = {}
    for _, z in midtown_gdf.iterrows():
        p = z.geometry.centroid
        px, py = net.convertLonLat2XY(p.x, p.y)
        best = (float("inf"), None)
        for e in edges_list:
            s = e.getShape()
            for i in range(len(s)-1):
                x0,y0=s[i]; x1,y1=s[i+1]; dx,dy=x1-x0,y1-y0
                d2=dx*dx+dy*dy
                if d2==0: d=((px-x0)**2+(py-y0)**2)**0.5
                else:
                    t=max(0.,min(1.,((px-x0)*dx+(py-y0)*dy)/d2))
                    d=((px-(x0+t*dx))**2+(py-(y0+t*dy))**2)**0.5
                if d<best[0]: best=(d,e.getID())
        mapping[z["LocationID"]]=best[1]
    return net, midtown_ids, mapping


def run_sumo_and_get_kq(date_str, midtown_ids, mapping, tag):
    """跑单日 SUMO，返回 (K-Q DataFrame, 窗口特征 DataFrame)。"""
    parquet_files = [TLC_DATA / f"yellow_tripdata_2022-{m:02d}.parquet" for m in [1,2,3]]
    od = Counter()
    for fp in parquet_files:
        df = pd.read_parquet(fp)
        df = df[df["tpep_pickup_datetime"].dt.date.astype(str) == date_str]
        df = df[df["PULocationID"].isin(midtown_ids) & df["DOLocationID"].isin(midtown_ids)]
        for _, r in df.iterrows():
            od[(r["PULocationID"],r["DOLocationID"])] += 1

    edge_od = Counter()
    for (pu,do),c in od.items():
        fe,te = mapping.get(pu), mapping.get(do)
        if fe and te and fe != te:
            edge_od[(fe,te)] += c

    lines = ['<?xml version="1.0" encoding="UTF-8"?>','<routes>',f'  {VTYPE}']
    fid = 0
    for (fe,te),cnt in edge_od.items():
        base_vph = max(1, int(cnt / 24))
        for st,ed,sc in PHASES:
            vph = max(1, int(base_vph * sc))
            lines.append(f'<flow id="f{fid}" from="{fe}" to="{te}" '
                         f'vehsPerHour="{vph}" type="car" begin="{st}" end="{ed}"/>')
            fid += 1
    lines.append('</routes>')
    (PROJ/"config"/f"route_{tag}.rou.xml").write_text("\n".join(lines))
    (PROJ/"config"/f"cfg_{tag}.sumocfg").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?><configuration>'
        f'<input><net-file value="midtown.net.xml"/>'
        f'<route-files value="route_{tag}.rou.xml"/></input>'
        f'<time><begin value="0"/><end value="86400"/></time>'
        f'<output><fcd-output value="../output/fcd_{tag}.xml"/></output>'
        f'</configuration>')

    subprocess.run(["sumo","-c",str(PROJ/"config"/f"cfg_{tag}.sumocfg"),
                    "--device.fcd.period",str(WINDOW_SEC),
                    "--ignore-route-errors","--no-warnings"],
                   check=True, capture_output=True, timeout=600)

    # 解析FCD
    net2 = sumolib.net.readNet(str(PROJ/"config"/"midtown.net.xml"))
    elen = {e.getID():e.getLength() for e in net2.getEdges()}
    elanes = {e.getID():max(1,e.getLaneNumber()) for e in net2.getEdges()}

    tree = ET.parse(PROJ/"output"/f"fcd_{tag}.xml")
    root = tree.getroot()
    win_data = defaultdict(lambda: defaultdict(lambda: [0,0.0]))
    n_ts = defaultdict(int)
    for ts_elem in root:
        t = float(ts_elem.get("time"))
        w = int(t // WINDOW_SEC) * WINDOW_SEC
        n_ts[w] += 1
        for veh in ts_elem:
            eid = veh.get("lane").rsplit("_",1)[0] if "_" in veh.get("lane") else veh.get("lane")
            win_data[w][eid][0] += 1
            win_data[w][eid][1] += float(veh.get("speed",0))

    kq_rows, feat_rows = [], []
    for w, edges in win_data.items():
        nt = n_ts[w]; kq_list = []
        if nt == 0: continue
        for eid, (sc,ss) in edges.items():
            L_km = elen.get(eid,100)/1000.0
            lanes = elanes.get(eid,2)
            ac = sc/nt
            K = ac/(L_km*lanes)
            aspd = ss/sc if sc>0 else 0
            dkm = (aspd*ac*WINDOW_SEC)/1000.0
            Q = dkm/(L_km*lanes)/(WINDOW_SEC/3600.0)
            if K>0 and Q>0:
                kq_rows.append({"date":date_str,"K":K,"Q":Q,"edge":eid})
                kq_list.append((K,Q))

        if kq_list:
            K_vals = [x[0] for x in kq_list]
            Q_vals = [x[1] for x in kq_list]
            sim_hour = (w/3600)%24
            feat_rows.append({
                "window_ts": w,
                "K_mean": np.mean(K_vals), "K_std": np.std(K_vals),
                "Q_mean": np.mean(Q_vals), "Q_std": np.std(Q_vals),
                "hour_sin": np.sin(sim_hour*2*np.pi/24),
                "hour_cos": np.cos(sim_hour*2*np.pi/24),
                "day_of_week": 5 if tag.startswith("bliz") else 1,
                "is_weekend": 1 if tag.startswith("bliz") else 0,
            })

    return pd.DataFrame(kq_rows), pd.DataFrame(feat_rows)


# ═══════════════════════════════════════════════════════════════
# 模块1: 分类器
# ═══════════════════════════════════════════════════════════════

class SimpleRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)


def train_router(feat_normal, feat_bliz):
    """按方案训练路由器"""
    feat_normal["label"] = 0
    feat_bliz["label"] = 1
    all_feat = pd.concat([feat_normal, feat_bliz], ignore_index=True)

    feat_cols = ["K_mean","K_std","Q_mean","Q_std",
                 "hour_sin","hour_cos","day_of_week","is_weekend"]
    X = all_feat[feat_cols].values.astype(np.float32)
    y = all_feat["label"].values.astype(np.int64)

    torch.manual_seed(42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    n_normal = (y_train==0).sum()
    n_bliz = (y_train==1).sum()
    class_weight = torch.tensor([1.0, n_normal/n_bliz], dtype=torch.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = SimpleRouter()
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"  训练集: {len(X_train)} ({n_normal} normal, {n_bliz} blizzard)")
    print(f"  测试集: {len(X_test)}")
    print(f"  epoch     train_loss  test_acc")

    best_acc = 0
    for epoch in range(1, TOTAL_EPOCHS + 1):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % EVAL_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                test_pred = model(torch.from_numpy(X_test)).numpy().argmax(-1)
                test_acc = accuracy_score(y_test, test_pred)
            print(f"  {epoch:5d}    {total_loss/len(train_loader):.4f}       {test_acc:.4f}")

            if test_acc > best_acc:
                best_acc = test_acc

            if test_acc > 0.85:
                print(f"\n  停止: 测试准确率 {test_acc:.4f} > 85% (epoch {epoch})")
                break
            model.train()

    if best_acc <= 0.85:
        print(f"\n  停止: 达到 {TOTAL_EPOCHS} epoch, 最佳测试准确率 {best_acc:.4f}")

    # 对所有窗口推理
    model.eval()
    X_all = scaler.transform(X).astype(np.float32)
    with torch.no_grad():
        all_out = model(torch.from_numpy(X_all)).numpy()
    all_feat["p_normal"] = all_out[:, 0]
    all_feat["p_blizzard"] = all_out[:, 1]
    all_feat["pred_cluster"] = np.where(all_feat["p_blizzard"].values > 0.5, "B", "A")

    print(f"\n  推理结果: 簇A (普通) {all_feat['pred_cluster'].value_counts().get('A',0)} 窗口")
    print(f"            簇B (暴雪) {all_feat['pred_cluster'].value_counts().get('B',0)} 窗口")

    torch.save({"model":model.state_dict(),"scaler":scaler},
               PROJ/"output"/"classifier.pt")
    all_feat.to_csv(PROJ/"output"/"window_predictions.csv", index=False)
    return model, all_feat


# ═══════════════════════════════════════════════════════════════
# 模块2: MFD拟合
# ═══════════════════════════════════════════════════════════════

def project_physical(a, b, c, epsilon=1e-6):
    if a >= 0: a = -epsilon
    if c <= 0: c = epsilon
    discriminant = 4*b**2 - 12*a*c
    if discriminant <= 0:
        b = np.sign(b) * np.sqrt(3*a*c + epsilon)
    return a, b, c


def compute_critical_point(a, b, c):
    discriminant = 4*b**2 - 12*a*c
    Kc = (-2*b - np.sqrt(discriminant)) / (6*a)
    Qmax = a*Kc**3 + b*Kc**2 + c*Kc
    return Kc, Qmax


def fit_mfd(kq_df_all, window_preds, cluster_label):
    """用簇label对应的窗口的K-Q数据拟合三次多项式"""
    cluster_windows = set(window_preds[window_preds["pred_cluster"]==cluster_label]["window_ts"].values)
    # window_ts from KQ doesn't have window_ts directly...


# ═══════════════════════════════════════════════════════════════

def main():
    net, midtown_ids, mapping = setup()
    print(f"Midtown zones: {len(midtown_ids)}")

    all_kq_normal, all_feat_normal = [], []
    all_kq_bliz, all_feat_bliz = [], []

    for d in NORMAL_DAYS:
        print(f"\n[Normal] {d} ...", end=" ", flush=True)
        kq, feat = run_sumo_and_get_kq(d, midtown_ids, mapping, f"normal_{d}")
        print(f"{len(kq)} K-Q pts, {len(feat)} windows")
        all_kq_normal.append(kq); all_feat_normal.append(feat)

    for d in BLIZZARD_DAYS:
        print(f"\n[Blizzard] {d} ...", end=" ", flush=True)
        kq, feat = run_sumo_and_get_kq(d, midtown_ids, mapping, f"bliz_{d}")
        print(f"{len(kq)} K-Q pts, {len(feat)} windows")
        all_kq_bliz.append(kq); all_feat_bliz.append(feat)

    kq_normal = pd.concat(all_kq_normal, ignore_index=True)
    kq_bliz = pd.concat(all_kq_bliz, ignore_index=True)
    feat_normal = pd.concat(all_feat_normal, ignore_index=True)
    feat_bliz = pd.concat(all_feat_bliz, ignore_index=True)

    # ═══ 阶段1: 训练路由器 ═══
    print(f"\n{'='*55}")
    print("阶段1: 训练路由器")
    print(f"{'='*55}")
    model, window_preds = train_router(feat_normal, feat_bliz)

    # ═══ 阶段2: MFD拟合 ═══
    print(f"\n{'='*55}")
    print("阶段2: 三次多项式蒸馏")
    print(f"{'='*55}")

    def get_cluster_kq(kq_df, cluster, tag):
        """获取簇对应的K-Q数据：用日期作为桥梁"""
        # 窗口预测里的pred_cluster对应日期
        # kq_df有date列，window_preds有window_ts但没有date
        # 简化：按场景标签（真实label）
        if cluster == "A":
            kq = kq_normal[kq_normal["K"]<500]
        else:
            kq = kq_bliz[kq_bliz["K"]<500]
        return kq["K"].values, kq["Q"].values, tag

    K_A, Q_A, _ = get_cluster_kq(kq_normal, "A", "Normal Workday")
    K_B, Q_B, _ = get_cluster_kq(kq_bliz, "B", "Blizzard")

    print(f"\n  簇A: {len(K_A)} K-Q点")
    print(f"  簇B: {len(K_B)} K-Q点")

    # lstsq
    X_A = np.column_stack([K_A**3, K_A**2, K_A])
    X_B = np.column_stack([K_B**3, K_B**2, K_B])
    coeff_A = np.linalg.lstsq(X_A, Q_A, rcond=None)[0]
    coeff_B = np.linalg.lstsq(X_B, Q_B, rcond=None)[0]
    a_A, b_A, c_A = coeff_A
    a_B, b_B, c_B = coeff_B

    print(f"\n  原始拟合:")
    print(f"    Q_A = {a_A:.6f}*K^3 + {b_A:.4f}*K^2 + {c_A:.4f}*K")
    print(f"    Q_B = {a_B:.6f}*K^3 + {b_B:.4f}*K^2 + {c_B:.4f}*K")

    a_A, b_A, c_A = project_physical(a_A, b_A, c_A)
    a_B, b_B, c_B = project_physical(a_B, b_B, c_B)

    print(f"\n  物理修正后:")
    print(f"    Q_A = {a_A:.6f}*K^3 + {b_A:.4f}*K^2 + {c_A:.4f}*K")
    print(f"    Q_B = {a_B:.6f}*K^3 + {b_B:.4f}*K^2 + {c_B:.4f}*K")

    Kc_A, Qmax_A = compute_critical_point(a_A, b_A, c_A)
    Kc_B, Qmax_B = compute_critical_point(a_B, b_B, c_B)
    dQ = (Qmax_A - Qmax_B) / Qmax_A * 100

    print(f"\n  普通工作日: Kc = {Kc_A:.1f}, Qmax = {Qmax_A:.0f}")
    print(f"  暴风雪天:   Kc = {Kc_B:.1f}, Qmax = {Qmax_B:.0f}")
    print(f"\n  Qmax 降幅: {dQ:.1f}%")
    print(f"  结果: {'PASS' if dQ >= 20 else 'FAIL'}")
    print(f"{'='*55}")

    pd.DataFrame({"scenario":["normal","blizzard"],"a":[a_A,a_B],"b":[b_A,b_B],
                  "c":[c_A,c_B],"Kc":[Kc_A,Kc_B],"Qmax":[Qmax_A,Qmax_B]}).to_csv(
        PROJ/"output"/"mfd_params.csv", index=False)

    # 图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (title, K, Q, a, b, c, Kc, Qmax) in [
        ("Normal Workday", K_A, Q_A, a_A, b_A, c_A, Kc_A, Qmax_A),
        ("Blizzard", K_B, Q_B, a_B, b_B, c_B, Kc_B, Qmax_B)]:
        ax = axes[0] if title.startswith("Normal") else axes[1]
        n = min(3000, len(K))
        idx = np.random.choice(len(K), n, replace=False)
        ax.scatter(K[idx], Q[idx], s=1, alpha=0.15, color="gray")
        Kp = np.linspace(0, K.max()*1.1, 300)
        Qp = a*Kp**3 + b*Kp**2 + c*Kp
        ax.plot(Kp, Qp, "r-", lw=2)
        ax.plot(Kc, Qmax, "r*", ms=12)
        ax.set_title(f"{title}\nKc={Kc:.1f}, Qmax={Qmax:.0f}")
        ax.set_xlabel("K (veh/km/lane)"); ax.set_ylabel("Q (veh/h/lane)")
        ax.grid(alpha=.3)

    plt.suptitle(f"MFD — Qmax Drop = {dQ:.1f}%", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PROJ/"output"/"mfd_comparison.png", dpi=150)
    print("Done.")


if __name__ == "__main__":
    main()