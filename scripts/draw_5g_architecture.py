import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
out = sys.argv[1]

fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
ax.set_xlim(0, 160); ax.set_ylim(0, 90); ax.axis("off")

C_VD, C_MEC, C_CLOUD, C_OUT = "#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3"
EDGE = "#334155"

def box(x, y, w, h, title, body, color, ts=15, bs=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8",
                                fc=color, ec=EDGE, lw=1.6))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=ts, weight="bold", color="#0f172a")
    if body:
        ax.text(x + w / 2, y + h - 6.8, body, ha="center", va="top", fontsize=bs, color="#1e293b", linespacing=1.45)

def arrow(p, q, label, color="#2563eb", side=1.6, ls="-", fs=10.5, rad=0.0, lx=None, ly=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=2.0, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    mx = lx if lx is not None else (p[0] + q[0]) / 2
    my = ly if ly is not None else (p[1] + q[1]) / 2 + side
    ax.text(mx, my, label, ha="center", va="bottom", fontsize=fs, color=color,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))

if "--title" in sys.argv:
    ax.text(80, 87, "圖 3.1　VD 經 5G 與 MEC 兩層聚合的部署架構", ha="center", va="center", fontsize=19, weight="bold")

# layer headers
for x, t in [(14, "路側 VD（加裝 5G 模組）"), (66, "5G 基地台＋MEC 邊緣節點"), (127, "交控中心雲端")]:
    ax.text(x, 80.5, t, ha="center", fontsize=13.5, color="#475569", weight="bold")

# VDs
vd_body = "本地 DP 訓練\n5 分鐘車速彙整"
vd_pos = [(3, 61), (3, 45), (3, 22), (3, 6)]
names = ["VD 1", "VD 2～16", "VD 17", "VD 18～32"]
for (x, y), n in zip(vd_pos, names):
    box(x, y, 22, 13, n, vd_body, C_VD, ts=13, bs=10.5)
for yy in (40, 38, 36):
    ax.plot([14], [yy], "o", color=EDGE, ms=3)


# MECs
box(50, 48, 32, 25, "gNB＋MEC 1（轄區 16 台）",
    "① 驗 HMAC、撤銷清單\n② Multi-Krum＋長度上限\n③ 依樣本數加權聚合\n④ 推論未來 5／10／15 分鐘", C_MEC, ts=13.5, bs=11)
box(50, 8, 32, 25, "gNB＋MEC 2（轄區 16 台）",
    "① 驗 HMAC、撤銷清單\n② Multi-Krum＋長度上限\n③ 依樣本數加權聚合\n④ 推論未來 5／10／15 分鐘", C_MEC, ts=13.5, bs=11)

# cloud
box(110, 30, 34, 27, "交控中心雲端伺服器",
    "安全聚合：只解出加總\n（看不到單一路段模型）\n更新全域模型\nEd25519 簽章後下發", C_CLOUD, ts=14, bs=11.5)

# outputs
box(110, 65, 34, 12, "可變資訊標誌（CMS）", "顯示預測壅塞提醒", C_OUT, ts=13, bs=11)
box(110, 6, 34, 15, "車輛（V2N）／交控監看", "提前改道、匝道儀控", C_OUT, ts=13, bs=11)

# VD -> MEC uplink
for (x, y) in vd_pos[:2]:
    arrow((26, y + 7), (49.5, 60 + (y - 53) * 0.3), "", color="#2563eb")
for (x, y) in vd_pos[2:]:
    arrow((26, y + 7), (49.5, 20 + (y - 14) * 0.3), "", color="#2563eb")
ax.text(38, 73, "5G 上行（mMTC）\n模型更新 6,308 B＋HMAC\n5 分鐘車速 每筆數十 B", ha="center", fontsize=10.5,
        color="#2563eb", bbox=dict(fc="white", ec="#2563eb", pad=3, alpha=0.95))
ax.text(37.5, 34.5, "5G 下行（eMBB／群播）\n簽章全域模型 6,340 B", ha="center", fontsize=10.5,
        color="#7c3aed", bbox=dict(fc="white", ec="#7c3aed", pad=3, alpha=0.95))
# downlink dashed
arrow((49.5, 52), (26, 49), "", color="#7c3aed", ls="--")
arrow((49.5, 12), (26, 9), "", color="#7c3aed", ls="--")

# MEC -> cloud backhaul
arrow((82.6, 58), (109.4, 50), "回程（光纖）：成對遮罩\n每台 MEC 1 份", color="#16a34a", lx=96, ly=55.6)
arrow((82.6, 26), (109.4, 35), "", color="#16a34a")
arrow((109.4, 45), (82.6, 51), "", color="#7c3aed", ls="--")
arrow((109.4, 40), (82.6, 30), "簽章全域模型", color="#7c3aed", ls="--", lx=93, ly=36.5)

# predictions push
arrow((82.6, 70), (109.4, 71), "URLLC 切片：預測車速 224 B", color="#db2777", lx=96, ly=72.2)
arrow((82.6, 14), (109.4, 13), "URLLC／C-V2X", color="#db2777", lx=96, ly=14.3)

ax.text(80, 1.2, "實線：上行／回程　虛線：下行　數字為本專題實際訊息大小（推播 224 B 為假設格式）；32 台 VD 分 2 台 MEC 時雲端每輪收到 32 份 → 2 份（少 94%）",
        ha="center", fontsize=10.5, color="#475569")

fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
