"""期末書面報告 2.1 節用圖：兩台 VD 的 28 天 5 分鐘車速與訓練／測試切點（與 data.split_series 相同的 80% 切法）。

用法：python scripts/plot_report_data_split.py <資料夾，含 VD CSV> <輸出 png> <VDID> [<VDID> ...]
"""
import csv
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ("Noto Sans CJK TC", "WenQuanYi Zen Hei", "Microsoft JhengHei"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break

src, out, vds = sys.argv[1], sys.argv[2], sys.argv[3:]
fig, axes = plt.subplots(len(vds), 1, figsize=(11, 2.6 * len(vds)), sharex=True)
for ax, vd in zip(axes, vds):
    t, v = [], []
    with open(f"{src}/{vd}.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t.append(datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S"))
            v.append(float(row["speed"]) if row["speed"] else float("nan"))
    split = int(len(v) * 0.8)
    ax.plot(t[:split], v[:split], lw=0.5, color="#1f6fb4", label="訓練段（前 80%）")
    ax.plot(t[split:], v[split:], lw=0.5, color="#d2691e", label="測試段（後 20%）")
    ax.axvline(t[split], color="k", ls="--", lw=1)
    ax.set_ylabel("車速 km/h")
    ax.set_ylim(0, 130)
    ax.set_title(f"{vd}（切點 {t[split]:%m/%d %H:%M}）", fontsize=10, loc="left")
    ax.grid(alpha=0.3)
axes[-1].legend(loc="lower left", fontsize=9, ncol=2)
axes[-1].set_xlabel("時間（2024 年 3 月，每點為 5 分鐘平均）")
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved", out)
