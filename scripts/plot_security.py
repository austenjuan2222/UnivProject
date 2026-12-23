#!/usr/bin/env python3
"""攻擊與可用性實驗（32 個 VD、DP σ=1.1）：各情境的全域模型與微調後 MAE。

依 scientific-visualization skill：每個 seed 畫空心點、平均畫實心點，不用長條圖遮住分布；
x 軸用對數刻度，因為被攻擊時誤差可能大上好幾倍。虛線是 naive 基準。

用法：python scripts/plot_security.py [results 根目錄] [輸出 png]
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotkit import num, nums, plt, root_and_out, save_figure, seed_dots, style_axes, summary_rows  # noqa: E402

# (標籤, batch, 分組)；分組決定顏色
SCENARIOS = [
    ("No security checks (earlier code)", "d32_fair", "base"),
    ("HMAC + model signature on", "s32_secure", "base"),
    ("25% of uploads tampered, no HMAC", "s32_tamper_noverify", "attack"),
    ("25% of uploads tampered, HMAC on", "s32_tamper_verify", "defended"),
    ("3 compromised VDs, FedAvg", "s32_atk_fedavg", "attack"),
    ("3 compromised VDs, median", "s32_atk_median", "defended"),
    ("3 compromised VDs, trimmed mean", "s32_atk_trimmed", "defended"),
    ("6 compromised VDs, median", "s32_atk6_median", "defended"),
    ("6 compromised VDs, trimmed mean", "s32_atk6_trimmed", "defended"),
    ("10 compromised VDs, median", "s32_atk10_median", "defended"),
    ("10 compromised VDs, trimmed mean", "s32_atk10_trimmed", "attack"),
    ("3 compromised VDs, server clipping", "s32_atk3_clip", "defended"),
    ("10 compromised VDs, server clipping", "s32_atk10_clip", "defended"),
    ("10 compromised VDs, clipping + median", "s32_atk10_clipmed", "defended"),
    ("14 compromised VDs, server clipping", "s32_atk14_clip", "attack"),
    ("14 compromised VDs, median", "s32_atk14_median", "attack"),
    ("No attack, server clipping", "s32_clip_noatk", "base"),
    ("3 VDs send random noise, FedAvg", "s32_atknoise_fedavg", "attack"),
    ("3 VDs send random noise, median", "s32_atknoise_median", "defended"),
    ("Secure aggregation (server sees only the sum)", "s32_secagg", "base"),
    ("No attack, median", "s32_median", "base"),
    ("No attack, trimmed mean", "s32_trimmed", "base"),
    ("30% of VDs drop out each round", "s32_drop30", "base"),
    ("All defences on, no attack", "s32_full_noatk", "base"),
    ("All defences on, 3 bad VDs + 10% tamper + 10% dropout", "s32_full_atk3", "defended"),
]
COLORS = {"base": "#0072B2", "attack": "#D55E00", "defended": "#009E73"}  # Okabe-Ito


def collect(root: Path) -> list[dict]:
    out = []
    for label, batch, group in SCENARIOS:
        if rows := summary_rows(root, batch, "dp_sigma1.1"):
            out.append({"label": label, "group": group, "n": len(rows), "g": nums(rows, "final_mae_kmh"),
                        "ft": nums(rows, "finetuned_mae_kmh"), "naive": num(rows[0]["naive_mae_kmh"])})
    return out


def plot(data: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(data) + 1.6), dpi=200, sharey=True)
    ys = list(range(len(data)))[::-1]
    for ax, key, title in [(axes[0], "g", "Global model (shared with everyone)"),
                           (axes[1], "ft", "After local fine-tuning (each VD)")]:
        for y, d in zip(ys, data):
            c = COLORS[d["group"]]
            if d[key]:
                seed_dots(ax, d[key], [y] * len(d[key]), c, size=22, width=0.9)
                ax.scatter([statistics.fmean(d[key])], [y], color=c, s=50, zorder=3)
        ax.axvline(data[0]["naive"], color="#999999", linestyle="--", linewidth=1)
        ax.text(data[0]["naive"], -0.7, " naive", color="#777777", fontsize=7, va="bottom")
        ax.set_xscale("log")
        style_axes(ax, title, "Test MAE (km/h, log scale), lower is better", grid="x")
    axes[0].set_yticks(ys, [d["label"] for d in data], fontsize=8)
    handles = [plt.Line2D([], [], color=COLORS[g], marker="o", linestyle="", label=l)
               for g, l in (("base", "Normal operation"), ("attack", "Under attack, undefended"),
                            ("defended", "Under attack, defended"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    save_figure(fig, out, "32 VDs, record-level DP σ=1.1: attacks and defences (open = each seed, filled = mean)", 0.06, 0.96)


def main(argv=None):
    root, out = root_and_out(argv, "security_32.png")
    data = collect(root)
    if not data:
        print(f"{root} 底下找不到結果")
        return 1
    plot(data, out)
    for d in data:
        g, ft = (f"{statistics.fmean(v):.3f}" if v else "–" for v in (d["g"], d["ft"]))
        print(f"{d['label']:<40} n={d['n']}  global {g}  fine-tuned {ft}  (naive {d['naive']:.3f})")
    print(f"已輸出 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
