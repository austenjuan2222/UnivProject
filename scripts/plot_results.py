#!/usr/bin/env python3
"""比較同一批實驗（一個資料夾底下多個 run）：輸出 comparison.png 與 summary.csv。

範例：python scripts/plot_results.py results/20261020-0300
左圖：各設定每輪測試 MAE（km/h）；右圖：DP 設定的累計 ε（最大 client）。
同一設定跑了多個 seed（run 名稱 *_seed<N>）時，圖上畫平均，summary_by_config.csv 給平均 ± 標準差。
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotkit import num, plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# 固定順序的分類色（對照組永遠是第 1 色，DP run 依 σ 由大到小取後續色）
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


def _f(x):
    return num(x, keep_inf=True)


# ε 欄位用 num：σ=0（只裁剪不加噪）時是 inf，沒有隱私保證，當作缺值
COLUMNS = {"mae": ("mae_kmh", _f), "rmse": ("rmse_kmh", _f), "eps": ("epsilon_max", num), "naive": ("naive_mae_kmh", _f),
           "local": ("local_mae_kmh", _f), "ft": ("ft_mae_kmh", _f), "ft_eps": ("ft_epsilon_max", num)}


def collect_runs(root: Path) -> list[dict]:
    runs = []
    for d in sorted(p for p in root.iterdir() if (p / "metrics.csv").exists()):
        meta = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cfg = meta.get("run_config", {})
        with (d / "metrics.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        use_dp = bool(cfg.get("use-dp"))
        sigma = _f(cfg.get("noise-multiplier"))
        cl_sigma = _f(cfg.get("client-dp-noise")) or 0.0
        if cl_sigma > 0:
            # use-dp=true 且 σ=0 時只做逐樣本裁剪（穩定訓練），隱私保證以 client-level ε 為準
            label = f"Client-level DP σ={cl_sigma:g}" + (" + clip" if use_dp and not sigma else "")
        elif use_dp:
            label = f"DP σ={sigma:g}"
        else:
            label = "No DP (baseline)"
        runs.append({
            "name": d.name, "use_dp": use_dp, "sigma": sigma,
            "label": label,
            "client_eps": _f((meta.get("client_level_dp") or {}).get("epsilon")),
            "round": [int(r["round"]) for r in rows],
            **{k: [f(r.get(col)) for r in rows] for k, (col, f) in COLUMNS.items()},
        })
    # 對照組 → record-level DP（σ 由大到小）→ client-level DP
    runs.sort(key=lambda r: (1 if r["use_dp"] else (2 if r["client_eps"] else 0),
                             -(r["sigma"] or 0) if r["use_dp"] else 0, r["name"]))
    return runs


def _mean_curve(curves):
    """逐輪平均（略過缺值）；各 run 輪數不同時取最短。"""
    n = min(len(c) for c in curves)
    vals = [[c[i] for c in curves if c[i] is not None] for i in range(n)]
    return [sum(v) / len(v) if v else None for v in vals]


def group_runs(runs: list[dict]) -> list[dict]:
    """依 label（設定）合併多個 seed 的 run，保持 collect_runs 的順序。"""
    groups: dict[str, dict] = {}
    for r in runs:
        g = groups.setdefault(r["label"], {"label": r["label"], "use_dp": r["use_dp"],
                                           "sigma": r["sigma"], "members": []})
        g["members"].append(r)
    for g in groups.values():
        m = g["members"]
        g["n"] = len(m)
        g["round"] = m[0]["round"][:min(len(x["round"]) for x in m)]
        for k in ("mae", "rmse", "eps", "naive"):
            g[k] = _mean_curve([x[k] for x in m])
    return list(groups.values())


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Round", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot(runs: list[dict], out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    groups = group_runs(runs)
    for i, r in enumerate(groups):
        label = f"{r['label']} (mean of {r['n']} seeds)" if r["n"] > 1 else r["label"]
        line = dict(color=PALETTE[i % len(PALETTE)], linewidth=2, marker="o", markersize=3, label=label)
        mae, eps = ([(x, y) for x, y in zip(r["round"], r[k]) if y is not None] for k in ("mae", "eps"))
        if mae:
            a1.plot(*zip(*mae), **line)
        if r["use_dp"] and eps:
            a2.plot(*zip(*eps), **line)
            a2.annotate(f"ε={eps[-1][1]:.2f}", eps[-1], textcoords="offset points",
                        xytext=(4, 0), color=INK, fontsize=8, va="center")
    naive = next((g["naive"][-1] for g in groups if g["naive"] and g["naive"][-1]), None)
    if naive is not None:
        a1.axhline(naive, color=MUTED, linestyle="--", linewidth=1,
                   label=f"Naive: next = last ({naive:.2f})")
    _style(a1, "Test MAE per round", "MAE (km/h)")
    _style(a2, "Cumulative privacy budget (max over clients)", "ε")
    a2.set_ylim(bottom=0)
    a1.legend(frameon=False, fontsize=8)
    if any(r["use_dp"] for r in runs):
        a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _write(out: Path, header: str, rows: list) -> None:
    with out.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header.split(), *rows])


def _last(xs):
    return xs[-1] if xs and xs[-1] is not None else ""


def write_summary(runs: list[dict], out: Path) -> None:
    rows = []
    for r in runs:
        naive, mae = _last(r["naive"]), _last(r["mae"])
        rows.append([r["name"], r["label"], r["use_dp"], r["sigma"] if r["use_dp"] else "", len(r["round"]), mae,
                     _last(r["rmse"]), min((m for m in r["mae"] if m is not None), default=""),
                     r["client_eps"] or (_last(r["eps"]) if r["use_dp"] else ""), naive,
                     100 * (naive - mae) / naive if naive and mae != "" else "",
                     _last(r["local"]), _last(r["ft"]), _last(r["ft_eps"])])
    _write(out, "run label use_dp sigma rounds final_mae_kmh final_rmse_kmh best_mae_kmh final_epsilon naive_mae_kmh "
                "improve_vs_naive_pct final_local_mae_kmh finetuned_mae_kmh finetuned_epsilon", rows)


def write_group_summary(runs: list[dict], out: Path) -> None:
    def stats(members, key):
        # 發散的 run（MAE 為 inf）不納入平均與標準差
        xs = [x for m in members if (x := _last(m[key])) != "" and math.isfinite(x)]
        return (statistics.fmean(xs) if xs else ""), (statistics.stdev(xs) if len(xs) > 1 else "")

    rows = []
    for g in group_runs(runs):
        s = {k: stats(g["members"], k) for k in COLUMNS}
        rows.append([g["label"], g["use_dp"], g["sigma"] if g["use_dp"] else "", g["n"], *s["mae"], s["rmse"][0],
                     g["members"][0]["client_eps"] or (s["eps"][0] if g["use_dp"] else ""), s["naive"][0], *s["ft"],
                     s["ft_eps"][0]])
    _write(out, "label use_dp sigma n_seeds final_mae_mean final_mae_std final_rmse_mean final_epsilon_mean naive_mae_mean "
                "finetuned_mae_mean finetuned_mae_std finetuned_epsilon_mean", rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    root = Path(argv[0])
    runs = collect_runs(root)
    if not runs:
        print(f"{root} 底下沒有任何含 metrics.csv 的 run")
        return 1
    plot(runs, root / "comparison.png")
    write_summary(runs, root / "summary.csv")
    write_group_summary(runs, root / "summary_by_config.csv")
    print(f"已輸出 {root / 'comparison.png'}、{root / 'summary.csv'} 與 {root / 'summary_by_config.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
