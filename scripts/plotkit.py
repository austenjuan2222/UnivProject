"""畫結果圖的共用零件：讀各批次的 summary.csv、數字欄位轉換、座標軸樣式、存檔、命令列。"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def num(x, keep_inf: bool = False) -> float | None:
    """CSV 欄位 → float；空白、NaN（和 inf，除非 keep_inf）當缺值。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) or (keep_inf and math.isinf(v)) else None


def nums(rows: list[dict], col: str) -> list[float]:
    return [v for v in (num(r[col]) for r in rows) if v is not None]


def summary_rows(root: Path, batch: str, prefix: str = "") -> list[dict]:
    """一批實驗（<root>/<batch>/<時間戳>/summary.csv）裡名稱以 prefix 開頭的 run。"""
    rows = []
    for f in sorted((root / batch).glob("*/summary.csv")):
        with f.open(encoding="utf-8") as fh:
            rows += [r for r in csv.DictReader(fh) if r["run"].startswith(prefix)]
    return rows


def style_axes(ax, title: str, xlabel: str, grid: str = "y") -> None:
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis=grid, color="#e6e6e6", linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def seed_dots(ax, xs, ys, color: str, marker: str = "o", size: float = 18, width: float = 0.8) -> None:
    """每個 seed 一個空心點。"""
    ax.scatter(xs, ys, facecolors="none", edgecolors=color, marker=marker, s=size, linewidths=width, zorder=2)


def save_figure(fig, out: Path, title: str, bottom: float, top: float) -> None:
    fig.suptitle(title, fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(out)
    plt.close(fig)


def root_and_out(argv, default_name: str) -> tuple[Path, Path]:
    """[results 根目錄] [輸出 png]。"""
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else Path("results")
    return root, Path(argv[1]) if len(argv) > 1 else root / default_name
