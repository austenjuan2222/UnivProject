"""scripts/ 評估腳本共用的零件：命令列選項、numpy 版聯邦訓練、測試樣本的分組欄位、按天重抽區間、寫檔。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import load_client_arrays, load_manifest  # noqa: E402
from edge_numpy import B0, B1, B2, W0, W1, W2, dp_train  # noqa: E402
from mec import vd_direction, vd_km  # noqa: E402

KEYS = [W0, B0, W1, B1, W2, B2]
BANDS = ["晨峰", "昏峰", "離峰", "夜間"]
REGIONS = ["北段", "中段", "南段"]
JAM_KMH = 60.0
# 和 Flower 主實驗相同的訓練設定
FED = dict(rounds=20, local_epochs=1, batch_size=64, lr=0.2, sigma=1.1, clip=1.0, hidden=32, lookback=12, calendar="tod")


# ---------- 命令列與寫檔 ----------
def parser(doc: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)


def add_options(p: argparse.ArgumentParser, helps: dict | None = None, **defaults) -> None:
    """依預設值的型別加選項（ft_lr=0.05 → --ft-lr，float）；預設值是清單就可以給多個。"""
    for name, v in defaults.items():
        many = isinstance(v, list)
        p.add_argument("--" + name.replace("_", "-"), type=type(v[0] if many else v), default=v,
                       nargs="+" if many else None, help=(helps or {}).get(name))


def make_out(path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_report(out: Path, md: str, config: dict | None = None, **tables: pd.DataFrame) -> None:
    """寫 <表名>.csv、summary.md、config.json。"""
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    (out / "summary.md").write_text(md, encoding="utf-8")
    if config is not None:
        write_json(out / "config.json", config)


# ---------- 模型與聯邦訓練 ----------
def init_params(n_in: int, hidden: int, rng: np.random.Generator) -> dict:
    """和 torch.nn.Linear 預設初始化同分佈：權重與偏差都是 U(−1/√fan_in, 1/√fan_in)。"""
    shapes = [(hidden, n_in), (hidden,), (hidden, hidden), (hidden,), (1, hidden), (1,)]
    fans = [n_in, n_in, hidden, hidden, hidden, hidden]
    return {k: rng.uniform(-1 / np.sqrt(f), 1 / np.sqrt(f), s).astype(np.float32)
            for k, s, f in zip(KEYS, shapes, fans)}


def flat(p: dict) -> np.ndarray:
    return np.concatenate([p[k].ravel() for k in KEYS]).astype(np.float64)


def unflat(v: np.ndarray, like: dict) -> dict:
    parts = np.split(v, np.cumsum([like[k].size for k in KEYS])[:-1])
    return {k: x.reshape(like[k].shape).astype(np.float32) for k, x in zip(KEYS, parts)}


def load_params(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in KEYS}


def load_all(data_dir, n: int | None = None, lookback: int = 12, horizon: int = 1, calendar: str = "tod") -> list[dict]:
    """manifest 裡每台 VD 的訓練／測試視窗（前 80%／後 20%）。"""
    n = n or len(load_manifest(data_dir)["clients"])
    return [load_client_arrays(str(Path(data_dir).resolve()), i, n, lookback, 0.8, horizon, calendar) for i in range(n)]


def train_global(data: list[dict], rounds: int, seed: int, sigma: float = FED["sigma"]) -> dict:
    """numpy 版聯邦訓練（FedAvg、record-level DP），設定和 mec_sim 的單層基準相同。"""
    g = init_params(data[0]["X_train"].shape[1], FED["hidden"], np.random.default_rng([seed, 0]))
    w = np.array([len(d["y_train"]) for d in data], float)
    for rnd in range(1, rounds + 1):
        gv = flat(g)
        U = [flat(dp_train(dict(g), d["X_train"], d["y_train"], FED["local_epochs"], FED["batch_size"], FED["lr"],
                           sigma, FED["clip"], np.random.default_rng([seed, pid, rnd]))[0]) - gv
             for pid, d in enumerate(data)]
        g = unflat(gv + np.average(U, axis=0, weights=w), g)
    return g


# ---------- 測試樣本的分組與統計 ----------
def time_band(hours: np.ndarray) -> np.ndarray:
    """目標時間點的小時（可帶小數）→ 晨峰／昏峰／夜間／離峰。"""
    h = np.asarray(hours, dtype=float)
    out = np.full(h.shape, "離峰", dtype=object)
    out[(h >= 7) & (h < 9)] = "晨峰"
    out[(h >= 17) & (h < 19)] = "昏峰"
    out[(h >= 22) | (h < 6)] = "夜間"
    return out


def region(km: float) -> str:
    return "北段" if km < 100 else ("中段" if km < 250 else "南段")


def direction(vdid: str) -> str:
    return "北向" if vd_direction(vdid) == "N" else "南向"


def sample_info(d: dict) -> dict:
    """一台 VD 每個測試樣本的分組欄位；時間都是「目標時間點」。"""
    tt, km = pd.DatetimeIndex(d["t_test"]), vd_km(d["vdid"])
    return {"vdid": d["vdid"], "dir": direction(d["vdid"]), "km": km, "region": region(km), "time": tt,
            "band": time_band(tt.hour + tt.minute / 60), "date": tt.normalize()}


def stack_seeds(df: pd.DataFrame, seeds: list[int], col: str) -> np.ndarray:
    """同一批測試樣本在各 seed 的值並排成（樣本, seed）；資料不變、只換初始化與取樣，所以列順序相同。"""
    return np.stack([df[df["seed"] == s][col].to_numpy(float) for s in seeds], 1)


def score(err: np.ndarray, naive: np.ndarray) -> dict:
    """（樣本, seed）的絕對誤差和 naive 比。"""
    per_seed, nv = err.mean(0), naive.mean(dtype=float)
    mae = per_seed.mean()
    return {"mae": mae, "mae_seeds": " / ".join(f"{v:.3f}" for v in per_seed), "naive": nv,
            "improve_pct": 100 * (1 - mae / nv) if nv else float("nan"), "seeds_beat_naive": int((per_seed < nv).sum())}


def day_bootstrap(diff_by_day: np.ndarray, n_by_day: np.ndarray, rng: np.random.Generator, b: int = 2000):
    """按天重抽：每天的誤差差值總和與樣本數一起抽，回傳平均差值的 95% 區間。"""
    k = len(diff_by_day)
    if k < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, k, size=(b, k))
    stats = diff_by_day[idx].sum(1) / np.maximum(n_by_day[idx].sum(1), 1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def day_ci(diff: np.ndarray, dates, rng: np.random.Generator) -> tuple[float, float]:
    """逐筆差值 → 按天重抽的 95% 區間。"""
    g = pd.Series(np.asarray(diff)).groupby(np.asarray(dates)).agg(["sum", "count"])
    return day_bootstrap(g["sum"].to_numpy(), g["count"].to_numpy(), rng)
