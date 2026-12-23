#!/usr/bin/env python3
"""三個弱點（晨峰、北段北向、塞車）的誤差來源分析與改進實驗（第 74 項）。

和 scripts/nationwide_eval.py 同一份資料、同一個模型、同一套切法與分組；每個 seed 訓練兩個全域模型：
  base   原本的輸入：時段 sin/cos ＋ 12 筆標準化車速
  abs    再加 5 個輸入：最後一筆原始車速/100、視窗平均/100、視窗最小值/100（量測本身，逐筆），
         VD 里程/373、是否北向（VD 位置，公開資訊）。
         原因：每台 VD 各自標準化後，全域模型看不出「現在是不是塞車」（標準化值 −1 在某台是 70 km/h、
         在另一台是 30 km/h），也看不出自己在哪個路段。

全域模型訓練完，每台 VD 在自己設備上可以再做（都不上傳、不改 DP 帳）：
  ft     本地微調：拿全域模型在自己的訓練資料再跑 --ft-epochs 個 epoch（不加雜訊，模型只留在本機）
  sel    本地選擇：在自己的訓練資料上，按（時段 × 最後一筆是否 < 60 km/h）各格比較模型與 naive 的誤差，
         哪格 naive 比較好就在該格改用 naive
  gate60 簡單規則：最後一筆 < 60 km/h 就直接用 naive（不看資料）

評估的方法（每個都和 naive、和 base 比）：
  base、base+gate60、base+sel、base+ft、base+ft+sel、abs、abs+sel、abs+ft、abs+ft+sel

誤差來源分析：每組另外記「有號誤差」（預測 − 實際的平均，正＝預測太快），並分成
「速度正在下降」（最後一筆比 3 筆前低 ≥ 5 km/h）、「正在回升」、「平穩」看。

範例：
  python scripts/weak_spot_fix.py --data-dir data/processed_28d_256 --out results/weak_spot
  python scripts/weak_spot_fix.py --data-dir data/processed_28d_256 --folds main --seeds 1 --rounds 2   # 快速試跑
"""
from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from evalkit import (BANDS, FED, JAM_KMH, add_options, day_ci, make_out, parser, sample_info, save_report, score,
                     stack_seeds, time_band)
from data import load_manifest
from edge_numpy import predict
from mec import vd_direction, vd_km
from nationwide_eval import load_fold, local_finetune, parse_fold, split_with_times, train_fedavg

KM_MAX = 373.0
N_EXTRA = 5
METHODS = ["base", "base+gate60", "base+sel", "base+ft", "base+ft+sel", "abs", "abs+sel", "abs+ft", "abs+ft+sel"]
TREND_KMH = 5.0


def train_target_times(df: pd.DataFrame, fold: tuple, lookback: int) -> np.ndarray:
    """訓練視窗的目標時間點。"""
    return split_with_times(df, fold, lookback, "")["t_train"]


def extra_features(X: np.ndarray, mean: float, std: float, lookback: int, vdid: str) -> np.ndarray:
    """abs 版多出的 5 個輸入（放在最前面，X[:, -1] 仍是最後一筆標準化車速）。"""
    raw = X[:, -lookback:] * std + mean
    n = len(X)
    return np.stack([raw[:, -1] / 100, raw.mean(1) / 100, raw.min(1) / 100,
                     np.full(n, vd_km(vdid) / KM_MAX), np.full(n, float(vd_direction(vdid) == "N"))],
                    1).astype(np.float32)


def augment(d: dict, lookback: int) -> dict:
    out = dict(d)
    for s in ("train", "test"):
        X = d[f"X_{s}"]
        out[f"X_{s}"] = np.concatenate([extra_features(X, d["mean"], d["std"], lookback, d["vdid"]), X], 1)
    return out


def cells(times, last_raw: np.ndarray) -> np.ndarray:
    """本地選擇的格子：時段（0～3）× 最後一筆是否 < 60 km/h。"""
    tt = pd.DatetimeIndex(times)
    band = pd.Categorical(time_band(tt.hour + tt.minute / 60), categories=BANDS).codes
    return band * 2 + (last_raw < JAM_KMH).astype(int)


def select_mask(err_model_tr: np.ndarray, err_naive_tr: np.ndarray, cell_tr: np.ndarray, cell_te: np.ndarray,
                min_n: int = 20) -> np.ndarray:
    """回傳測試樣本是否改用 naive：訓練資料上該格 naive 的 MAE 比模型低（且樣本 ≥ min_n）。"""
    use_naive = np.zeros(8, dtype=bool)
    for c in range(8):
        m = cell_tr == c
        if m.sum() >= min_n:
            use_naive[c] = err_naive_tr[m].mean() < err_model_tr[m].mean()
    return use_naive[cell_te]


def method_preds(g_base: dict, g_abs: dict, d: dict, da: dict, a, seed: int, pid: int) -> dict:
    """一台 VD 在各方法下的測試預測（km/h）。"""
    std, mean = d["std"], d["mean"]
    to_kmh = lambda z: z * std + mean  # noqa: E731
    last_tr, last_te = to_kmh(d["X_train"][:, -1]), to_kmh(d["X_test"][:, -1])
    y_tr = to_kmh(d["y_train"])
    cell_tr, cell_te = cells(d["t_train"], last_tr), cells(d["t_test"], last_te)
    out = {"naive": last_te}
    for name, g, dd in (("base", g_base, d), ("abs", g_abs, da)):
        variants = {name: g}
        rng = np.random.default_rng([seed, pid, 999])
        variants[name + "+ft"] = local_finetune(dict(g), dd["X_train"], dd["y_train"], a.ft_epochs, a.batch_size,
                                                a.ft_lr, rng)
        for vname, p in variants.items():
            pte = to_kmh(predict(p, dd["X_test"]))
            out[vname] = pte
            ptr = to_kmh(predict(p, dd["X_train"]))
            sw = select_mask(np.abs(ptr - y_tr), np.abs(last_tr - y_tr), cell_tr, cell_te)
            out[vname + "+sel"] = np.where(sw, last_te, pte)
            if vname == "base":
                out["base+gate60"] = np.where(last_te < JAM_KMH, last_te, pte)
    return out


_CACHE: dict = {}


def _job(args):
    data_dir, fold, seed, a = args
    key = (data_dir, fold)
    if key not in _CACHE:
        cl = load_fold(Path(data_dir), fold, a.lookback, a.calendar)
        _CACHE[key] = (cl, [augment(d, a.lookback) for d in cl])
    clients, clients_abs = _CACHE[key]
    t0 = time.time()
    g_base = train_fedavg(clients, a, True, seed)
    g_abs = train_fedavg(clients_abs, a, True, seed)
    parts = []
    for pid, (d, da) in enumerate(zip(clients, clients_abs)):
        preds = method_preds(g_base, g_abs, d, da, a, seed, pid)
        y = d["y_test"] * d["std"] + d["mean"]
        raw = d["X_test"][:, -a.lookback:] * d["std"] + d["mean"]
        trend = raw[:, -1] - raw[:, -4]
        cols = {**sample_info(d), "y": y.astype(np.float32), "last": raw[:, -1].astype(np.float32),
                "trend": np.where(trend <= -TREND_KMH, "下降", np.where(trend >= TREND_KMH, "回升", "平穩"))}
        for m, p in preds.items():
            cols[f"e_{m}"] = (p - y).astype(np.float32)   # 有號誤差
        parts.append(pd.DataFrame(cols))
    df = pd.concat(parts, ignore_index=True)
    df["fold"], df["seed"] = fold[0], seed
    print(f"{fold[0]:5s} seed={seed} VD={len(clients)} " + " ".join(
        f"{m}={df[f'e_{m}'].abs().mean():.3f}" for m in ["naive"] + METHODS) + f"  {time.time() - t0:.0f}s", flush=True)
    return df


GROUPS = {
    "全部": lambda df: np.ones(len(df), bool),
    "北段北向": lambda df: (df["region"] == "北段") & (df["dir"] == "北向"),
    "晨峰": lambda df: df["band"] == "晨峰",
    "北段晨峰": lambda df: (df["region"] == "北段") & (df["band"] == "晨峰"),
    "北段北向晨峰": lambda df: (df["region"] == "北段") & (df["dir"] == "北向") & (df["band"] == "晨峰"),
    "塞車（實際<60）": lambda df: df["y"] < JAM_KMH,
    "非塞車": lambda df: df["y"] >= JAM_KMH,
    "昏峰": lambda df: df["band"] == "昏峰",
    "夜間": lambda df: df["band"] == "夜間",
}


def summarize(all_df: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)
    for fold, df in all_df.groupby("fold", sort=False):
        base = df[df["seed"] == seeds[0]].reset_index(drop=True)
        errs = {m: stack_seeds(df, seeds, f"e_{m}") for m in METHODS}      # 有號誤差（樣本, seed）
        naive = base["e_naive"].abs().to_numpy(float)
        for gname, fn in GROUPS.items():
            k = np.asarray(fn(base))
            if not k.any():
                continue
            date, vds, ref = base["date"][k], base["vdid"][k].nunique(), np.abs(errs["base"][k])
            for m in METHODS:
                e = np.abs(errs[m][k])
                s = score(e, naive[k])
                (lo, hi), (blo, bhi) = (day_ci(e.mean(1) - r, date, rng) for r in (naive[k], ref.mean(1)))
                rows.append({"fold": fold, "group": gname, "method": m, "n": int(k.sum()), "days": date.nunique(),
                             "vds": vds, **s, "vs_naive_lo": lo, "vs_naive_hi": hi, "vs_base": s["mae"] - ref.mean(),
                             "vs_base_lo": blo, "vs_base_hi": bhi, "bias": errs[m][k].mean()})
    return pd.DataFrame(rows)


def error_sources(all_df: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    """base 模型的誤差來源：各弱點 × 速度趨勢的樣本占比、MAE、naive、有號偏差。"""
    rows = []
    for fold, df in all_df.groupby("fold", sort=False):
        b = df[df["seed"] == seeds[0]].reset_index(drop=True)
        se = stack_seeds(df, seeds, "e_base")
        b["ae"], b["se"] = np.abs(se).mean(1), se.mean(1)
        for gname, fn in GROUPS.items():
            sub = b[np.asarray(fn(b))]
            for tr in ["下降", "平穩", "回升"]:
                s2 = sub[sub["trend"] == tr]
                if len(s2):
                    rows.append({"fold": fold, "group": gname, "trend": tr, "share": len(s2) / len(sub),
                                 "mae": s2["ae"].mean(), "naive": s2["e_naive"].abs().mean(), "bias": s2["se"].mean(),
                                 "err_share": s2["ae"].sum() / sub["ae"].sum()})
    return pd.DataFrame(rows)


def markdown(summary: pd.DataFrame, src: pd.DataFrame, a) -> str:
    lines = [f"# 弱點改進實驗（{a.n_vd} 台 VD、{a.rounds} 輪 FedAvg、DP σ={a.sigma}、seeds {a.seeds}）", "",
             "MAE 單位 km/h；改善＝比 naive 少幾 %；vs base＝與原本模型的差（負＝更好），區間為按天重抽 95%；"
             "偏差＝預測−實際平均（正＝預測偏快）。", ""]
    for fold, s in summary.groupby("fold", sort=False):
        lines += [f"## 切法 {fold}", "",
                  "| 組別 | 方法 | MAE | naive | 改善 | 贏 naive seed | vs naive [95%] | vs base [95%] | 偏差 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in s.itertuples():
            lines.append(f"| {r.group} | {r.method} | {r.mae:.3f} | {r.naive:.3f} | {r.improve_pct:+.1f}% | "
                         f"{r.seeds_beat_naive}/{len(a.seeds)} | [{r.vs_naive_lo:+.3f}, {r.vs_naive_hi:+.3f}] | "
                         f"{r.vs_base:+.3f} [{r.vs_base_lo:+.3f}, {r.vs_base_hi:+.3f}] | {r.bias:+.2f} |")
        lines.append("")
        e = src[src["fold"] == fold]
        lines += [f"### 誤差來源（base 模型，切法 {fold}）", "",
                  "| 組別 | 速度趨勢 | 樣本占比 | 占該組誤差 | MAE | naive | 偏差 |", "|---|---|---|---|---|---|---|"]
        for r in e.itertuples():
            lines.append(f"| {r.group} | {r.trend} | {r.share:.1%} | {r.err_share:.1%} | {r.mae:.2f} | {r.naive:.2f} | {r.bias:+.2f} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--data-dir", required=True)
    add_options(p, out="results/weak_spot", folds=["main", "w3", "w4"], seeds=[1, 2, 3], nodp_grad_clip=1.0,
                ft_epochs=2, ft_lr=0.05, workers=4, **FED)
    a = p.parse_args(argv)
    data_dir = Path(a.data_dir).resolve()
    a.n_vd = len(load_manifest(data_dir)["clients"])
    out = make_out(a.out)
    folds = [parse_fold(f) for f in a.folds]
    jobs = [(str(data_dir), f, s, a) for f in folds for s in a.seeds]
    with Pool(min(a.workers, len(jobs))) as pool:
        frames = pool.map(_job, jobs, chunksize=1)
    all_df = pd.concat(frames, ignore_index=True)
    summary, src = summarize(all_df, a.seeds), error_sources(all_df, a.seeds)
    md = markdown(summary, src, a)
    save_report(out, md, vars(a) | {"folds_resolved": folds, "data_dir": str(data_dir)}, groups=summary, error_sources=src)
    print(md)


if __name__ == "__main__":
    main()
