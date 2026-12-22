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

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data import load_manifest, read_vd_csv  # noqa: E402
from edge_numpy import per_sample_grads, predict, sampling  # noqa: E402
from mec import vd_direction, vd_km  # noqa: E402
from nationwide_eval import (BANDS, JAM_KMH, day_bootstrap, parse_fold, region, split_with_times,  # noqa: E402
                             time_band, train_fedavg)

KM_MAX = 373.0
N_EXTRA = 5
METHODS = ["base", "base+gate60", "base+sel", "base+ft", "base+ft+sel", "abs", "abs+sel", "abs+ft", "abs+ft+sel"]
TREND_KMH = 5.0


def train_target_times(df: pd.DataFrame, fold: tuple, lookback: int, train_frac: float = 0.8) -> np.ndarray:
    """訓練視窗的目標時間點（和 data.make_windows 的 NaN 篩選一致）。"""
    t = pd.to_datetime(df["time"]).reset_index(drop=True)
    x = df["speed"].to_numpy(dtype=float)
    _, train_end, test_end = fold
    if train_end is None:
        split = int(len(x) * train_frac)
    else:
        split = int((t < pd.Timestamp(train_end)).sum())
    seg = x[:split]
    n = len(seg) - lookback
    if n <= 0:
        return np.array([], dtype="datetime64[ns]")
    idx = np.arange(lookback)[None, :] + np.arange(n)[:, None]
    ok = ~np.isnan(seg[idx]).any(axis=1) & ~np.isnan(seg[lookback:])
    return t[lookback:split].to_numpy()[ok]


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


def load_fold(data_dir: Path, fold: tuple, lookback: int, calendar: str) -> list[dict]:
    clients = []
    for c in load_manifest(data_dir)["clients"]:
        df = read_vd_csv(data_dir / c["file"])
        d = split_with_times(df, fold, lookback, calendar)
        if len(d["y_train"]) == 0 or len(d["y_test"]) == 0:
            continue
        d["t_train"] = train_target_times(df, fold, lookback)
        assert len(d["t_train"]) == len(d["y_train"])
        d["vdid"] = c["vdid"]
        clients.append(d)
    return clients


def local_finetune(p: dict, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int, lr: float,
                   rng: np.random.Generator) -> dict:
    """本地微調（不加雜訊、整批梯度範數裁到 1.0 防發散）；結果只留在這台 VD。"""
    q, n_steps, expected = sampling(len(y), batch_size)
    for _ in range(epochs):
        for _ in range(n_steps):
            m = rng.random(len(y)) < q
            if not m.any():
                continue
            gs = per_sample_grads(p, X[m], y[m])
            g = {k: v.sum(0) / expected for k, v in gs.items()}
            norm = float(np.sqrt(sum((v.astype(np.float64) ** 2).sum() for v in g.values())))
            f = min(1.0, 1.0 / (norm + 1e-6))
            p = {k: (p[k] - lr * f * g[k]).astype(np.float32) for k in p}
    return p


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
        tt = pd.DatetimeIndex(d["t_test"])
        km = vd_km(d["vdid"])
        cols = {"vdid": d["vdid"], "dir": "北向" if vd_direction(d["vdid"]) == "N" else "南向", "km": km,
                "region": region(km), "time": tt, "band": time_band(tt.hour + tt.minute / 60),
                "date": tt.normalize(), "y": y.astype(np.float32), "last": raw[:, -1].astype(np.float32),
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
        avg = {}
        for m in METHODS:
            stack = np.stack([df[df["seed"] == s][f"e_{m}"].to_numpy() for s in seeds], 1)
            base[f"ae_{m}"] = np.abs(stack).mean(1)                 # 各 seed 絕對誤差平均（＝seed 平均 MAE 的逐筆版）
            base[f"se_{m}"] = stack.mean(1)                         # 有號誤差（seed 平均）
            for i, s in enumerate(seeds):
                base[f"ae_{m}_s{s}"] = np.abs(stack[:, i])
            avg[m] = base[f"ae_{m}"]
        base["ae_naive"] = base["e_naive"].abs()
        for gname, fn in GROUPS.items():
            sub = base[np.asarray(fn(base))]
            if len(sub) == 0:
                continue
            nv = float(sub["ae_naive"].mean())
            mb = float(sub["ae_base"].mean())
            for m in METHODS:
                per_seed = [float(sub[f"ae_{m}_s{s}"].mean()) for s in seeds]
                mae = float(np.mean(per_seed))
                d1 = sub.assign(d=sub[f"ae_{m}"] - sub["ae_naive"]).groupby("date")["d"].agg(["sum", "count"])
                lo, hi = day_bootstrap(d1["sum"].to_numpy(), d1["count"].to_numpy(), rng)
                d2 = sub.assign(d=sub[f"ae_{m}"] - sub["ae_base"]).groupby("date")["d"].agg(["sum", "count"])
                blo, bhi = day_bootstrap(d2["sum"].to_numpy(), d2["count"].to_numpy(), rng)
                rows.append({"fold": fold, "group": gname, "method": m, "n": len(sub), "days": len(d1),
                             "vds": sub["vdid"].nunique(), "mae": mae,
                             "mae_seeds": " / ".join(f"{v:.3f}" for v in per_seed), "naive": nv,
                             "improve_pct": 100 * (1 - mae / nv), "seeds_beat_naive": sum(v < nv for v in per_seed),
                             "vs_naive_lo": lo, "vs_naive_hi": hi, "vs_base": mae - mb, "vs_base_lo": blo,
                             "vs_base_hi": bhi, "bias": float(sub[f"se_{m}"].mean())})
    return pd.DataFrame(rows)


def error_sources(all_df: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    """base 模型的誤差來源：各弱點 × 速度趨勢的樣本占比、MAE、naive、有號偏差。"""
    rows = []
    for fold, df in all_df.groupby("fold", sort=False):
        b = df[df["seed"] == seeds[0]].reset_index(drop=True)
        se = np.stack([df[df["seed"] == s]["e_base"].to_numpy() for s in seeds], 1)
        b["ae"], b["se"] = np.abs(se).mean(1), se.mean(1)
        for gname, fn in GROUPS.items():
            sub = b[np.asarray(fn(b))]
            for tr in ["下降", "平穩", "回升"]:
                s2 = sub[sub["trend"] == tr]
                if len(s2) == 0:
                    continue
                rows.append({"fold": fold, "group": gname, "trend": tr, "share": len(s2) / len(sub),
                             "mae": float(s2["ae"].mean()), "naive": float(s2["e_naive"].abs().mean()),
                             "bias": float(s2["se"].mean()),
                             "err_share": float(s2["ae"].sum() / sub["ae"].sum())})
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="results/weak_spot")
    p.add_argument("--folds", nargs="+", default=["main", "w3", "w4"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--sigma", type=float, default=1.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--nodp-grad-clip", type=float, default=1.0)
    p.add_argument("--ft-epochs", type=int, default=2)
    p.add_argument("--ft-lr", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--lookback", type=int, default=12)
    p.add_argument("--calendar", default="tod")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    data_dir = Path(a.data_dir).resolve()
    a.n_vd = len(load_manifest(data_dir)["clients"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folds = [parse_fold(f) for f in a.folds]
    jobs = [(str(data_dir), f, s, a) for f in folds for s in a.seeds]
    with Pool(min(a.workers, len(jobs))) as pool:
        frames = pool.map(_job, jobs, chunksize=1)
    all_df = pd.concat(frames, ignore_index=True)
    summary = summarize(all_df, a.seeds)
    src = error_sources(all_df, a.seeds)
    summary.to_csv(out / "groups.csv", index=False, encoding="utf-8")
    src.to_csv(out / "error_sources.csv", index=False, encoding="utf-8")
    md = markdown(summary, src, a)
    (out / "summary.md").write_text(md, encoding="utf-8")
    cfg = dict(vars(a))
    cfg["folds_resolved"] = [list(f) for f in folds]
    cfg["data_dir"] = str(data_dir)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
