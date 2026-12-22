#!/usr/bin/env python3
"""全線多時段評估：單一國道全線（南北向，國道 1 號、3 號等）× 路段 × 時段（晨峰／昏峰／離峰／夜間）× 平日／假日。

和主實驗同一個模型與評估方式：殘差 MLP（12 筆車速＋時段 sin/cos → 下一個 5 分鐘車速）、
每台 VD 一個 client、FedAvg 20 輪、record-level DP-SGD（σ=1.1、C=1.0）或無 DP 對照、
依時間切訓練／測試、標準化只用訓練段、對照「下一筆＝最後一筆」（naive，維持現狀）。
VD 端訓練用 edge_numpy（和 Opacus 同一個 DP-SGD 演算法，只靠 numpy），不需要 Flower／PyTorch，
所以數字只和本腳本裡的 naive、其他設定互相比，不直接和 Flower 主實驗的小數點後三位比。

切法（--folds，可多選）：
  main  和主實驗相同：每台 VD 前 80% 訓練、後 20% 測試（28 天資料約 3/26 晚～3/31）
  w3    3/4～3/17 訓練，3/18（一）～3/24（日）整週測試
  w4    3/4～3/24 訓練，3/25（一）～3/31（日）整週測試
  也可以寫成 名稱:訓練截止日:測試截止日（不含），例如 w2:2024-03-11:2024-03-18

分組（看「目標時間點」，台北時間）：
  時段  晨峰 07:00–09:00、昏峰 17:00–19:00、夜間 22:00–06:00、離峰＝其餘
  日別  平日（週一～五）、假日（週六、日；2024 年 3 月沒有國定假日）
  路段  北段 km < 100（約基隆–新竹）、中段 100–250（約新竹–雲林）、南段 ≥ 250（約雲林–高雄），再分北向／南向

範例：
  python scripts/nationwide_eval.py --data-dir data/processed_28d_256 --out results/nationwide
  python scripts/nationwide_eval.py --data-dir data/n3 --out results/n1_to_n3 --models-from results/n1/models   # 換路測試
  python scripts/nationwide_eval.py --data-dir data/processed_28d_256 --folds main --configs dp --seeds 1 --rounds 5   # 快速試跑
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import calendar_features, load_manifest, read_vd_csv, split_series  # noqa: E402
from edge_numpy import dp_train, per_sample_grads, predict, sampling  # noqa: E402
from mec import vd_direction, vd_km  # noqa: E402

KEYS = ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"]
FOLDS = {"w3": ("2024-03-18", "2024-03-25"), "w4": ("2024-03-25", "2024-04-01")}
BANDS = ["晨峰", "昏峰", "離峰", "夜間"]
REGIONS = ["北段", "中段", "南段"]
JAM_KMH = 60.0
ORDER = {"region": REGIONS, "dir": ["北向", "南向"], "band": BANDS, "daytype": ["平日", "假日"]}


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


def init_params(n_in: int, hidden: int, rng: np.random.Generator) -> dict:
    """和 torch.nn.Linear 預設初始化同分佈（同 scripts/mec_sim.py）。"""
    shapes = [(hidden, n_in), (hidden,), (hidden, hidden), (hidden,), (1, hidden), (1,)]
    fans = [n_in, n_in, hidden, hidden, hidden, hidden]
    return {k: rng.uniform(-1 / np.sqrt(f), 1 / np.sqrt(f), s).astype(np.float32)
            for k, s, f in zip(KEYS, shapes, fans)}


def parse_fold(spec: str) -> tuple[str, str | None, str | None]:
    if spec == "main":
        return "main", None, None
    if spec in FOLDS:
        return (spec, *FOLDS[spec])
    name, train_end, test_end = spec.split(":")
    return name, train_end, test_end


def split_with_times(df: pd.DataFrame, fold: tuple, lookback: int, calendar: str, train_frac: float = 0.8) -> dict:
    """和 data.split_series 完全相同的切法與視窗，另外回傳每個測試樣本的目標時間點。

    fold 是 main 時用 train_frac；否則訓練段到 train_end（不含）、測試段到 test_end（不含）。
    """
    t = pd.to_datetime(df["time"]).reset_index(drop=True)
    x = df["speed"].to_numpy(dtype=float)
    _, train_end, test_end = fold
    if train_end is None:
        end, split = len(x), int(len(x) * train_frac)
    else:
        end = int((t < pd.Timestamp(test_end)).sum())
        split = int((t < pd.Timestamp(train_end)).sum())
        if not 0 < split < end:
            raise ValueError(f"切點不在資料範圍內：{fold}")
    x, t = x[:end], t[:end]
    cal = calendar_features(t, calendar) if calendar else None
    d = split_series(x, lookback, (split + 0.5) / end, 1, cal)   # +0.5：讓 int(len×frac) 剛好等於 split
    assert d["split_index"] == split
    seg = x[split:]
    n = len(seg) - lookback
    if n > 0 and np.isfinite(d["mean"]):   # 訓練段全缺時 split_series 不產生測試視窗，呼叫端會略過這台
        idx = np.arange(lookback)[None, :] + np.arange(n)[:, None]
        ok = ~np.isnan(seg[idx]).any(axis=1) & ~np.isnan(seg[lookback:])
        d["t_test"] = t[split + lookback:].to_numpy()[ok]
    else:
        d["t_test"] = np.array([], dtype="datetime64[ns]")
    assert len(d["t_test"]) == len(d["y_test"])
    return d


def load_fold(data_dir: Path, fold: tuple, lookback: int, calendar: str) -> list[dict]:
    clients = []
    for c in load_manifest(data_dir)["clients"]:
        d = split_with_times(read_vd_csv(data_dir / c["file"]), fold, lookback, calendar)
        if len(d["y_train"]) == 0 or len(d["y_test"]) == 0:
            print(f"略過 {c['vdid']}（{fold[0]} 有效視窗不足）", flush=True)
            continue
        d["vdid"] = c["vdid"]
        clients.append(d)
    return clients


def sgd_train(p: dict, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int, lr: float,
              grad_clip: float, rng: np.random.Generator) -> dict:
    """無 DP 對照：同樣 Poisson 取樣的小批次 SGD（MSE），grad_clip > 0 時把整批梯度的範數裁到 grad_clip
    （同 Flower 主實驗的 nodp-grad-clip：只穩定訓練，沒有隱私保證）。"""
    q, n_steps, expected = sampling(len(y), batch_size)
    for _ in range(epochs):
        for _ in range(n_steps):
            m = rng.random(len(y)) < q
            if not m.any():
                continue
            gs = per_sample_grads(p, X[m], y[m])
            g = {k: v.sum(0) / expected for k, v in gs.items()}
            norm = float(np.sqrt(sum((v.astype(np.float64) ** 2).sum() for v in g.values())))
            f = min(1.0, grad_clip / (norm + 1e-6)) if grad_clip > 0 else 1.0
            p = {k: (p[k] - lr * f * g[k]).astype(np.float32) for k in p}
    return p


def train_fedavg(clients: list[dict], a, use_dp: bool, seed: int) -> dict:
    n_in = clients[0]["X_train"].shape[1]
    g = init_params(n_in, a.hidden, np.random.default_rng([seed, 0]))
    w = np.array([len(d["y_train"]) for d in clients], dtype=np.float64)
    w /= w.sum()
    for rnd in range(1, a.rounds + 1):
        acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in g.items()}
        for pid, d in enumerate(clients):
            rng = np.random.default_rng([seed, pid, rnd])
            if use_dp:
                local, _, _ = dp_train(dict(g), d["X_train"], d["y_train"], a.local_epochs, a.batch_size, a.lr,
                                       a.sigma, a.clip, rng)
            else:
                local = sgd_train(dict(g), d["X_train"], d["y_train"], a.local_epochs, a.batch_size, a.lr,
                                  a.nodp_grad_clip, rng)
            for k in acc:
                acc[k] += w[pid] * local[k]
        g = {k: v.astype(np.float32) for k, v in acc.items()}
    return g


def errors_frame(g: dict, clients: list[dict]) -> pd.DataFrame:
    parts = []
    for d in clients:
        X, y = d["X_test"], d["y_test"]
        pred = predict(g, X) * d["std"] + d["mean"]
        yk = y * d["std"] + d["mean"]
        naive = X[:, -1] * d["std"] + d["mean"]
        tt = pd.DatetimeIndex(d["t_test"])
        km = vd_km(d["vdid"])
        parts.append(pd.DataFrame({
            "vdid": d["vdid"], "dir": "北向" if vd_direction(d["vdid"]) == "N" else "南向", "km": km,
            "region": region(km), "time": tt,
            "band": time_band(tt.hour + tt.minute / 60), "daytype": np.where(tt.dayofweek >= 5, "假日", "平日"),
            "date": tt.normalize(), "y": yk.astype(np.float32),
            "err": np.abs(pred - yk).astype(np.float32), "err_naive": np.abs(naive - yk).astype(np.float32)}))
    df = pd.concat(parts, ignore_index=True)
    for col, cats in ORDER.items():   # 表格依路段、時段的自然順序排，不照筆畫
        df[col] = pd.Categorical(df[col], categories=cats, ordered=True)
    return df


_CACHE: dict = {}


def _job(args):
    data_dir, fold, cfg, seed, a = args
    key = (str(data_dir), fold)
    if key not in _CACHE:
        _CACHE[key] = load_fold(Path(data_dir), fold, a.lookback, a.calendar)
    clients = _CACHE[key]
    t0 = time.time()
    name = f"{fold[0]}_{cfg}_s{seed}.npz"
    if a.models_from:   # 換路測試：沿用別條路訓練好的模型，這條路不訓練（標準化仍用這條路自己的訓練段）
        with np.load(Path(a.models_from) / name) as z:
            g = {k: z[k] for k in KEYS}
    else:
        g = train_fedavg(clients, a, cfg == "dp", seed)
        (Path(a.out) / "models").mkdir(parents=True, exist_ok=True)
        np.savez(Path(a.out) / "models" / name, **g)
    df = errors_frame(g, clients)
    df["fold"], df["config"], df["seed"] = fold[0], cfg, seed
    print(f"{fold[0]:5s} {cfg:5s} seed={seed}  VD={len(clients)}  MAE={df['err'].mean():.3f}  "
          f"naive={df['err_naive'].mean():.3f}  {time.time() - t0:.0f}s", flush=True)
    return df


GROUPINGS = {
    "全部": [],
    "方向": ["dir"],
    "路段×方向": ["region", "dir"],
    "時段": ["band"],
    "日別": ["daytype"],
    "時段×日別": ["band", "daytype"],
    "路段×時段": ["region", "band"],
}


def day_bootstrap(diff_by_day: np.ndarray, n_by_day: np.ndarray, rng: np.random.Generator, b: int = 2000):
    """按天重抽：每天的誤差差值總和與樣本數一起抽，回傳平均差值的 95% 區間。"""
    k = len(diff_by_day)
    if k < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, k, size=(b, k))
    stats = diff_by_day[idx].sum(1) / np.maximum(n_by_day[idx].sum(1), 1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarize(all_df: pd.DataFrame, seed_list: list[int]) -> pd.DataFrame:
    """每個（切法、設定、分組）：各 seed MAE、naive、改善幅度、贏 naive 的 seed 數、按天 bootstrap 的差值區間。"""
    rows = []
    rng = np.random.default_rng(0)
    for (fold, cfg), df in all_df.groupby(["fold", "config"], sort=False):
        # 同一個測試樣本在各 seed 都一樣（資料不變、只換初始化與取樣）：先把各 seed 的誤差並排
        base = df[df["seed"] == seed_list[0]].reset_index(drop=True)
        errs = np.stack([df[df["seed"] == s]["err"].to_numpy() for s in seed_list], 1)
        base["err_mean"] = errs.mean(1)
        for s_i, s in enumerate(seed_list):
            base[f"err_s{s}"] = errs[:, s_i]
        base["jam"] = base["y"] < JAM_KMH
        for gname, cols in GROUPINGS.items():
            groups = [((), base)] if not cols else base.groupby(cols, sort=True, observed=True)
            for key, sub in groups:
                key = key if isinstance(key, tuple) else (key,)
                per_seed = [float(sub[f"err_s{s}"].mean()) for s in seed_list]
                nv = float(sub["err_naive"].mean())
                by_day = sub.assign(d=sub["err_mean"] - sub["err_naive"]).groupby("date")["d"].agg(["sum", "count"])
                lo, hi = day_bootstrap(by_day["sum"].to_numpy(), by_day["count"].to_numpy(), rng)
                jam = sub[sub["jam"]]
                rows.append({
                    "fold": fold, "config": cfg, "grouping": gname, "group": "／".join(map(str, key)) or "全部",
                    "n": len(sub), "days": len(by_day), "vds": sub["vdid"].nunique(),
                    "mae": float(np.mean(per_seed)), "mae_seeds": " / ".join(f"{m:.3f}" for m in per_seed),
                    "naive": nv, "improve_pct": 100 * (1 - np.mean(per_seed) / nv) if nv else float("nan"),
                    "seeds_beat_naive": sum(m < nv for m in per_seed),
                    "diff": float(np.mean(per_seed)) - nv, "diff_lo": lo, "diff_hi": hi,
                    "jam_share": float(sub["jam"].mean()),
                    "jam_mae": float(jam["err_mean"].mean()) if len(jam) else float("nan"),
                    "jam_naive": float(jam["err_naive"].mean()) if len(jam) else float("nan"),
                })
    return pd.DataFrame(rows)


def per_vd(all_df: pd.DataFrame) -> pd.DataFrame:
    g = all_df.groupby(["fold", "config", "vdid", "dir", "km", "region"], observed=True)
    out = g.agg(n=("err", "size"), mae=("err", "mean"), naive=("err_naive", "mean"),
                jam_share=("y", lambda v: float((v < JAM_KMH).mean()))).reset_index()
    out["n"] //= all_df["seed"].nunique()
    out["improve_pct"] = 100 * (1 - out["mae"] / out["naive"])
    return out


def road_name(vdids) -> str:
    """VDID（VD-N3-S-…）→「國道 3 號」；多條國道用頓號相連。"""
    nums = sorted({int(m.group(1)) for v in vdids if (m := re.match(r"VD-N(\d+)", v))})
    return "國道 " + "、".join(map(str, nums)) + " 號"


def markdown(summary: pd.DataFrame, vd: pd.DataFrame, a) -> str:
    lines = [f"# {road_name(vd['vdid'])}全線分路段、分時段評估（{a.n_vd} 台 VD、{a.rounds} 輪 FedAvg、seeds {a.seeds}）", "",
             "MAE 單位 km/h；改善＝比 naive（下一筆＝最後一筆）少幾 %；區間＝模型−naive 按天重抽的 95% 區間（3 seed 平均預測）。", ""]
    for (fold, cfg), s in summary.groupby(["fold", "config"], sort=False):
        lines += [f"## 切法 {fold}、{'DP σ=' + str(a.sigma) if cfg == 'dp' else '無 DP'}", "",
                  "| 分組 | 組別 | 樣本 | 天 | VD | MAE | naive | 改善 | 贏 naive 的 seed | 模型−naive [95%] | 塞車占比 | 塞車 MAE／naive |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in s.itertuples():
            lines.append(f"| {r.grouping} | {r.group} | {r.n} | {r.days} | {r.vds} | {r.mae:.3f} | {r.naive:.3f} | "
                         f"{r.improve_pct:+.1f}% | {r.seeds_beat_naive}/{len(a.seeds)} | {r.diff:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | "
                         f"{r.jam_share:.1%} | {r.jam_mae:.2f}／{r.jam_naive:.2f} |")
        v = vd[(vd["fold"] == fold) & (vd["config"] == cfg)]
        lose = v[v["mae"] >= v["naive"]].sort_values("improve_pct")
        lines += ["", f"贏 naive 的 VD：{(v['mae'] < v['naive']).sum()}／{len(v)}（seed 平均誤差）。"]
        if len(lose):
            lines.append("輸 naive 的 VD：" + "、".join(f"{r.vdid}（{r.improve_pct:+.1f}%）" for r in lose.head(10).itertuples())
                         + ("…" if len(lose) > 10 else ""))
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="results/nationwide")
    p.add_argument("--folds", nargs="+", default=["main", "w3", "w4"])
    p.add_argument("--configs", nargs="+", default=["dp", "nodp"], choices=["dp", "nodp"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--sigma", type=float, default=1.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--nodp-grad-clip", type=float, default=1.0,
                   help="無 DP 對照組的整批梯度範數上限（0 = 不裁剪；lr 0.2 不裁剪時 256 台有 seed 發散成 NaN）")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--lookback", type=int, default=12)
    p.add_argument("--calendar", default="tod")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--models-from", help="另一次執行的 <out>/models；給了就不訓練，直接拿那些模型測這份資料")
    a = p.parse_args(argv)
    data_dir = Path(a.data_dir).resolve()
    a.n_vd = len(load_manifest(data_dir)["clients"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    folds = [parse_fold(f) for f in a.folds]
    jobs = [(str(data_dir), f, c, s, a) for f in folds for c in a.configs for s in a.seeds]
    with Pool(min(a.workers, len(jobs))) as pool:
        frames = pool.map(_job, jobs, chunksize=1)
    all_df = pd.concat(frames, ignore_index=True)

    summary = summarize(all_df, a.seeds)
    vd = per_vd(all_df)
    summary.to_csv(out / "groups.csv", index=False, encoding="utf-8")
    vd.to_csv(out / "per_vd.csv", index=False, encoding="utf-8")
    md = markdown(summary, vd, a)
    (out / "summary.md").write_text(md, encoding="utf-8")
    cfg = {k: v for k, v in vars(a).items()}
    cfg["folds_resolved"] = [list(f) for f in folds]
    cfg["data_dir"] = str(data_dir)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
