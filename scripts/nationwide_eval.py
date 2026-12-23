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

import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from evalkit import (BANDS, FED, JAM_KMH, REGIONS, add_options, day_ci, init_params, load_params, make_out,  # noqa: F401
                     parser, region, sample_info, save_report, score, stack_seeds, time_band)
from data import calendar_features, load_manifest, read_vd_csv, split_series
from edge_numpy import dp_train, grad_sum, per_sample_grads, predict, sampling

FOLDS = {"w3": ("2024-03-18", "2024-03-25"), "w4": ("2024-03-25", "2024-04-01")}
ORDER = {"region": REGIONS, "dir": ["北向", "南向"], "band": BANDS, "daytype": ["平日", "假日"]}


def parse_fold(spec: str) -> tuple[str, str | None, str | None]:
    if spec == "main":
        return "main", None, None
    if spec in FOLDS:
        return (spec, *FOLDS[spec])
    name, train_end, test_end = spec.split(":")
    return name, train_end, test_end


def window_times(t: pd.Series, x: np.ndarray, lookback: int) -> np.ndarray:
    """每個有效視窗的目標時間點（輸入和目標都沒有缺值，和 data.make_windows 的篩選一致）。"""
    if len(x) <= lookback:
        return np.array([], dtype="datetime64[ns]")
    ok = ~np.isnan(np.lib.stride_tricks.sliding_window_view(x, lookback + 1)).any(axis=1)
    return t[lookback:].to_numpy()[ok]


def split_with_times(df: pd.DataFrame, fold: tuple, lookback: int, calendar: str, train_frac: float = 0.8) -> dict:
    """和 data.split_series 完全相同的切法與視窗，另外回傳每個訓練／測試樣本的目標時間點。

    fold 是 main 時用 train_frac；否則訓練段到 train_end（不含）、測試段到 test_end（不含）。
    """
    t = pd.to_datetime(df["time"]).reset_index(drop=True)
    x = df["speed"].to_numpy(dtype=float)
    _, train_end, test_end = fold
    if train_end is None:
        end, split = len(x), int(len(x) * train_frac)
    else:
        split, end = (int((t < pd.Timestamp(e)).sum()) for e in (train_end, test_end))
        if not 0 < split < end:
            raise ValueError(f"切點不在資料範圍內：{fold}")
    x, t = x[:end], t[:end]
    cal = calendar_features(t, calendar) if calendar else None
    d = split_series(x, lookback, (split + 0.5) / end, 1, cal)   # +0.5：讓 int(len×frac) 剛好等於 split
    assert d["split_index"] == split
    z = x - d["mean"]   # 訓練段全缺時平均是 NaN，兩段都不會有視窗
    d["t_train"], d["t_test"] = window_times(t[:split], z[:split], lookback), window_times(t[split:], z[split:], lookback)
    assert len(d["t_test"]) == len(d["y_test"]) and len(d["t_train"]) == len(d["y_train"])
    return d


def load_fold(data_dir: Path, fold: tuple, lookback: int, calendar: str) -> list[dict]:
    clients = []
    for c in load_manifest(data_dir)["clients"]:
        d = split_with_times(read_vd_csv(data_dir / c["file"]), fold, lookback, calendar)
        if len(d["y_train"]) == 0 or len(d["y_test"]) == 0:
            print(f"略過 {c['vdid']}（{fold[0]} 有效視窗不足）", flush=True)
            continue
        clients.append(d | {"vdid": c["vdid"]})
    return clients


def local_finetune(p: dict, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int, lr: float,
                   rng: np.random.Generator, loss: str = "mse", grad_clip: float = 1.0,
                   grads=grad_sum) -> dict:
    """不加雜訊的小批次 SGD（Poisson 取樣）：整批梯度的範數裁到 grad_clip 防發散（0 = 不裁），沒有隱私保證。
    用在本機微調（結果只留在這台 VD）和無 DP 對照組（同 Flower 主實驗的 nodp-grad-clip）。"""
    q, n_steps, expected = sampling(len(y), batch_size)
    for _ in range(epochs * n_steps):
        m = rng.random(len(y)) < q
        if not m.any():
            continue
        g = {k: v / expected for k, v in grads(p, X[m], y[m], loss=loss).items()}
        norm = float(np.sqrt(sum((v.astype(np.float64) ** 2).sum() for v in g.values())))
        f = min(1.0, grad_clip / (norm + 1e-6)) if grad_clip > 0 else 1.0
        p = {k: (p[k] - lr * f * g[k]).astype(np.float32) for k in p}
    return p


def _expanded_grads(p: dict, X: np.ndarray, y: np.ndarray, loss: str) -> dict:
    """同 grad_sum，但逐筆展開再相加：捨入順序不同，無 DP 對照組沿用這個才能重現先前紀錄的數字。"""
    return {k: v.sum(0) for k, v in per_sample_grads(p, X, y).items()}


def train_fedavg(clients: list[dict], a, use_dp: bool, seed: int) -> dict:
    g = init_params(clients[0]["X_train"].shape[1], a.hidden, np.random.default_rng([seed, 0]))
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
                local = local_finetune(g, d["X_train"], d["y_train"], a.local_epochs, a.batch_size, a.lr, rng,
                                       grad_clip=a.nodp_grad_clip, grads=_expanded_grads)
            for k in acc:
                acc[k] += w[pid] * local[k]
        g = {k: v.astype(np.float32) for k, v in acc.items()}
    return g


def errors_frame(g: dict, clients: list[dict]) -> pd.DataFrame:
    parts = []
    for d in clients:
        X, info = d["X_test"], sample_info(d)
        pred, y, naive = (z * d["std"] + d["mean"] for z in (predict(g, X), d["y_test"], X[:, -1]))
        parts.append(pd.DataFrame({
            **info, "daytype": np.where(info["time"].dayofweek >= 5, "假日", "平日"), "y": y.astype(np.float32),
            "err": np.abs(pred - y).astype(np.float32), "err_naive": np.abs(naive - y).astype(np.float32)}))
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
        g = load_params(Path(a.models_from) / name)
    else:
        g = train_fedavg(clients, a, cfg == "dp", seed)
        np.savez(make_out(Path(a.out) / "models") / name, **g)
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


def summarize(all_df: pd.DataFrame, seed_list: list[int]) -> pd.DataFrame:
    """每個（切法、設定、分組）：各 seed MAE、naive、改善幅度、贏 naive 的 seed 數、按天 bootstrap 的差值區間。"""
    rows = []
    rng = np.random.default_rng(0)
    for (fold, cfg), df in all_df.groupby(["fold", "config"], sort=False):
        base = df[df["seed"] == seed_list[0]].reset_index(drop=True)
        errs = stack_seeds(df, seed_list, "err")
        for gname, cols in GROUPINGS.items():
            for key, sub in base.groupby(cols, sort=True, observed=True) if cols else [((), base)]:
                key = key if isinstance(key, tuple) else (key,)
                err = errs[sub.index]
                naive, jam = sub["err_naive"].to_numpy(float), (sub["y"] < JAM_KMH).to_numpy()
                s = score(err, naive)
                lo, hi = day_ci(err.mean(1) - naive, sub["date"], rng)
                rows.append({
                    "fold": fold, "config": cfg, "grouping": gname, "group": "／".join(map(str, key)) or "全部",
                    "n": len(sub), "days": sub["date"].nunique(), "vds": sub["vdid"].nunique(), **s,
                    "diff": s["mae"] - s["naive"], "diff_lo": lo, "diff_hi": hi, "jam_share": jam.mean(),
                    "jam_mae": err[jam].mean() if jam.any() else float("nan"),
                    "jam_naive": naive[jam].mean() if jam.any() else float("nan")})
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
    p = parser(__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--configs", nargs="+", default=["dp", "nodp"], choices=["dp", "nodp"])
    p.add_argument("--models-from", help="另一次執行的 <out>/models；給了就不訓練，直接拿那些模型測這份資料")
    add_options(p, {"nodp_grad_clip": "無 DP 對照組的整批梯度範數上限（0 = 不裁剪；lr 0.2 不裁剪時 256 台有 seed 發散成 NaN）"},
                out="results/nationwide", folds=["main", "w3", "w4"], seeds=[1, 2, 3], nodp_grad_clip=1.0, workers=4, **FED)
    a = p.parse_args(argv)
    data_dir = Path(a.data_dir).resolve()
    a.n_vd = len(load_manifest(data_dir)["clients"])
    out = make_out(a.out)

    folds = [parse_fold(f) for f in a.folds]
    jobs = [(str(data_dir), f, c, s, a) for f in folds for c in a.configs for s in a.seeds]
    with Pool(min(a.workers, len(jobs))) as pool:
        frames = pool.map(_job, jobs, chunksize=1)
    all_df = pd.concat(frames, ignore_index=True)

    summary, vd = summarize(all_df, a.seeds), per_vd(all_df)
    md = markdown(summary, vd, a)
    save_report(out, md, vars(a) | {"folds_resolved": folds, "data_dir": str(data_dir)}, groups=summary, per_vd=vd)
    print(md)


if __name__ == "__main__":
    main()
