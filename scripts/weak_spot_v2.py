#!/usr/bin/env python3
"""弱點改進第二輪（第 75 項）：接續 weak_spot_fix.py，回答四個沒解決的問題。

  1. sel 用訓練資料挑格子 → 改用獨立驗證段（selval：訓練段最後 --val-days 天，微調時沒看過）；
     另外比較全部 VD 共用一條規則（gate60 固定 60 km/h；gateval 在驗證段挑門檻）。
  2. 評分用 MAE、微調卻用 MSE → 微調改 L1（ftL1）。
  3. 塞車仍輸 naive → 除了「實際 < 60」（事後才知道），也看「最後一筆 < 60」（預測當下就知道）。
  4. 相鄰 VD 資訊值不值得分享 → 微調時加入同方向最近的下游／上游 VD 車速（nb），和同樣 epoch 數、不加的版本比。
     nb 沒有任何隱私保護，只用來估計「分享的好處有多少」。

全域模型和第 74 項的 base 相同（numpy DP-FedAvg）。先訓練並快取，再跑本機方法，改本機方法不用重訓：
  python scripts/weak_spot_v2.py --data-dir data/processed_28d_256 --out results/weak_spot_v2 --stage train
  python scripts/weak_spot_v2.py --data-dir data/processed_28d_256 --out results/weak_spot_v2 --stage eval
Flower 版訓練的模型存成 <out>/globals/<切法>_s<seed>.npz 後，只跑 eval 就能套同一套本機方法。
"""
from __future__ import annotations

import os
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # 每個行程一個 seed，BLAS 再開多緒只會互搶

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evalkit import (FED, JAM_KMH, add_options, day_ci, load_params, make_out, parser, sample_info, save_report,  # noqa: E402
                     score, stack_seeds)
from data import load_manifest, read_vd_csv  # noqa: E402
from edge_numpy import W0, predict  # noqa: E402
from mec import vd_direction, vd_km  # noqa: E402
from nationwide_eval import load_fold, local_finetune, parse_fold, train_fedavg  # noqa: E402
from weak_spot_fix import cells, select_mask  # noqa: E402

RAW = ["base", "ft", "ft+sel", "ft+selval", "ftL1", "ftx5", "ftx5+nb", "ftx5+nb5"]
GATED = ["base", "ft", "ftx5", "ftx5+nb"]          # 另外各出一個「最後一筆 < 60 就用 naive」的版本（+gate60）
METHODS = RAW + [m + "+gate60" for m in GATED] + ["ft+gateval"]
PAIRS = [("ft+selval", "ft+sel"), ("ftL1", "ft"), ("ftx5+nb", "ftx5"), ("ftx5+nb5", "ftx5"),
         ("ft+gate60", "ft+sel"), ("ft+gateval", "ft+gate60"), ("ftx5+gate60", "ft+sel"),
         ("ftx5+nb+gate60", "ftx5+gate60")]
SPEED_GRID = [0, 40, 50, 60, 70, 80]                # gateval 的候選：最後一筆低於多少就用 naive（0＝不用）
DROP_GRID = [-np.inf, -30, -20, -15, -10]           # 或 15 分鐘內降了多少以上就用 naive
STEP = np.timedelta64(5, "m")


def neighbors(vdids: list[str]) -> list[tuple[int | None, int | None]]:
    """每台 VD 同方向最近的（下游, 上游）索引；北向車往里程小的方向開。"""
    out = []
    for i, v in enumerate(vdids):
        ahead = -1 if vd_direction(v) == "N" else 1
        gap = [(ahead * (vd_km(u) - vd_km(v)), j) for j, u in enumerate(vdids)
               if j != i and vd_direction(u) == vd_direction(v)]
        down = min((g for g in gap if g[0] > 0), default=(None, None))[1]
        up = max((g for g in gap if g[0] < 0), default=(None, None))[1]
        out.append((down, up))
    return out


def neighbor_features(times: np.ndarray, series: list[pd.Series | None]) -> np.ndarray:
    """每個鄰居兩欄：預測當下的最後一筆、和 15 分鐘前相比的變化（標準化後；缺值補 0）。"""
    cols = []
    for s in series:
        if s is None:
            cols += [np.zeros(len(times))] * 2
            continue
        last = s.reindex(pd.DatetimeIndex(times - STEP)).to_numpy()
        cols += [last, last - s.reindex(pd.DatetimeIndex(times - 4 * STEP)).to_numpy()]
    return np.nan_to_num(np.stack(cols, 1)).astype(np.float32)


def widen(p: dict, n_extra: int) -> dict:
    """第一層前面加 n_extra 個權重為 0 的輸入：微調前輸出和全域模型完全相同。"""
    return {**p, W0: np.concatenate([np.zeros((p[W0].shape[0], n_extra), np.float32), p[W0]], 1)}


def vd_preds(g: dict, d: dict, nb: tuple[np.ndarray, np.ndarray], nb_std: np.ndarray, a, seed: int, pid: int):
    """一台 VD 各方法的測試預測（km/h）、驗證段上模型和 naive 的比較。"""
    kmh = lambda z: z * d["std"] + d["mean"]  # noqa: E731
    X, y, Xte = d["X_train"], d["y_train"], d["X_test"]
    last_tr, last_te, y_tr = kmh(X[:, -1]), kmh(Xte[:, -1]), kmh(y)
    cell_tr, cell_te = cells(d["t_train"], last_tr), cells(d["t_test"], last_te)
    err_naive = np.abs(last_tr - y_tr)
    # 視窗要整個落在驗證段才算驗證樣本，中間重疊的丟掉
    cut = d["t_train"].max() - np.timedelta64(a.val_days, "D")
    fit, val = d["t_train"] <= cut, d["t_train"] > cut + a.lookback * STEP

    def tune(p, Xt, yt, epochs, loss="mse"):
        return local_finetune(p, Xt, yt, epochs, a.batch_size, a.ft_lr, np.random.default_rng([seed, pid, 999]), loss)

    p = tune(dict(g), X, y, a.ft_epochs)
    pte = kmh(predict(p, Xte))
    out = {"naive": last_te, "base": kmh(predict(g, Xte)), "ft": pte,
           "ftL1": kmh(predict(tune(dict(g), X, y, a.ft_epochs, "l1"), Xte)),
           "ftx5": kmh(predict(tune(dict(g), X, y, 5 * a.ft_epochs), Xte))}
    sw = select_mask(np.abs(kmh(predict(p, X)) - y_tr), err_naive, cell_tr, cell_te)
    out["ft+sel"] = np.where(sw, last_te, pte)
    ev = np.abs(kmh(predict(tune(dict(g), X[fit], y[fit], a.ft_epochs), X[val])) - y_tr[val])
    out["ft+selval"] = np.where(select_mask(ev, err_naive[val], cell_tr[val], cell_te), last_te, pte)
    noise = np.random.default_rng([seed, pid, 5])
    for name, sd in (("ftx5+nb", 0.0), ("ftx5+nb5", 5.0)):     # nb5：鄰居分享前先加標準差 5 km/h 的雜訊
        n_tr, n_te = (x + (noise.normal(0, sd, x.shape) / nb_std).astype(np.float32) * (x != 0) for x in nb)
        q = tune(widen(g, n_tr.shape[1]), np.concatenate([n_tr, X], 1), y, 5 * a.ft_epochs)
        out[name] = kmh(predict(q, np.concatenate([n_te, Xte], 1)))
    val_df = pd.DataFrame({"gain": ev - err_naive[val], "last": last_tr[val],
                           "trend": last_tr[val] - kmh(X[val, -4])})
    return out, val_df


def pick_gate(val: pd.DataFrame) -> tuple[float, float]:
    """在全部 VD 的驗證段上挑一組共用門檻（最後一筆 < 車速門檻，或 15 分鐘變化 ≤ 降幅門檻 → naive）。
    gain＝模型誤差 − naive 誤差；選換掉後總誤差省最多的。"""
    g, last, tr = (val[c].to_numpy() for c in ("gain", "last", "trend"))
    return max(((v, d) for v in SPEED_GRID for d in DROP_GRID), key=lambda t: g[(last < t[0]) | (tr <= t[1])].sum())


@lru_cache(None)
def _load(data_dir: str, fold: tuple, lookback: int, calendar: str) -> list[dict]:
    return load_fold(Path(data_dir), fold, lookback, calendar)


def _clients(data_dir: str, fold: tuple, a) -> list[dict]:
    return _load(data_dir, fold, a.lookback, a.calendar)


def global_path(out: Path, fold: str, seed: int) -> Path:
    return out / "globals" / f"{fold}_s{seed}.npz"


def _train_job(args):
    data_dir, fold, seed, a = args
    path = global_path(Path(a.out), fold[0], seed)
    if path.exists():
        return
    t0 = time.time()
    g = train_fedavg(_clients(data_dir, fold, a), a, True, seed)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **g)
    tmp.replace(path)
    print(f"訓練 {path.name} {time.time() - t0:.0f}s", flush=True)


def vd_series(data_dir: str, vdid: str) -> pd.DataFrame:
    """一台 VD 的完整時間序列（以時間為索引）。"""
    file = next(c["file"] for c in load_manifest(data_dir)["clients"] if c["vdid"] == vdid)
    return read_vd_csv(Path(data_dir) / file).set_index("time")


def sample_cols(d: dict) -> dict:
    """一台 VD 每個測試樣本的分組欄位、實際車速、最後一筆與 15 分鐘變化（km/h）。"""
    s, X = sample_info(d), d["X_test"]
    return {"vdid": s["vdid"], "north": (s["region"], s["dir"]) == ("北段", "北向"), "band": s["band"], "time": s["time"],
            "date": s["date"], "y": d["y_test"] * d["std"] + d["mean"], "last": X[:, -1] * d["std"] + d["mean"],
            "trend": (X[:, -1] - X[:, -4]) * d["std"]}


def _eval_job(args):
    """一個（切法, seed）的一段 VD；同一組 VD 分段平行。"""
    data_dir, fold, seed, part, a = args
    clients = _clients(data_dir, fold, a)
    g = load_params(global_path(Path(a.out), fold[0], seed))
    ids = [d["vdid"] for d in clients]
    nbs = neighbors(ids)

    @lru_cache(None)
    def series(j):
        return None if j is None else (vd_series(data_dir, ids[j])["speed"] - clients[j]["mean"]) / clients[j]["std"]

    parts, vals = [], []
    for pid in range(part, len(clients), a.parts):
        d = clients[pid]
        nb = tuple(neighbor_features(d[t], [series(j) for j in nbs[pid]]) for t in ("t_train", "t_test"))
        nb_std = np.array([clients[j]["std"] if j is not None else 1.0 for j in nbs[pid] for _ in range(2)])
        preds, val = vd_preds(g, d, nb, nb_std, a, seed, pid)
        vals.append(val)
        cols = sample_cols(d)
        parts.append(pd.DataFrame(cols | {f"e_{m}": (p - cols["y"]).astype(np.float32) for m, p in preds.items()}))
    tag = {"fold": fold[0], "seed": seed}
    return pd.concat(parts, ignore_index=True).assign(**tag), pd.concat(vals).assign(**tag)


def add_gates(df: pd.DataFrame, val: pd.DataFrame) -> dict:
    """把 +gate60 與 ft+gateval 的誤差加進 df；回傳每個（切法, seed）選到的門檻。"""
    for m in GATED:
        df[f"e_{m}+gate60"] = df[f"e_{m}"].where(df["last"] >= JAM_KMH, df["e_naive"])
    picked, df["e_ft+gateval"] = {}, df["e_ft"]
    for (fold, seed), v in val.groupby(["fold", "seed"], sort=False):
        speed, drop = picked[f"{fold}_s{seed}"] = pick_gate(v)
        k = (df["fold"] == fold) & (df["seed"] == seed) & ((df["last"] < speed) | (df["trend"] <= drop))
        df.loc[k, "e_ft+gateval"] = df.loc[k, "e_naive"]
    return picked


GROUPS = {
    "全部": lambda d: np.ones(len(d), bool),
    "晨峰": lambda d: d["band"] == "晨峰",
    "北段北向": lambda d: d["north"],
    "事後：實際<60": lambda d: d["y"] < JAM_KMH,
    "事後：實際≥60": lambda d: d["y"] >= JAM_KMH,
    "當下：最後一筆<60": lambda d: d["last"] < JAM_KMH,
    "當下：最後一筆≥60": lambda d: d["last"] >= JAM_KMH,
    "當下極端：最後一筆<40": lambda d: d["last"] < 40,
    "當下極端：15 分鐘內已降≥20": lambda d: d["trend"] <= -20,
    "事後極端：下一筆再降≥20": lambda d: d["y"] - d["last"] <= -20,
    "剛開始塞（≥60→<60）": lambda d: (d["last"] >= JAM_KMH) & (d["y"] < JAM_KMH),
    "持續塞（<60→<60）": lambda d: (d["last"] < JAM_KMH) & (d["y"] < JAM_KMH),
    "剛解除（<60→≥60）": lambda d: (d["last"] < JAM_KMH) & (d["y"] >= JAM_KMH),
}


def summarize(df: pd.DataFrame, seeds: list[int], methods=METHODS, pair_list=PAIRS, groups=GROUPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳（各組各方法對 naive、PAIRS 的配對差）；區間是 seed 平均後按天重抽 95%。"""
    rows, pairs, rng = [], [], np.random.default_rng(0)
    for fold, f in df.groupby("fold", sort=False):
        f = f.sort_values(["vdid", "time"])
        ref = f[f["seed"] == seeds[0]].reset_index(drop=True)
        assert (stack_seeds(f, seeds, "y") == ref[["y"]].to_numpy()).all()
        ae = {m: np.abs(stack_seeds(f, seeds, f"e_{m}")) for m in ["naive"] + methods}
        for gname, fn in groups.items():
            k = np.asarray(fn(ref))
            date, naive = ref["date"][k], ae["naive"][k, 0]
            head = {"fold": fold, "group": gname}
            for m in methods:
                s = score(ae[m][k], naive)
                lo, hi = day_ci((ae[m] - ae["naive"])[k].mean(1), date, rng)
                rows.append({**head, "share": k.mean(), "n": int(k.sum()), "vds": ref["vdid"][k].nunique(),
                             "days": date.nunique(), "method": m, "mae": s["mae"], "naive": s["naive"],
                             "improve_pct": s["improve_pct"], "seeds_beat": s["seeds_beat_naive"],
                             "vs_naive": s["mae"] - s["naive"], "lo": lo, "hi": hi})
            for m, r in pair_list:
                diff = (ae[m] - ae[r])[k]
                lo, hi = day_ci(diff.mean(1), date, rng)
                pairs.append({**head, "pair": f"{m} − {r}", "diff": diff.mean(), "lo": lo, "hi": hi,
                              "seeds": " / ".join(f"{v:+.4f}" for v in diff.mean(0))})
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def markdown(s: pd.DataFrame, p: pd.DataFrame, methods=METHODS, title="弱點改進第二輪") -> str:
    out = [f"# {title}", "", "MAE km/h；區間為按天重抽 95%；配對差負＝前者較好。", ""]
    for fold in s["fold"].unique():
        t = s[s["fold"] == fold]
        out += [f"## 切法 {fold}", "", "| 組別 | 樣本數 | VD 數 | 占比 | naive | " + " | ".join(methods) + " |", "|---" * (5 + len(methods)) + "|"]
        for g, r in t.groupby("group", sort=False):
            v = r.set_index("method")["mae"]
            out.append(f"| {g} | {r['n'].iloc[0]:,} | {r['vds'].iloc[0]} | {r['share'].iloc[0]:.1%} | {r['naive'].iloc[0]:.3f} | "
                       + " | ".join(f"{v[m]:.3f}" for m in methods) + " |")
        out += ["", "| 組別 | 配對 | 差 [95%] | 各 seed |", "|---|---|---|---|"]
        for r in p[p["fold"] == fold].itertuples():
            out.append(f"| {r.group} | {r.pair} | {r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] | {r.seeds} |")
        out.append("")
    return "\n".join(out)


def plan_runs(a) -> tuple[Path, list[tuple]]:
    """建輸出資料夾，列出每個（資料, 切法, seed）；行程比組合多時，每組的 VD 再分 a.parts 段平行。"""
    data_dir = str(Path(a.data_dir).resolve())
    runs = [(data_dir, parse_fold(f), s) for f in a.folds for s in a.seeds]
    a.parts = max(1, -(-a.workers // len(runs)))
    return make_out(a.out), runs


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    add_options(p, {"val_days": "selval 的驗證段；7 天才同時有平日與假日"}, out="results/weak_spot_v2",
                folds=["main", "w3", "w4"], seeds=[1, 2, 3], rounds=20, val_days=7, ft_epochs=2, ft_lr=0.05, workers=9)
    p.set_defaults(**{k: v for k, v in FED.items() if k != "rounds"})
    a = p.parse_args(argv)
    out, runs = plan_runs(a)
    make_out(out / "globals")
    with Pool(a.workers) as pool:
        if a.stage != "eval":
            pool.map(_train_job, [(*r, a) for r in runs], chunksize=1)
        if a.stage == "train":
            return
        frames = pool.map(_eval_job, [(*r, i, a) for r in runs for i in range(a.parts)], chunksize=1)
    df = pd.concat([f for f, _ in frames], ignore_index=True)
    picked = add_gates(df, pd.concat([v for _, v in frames], ignore_index=True))
    df.to_pickle(out / "errors.pkl")
    summary, pairs = summarize(df, a.seeds)
    md = markdown(summary, pairs)
    save_report(out, md, vars(a) | {"gateval（車速, 降幅）": picked}, groups=summary, pairs=pairs)
    print(md, picked, sep="\n")


if __name__ == "__main__":
    main()
