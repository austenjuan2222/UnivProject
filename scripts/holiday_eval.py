#!/usr/bin/env python3
"""連假壓力測試：用連假前的資料訓練，把清明、春節當測試期，和同星期的平常日對照。

模型、FedAvg、DP-SGD 設定與本機微調（ft）、本機選擇（sel）都沿用 nationwide_eval／weak_spot_fix，這裡不改模型。
每個連假一個切法：28 天訓練 → 同一個凍結的模型同時測「連假」「連假前一天」「平常日對照」。
平常日對照的星期組成和連假完全相同（清明：週四～日 ×2 週；春節：週四～三 ×3 週），都在訓練期之後。

  python scripts/holiday_eval.py prep   --fold qm  --raw data/raw data/raw_holiday --vd-manifest data/processed_28d_n1_all471/manifest.json --data data/holiday_qm
  python scripts/holiday_eval.py run    --fold qm  --data data/holiday_qm --out results/holiday/qm
  python scripts/holiday_eval.py report --fold qm  --data data/holiday_qm --out results/holiday/qm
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
from edge_numpy import predict  # noqa: E402
from mec import vd_direction, vd_km  # noqa: E402
from nationwide_eval import BANDS, JAM_KMH, REGIONS, region, time_band, train_fedavg  # noqa: E402
from vd_preprocess import FREQ, _finalize, _partials, fill_short_gaps, safe_name  # noqa: E402
from weak_spot_fix import cells, load_fold, local_finetune, select_mask  # noqa: E402


def days(start: str, end: str) -> list[str]:
    """含頭含尾的日期清單。"""
    return [str(d.date()) for d in pd.date_range(start, end)]


# train_start 起訓練到 test_start（不含）；測試到 test_end（不含）
FOLDS = {
    "qm": {"name": "清明 2024", "train_start": "2024-02-21", "test_start": "2024-03-20", "test_end": "2024-04-08",
           "periods": {"連假": days("2024-04-04", "2024-04-07"),
                       "平常日": days("2024-03-21", "2024-03-24") + days("2024-03-28", "2024-03-31"),
                       "連假前一天": ["2024-04-03"], "平常日（前一天）": ["2024-03-20", "2024-03-27"]}},
    "cny": {"name": "春節 2024", "train_start": "2024-01-10", "test_start": "2024-02-07", "test_end": "2024-03-21",
            "periods": {"連假": days("2024-02-08", "2024-02-14"), "平常日": days("2024-02-29", "2024-03-20"),
                        "連假前一天": ["2024-02-07"],
                        "平常日（前一天）": ["2024-03-06", "2024-03-13", "2024-03-20"]}},
}
PAIRS = [("連假", "平常日"), ("連假前一天", "平常日（前一天）")]
METHODS = ["base", "base+ft", "base+ft+sel", "base+ft+gate60"]
MIN_DAYS, MIN_VDS, MIN_N = 3, 10, 1000   # 低於任一項就標「樣本不足，不下結論」


# ---------- prep ----------
def find_raw(raw_dirs: list[Path], day: str) -> Path:
    name = f"vd_minute_{day.replace('-', '')}.csv"
    for d in raw_dirs:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"{day} 沒有原始檔（找過 {[str(d) for d in raw_dirs]}）")


def _day_partials(args) -> pd.DataFrame:
    path, vdids = args
    df = pd.read_csv(path, usecols=["vdid", "time", "speed", "volume", "occupancy"], dtype={"vdid": str, "time": str})
    p = _partials(df[df["vdid"].isin(vdids)])
    num = p.columns.difference(["vdid", "bucket"])
    p[num] = p[num].astype(np.float32)
    p["vdid"] = pd.Categorical(p["vdid"], categories=vdids)
    return p


def prep(fold: dict, raw_dirs: list[Path], vdids: list[str], out: Path, workers: int = 4,
         min_valid_ratio: float = 0.8, max_gap: int = 3) -> dict:
    """和 vd_preprocess.preprocess 同樣的聚合與補缺口；VD 名單固定，只用「訓練期」有效率篩選（不看測試期）。"""
    last = str((pd.Timestamp(fold["test_end"]) - pd.Timedelta(days=1)).date())
    files = [find_raw(raw_dirs, d) for d in days(fold["train_start"], last)]
    with Pool(workers) as pool:
        allp = pd.concat(pool.map(_day_partials, [(f, vdids) for f in files], chunksize=1), ignore_index=True)
    index = pd.date_range(fold["train_start"], pd.Timestamp(fold["test_end"]) - pd.Timedelta(FREQ), freq=FREQ)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("VD-*.csv"):
        old.unlink()
    groups = {k: g.drop(columns="vdid") for k, g in allp.groupby("vdid", observed=True)}
    clients, dropped = [], {}
    for v in vdids:
        if v not in groups:
            dropped[v] = "期間內沒有資料"
            continue
        df = _finalize(groups[v], 3).reindex(index)
        df["speed"] = fill_short_gaps(df["speed"], max_gap)
        ratio = float(df.loc[df.index < fold["test_start"], "speed"].notna().mean())
        if ratio < min_valid_ratio:
            dropped[v] = f"訓練期有效率 {ratio:.1%}"
            continue
        df.rename_axis("time").reset_index().to_csv(out / f"{safe_name(v)}.csv", index=False, float_format="%.3f")
        clients.append({"partition": len(clients), "vdid": v, "file": f"{safe_name(v)}.csv", "valid_ratio": round(ratio, 4)})
    m = {"freq_minutes": 5, "start": str(index[0]), "end": str(index[-1]), "num_steps": len(index),
         "fold": fold, "requested": len(vdids), "dropped": dropped, "clients": clients}
    (out / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return m


# ---------- run ----------
def _train(args):
    data_dir, fold, seed, a = args
    t0 = time.time()
    clients = load_fold(Path(data_dir), ("holiday", fold["test_start"], fold["test_end"]), a.lookback, a.calendar)
    g = train_fedavg(clients, a, True, seed)
    keep = pd.DatetimeIndex(sorted({d for ds in fold["periods"].values() for d in ds}))
    parts = []
    for pid, d in enumerate(clients):
        kmh = lambda z: z * d["std"] + d["mean"]  # noqa: E731
        ft = local_finetune(dict(g), d["X_train"], d["y_train"], a.ft_epochs, a.batch_size, a.ft_lr,
                            np.random.default_rng([seed, pid, 999]))
        m = pd.DatetimeIndex(d["t_test"]).normalize().isin(keep)
        X, y, t = d["X_test"][m], kmh(d["y_test"][m]), d["t_test"][m]
        raw = kmh(X[:, -a.lookback:])
        last_tr, y_tr = kmh(d["X_train"][:, -1]), kmh(d["y_train"])
        p_ft = kmh(predict(ft, X))
        sw = select_mask(np.abs(kmh(predict(ft, d["X_train"])) - y_tr), np.abs(last_tr - y_tr),
                         cells(d["t_train"], last_tr), cells(t, raw[:, -1]))
        parts.append(pd.DataFrame({
            "vdid": d["vdid"], "time": t, "y": y, "last": raw[:, -1], "trend": raw[:, -1] - raw[:, -4],
            "base": kmh(predict(g, X)), "base+ft": p_ft, "base+ft+sel": np.where(sw, raw[:, -1], p_ft)}))
    df = pd.concat(parts, ignore_index=True)
    num = df.columns.difference(["vdid", "time"])
    df[num] = df[num].astype(np.float32)
    df["vdid"] = df["vdid"].astype("category")
    df.to_pickle(Path(a.out) / f"pred_s{seed}.pkl")
    print(f"seed={seed} VD={len(clients)} n={len(df)} {time.time() - t0:.0f}s", flush=True)


# ---------- report ----------
def load_preds(out: Path, seeds: list[int], fold: dict) -> pd.DataFrame:
    """各 seed 合併：ae_<方法>_s<seed>、ae_naive、se_<方法>（有號，seed 平均）與分組欄位。"""
    df = None
    for s in seeds:
        p = pd.read_pickle(out / f"pred_s{s}.pkl")
        p["base+ft+gate60"] = p["base+ft"].where(p["last"] >= JAM_KMH, p["last"])  # 最後一筆 < 60 就用 naive（固定規則）
        if df is None:
            df = p[["vdid", "time", "y", "last", "trend"]].copy()
            df["ae_naive"] = (p["last"] - p["y"]).abs()
            for m in METHODS:
                df[f"se_{m}"] = np.float32(0)
        elif not (p["time"].equals(df["time"]) and p["y"].equals(df["y"])):
            raise ValueError(f"seed {s} 的測試樣本和其他 seed 對不上")
        for m in METHODS:
            e = p[m] - p["y"]
            df[f"ae_{m}_s{s}"] = e.abs()
            df[f"se_{m}"] += e / len(seeds)
    t = pd.DatetimeIndex(df["time"])
    df["date"] = t.strftime("%Y-%m-%d")
    df["band"] = pd.Categorical(time_band(t.hour + t.minute / 60), categories=BANDS)
    vds = pd.Series(df["vdid"].cat.categories)
    codes = df["vdid"].cat.codes.to_numpy()
    df["dir"] = pd.Categorical(np.array(["北向" if vd_direction(v) == "N" else "南向" for v in vds])[codes])
    df["region"] = pd.Categorical(np.array([region(vd_km(v)) for v in vds])[codes], categories=REGIONS)
    return df


def group_masks(df: pd.DataFrame) -> dict:
    y, last = df["y"], df["last"]
    g = {("全部", "全部"): np.ones(len(df), bool),
         ("極端", "塞車（實際<60）"): y < JAM_KMH, ("極端", "嚴重塞車（實際<40）"): y < 40,
         ("極端", "非塞車（實際≥60）"): y >= JAM_KMH, ("極端", "已在塞（最後一筆<60）"): last < JAM_KMH,
         ("極端", "剛開始塞（最後一筆≥60、實際<60）"): (last >= JAM_KMH) & (y < JAM_KMH),
         ("極端", "急減速（5 分鐘掉≥15）"): last - y >= 15, ("極端", "減速中（前 15 分鐘掉≥5）"): df["trend"] <= -5}
    for d in ["北向", "南向"]:
        g[("方向", d)] = df["dir"] == d
        g[("方向×塞車", f"{d}／塞車")] = (df["dir"] == d) & (y < JAM_KMH)
    for b in BANDS:
        g[("時段", b)] = df["band"] == b
        g[("時段×塞車", f"{b}／塞車")] = (df["band"] == b) & (y < JAM_KMH)
        for d in ["北向", "南向"]:
            g[("時段×方向", f"{b}／{d}")] = (df["band"] == b) & (df["dir"] == d)
    for r in REGIONS:
        for d in ["北向", "南向"]:
            g[("路段×方向", f"{r}／{d}")] = (df["region"] == r) & (df["dir"] == d)
    return {k: np.asarray(v) for k, v in g.items()}


def boot(day_sum: np.ndarray, day_n: np.ndarray, rng, b: int = 2000) -> np.ndarray:
    """按天重抽的平均值分佈；少於 MIN_DAYS 天回傳 NaN（天數太少，區間沒有意義）。"""
    k = len(day_n)
    if k < MIN_DAYS:
        return np.full(b, np.nan)
    i = rng.integers(0, k, (b, k))
    return day_sum[i].sum(1) / day_n[i].sum(1)


def summarize(df: pd.DataFrame, fold: dict, seeds: list[int]) -> pd.DataFrame:
    """每個（期間、分組、方法）一列；連假列另附和平常日的「模型−naive」差距之差。"""
    rng = np.random.default_rng(0)
    rows, masks = [], group_masks(df)
    in_period = {p: df["date"].isin(ds).to_numpy() for p, ds in fold["periods"].items()}
    ae = {m: df[[f"ae_{m}_s{s}" for s in seeds]].to_numpy() for m in METHODS}
    for (gtype, gname), gm in masks.items():
        gap_boot = {}
        for hol, ctl in PAIRS:
            for period in (ctl, hol):
                idx = np.flatnonzero(gm & in_period[period])
                if len(idx) == 0:
                    continue
                sub = df.iloc[idx]
                n_vd = sub["vdid"].nunique()
                nv = sub["ae_naive"].to_numpy()
                date = sub["date"].to_numpy()
                n_day = pd.Series(date).value_counts().sort_index()
                enough = len(n_day) >= MIN_DAYS and n_vd >= MIN_VDS and len(sub) >= MIN_N
                for m in METHODS:
                    per_seed = ae[m][idx].mean(0, dtype=float)
                    d = pd.Series(ae[m][idx].mean(1) - nv).groupby(date).sum().sort_index()
                    bs = boot(d.to_numpy(), n_day.to_numpy(), rng)
                    gap = float(per_seed.mean() - nv.mean(dtype=float))
                    gap_boot[(period, m)] = (gap, bs)
                    row = {"period": period, "grouping": gtype, "group": gname, "method": m, "vds": n_vd,
                           "days": len(n_day), "n": len(sub), "enough": enough, "mae": per_seed.mean(),
                           "mae_seeds": " / ".join(f"{v:.3f}" for v in per_seed), "naive": nv.mean(dtype=float),
                           "improve_pct": 100 * (1 - per_seed.mean() / nv.mean(dtype=float)),
                           "seeds_beat_naive": int((per_seed < nv.mean(dtype=float)).sum()),
                           "diff": gap, "diff_lo": np.percentile(bs, 2.5), "diff_hi": np.percentile(bs, 97.5),
                           "bias": float(sub[f"se_{m}"].mean())}
                    if period == hol and (ctl, m) in gap_boot:
                        c_gap, c_bs = gap_boot[(ctl, m)]
                        row |= {"vs_normal": gap - c_gap, "vs_normal_lo": np.percentile(bs - c_bs, 2.5),
                                "vs_normal_hi": np.percentile(bs - c_bs, 97.5)}
                    rows.append(row)
    return pd.DataFrame(rows)


def daily(df: pd.DataFrame, fold: dict, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for period, ds in fold["periods"].items():
        for (date, d), s in df[df["date"].isin(ds)].groupby(["date", "dir"], observed=True):
            jam = s["y"] < JAM_KMH
            r = {"period": period, "date": date, "weekday": "一二三四五六日"[pd.Timestamp(date).dayofweek], "dir": d,
                 "n": len(s), "jam_share": jam.mean(), "naive": s["ae_naive"].mean()}
            for m in METHODS:
                r[m] = s[[f"ae_{m}_s{x}" for x in seeds]].to_numpy().mean(dtype=float)
            rows.append(r)
    return pd.DataFrame(rows).drop_duplicates(["date", "dir", "period"])


def volume_table(data_dir: Path, fold: dict) -> pd.DataFrame:
    """車流量：每台 VD 每個 5 分鐘，和同一台、同星期、同時刻的平常日平均配對（兩邊都有值才算）。"""
    parts = []
    for c in load_manifest(data_dir)["clients"]:
        d = read_vd_csv(data_dir / c["file"])[["time", "speed", "volume"]]
        d["date"] = d["time"].dt.strftime("%Y-%m-%d")
        d = d[d["date"].isin({x for ds in fold["periods"].values() for x in ds})]
        d["dow"], d["slot"] = d["time"].dt.dayofweek, d["time"].dt.hour * 12 + d["time"].dt.minute // 5
        for hol, ctl in PAIRS:
            ref = (d[d["date"].isin(fold["periods"][ctl])].groupby(["dow", "slot"])[["volume", "speed"]].mean()
                   .rename(columns={"volume": "ref_volume", "speed": "ref_speed"}))
            h = d[d["date"].isin(fold["periods"][hol])].join(ref, on=["dow", "slot"]).dropna()
            h["band"] = time_band(h["slot"].to_numpy() / 12)
            g = h.assign(n=1).groupby(["date", "band"])[["volume", "ref_volume", "speed", "ref_speed", "n"]].sum().reset_index()
            parts.append(g.assign(period=hol, vdid=c["vdid"], dir="北向" if vd_direction(c["vdid"]) == "N" else "南向"))
    x = pd.concat(parts, ignore_index=True)
    out = []
    for label, cols in {"整段": ["period"], "方向": ["period", "dir"], "每天×方向": ["period", "date", "dir"],
                        "時段×方向": ["period", "band", "dir"]}.items():
        a = x.groupby(cols, observed=True).agg(vds=("vdid", "nunique"), n=("n", "sum"), volume=("volume", "sum"),
                                               ref_volume=("ref_volume", "sum"), speed=("speed", "sum"),
                                               ref_speed=("ref_speed", "sum")).reset_index()
        a["grouping"], a["group"] = label, a[cols].astype(str).agg("／".join, axis=1)
        out.append(a)
    v = pd.concat(out, ignore_index=True)
    v["volume_change_pct"] = 100 * (v["volume"] / v["ref_volume"] - 1)
    v["veh_per_5min"], v["ref_veh_per_5min"] = v["volume"] / v["n"], v["ref_volume"] / v["n"]
    v["speed"], v["ref_speed"] = v["speed"] / v["n"], v["ref_speed"] / v["n"]
    return v[["grouping", "group", "vds", "n", "veh_per_5min", "ref_veh_per_5min", "volume_change_pct", "speed", "ref_speed"]]


def markdown(s: pd.DataFrame, day: pd.DataFrame, vol: pd.DataFrame, m: dict, fold: dict, seeds) -> str:
    L = [f"# {fold['name']}連假測試（國道 1 號主線 {len(m['clients'])}／{m['requested']} 台、DP σ=1.1、seeds {seeds}）", "",
         f"訓練 {fold['train_start']} 起、{fold['test_start']} 前（28 天）；模型之後凍結。MAE 單位 km/h；改善＝比 naive（下一筆＝最後一筆）少幾 %；"
         "區間＝按天重抽 95%。「比平常日」＝連假的（模型−naive）減平常日的（模型−naive），正＝連假時模型相對變差。"
         f"⚠＝不到 {MIN_DAYS} 天、{MIN_VDS} 台或 {MIN_N} 筆，樣本不足，不下結論。", ""]
    L += ["## 車流量（同一台、同星期、同時刻配對）", "", "| 分組 | 組別 | VD | 配對筆數 | 輛／5 分（平常日） | 流量變化 | 車速（平常日） |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r.grouping} | {r.group} | {r.vds} | {r.n:,} | {r.veh_per_5min:.0f}（{r.ref_veh_per_5min:.0f}） | {r.volume_change_pct:+.1f}% | {r.speed:.1f}（{r.ref_speed:.1f}） |"
          for r in vol.itertuples()]
    for period in [p for pair in PAIRS for p in pair]:
        L += ["", f"## {period}（{'、'.join(d[5:] for d in fold['periods'][period])}）", "",
              "| 分組 | 組別 | 方法 | VD | 天 | 樣本 | MAE | naive | 改善 | 贏 naive seed | 模型−naive [95%] | 比平常日 [95%] | 偏差 |", "|" + "---|" * 13]
        for r in s[s["period"] == period].itertuples():
            vs = "" if pd.isna(r.vs_normal) else f"{r.vs_normal:+.3f} [{r.vs_normal_lo:+.3f}, {r.vs_normal_hi:+.3f}]"
            L.append(f"| {r.grouping} | {'' if r.enough else '⚠ '}{r.group} | {r.method} | {r.vds} | {r.days} | {r.n:,} | {r.mae:.3f} | {r.naive:.3f} | "
                     f"{r.improve_pct:+.1f}% | {r.seeds_beat_naive}/{len(seeds)} | {r.diff:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | {vs} | {r.bias:+.2f} |")
    L += ["", "## 逐日", "", "| 期間 | 日期 | 方向 | 樣本 | 塞車占比 | naive | " + " | ".join(METHODS) + " |", "|" + "---|" * (6 + len(METHODS))]
    for r in day.to_dict("records"):
        L.append(f"| {r['period']} | {r['date'][5:]}（{r['weekday']}） | {r['dir']} | {r['n']:,} | {r['jam_share']:.1%} | {r['naive']:.3f} | "
                 + " | ".join(f"{r[k]:.3f}" for k in METHODS) + " |")
    return "\n".join(L) + "\n"


def report(data_dir: Path, out: Path, fold: dict, seeds: list[int]) -> pd.DataFrame:
    df = load_preds(out, seeds, fold)
    s, d, v = summarize(df, fold, seeds), daily(df, fold, seeds), volume_table(data_dir, fold)
    for name, t in (("groups", s), ("daily", d), ("volume", v)):
        t.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    (out / "summary.md").write_text(markdown(s, d, v, load_manifest(data_dir), fold, seeds), encoding="utf-8")
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prep", "run", "report"])
    p.add_argument("--fold", required=True, choices=list(FOLDS))
    p.add_argument("--data", required=True)
    p.add_argument("--out")
    p.add_argument("--raw", nargs="+", default=["data/raw", "data/raw_holiday"])
    p.add_argument("--vd-manifest", help="VD 名單取自這份 manifest（只在 prep 用）")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--workers", type=int, default=3)
    for name, v in dict(rounds=20, local_epochs=1, batch_size=64, lr=0.2, sigma=1.1, clip=1.0, ft_epochs=2, ft_lr=0.05,
                        hidden=32, lookback=12).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(v), default=v)
    p.add_argument("--calendar", default="tod")
    a = p.parse_args(argv)
    fold, data_dir = FOLDS[a.fold], Path(a.data)
    if a.stage == "prep":
        vdids = [c["vdid"] for c in json.loads(Path(a.vd_manifest).read_text(encoding="utf-8"))["clients"]]
        m = prep(fold, [Path(r) for r in a.raw], vdids, data_dir, a.workers)
        print(f"{len(m['clients'])}／{m['requested']} 台；剔除 {m['dropped']}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "run":
        (out / "config.json").write_text(json.dumps(vars(a) | {"fold_def": fold}, ensure_ascii=False, indent=2), encoding="utf-8")
        with Pool(min(a.workers, len(a.seeds))) as pool:
            pool.map(_train, [(str(data_dir), fold, s, a) for s in a.seeds], chunksize=1)
    report(data_dir, out, fold, a.seeds)
    print((out / "summary.md").read_text(encoding="utf-8")[:6000])


if __name__ == "__main__":
    main()
