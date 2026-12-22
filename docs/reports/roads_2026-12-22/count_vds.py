"""數某條國道的 VD：全部／主線／有效率 >= 0.8 的主線（沿用 vd_preprocess 的聚合與補缺口）。
用法：count_vds.py <raw 資料夾> <全部 regex> <主線 regex> <processed manifest.json 或 -> <輸出 csv>"""
import json, re, sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vd_preprocess import FREQ, _finalize, _partials, fill_short_gaps

def day(a):
    f, rx_all, rx_main = a
    df = pd.read_csv(f, usecols=["vdid", "time", "speed", "volume", "occupancy"], dtype={"vdid": str, "time": str})
    ids = {v for v in df["vdid"].unique() if re.search(rx_all, v)}
    main = {v for v in ids if re.search(rx_main, v)}
    return ids, _partials(df[df["vdid"].isin(main)])

if __name__ == "__main__":
    raw, rx_all, rx_main, man, out = sys.argv[1:6]
    files = [f for f in sorted(Path(raw).glob("vd_minute_202403*.csv")) if "20240304" <= f.stem[-8:] <= "20240331"]
    with Pool(5) as p:
        res = p.map(day, [(f, rx_all, rx_main) for f in files], chunksize=1)
    ids = set().union(*(r[0] for r in res))
    allp = pd.concat([r[1] for r in res], ignore_index=True)
    per = {v: _finalize(g, 3) for v, g in allp.groupby("vdid")}
    idx = pd.date_range(min(d.index.min() for d in per.values()), max(d.index.max() for d in per.values()), freq=FREQ)
    rows = []
    for v, d in per.items():
        s = fill_short_gaps(d["speed"].reindex(idx), 3)
        rows.append({"vdid": v, "valid_ratio": s.notna().mean(), "distinct_speeds": s.round(3).nunique()})
    t = pd.DataFrame(rows)
    t["used"] = t["vdid"].isin([c["vdid"] for c in json.load(open(man, encoding="utf-8"))["clients"]]) if man != "-" else False
    t.to_csv(out, index=False)
    ok = t[t["valid_ratio"] >= 0.8]
    d = lambda x: x["vdid"].str.extract(r"-([NS])-")[0].value_counts().to_dict()
    print(len(files), "天；全部", len(ids), "主線", len(t), d(t), "合格", len(ok), d(ok), "已用", int(t["used"].sum()), "合格未用", int((~ok["used"]).sum()))
    print("已用最低有效率", t.loc[t.used, "valid_ratio"].min(), "合格未用最高", ok.loc[~ok.used, "valid_ratio"].max())
    print(ok["valid_ratio"].describe().to_dict())
