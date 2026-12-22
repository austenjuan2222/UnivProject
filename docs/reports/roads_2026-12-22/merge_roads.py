"""把兩個 processed 資料夾合成一個（CSV 用硬連結，不佔空間）：merge_roads.py <輸出> <輸入1> <輸入2>"""
import json, os, sys
from pathlib import Path
out, srcs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
out.mkdir(parents=True)
ms = [json.load(open(s / "manifest.json", encoding="utf-8")) for s in srcs]
assert len({(m["start"], m["end"], m["num_steps"]) for m in ms}) == 1, "期間不同，不能合併"
clients = []
for s, m in zip(srcs, ms):
    for c in m["clients"]:
        os.link(s / c["file"], out / c["file"])
        clients.append({**c, "partition": len(clients)})
(out / "manifest.json").write_text(json.dumps({**ms[0], "selection": [m["selection"] for m in ms], "clients": clients},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
print(len(clients))
