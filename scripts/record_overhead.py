#!/usr/bin/env python3
"""加上應用層加密記錄（secure_record.py）後，每輪上傳在 LoRaWAN／5G 上多花多少（Lecture 4 記錄協定的成本）。

每段固定多 25 bytes（9 bytes 標頭＋16 bytes AEAD 標籤），所以每包能放的模型資料變少、包數可能變多。
空中時間用 scripts/lpwan_budget.py 的 Semtech 公式；5G 只算位元組（25 bytes 對 6 KB 可忽略）。
另外在本機量 VD 端加密＋伺服器端解密一份更新要多久（ChaCha20-Poly1305，純軟體）。

  python scripts/record_overhead.py
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lpwan_budget import LORAWAN_OVERHEAD, MAX_PAYLOAD, time_on_air_ms, upload_cost  # noqa: E402
from secure_record import OVERHEAD, session_pair  # noqa: E402

# 每 VD 每輪上傳量（與 lpwan_budget.py 相同），+32 B HMAC 標籤（應用層仍保留 HMAC：記錄層保護的是「這一段鏈路」，
# HMAC 保護「VD 到伺服器」，經過 MEC 轉送也成立）
SIZES = {"32 位元（不壓縮）": 6276, "8 位元": 1597, "4 位元": 809}


def record_cost(nbytes: int, sf: int) -> tuple[int, float]:
    """實際用 secure_record 切段，回傳（封包數, 總空中時間 ms）。"""
    tx, _ = session_pair(bytes(32), bytes(16), bytes(16))
    recs = tx.seal(bytes(nbytes), MAX_PAYLOAD[sf])
    return len(recs), sum(time_on_air_ms(len(r) + LORAWAN_OVERHEAD, sf) for r in recs)


def crypto_ms(nbytes: int, reps: int = 200) -> float:
    tx, rx = session_pair(bytes(32), bytes(16), bytes(16), window=64, max_pending=8)
    msg = bytes(nbytes)
    t = time.perf_counter()
    for _ in range(reps):
        for r in tx.seal(msg, MAX_PAYLOAD[7]):
            rx.open(r)
    return (time.perf_counter() - t) / reps * 1000


def main() -> int:
    print("| 上傳 | SF | 明文：包數／空中時間 | 加密記錄：包數／空中時間 | 多出的空中時間 |")
    print("|---|---|---|---|---|")
    for name, b in SIZES.items():
        n = b + 32
        for sf in (7, 9, 12):
            p0, t0 = upload_cost(n, sf)
            p1, t1 = record_cost(n, sf)
            print(f"| {name} {n} B | SF{sf} | {p0} 包／{t0 / 1000:.2f} 秒 | {p1} 包／{t1 / 1000:.2f} 秒 | +{(t1 / t0 - 1) * 100:.0f}% |")
    print(f"\n5G（一段 ≤ 16384 bytes）：每份更新只多 {OVERHEAD} bytes（{OVERHEAD / (6276 + 32):.1%}）。")
    print(f"\n本機加密＋解密一份更新（切成 SF7 封包，{platform.processor() or platform.machine()}，Python {platform.python_version()}）：")
    for name, b in SIZES.items():
        print(f"- {name}：{crypto_ms(b + 32):.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
