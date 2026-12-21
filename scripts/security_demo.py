#!/usr/bin/env python3
"""資安 Demo：同一套流程跑「正常」與「攻擊」兩個情境，輸出資安事件紀錄與對照表（期末專題 Demo 用）。

不需要 Flower／PyTorch：模型更新用隨機數字代替（大小和本專案 MLP 一樣，1,569 個參數），
但金鑰、HMAC、Ed25519 模型簽章都是專案原本的 security.py，加密分段是 secure_record.py，
鎖定與異常流量偵測是 security_events.py。

每台 VD 每輪的流程（上行走 LoRa SF7，每包 ≤ 242 bytes）：
  訓練 → HMAC 簽更新（綁執行編號、輪次、VD 編號）→ 序列化 → 記錄層加密分段 → 送出
伺服器：異常流量統計 → 鎖定檢查（以傳輸層節點為單位）→ 解密重組 → 驗 HMAC → 核對節點與 VD 編號 → 聚合
下行：伺服器用 Ed25519 簽全域模型，VD 驗過才用。

攻擊情境（每輪一種，事件都寫進紀錄）：
  第 2 輪：中間人改了 VD 3 上傳的一個位元組 → 記錄層 MAC 驗不過（fatal）
  第 3 輪：中間人把 VD 1 這輪的一包重送一次 → 序號重複（replay）；把 VD 1 上一輪的封包拿來重送 → 換了會期金鑰，解不開
  第 1～6 輪：沒註冊的節點 99 冒用 VD 2 的編號、自己產生金鑰，每輪都送 → 連續 3 次失敗後被鎖（像 ATM 三次鎖卡）
  第 4 輪：被入侵的 VD 5（有合法金鑰）一輪灌 6 份 → 異常流量（flood），只收第一份
  第 5 輪：VD 6 送 10 倍大的更新 → 大小異常、形狀不對，不聚合；中間人改了發給 VD 2 的全域模型 → VD 2 驗簽失敗、不使用
  第 6 輪：節點 77 偷到 VD 4 的金鑰，冒充 VD 4 → 加密與 HMAC 都過，但節點和編號對不上（安裝時登記的綁定）

  python scripts/security_demo.py --out results/security_demo
"""
from __future__ import annotations

import argparse
import json
import secrets
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from secure_record import RecordError, RecordReceiver, RecordSender, decode_arrays, derive_keys, encode_arrays  # noqa: E402
from security import (load_server_public_key, load_server_secrets, load_vd_key, provision_keys,  # noqa: E402
                      sign_model, sign_update, verify_model, verify_update)
from security_events import AuthLockout, SecurityEventLog, TrafficMonitor, compare_table  # noqa: E402

N_VD, ROUNDS, MTU, RUN = 8, 6, 242, 1
SHAPES = {"fc1.weight": (32, 14), "fc1.bias": (32,), "fc2.weight": (32, 32), "fc2.bias": (32,),
          "out.weight": (1, 32), "out.bias": (1,)}  # 1,569 個參數，和本專案殘差 MLP 相同


def _pack(pid: int, rnd: int, tag: str, arrays: dict) -> bytes:
    meta = json.dumps({"pid": pid, "round": rnd, "tag": tag}).encode()
    return struct.pack(">H", len(meta)) + meta + encode_arrays(arrays)


def _unpack(blob: bytes):
    (n,) = struct.unpack(">H", blob[:2])
    return json.loads(blob[2:2 + n]), decode_arrays(blob[2 + n:])


def run(scenario: str, key_dir: Path, seed: int = 0) -> tuple[SecurityEventLog, list[int]]:
    attack = scenario == "attack"
    rng = np.random.default_rng(seed)
    log = SecurityEventLog()
    priv, verify_table = load_server_secrets(key_dir)
    server_pub = load_server_public_key(key_dir)
    vd_keys = {p: load_vd_key(key_dir, p) for p in range(N_VD)}
    registry = {100 + p: p for p in range(N_VD)}  # 安裝時登記：傳輸層節點 → VD 編號（不用 TOFU）
    lockout = AuthLockout(max_failures=3, cooldown_rounds=3, log=log)
    traffic = TrafficMonitor(known_nodes=set(registry), max_msgs_per_round=1, log=log)
    glob = {k: np.zeros(s, np.float32) for k, s in SHAPES.items()}
    accepted_per_round, prev_round_records = [], {}
    rogue_key = secrets.token_bytes(32)

    for rnd in range(1, ROUNDS + 1):
        server_random = secrets.token_bytes(16)  # 每輪伺服器亂數，和全域模型一起下發
        wire = []  # (節點, 宣稱的 VD 編號, client_random, 紀錄串)
        for pid in range(N_VD):
            upd = {k: (glob[k] + rng.normal(0, 0.01, s)).astype(np.float32) for k, s in SHAPES.items()}
            if attack and rnd == 5 and pid == 6:
                upd["fc1.weight"] = np.tile(upd["fc1.weight"], (10, 1))
            tag = sign_update(vd_keys[pid], upd, rnd, pid, run=RUN)
            cr = secrets.token_bytes(16)
            km = derive_keys(vd_keys[pid], cr, server_random)
            recs = RecordSender(km.c2s_key, km.c2s_iv).seal(_pack(pid, rnd, tag, upd), MTU)
            copies = 6 if attack and rnd == 4 and pid == 5 else 1
            for _ in range(copies):
                wire.append([100 + pid, pid, cr, list(recs)])
        if attack:
            if rnd == 2:  # 中間人改一個位元組
                i = next(i for i, w in enumerate(wire) if w[1] == 3)
                r = bytearray(wire[i][3][0])
                r[20] ^= 0x01
                wire[i][3][0] = bytes(r)
            if rnd == 3:
                i = next(i for i, w in enumerate(wire) if w[1] == 1)
                wire[i][3].append(wire[i][3][0])  # 同一輪重送一包
                wire.append([101, 1, *prev_round_records[1]])  # 上一輪的整份重送
            wire.append([99, 2, secrets.token_bytes(16),  # 沒註冊的節點冒用 VD 2
                         RecordSender(*_rogue(rogue_key, server_random)).seal(b"x" * 300, MTU)])
            if rnd == 6:  # 偷到 VD 4 金鑰的節點 77
                upd = {k: rng.normal(0, 5, s).astype(np.float32) for k, s in SHAPES.items()}
                cr = secrets.token_bytes(16)
                km = derive_keys(vd_keys[4], cr, server_random)
                wire.append([77, 4, cr, RecordSender(km.c2s_key, km.c2s_iv).seal(
                    _pack(4, rnd, sign_update(vd_keys[4], upd, rnd, 4, run=RUN), upd), MTU)])
        prev_round_records = {w[1]: (w[2], w[3]) for w in wire if w[0] == 100 + w[1]}

        # ---- 伺服器 ----
        kept, seen_nodes = [], set()
        for node, pid, cr, recs in wire:
            traffic.observe(rnd, node, sum(len(r) for r in recs))
            if not lockout.allowed(node, rnd):
                continue
            key = verify_table.get(pid)
            if key is None:
                log.add(rnd, node, "unknown_vd_id", "warning", pid)
                lockout.failure(node, rnd, "unknown id")
                continue
            km = derive_keys(key, cr, server_random)
            rx = RecordReceiver(km.c2s_key, km.c2s_iv)
            blob, err = None, None
            for r in recs:
                try:
                    out = rx.open(r)
                except RecordError as e:
                    err = e
                    log.add(rnd, node, e.description, e.level, pid)
                    if e.level == "fatal":
                        break
                    continue
                blob = out if out is not None else blob
            if blob is None:
                if err is not None and err.level == "fatal":
                    lockout.failure(node, rnd, err.description)
                else:
                    log.add(rnd, node, "incomplete_message", "warning", pid)
                continue
            meta, arrays = _unpack(blob)
            if meta["pid"] != pid or not verify_update(key, arrays, rnd, pid, meta["tag"], run=RUN):
                log.add(rnd, node, "bad_hmac", "warning", pid)
                lockout.failure(node, rnd, "bad hmac")
                continue
            if registry.get(node) != pid:
                log.add(rnd, node, "id_binding_mismatch", "warning", pid, f"node registered as {registry.get(node)}")
                lockout.failure(node, rnd, "id binding")
                continue
            if set(arrays) != set(SHAPES) or any(arrays[k].shape != s for k, s in SHAPES.items()):
                log.add(rnd, node, "bad_shape", "warning", pid)
                continue
            if node in seen_nodes:  # 驗證通過後才算「送過」：驗不過的冒用訊息不能搶先佔掉誠實 VD 的名額
                log.add(rnd, node, "duplicate_from_node", "warning", pid, "only the first valid message per round counts")
                continue
            seen_nodes.add(node)
            lockout.success(node)
            log.add(rnd, node, "accepted", "info", pid)
            kept.append(arrays)
        traffic.close_round(rnd)
        accepted_per_round.append(len(kept))
        if kept:
            glob = {k: np.mean([a[k] for a in kept], axis=0).astype(np.float32) for k in SHAPES}

        # ---- 下行：Ed25519 簽全域模型 ----
        sig = sign_model(priv, glob, rnd, run=RUN)
        for pid in range(N_VD):
            got = glob
            if attack and rnd == 5 and pid == 2:
                got = {k: v + (1.0 if k == "out.bias" else 0.0) for k, v in glob.items()}
            if not verify_model(server_pub, got, rnd, sig, run=RUN):
                log.add(rnd, 100 + pid, "bad_model_signature", "fatal", pid, "VD refused the global model")
    return log, accepted_per_round


def _rogue(key: bytes, server_random: bytes):
    km = derive_keys(key, secrets.token_bytes(16), server_random)
    return km.c2s_key, km.c2s_iv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/security_demo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:  # Demo 用的金鑰，不碰專案的 keys/
        provision_keys(td, N_VD)
        logs, acc = {}, {}
        for name, scen in (("正常", "normal"), ("攻擊", "attack")):
            logs[name], acc[name] = run(scen, Path(td), a.seed)
            logs[name].write_jsonl(out / f"events_{scen}.jsonl")
    lines = ["# 資安事件紀錄：正常 vs 攻擊", "", f"{N_VD} 台 VD、{ROUNDS} 輪、上行 LoRa SF7（每包 ≤ {MTU} bytes）。", "",
             compare_table(logs), "", "| 情境 | 每輪收下的更新數 |", "|---|---|"]
    lines += [f"| {k} | {' '.join(map(str, v))} |" for k, v in acc.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
