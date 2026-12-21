"""資安事件紀錄、連續認證失敗鎖定、異常流量偵測（不依賴 Flower，可接在 guard 前面或單獨跑 Demo）。

對應課程：
- 期末專題說明：資安實作要「比較正常與異常情境下的系統紀錄及處理結果」，Demo 用「資安事件紀錄」→ SecurityEventLog、compare_table。
- Lecture 4 Alert Protocol：每個事件有等級，info／warning／fatal（TLS 只有 warning 與 fatal；info 記正常收下的訊息，方便對照）。
- Lecture 3 p.35 ATM：「PIN 輸入錯誤三次就鎖卡」→ AuthLockout：同一個節點連續認證失敗 N 次，鎖定幾輪。
  原本系統對驗不過的更新只是每輪拒絕，攻擊者可以無限次重試（線上猜金鑰、灌爆驗證運算）。
- Lecture 6 p.37–38 RFID 標籤的 Kill 與休眠（Sleep／Wake）：鎖定＝休眠，冷卻到期或管理者 wake() 喚醒；
  一再被鎖就發 fatal 事件「revoke_recommended」，真正撤銷（Kill）仍由管理者執行 scripts/revoke_vd.py，不自動做。
- 期末專題說明「異常流量偵測」、Lecture 3 的 DoS → TrafficMonitor：同一輪送太多份、大小異常、沒註冊的節點。

鎖定以「傳輸層節點」為單位（Flower 的 src_node_id，開 SuperNode 認證時才可信），不是訊息裡宣稱的 VD 編號：
若以 VD 編號鎖，攻擊者冒用誠實 VD 的編號亂送三次，就能讓真正的 VD 被鎖（把防護變成阻斷服務）。
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

SEVERITIES = ("info", "warning", "fatal")


@dataclass(frozen=True)
class SecurityEvent:
    round: int
    node: int | str
    vd: int | None
    kind: str
    severity: str
    detail: str = ""


class SecurityEventLog:
    def __init__(self):
        self.events: list[SecurityEvent] = []

    def add(self, rnd: int, node, kind: str, severity: str, vd: int | None = None, detail: str = "") -> SecurityEvent:
        if severity not in SEVERITIES:
            raise ValueError(f"severity 要是 {SEVERITIES} 之一")
        ev = SecurityEvent(int(rnd), node, vd, kind, severity, detail)
        self.events.append(ev)
        return ev

    def counts(self, severity: str | None = None) -> dict:
        return dict(Counter(e.kind for e in self.events if severity is None or e.severity == severity))

    def write_jsonl(self, path) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")

    @staticmethod
    def read_jsonl(path) -> "SecurityEventLog":
        log = SecurityEventLog()
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                log.add(d["round"], d["node"], d["kind"], d["severity"], d.get("vd"), d.get("detail", ""))
        return log


class AuthLockout:
    """同一個節點連續 max_failures 次認證失敗 → 之後 cooldown_rounds 輪不處理它的訊息。"""

    def __init__(self, max_failures: int = 3, cooldown_rounds: int = 5, kill_after: int = 3,
                 log: SecurityEventLog | None = None):
        if max_failures < 1 or cooldown_rounds < 1 or kill_after < 1:
            raise ValueError("max_failures、cooldown_rounds、kill_after 都至少 1")
        self.max_failures, self.cooldown_rounds, self.kill_after = max_failures, cooldown_rounds, kill_after
        self.log = log
        self._fails: Counter = Counter()
        self._locked_until: dict = {}
        self._lockouts: Counter = Counter()

    def _emit(self, rnd, node, kind, severity, detail=""):
        if self.log is not None:
            self.log.add(rnd, node, kind, severity, detail=detail)

    def allowed(self, node, rnd: int) -> bool:
        until = self._locked_until.get(node)
        if until is not None and rnd <= until:
            self._emit(rnd, node, "blocked_while_locked", "warning", f"locked through round {until}")
            return False
        return True

    def failure(self, node, rnd: int, reason: str = "") -> None:
        self._fails[node] += 1
        if self._fails[node] < self.max_failures:
            return
        self._fails[node] = 0
        self._locked_until[node] = rnd + self.cooldown_rounds
        self._lockouts[node] += 1
        self._emit(rnd, node, "lockout", "warning",
                   f"{self.max_failures} consecutive failures ({reason}); locked {self.cooldown_rounds} rounds")
        if self._lockouts[node] >= self.kill_after:
            self._emit(rnd, node, "revoke_recommended", "fatal", f"locked out {self._lockouts[node]} times")

    def success(self, node) -> None:
        self._fails.pop(node, None)

    def wake(self, node, rnd: int) -> None:
        """管理者確認後手動解除（RFID 的 Wake Up 指令）。"""
        self._locked_until.pop(node, None)
        self._fails.pop(node, None)
        self._emit(rnd, node, "wake", "info", "unlocked by admin")


class TrafficMonitor:
    """每輪統計各節點送了幾份、多大，收尾時找出異常。"""

    def __init__(self, known_nodes=None, max_msgs_per_round: int = 1, size_ratio: float = 3.0,
                 min_for_size: int = 3, log: SecurityEventLog | None = None):
        self.known = None if known_nodes is None else set(known_nodes)
        self.max_msgs, self.ratio, self.min_for_size, self.log = max_msgs_per_round, size_ratio, min_for_size, log
        self._seen: dict = defaultdict(list)

    def observe(self, rnd: int, node, nbytes: int) -> None:
        self._seen[node].append(int(nbytes))

    def close_round(self, rnd: int) -> list[SecurityEvent]:
        out = []

        def emit(node, kind, detail):
            ev = SecurityEvent(int(rnd), node, None, kind, "warning", detail)
            out.append(ev)
            if self.log is not None:
                self.log.events.append(ev)

        sizes = [s for v in self._seen.values() for s in v]
        med = statistics.median(sizes) if len(sizes) >= self.min_for_size else None
        for node, v in self._seen.items():
            if self.known is not None and node not in self.known:
                emit(node, "unknown_node", f"{len(v)} messages from unregistered node")
            if len(v) > self.max_msgs:
                emit(node, "flood", f"{len(v)} messages in one round (limit {self.max_msgs})")
            if med and any(s > med * self.ratio or s < med / self.ratio for s in v):
                emit(node, "size_anomaly", f"sizes {v} vs round median {med:g}")
        self._seen.clear()
        return out


def compare_table(logs: dict) -> str:
    """多個情境的事件數對照表（Markdown）。logs：{情境名稱: SecurityEventLog}。"""
    keys = sorted({(e.kind, e.severity) for log in logs.values() for e in log.events},
                  key=lambda k: (SEVERITIES.index(k[1]), k[0]))
    head = "| 事件 | 等級 | " + " | ".join(logs) + " |"
    sep = "|---|---|" + "---|" * len(logs)
    rows = []
    for kind, sev in keys:
        n = [sum(1 for e in log.events if e.kind == kind and e.severity == sev) for log in logs.values()]
        rows.append(f"| {kind} | {sev} | " + " | ".join(map(str, n)) + " |")
    return "\n".join([head, sep, *rows])
