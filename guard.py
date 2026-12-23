"""伺服器端的安全閘道（包在 FedAvg／DP 策略外層）。

每輪：
1. 下發：替全域模型加上 Ed25519 簽章（sign-models=true），VD 驗證通過才訓練。
2. 收回：剔除斷線（回覆帶錯誤）的 VD，讓其他 VD 照常聚合（可用性）；
   可選擇模擬網路中間人竄改（tamper-rate）；再用各 VD 的金鑰驗 HMAC（verify-updates=true），
   驗不過的更新不進入聚合（完整性）。
3. 把通過的更新交給內層策略（DP 裁剪＋加噪、FedAvg／中位數／截尾平均）。
"""
from __future__ import annotations

import io
import math
import re
import time
from functools import lru_cache
from typing import Callable, Iterable

from collections import Counter, deque
import secrets
import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common.differential_privacy import get_norm
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Strategy

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from compress import quantize_update
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from secagg import (MAC_LEN, SHARE_CT_LEN, neighbors, prune_present, share_holders, share_threshold, drop_correction, open_seeds, open_shares, pair_seed, seed_tag, shamir_combine, shamir_threshold,
                    unmask_sum)
from security import canonical_metrics, sign_model, sign_recover, sign_update, tamper, update_digest, verify_update

AUTH = "auth"


def arrays_of(record: ArrayRecord) -> dict:
    return {k: v.numpy() for k, v in record.items()}


def npy_header(data: bytes) -> tuple[tuple, np.dtype] | None:
    """自己解析 Array 資料裡的 npy 標頭，回傳 (形狀, 型別)；格式錯、Fortran 順序、物件型別或總長度不等於標頭＋資料時回傳 None。
    np.load（Array.numpy()）會照這個標頭先配置記憶體才讀資料，一百多 bytes 的標頭就能要 4 TB；
    長度剛好相符時，配置量就不會超過實際收到的 bytes。Array.shape／dtype 欄位是傳送方另外填的，不能信。"""
    # 標頭只有少數幾種，解析（ast.literal_eval）卻比讀資料慢得多：依標頭的位元組記住結果，總長度仍逐份檢查
    size = int.from_bytes(data[8:10], "little") + 10 if data[6:7] == b"\x01" else len(data)
    head = _parse_npy_header(bytes(data[:size])) if size <= 1024 else _parse_npy_header.__wrapped__(data)
    if head is None or len(data) != head[2] + head[1].itemsize * math.prod(head[0]):
        return None
    return head[:2]


@lru_cache(maxsize=256)
def _parse_npy_header(data: bytes) -> tuple[tuple, np.dtype, int] | None:
    """回傳 (形狀, 型別, 資料開始的位置)；不檢查總長度。"""
    f = io.BytesIO(data)
    try:
        major, minor = np.lib.format.read_magic(f)
        if (major, minor) not in ((1, 0), (2, 0)):  # np.save 寫的是 1.0；其他版本 np.load 不一定收
            return None
        read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
    except ValueError:
        return None
    # 負的維度、int64 乘積溢位都會讓長度看似相符，接著 np.load 丟例外；用 Python 整數相乘不會溢位
    # 只收數值型別：字串、結構型別形狀對也轉不成 float，聚合或評分時丟例外讓整輪當掉
    if fortran or dtype.hasobject or dtype.kind not in "fiub" or any(d < 0 for d in shape):
        return None
    return tuple(shape), dtype, f.tell()


def _array_record(arrays: dict) -> ArrayRecord:
    return ArrayRecord({k: Array(np.ascontiguousarray(v)) for k, v in arrays.items()})


def attach_update_tag(content: RecordDict, key: bytes, rnd: int, pid: int, run: int = 0) -> None:
    """VD 端：替要上傳的模型參數加上 HMAC。"""
    content[AUTH] = ConfigRecord({"tag": sign_update(key, _arrays_or_empty(content), rnd, pid, _meta(content), run)})


def _arrays_or_empty(c: RecordDict) -> dict:
    return arrays_of(c["arrays"]) if "arrays" in c else {}


def _meta(c: RecordDict) -> str:
    # 訓練和評估分開標示，評估的簽章不能拿去當訓練的用（反之亦然）
    return ("train|" if "arrays" in c else "eval|") + canonical_metrics(dict(c["metrics"]))


def _tag(c: RecordDict) -> str:
    # 沒驗過簽章的內容不能讓伺服器當掉：auth 少了 tag 或型別不對都當成沒簽
    try:
        return str(c[AUTH]["tag"]) if AUTH in c else ""
    except (KeyError, TypeError):
        return ""


def _has_records(c: RecordDict, *names: str) -> bool:
    # 只接受預期的紀錄：多出來的紀錄沒簽到，還會讓 Flower 的一致性檢查當掉
    return set(c.keys()) - {AUTH} == set(names)


def verify_reply(c: RecordDict, rnd: int, vd_keys: dict, run: int = 0) -> bool:
    """驗證並移除 auth 紀錄；驗證表沒有的 VD、沒附簽章、或參數／指標被改過都回傳 False。"""
    tag = _tag(c)
    c.pop(AUTH, None)
    pid = int(c["metrics"]["partition-id"])
    key = vd_keys.get(pid)
    try:
        if "arrays" in c and any(npy_header(a.data) is None for a in c["arrays"].values()):
            return False  # 先看標頭再 np.load，見 npy_header
        arrays = _arrays_or_empty(c)
    except (TypeError, AttributeError, ValueError, MemoryError):
        return False  # arrays 不是 ArrayRecord，或標頭過了但 np.load 仍不收
    return bool(tag) and key is not None and verify_update(key, arrays, rnd, pid, tag, _meta(c), run)


def _this_round(msgs: list[Message], rnd: int) -> list[Message]:
    """指標自報的輪次要等於伺服器的輪次：簽章綁的是伺服器輪次，自報 round 錯了紀錄會寫進別輪（之前已檢查是有限整數）。"""
    return [m for m in msgs if m.content["metrics"].get("round", rnd) == rnd]


def _majority_keyset(msgs: list[Message]) -> list[Message]:
    """Flower 的 FedAvg 要求所有回覆的指標鍵完全相同，否則拋例外讓整次訓練中止：合法簽章多／少一個欄位就能做到。
    只留多數回覆的鍵集合（假設誠實 VD 佔多數，和穩健聚合的前提一樣）。"""
    sets = [frozenset(m.content["metrics"].keys()) for m in msgs]
    if not sets:
        return msgs
    top = max(set(sets), key=sets.count)
    return [m for m, k in zip(msgs, sets) if k == top]


_COUNT_METRICS = {"round": 2**31, "diverged": 1, "ft-diverged": 1, "dp-steps": 2**53, "num-test": 2**31,
                  "num-jam": 2**31}


def _well_formed_metrics(c: RecordDict) -> bool:
    """編號與 num-examples（FedAvg 的加權）都要是正整數。"""
    try:
        m = c["metrics"]
        raw = m["partition-id"], m["num-examples"], m.get("unit-weight", 1)
    except (KeyError, TypeError, AttributeError):
        return False
    # 要真的是 MetricRecord 裡的數字：ConfigRecord 的 "1.0" 字串 float() 過得了，之後 int() 卻會在驗簽前讓整輪當掉
    if not isinstance(m, MetricRecord) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        return False
    # 其餘指標（train-loss、mae-kmh…）也要是純量：HMAC 簽得了列表，紀錄時 float([0.5]) 會讓整輪當掉；NaN 照留（模型發散要記錄）
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in m.values()):
        return False
    # 之後會被 int() 或當加權的計數欄位：NaN／inf／小數會讓紀錄當掉或把平均變 NaN（各欄位自己的上限，例如 diverged 只能 0／1）
    if not all(k not in m or (math.isfinite(m[k]) and float(m[k]).is_integer() and 0 <= m[k] <= hi)
               for k, hi in _COUNT_METRICS.items()):
        return False
    pid, n = float(raw[0]), float(raw[1])
    if raw[2] != 1:  # client-level DP 的等權平均：只能是 1
        return False
    # 紀錄程式會 int() 或拿來加權的欄位：NaN／inf 會讓 int() 丟例外、讓整輪當掉，非整數或負數也不合理
    if not all(k not in m or (math.isfinite(m[k]) and float(m[k]).is_integer() and 0 <= m[k] <= 2**31)
               for k in _INT_METRICS):
        return False
    # 絕對上限：只有兩三份更新時沒有中位數可比，自報天文數字的筆數也不能蓋過別人或讓加權總和溢位
    return pid.is_integer() and pid >= 0 and n.is_integer() and 0 < n <= 2**31


_INT_METRICS = ("round", "dp-steps", "diverged", "ft-diverged", "num-test", "num-jam")


def _majority_metric_keys(msgs: list, last: frozenset | None = None) -> tuple[list, frozenset | None]:
    """Flower 聚合指標時各回覆欄位不同就丟 InconsistentMessageReplies：合法金鑰多簽一個欄位就能讓整輪當掉。
    只留欄位集合和多數相同的回覆。最多的集合同票時選上一輪過半的集合 last（只剩兩份、一份是攻擊者時不讓它拖垮整輪）；
    同票的集合裡沒有 last（例如第一輪）才整輪不聚合，不讓先到或任一方決定。回傳 (留下的回覆, 採用的集合)。
    shortcut: 用多數決＋上一輪而不是依伺服器設定列出預期欄位（欄位隨 DP、安全聚合、微調、攻擊模擬而變），
    被入侵的 VD 過半時會由它們決定，但那時聚合本來就守不住。"""
    if not msgs:
        return msgs, last
    sets = [frozenset(m.content["metrics"].keys()) for m in msgs]
    counts = Counter(sets).most_common()
    top = [k for k, c in counts if c == counts[0][1]]
    pick = top[0] if len(top) == 1 else (last if last in top else None)
    if pick is None:
        return [], last
    # 只有過半的集合才記成之後同票時參考的 last：攻擊者靠「最多但沒過半」不能改掉它
    new_last = pick if 2 * dict(counts)[pick] > len(msgs) else last
    return [m for m, s in zip(msgs, sets) if s == pick], new_last


_SECAGG_INT_METRICS = ("secagg-clipped", "secagg-self-mask", "secagg-num-vd", "secagg-bits", "secagg-frac-bits",
                       "secagg-self-tag")


def _secagg_metrics_ok(c: RecordDict) -> bool:
    """安全聚合指標有 HMAC，但持合法金鑰的 VD 可簽 NaN、列表、31.5、1e308：之後 int(float()) 或加總溢位會讓整輪當掉，先擋。
    這些欄位都是非負整數（self-tag 是 48 位元雜湊），2^53 以內 float 也表示得精確。"""
    m = c["metrics"]
    # frac-bits 是唯一可以為負的（伺服器接受 -8～bits-2），其餘都是非負
    return all(k not in m or (isinstance(m[k], (int, float)) and math.isfinite(m[k]) and float(m[k]).is_integer()
                              and (-8 if k == "secagg-frac-bits" else 0) <= m[k] <= 2**53)
               for k in _SECAGG_INT_METRICS)


def _well_formed(c: RecordDict, kinds_ok: frozenset = frozenset("f")) -> bool:
    """可用性：指標合格、參數都是浮點數（安全聚合時是 mod 2^32 的 uint32）。不合格的連 HMAC 都不算（字串陣列會讓驗證本身當掉）。"""
    try:
        heads = [npy_header(v.data) for v in c["arrays"].values()]
        if None in heads:
            return False
        arrays_of(c["arrays"])  # 備援：標頭過了才真的 np.load（長度有上限，不會大量配置），解析器之間的差異也只會變成拒絕
        kinds = {d.kind for _, d in heads}
    except (KeyError, TypeError, ValueError, AttributeError, MemoryError):
        return False
    return _has_records(c, "arrays", "metrics") and _well_formed_metrics(c) and kinds <= kinds_ok


def screen_replies(contents: list[RecordDict], rnd: int, vd_keys: dict, verify: bool,
                   tamper_rate: float, rng: np.random.Generator, replay_rate: float = 0.0,
                   last: dict | None = None, kinds_ok: frozenset = frozenset("f"), run: int = 0) -> tuple[list[bool], dict]:
    """回傳每個回覆是否可用於聚合，以及統計（被竄改、被重送、被拒絕數）。會移除 auth 紀錄。
    replay_rate > 0：模擬中間人把該 VD 上一輪的整份訊息（參數＋簽章）再送一次；last 由呼叫端保存跨輪的上一份訊息。"""
    keep, n_tampered, n_replayed, n_rejected, audit = [], 0, 0, 0, []
    for c in contents:
        if not _well_formed(c, kinds_ok):
            c.pop(AUTH, None)
            n_rejected += 1
            keep.append(False)
            pid = int(c["metrics"]["partition-id"]) if _well_formed_metrics(c) else -1
            audit.append({"round": int(rnd), "pid": pid, "accepted": False, "digest": "", "tag": ""})
            continue
        pid = int(c["metrics"]["partition-id"])
        tag = _tag(c)
        if last is not None:
            prev, last[pid] = last.get(pid), (c["arrays"], tag)
            if prev is not None and replay_rate > 0 and rng.random() < replay_rate:
                c["arrays"], tag = prev
                n_replayed += 1
        if tamper_rate > 0 and rng.random() < tamper_rate:
            c["arrays"] = _array_record(tamper(arrays_of(c["arrays"]), 0.5, rng))
            n_tampered += 1
        if AUTH in c:
            del c[AUTH]
        ok = True
        if verify:
            key = vd_keys.get(pid)  # 驗證表裡沒有的 VD 一律拒絕
            ok = bool(tag) and key is not None and verify_update(key, arrays_of(c["arrays"]), rnd, pid, tag, _meta(c), run)
        n_rejected += int(not ok)
        keep.append(ok)
        # 稽核紀錄：哪個 VD、哪一輪、送了什麼（內容雜湊）、附了什麼簽章、有沒有被採用
        audit.append({"round": int(rnd), "pid": pid, "accepted": ok,
                      "digest": update_digest(arrays_of(c["arrays"]), rnd, pid), "tag": tag})
    return keep, {"n_tampered": n_tampered, "n_replayed": n_replayed, "n_rejected": n_rejected, "audit": audit}


def update_delta(local: dict, global_: dict) -> np.ndarray | None:
    """VD 上傳減全域模型，攤平成一條向量；參數名稱、形狀不符或含 NaN／inf 時回傳 None。"""
    if local.keys() != global_.keys() or any(local[k].shape != global_[k].shape for k in local):
        return None
    # 型別也要一樣：FedAvg 用第一份更新的型別當累加器，float64 排第一會讓全域模型變 float64、所有 VD 拒收
    # 安全聚合的遮罩更新是 uint32（kind 'u'），不在此限
    if any(local[k].dtype.kind == "f" and local[k].dtype != global_[k].dtype for k in local):
        return None
    d = np.concatenate([np.ravel(local[k] - global_[k]) for k in global_])
    # 先轉成聚合用的 float32 再看：float64 的 1e300 本身有限，轉過去就變 inf
    ok = np.isfinite(d).all() and all(np.isfinite(local[k].astype(np.float32)).all() for k in local)
    return d if ok else None


class CollusionFilter:
    """跨輪偵測串通（概念同 FoolsGold，Fung et al. 2018）：每輪算每個 VD 更新量和其他 VD 的最大餘弦相似度，
    跨輪平均後，明顯高於多數 VD 的（中位數 + z × 1.4826 × MAD）就標記。單輪看不出來的小幅同向偏移，
    因為每輪都一起偏，累積後會浮出來。被標記的 VD 之後的更新不進入聚合。"""

    def __init__(self, z: float = 3.0, min_rounds: int = 2):
        self.z, self.min_rounds = z, min_rounds
        self.total: dict[int, float] = {}
        self.count: dict[int, int] = {}

    def update(self, updates: dict[int, np.ndarray]) -> set[int]:
        pids = list(updates)
        if len(pids) >= 3:
            m = np.stack([np.ravel(updates[p]).astype(np.float64) for p in pids])
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
            sim = m @ m.T
            np.fill_diagonal(sim, -np.inf)
            for p, s in zip(pids, sim.max(axis=1)):
                if not np.isfinite(s):
                    continue
                self.total[p] = self.total.get(p, 0.0) + float(s)
                self.count[p] = self.count.get(p, 0) + 1
        return self.flagged()

    def flagged(self) -> set[int]:
        means = {p: self.total[p] / self.count[p] for p in self.total if self.count[p] >= self.min_rounds}
        if len(means) < 3:
            return set()
        v = np.array(list(means.values()))
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-9
        return {p for p, s in means.items() if s > med + self.z * mad}


HISTORY = 32  # 跨輪記憶只看最近 32 輪：記憶體有上限，也不讓長期表現好的 VD 存下大量額度再連續作怪


class ValidationFilter:
    """伺服器用自己的參考資料檢查每份更新（概念同 Zeno，Xie et al. 2019；FLTrust，Cao et al. 2021）：
    score(更新後的模型) 越大越差；比這一輪多數 VD 明顯差（中位數 + z × 1.4826 × MAD）的不聚合。
    只拒絕「變差」的一側；分數不是有限值的也拒絕。需要伺服器看得到個別更新，不能和安全聚合一起用。
    margin > 0：另外要求至少比中位數差 margin（比例）才拒絕，避免多數更新擠在一起、MAD 很小時誤擋只差一點的 VD。
    group > 1：每輪把更新隨機分成每組 group 份，只看各組的平均（模擬「組內安全聚合、伺服器只看得到小組加總」），
    整組一起採用或拒絕；最後一組不足 group 份時併進前一組。
    memory > 0：記住每個 VD 每輪的可疑程度（(分數 − 中位數) / (1.4826 × MAD)，截在 0～z，好的輪次不能抵銷壞的），
    看過至少 3 輪、平均超過 memory 的也拒絕，用來抓每輪都只差一點、單輪門檻抓不到的攻擊者。
    group > 1 時看不到個別更新，改記「這台這輪所在小組的可疑程度」：每輪重新隨機分組，攻擊者每輪都在壞組裡，
    誠實 VD 只是偶爾同組；平均夠突出的 VD 之後不再分組、單獨排除一段時間（見 _update_bans），它的組就不再連坐誠實 VD。
    歷史要用穩定的 VD 身分記：screen 的 ids 把每份訊息對應到它的 VD（伺服器驗過 HMAC 的編號）；同一 VD 同輪多份取最可疑的。
    strata：VD 編號 → 路段類別（例如依交通單位的歷史塞車比例分成「常塞車／順暢」），每類各自算中位數與門檻，
    避免幾乎不塞車的誠實路段只因為本地沒看過塞車就被當成可疑。需要 ids，只用在 group = 1。
    contrast > 0：score 改回傳 (塞車時段誤差, 順暢時段誤差)。隱藏塞車的攻擊者塞車時段變差、順暢時段反而變好；
    沒塞車經驗的誠實 VD 則是兩邊都差。判斷改用 塞車 robust z − contrast × min(順暢 robust z, 1)：
    順暢時段比別人好的加重懷疑，兩邊都差的最多寬容 contrast（上限 1，故意弄差順暢時段換不到更多寬容）；
    塞車誤差本身至少要比中位數差 z/2 個 MAD 才會被擋。只用在 group = 1。"""

    def __init__(self, score: Callable[[dict], float], z: float = 3.0, min_updates: int = 3, margin: float = 0.0,
                 group: int = 1, seed: int = 0, memory: float = 0.0, strata: dict | None = None,
                 contrast: float = 0.0, secret: bool = False):
        self.score, self.z, self.min_updates, self.margin, self.group = score, z, min_updates, margin, group
        self.contrast, self.last_free = contrast, {}
        if contrast > 0 and group > 1:
            raise ValueError("validation-contrast 只能搭配 validation-group = 1（分組時看不到個別 VD）")
        self.memory, self.history, self.strata = memory, {}, strata
        if strata and group > 1:
            raise ValueError("validation-strata 只能搭配 validation-group = 1")
        # secret：分組用作業系統的亂數，攻擊者無法從設定檔的 seed 算出自己會和誰同組（代價是不能重現）
        if secret and group <= 1:
            raise ValueError("validation-secret-groups 需要 validation-group > 1（不分組就沒有分組可以藏）")
        self.secret = secret
        self.rng = np.random.default_rng(secrets.randbits(128) if secret else seed + 31337)
        self.last_scores: dict = {}
        self.banned: dict = {}  # 分組＋記憶：VD → 排除到第幾輪
        self._strikes: dict = {}
        self._round = 0

    def _update_bans(self):
        """分組＋記憶：看過至少 8 輪、平均可疑程度超過 memory，而且在所有 VD 的平均裡也明顯突出（中位數 + z × MAD）
        才排除；只看絕對門檻時，誠實 VD 碰巧常和攻擊者同組也會被永久排除。排除 16 輪後清掉紀錄重新觀察，
        回來後只要 3 輪就再判斷一次（不用重等 8 輪），再被排除時期限加倍（16、32、64…輪）：
        誠實 VD 能回來，一直作怪的攻擊者大部分時間都在外面。"""
        for vd, until in list(self.banned.items()):
            if self._round >= until:
                del self.banned[vd]
                self.history[vd] = deque(maxlen=HISTORY)
        means = {vd: float(np.mean(h)) for vd, h in self.history.items() if len(h) >= 8 and vd not in self.banned}
        if len(means) < self.min_updates:
            return
        m = np.array(list(means.values()))  # 比較基準只用看滿 8 輪的 VD
        means |= {vd: float(np.mean(h)) for vd, h in self.history.items()
                  if vd in self._strikes and 3 <= len(h) < 8 and vd not in self.banned}
        med = float(np.median(m))
        limit = max(self.memory, med + self.z * float(np.median(np.abs(m - med))) * 1.4826)
        for vd, mu in means.items():
            if mu <= limit and vd in self._strikes and len(self.history[vd]) >= 8:
                del self._strikes[vd]  # 回來後乾淨地過了 8 輪：之前的紀錄不再加重
            if mu > limit:
                self._strikes[vd] = self._strikes.get(vd, 0) + 1
                self.banned[vd] = self._round + 16 * 2 ** (self._strikes[vd] - 1)

    def _score(self, a: dict):
        try:
            s = self.score(a)
            return (float(s[0]), float(s[1])) if self.contrast > 0 else float(s)
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError):  # 形狀或參數名稱不符
            return (float("nan"), float("nan")) if self.contrast > 0 else float("nan")

    def screen(self, updates: dict[int, dict], ids: dict | None = None) -> set[int]:
        if self.group > 1 and self.memory > 0 and ids is None:
            raise ValueError("分組＋跨輪記憶需要每份訊息的 VD 編號（ids）")
        out_pre: set = set()
        if self.group > 1:
            if self.memory > 0:
                self._round += 1
                self._update_bans()
                # 同一個 VD 編號這輪送了不只一份：全部拒絕，歷史只記一筆最可疑
                n_of = Counter(ids[p] for p in updates)
                out_pre = {p for p in updates if n_of[ids[p]] > 1 or ids[p] in self.banned}
                for vd in {ids[p] for p in out_pre if n_of[ids[p]] > 1}:
                    self.history.setdefault(vd, deque(maxlen=HISTORY)).append(self.z)
            # 參數名稱與形狀是公開資訊，分組前就個別擋掉格式不對的，免得整組變 nan、連坐誠實 VD
            shape = {p: tuple((k, np.shape(v)) for k, v in sorted(a.items())) for p, a in updates.items()}
            common = Counter(shape.values()).most_common(1)[0][0] if shape else None
            odd = {p for p in updates if shape[p] != common and p not in out_pre}
            if self.memory > 0:
                for p in odd:
                    self.history.setdefault(ids[p], deque(maxlen=HISTORY)).append(self.z)
            out_pre |= odd
            updates = {p: a for p, a in updates.items() if p not in out_pre}
        if self.group > 1 and len(updates) >= 2 * self.group:
            keys = [list(updates)[i] for i in self.rng.permutation(len(updates))]
            groups = [keys[i:i + self.group] for i in range(0, len(keys), self.group)]
            if len(groups[-1]) < self.group:
                last = groups.pop()  # 先 pop 再合併：groups[-2] += groups.pop() 會寫錯位置、吃掉一整組
                groups[-1] += last
            gs = {}
            for g, members in enumerate(groups):
                try:
                    avg = {k: np.mean([np.asarray(updates[m][k], np.float64) for m in members], axis=0)
                           for k in updates[members[0]]}
                except (ValueError, TypeError):  # 上游格式檢查之外的最後一道防線
                    avg = None
                gs[g] = self._score(avg) if avg is not None else float("nan")
            self.last_scores = {m: gs[g] for g, members in enumerate(groups) for m in members}
            if self.memory > 0:
                v = np.array([s for s in gs.values() if np.isfinite(s)])
                med = float(np.median(v)) if len(v) else 0.0
                mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-9 if len(v) else 1.0
                for g, members in enumerate(groups):
                    # 組分數算不出來（例如有人交了讓模型輸出變 nan 的權重）也記最可疑：作怪的那台每輪都在這種組裡，
                    # 會被相對離群的規則單獨挑出來；誠實 VD 只是偶爾同組，平均不會突出
                    zp = min(max((gs[g] - med) / mad, 0.0), self.z) if np.isfinite(gs[g]) else self.z
                    for m in members:
                        self.history.setdefault(ids[m], deque(maxlen=HISTORY)).append(zp)
            return out_pre | {m for g in self._outliers(gs) for m in groups[g]}
        if self.group > 1:  # 太少份不夠分組，退回個別檢查（不記跨輪歷史）；已排除、重複、格式不對的照樣拒絕
            self.last_scores = {p: self._score(a) for p, a in updates.items()}
            return out_pre | self._outliers(self.last_scores)
        self.last_scores = {p: self._score(a) for p, a in updates.items()}
        if self.contrast > 0:
            self.last_free = {p: s[1] for p, s in self.last_scores.items()}
            self.last_scores = {p: s[0] for p, s in self.last_scores.items()}
        mem_ids = ids if self.memory > 0 else None
        if not self.strata:
            return self._outliers(self.last_scores, mem_ids)
        if ids is None:
            raise ValueError("分層檢查需要每份訊息的 VD 編號（ids）")
        out, pooled = set(), None
        for label in {self.strata.get(ids[p]) for p in self.last_scores}:  # 不在表上的 VD 自成一類
            sub = {p: s for p, s in self.last_scores.items() if self.strata.get(ids[p]) == label}
            if sum(np.isfinite(v) for v in sub.values()) >= self.min_updates:
                out |= self._outliers(sub, mem_ids)
            else:  # 這類這輪太少份、自己判斷不了：併回全部一起比，不能就此不檢查（這幾份不記跨輪歷史）
                pooled = self._outliers(self.last_scores) if pooled is None else pooled
                out |= pooled & set(sub)
        return out

    def _outliers(self, scores: dict, ids: dict | None = None) -> set:
        bad = {p for p, s in scores.items() if not np.isfinite(s)}
        v = np.array([s for p, s in scores.items() if p not in bad])
        if len(v) < self.min_updates:  # 太少份無法判斷誰是離群值，只拒絕壞掉的
            return bad
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-9
        limit = med + max(self.z * mad, self.margin * abs(med))
        out = bad | {p for p, s in scores.items() if p not in bad and s > limit}
        if self.contrast > 0:
            fv = np.array([self.last_free.get(p, np.nan) for p in scores])
            fv = fv[np.isfinite(fv)]
            fmed = float(np.median(fv)) if len(fv) else 0.0
            # MAD 下限：順暢誤差幾乎一樣時，不能把一點點差距放大成很多個 MAD
            fmad = max(float(np.median(np.abs(fv - fmed))) * 1.4826, 1e-3 * abs(fmed), 1e-9) if len(fv) else 1.0
            # 順暢分數算不出來（模型在高車速輸入上壞掉）也算壞掉；參考資料沒塞車樣本時大家都是 nan，就不用這個訊號
            if len(fv):
                bad = bad | {p for p in scores if not np.isfinite(self.last_free.get(p, np.nan))}
            out = bad
            for p, s in scores.items():
                fr = self.last_free.get(p, np.nan)
                fz = min((fr - fmed) / fmad, 1.0) if np.isfinite(fr) else 0.0
                jz = (s - med) / mad
                # 塞車誤差至少要差 z/2 個 MAD：順暢時段特別好、塞車時段正常的不算可疑
                if p not in bad and jz > self.z / 2 and jz - self.contrast * fz > self.z and s > med + self.margin * abs(med):
                    out = out | {p}
        if ids is not None:
            now: dict = {}
            for p, s in scores.items():
                zp = self.z if p in bad else min(max((s - med) / mad, 0.0), self.z)
                now[ids[p]] = max(now.get(ids[p], 0.0), zp)
            for vd, zp in now.items():
                self.history.setdefault(vd, deque(maxlen=HISTORY)).append(zp)
            out |= {p for p in scores
                    if len(self.history[ids[p]]) >= 3 and np.mean(self.history[ids[p]]) > self.memory}
            # 同一個 VD 編號這輪送了不只一份：視為異常，全部拒絕（歷史照樣記最可疑的那份）
            dup = {vd for vd in now if sum(ids[p] == vd for p in scores) > 1}
            out |= {p for p in scores if ids[p] in dup}
        return out


def _hex(x) -> str:
    return x.hex() if isinstance(x, bytes) else str(x)


def secure_average(contents: list[RecordDict], expected: int, revealed: dict | None = None,
                   base: dict | None = None, frac_bits: int = 12, bits: int | None = None) -> ArrayRecord | None:
    """安全聚合：加總遮罩後的更新再除以總樣本數。少了 VD 時，需要在線 VD 交出的成對種子（revealed）
    才能扣掉沒抵銷的遮罩；拿不到就回傳 None 放棄這一輪。"""
    if not contents or (len(contents) != expected and revealed is None):
        return None
    masked = [arrays_of(c["arrays"]) for c in contents]
    total = sum(float(c["metrics"]["num-examples"]) for c in contents)
    try:
        if bits is not None and any(np.asarray(v).dtype.kind != "u" or np.asarray(v).dtype.itemsize * 8 != bits
                                    for m in masked for v in m.values()):
            return None  # 先擋寬度，drop_correction 才不會照攻擊者給的型別算
        avg = unmask_sum(masked, total, drop_correction(revealed, masked[0]) if revealed else None, frac_bits, bits)
    except ValueError:
        return None
    if base:  # VD 上傳的是相對於全域模型的差值
        avg = {k: avg[k] + np.asarray(base[k], dtype=np.float64) for k in avg}
    return _array_record({k: avg[k].astype(np.float32) for k in masked[0]})


class GuardedStrategy(Strategy):
    def __init__(self, inner: Strategy, signing_key: Ed25519PrivateKey | None, vd_keys: dict | None,
                 tamper_rate: float = 0.0, seed: int = 0,
                 on_round: Callable[[int, dict], None] | None = None, secure_agg_clients: int = 0,
                 on_audit: Callable[[list], None] | None = None,
                 collusion_filter: CollusionFilter | None = None, replay_rate: float = 0.0,
                 validation_filter: ValidationFilter | None = None, download_bits: int = 32,
                 norm_cap: float = 0.0, secagg_keys: tuple | None = None,
                 secagg_self_mask: bool = False, secagg_bits: int = 32, secagg_frac_bits: int = 12,
                 secagg_shamir: bool = False, secagg_neighbors: int = 0,
                 key_expiry: dict | None = None, clock: Callable[[], float] = time.time):
        """signing_key=None：不簽全域模型；vd_keys=None：不驗證上傳更新。
        norm_cap > 0：更新長度超過這輪中位數 norm_cap 倍的，縮回 norm_cap 倍。"""
        if norm_cap and (norm_cap < 1 or secure_agg_clients):
            raise ValueError("norm-cap 要 ≥ 1（小於 1 連中位數的誠實 VD 都會被縮），且不能和 secure-agg 一起用（伺服器看不到個別更新）")
        self.norm_cap = norm_cap
        self.inner = inner
        self.vd_keys = vd_keys or {}
        self.verify_updates = vd_keys is not None
        if key_expiry and not self.verify_updates:
            raise ValueError("金鑰有效期限要搭配 verify-updates=true（沒有驗證時到期不會有任何效果）")
        if key_expiry and secure_agg_clients and not secagg_shamir:
            raise ValueError("金鑰有效期限不能和基本版安全聚合一起用：一台到期被拒，基本版不容許少人，之後每輪都作廢；請開 secagg-shamir")
        self.key_expiry, self.clock = dict(key_expiry or {}), clock
        self.tamper_rate = tamper_rate
        self.rng = np.random.default_rng(seed + 7919)
        self.on_round = on_round
        self.secagg_keys = secagg_keys
        self.secagg_self_mask = secagg_self_mask
        self.secagg_ring = (int(secagg_bits), int(secagg_frac_bits))
        if secagg_shamir and not secagg_self_mask:
            raise ValueError("secagg-shamir 要搭配 secagg-self-mask=true（分享的是自我遮罩種子）")
        self.secagg_shamir = secagg_shamir
        self.secagg_k = int(secagg_neighbors) if secagg_shamir else 0
        if self.secagg_k and secure_agg_clients:
            neighbors(0, secure_agg_clients, self.secagg_k)  # 不合法的 k 先丟 ValueError
        self._shares: dict = {}  # 這輪各 VD 的自我遮罩種子加密份：_shares[擁有者][持有者] = 密文
        self._self_hash: dict = {}  # 各 VD 上傳時承諾的種子雜湊（HMAC 涵蓋的指標）
        self._epubs: dict = {}  # 這輪各 VD 公告的臨時公鑰（十六進位）
        self._eshares: dict = {}  # 臨時私鑰的加密份：_eshares[擁有者][持有者] = 密文
        self._priv = signing_key
        # > 0：安全聚合，需要這麼多個 VD 全部回覆遮罩後的更新（基本版不容許斷線）
        self.secure_agg_clients = secure_agg_clients
        self.on_audit = on_audit
        self.collusion_filter = collusion_filter
        self.replay_rate = replay_rate
        self.validation_filter = validation_filter
        self.validation_scores: list = []  # 每輪 (輪次, [(VD 編號, 驗證分數)])，事後分析誤擋用
        # 下行壓縮：只廣播「新全域模型 − VD 手上那一版」的量化差值；第一次（VD 手上沒有模型）送完整 float32
        self.download_bits = download_bits
        self.download_bytes: list[int] = []  # 每次實際廣播的位元組數（每個 VD 收到一樣的）
        self._bc_src: dict | None = None  # 上次廣播對應的真正全域模型
        self._bc: ArrayRecord | None = None  # 上次廣播出去（VD 手上）的版本
        self._bc_rng = np.random.default_rng(seed + 104729)
        self._last: dict = {}  # 每個 VD 上一輪的訊息（模擬重送用）
        # VD 編號 ↔ 送出它的節點：第一次通過 HMAC 時綁定（TOFU），之後別的節點拿同一編號（偷來的金鑰）或同節點換編號都拒絕
        self._node_of_pid: dict = {}
        self._metric_keys: dict = {}  # 上一輪聚合過的指標欄位集合（train／evaluate），同票時用
        self._pid_of_node: dict = {}
        self._global: dict = {}
        self._grid: Grid | None = None

    def _sign(self, messages: Iterable[Message], arrays: ArrayRecord, rnd: int) -> list[Message]:
        messages = list(messages)
        if self._priv is not None and messages:
            sig = sign_model(self._priv, arrays_of(arrays), rnd, self._run_id())
            for m in messages:  # 同一輪所有訊息共用同一份 RecordDict
                m.content[AUTH] = ConfigRecord({"sig": sig})
        return messages

    def _broadcast(self, arrays: ArrayRecord) -> ArrayRecord:
        if self.download_bits >= 32:
            return arrays
        a = arrays_of(arrays)
        if self._bc_src is not None and all(np.array_equal(a[k], self._bc_src[k]) for k in a):
            return self._bc  # 同一份全域模型（本輪評估 → 下一輪訓練）不重送
        if self._bc is None:
            q, n = quantize_update(a, a, 32, self._bc_rng)
        else:
            q, n = quantize_update(arrays_of(self._bc), a, self.download_bits, self._bc_rng)
        self._bc_src, self._bc = a, _array_record(q)
        self.download_bytes.append(n)
        return self._bc

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                        grid: Grid) -> Iterable[Message]:
        arrays = self._broadcast(arrays)
        self._global = arrays_of(arrays)
        self._grid = grid  # 安全聚合斷線復原時要再問一次在線 VD
        msgs = self.inner.configure_train(server_round, arrays, config, grid)
        if self.secure_agg_clients and self.secagg_shamir:
            self._expire_keys()  # 公告前先移除到期的金鑰，這輪就不把它列進名單
            msgs = self._advertise(server_round, msgs)
        return self._sign(msgs, arrays, server_round)

    def _advertise(self, rnd: int, messages) -> list[Message]:
        """公告回合：收集每台 VD 這輪的臨時公鑰、給別台的 MAC、臨時私鑰的加密份，再把公鑰和 MAC 附進各自的訓練訊息。"""
        messages, n = list(messages), self.secure_agg_clients
        q = RecordDict({"secagg": ConfigRecord({"round": int(rnd), "phase": "advertise"})})
        self._epubs, self._eshares, macs, pid_of = {}, {}, {}, {}
        for r in self._grid.send_and_receive(
                [Message(content=q, message_type="query", dst_node_id=m.metadata.dst_node_id) for m in messages],
                timeout=120):
            try:
                c = r.content["secagg"]
                if not all(isinstance(x, bytes) for x in [c["epub"], *c["epub-macs"], *c["eshares"]]):
                    continue  # 只收二進位（之後要 bytes.fromhex 轉回去，字串可能不是合法十六進位）
                if len(c["epub"]) != 32 or len(c["epub-macs"]) != n or len(c["eshares"]) != n \
                        or any(len(x) not in (0, MAC_LEN) for x in c["epub-macs"]) \
                        or any(len(x) not in (0, SHARE_CT_LEN) for x in c["eshares"]):
                    continue  # 長度固定：超大的格子會讓伺服器存下並轉發給所有人（資源耗盡）
                pid, epub = int(c["pid"]), _hex(c["epub"])
                m0, e0 = [_hex(x) for x in c["epub-macs"]], [_hex(x) for x in c["eshares"]]
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):  # int(inf) 丟 OverflowError
                continue
            if self.verify_updates and pid not in self.vd_keys:
                continue  # 金鑰到期或撤銷：上傳反正會被拒，列進名單只會每輪被當成斷線、白做復原
            node = r.metadata.src_node_id
            if self._node_of_pid.get(pid, node) != node or self._pid_of_node.get(node, pid) != pid:
                continue  # 編號已綁別的節點（或這個節點已綁別的編號）：冒用者搶先公告會讓真的 VD 這輪拿不到公鑰
            if 0 <= pid < n and pid not in pid_of.values() and len(m0) == n and len(e0) == n \
                    and re.fullmatch(r"[0-9a-f]{64}", epub) \
                    and {j for j, e in enumerate(e0) if e} == set(share_holders(pid, n, self.secagg_k, rnd, self._run_id())) \
                    and {j for j, x in enumerate(m0) if x} == set(neighbors(pid, n, self.secagg_k, rnd, self._run_id())):
                self._epubs[pid], macs[pid], pid_of[r.metadata.src_node_id] = epub, m0, pid
                self._eshares[pid] = {j: e for j, e in enumerate(e0) if e}
        # 只在公告過的 VD 之間遮罩：沒公告的 VD 收不到公鑰（會拒絕遮罩），這輪當作不在場；
        # 每台 VD 自己檢查在場的持有者夠不夠門檻（伺服器謊稱別人沒公告來削弱它時會拒絕）
        # 先剔除在場持有者不夠門檻的 VD（反覆到穩定）：它反正會拒絕遮罩，留著會讓整輪的份湊不滿
        adv = prune_present(self._epubs, n, self.secagg_k, rnd, self._run_id())
        for i in set(self._epubs) - adv:
            del self._epubs[i], self._eshares[i]
            pid_of = {node: p for node, p in pid_of.items() if p != i}
        out = []
        for m in messages:
            pid = pid_of.get(m.metadata.dst_node_id)
            if pid is None:
                out.append(m)
                continue
            content = RecordDict(dict(m.content.items()))  # 同一輪的訊息共用 RecordDict，每台要自己的一份
            nb = set(neighbors(pid, n, self.secagg_k, rnd, self._run_id())) & adv  # 只轉交在場鄰居的公鑰
            content["secagg-eph"] = ConfigRecord({
                "epubs": [bytes.fromhex(self._epubs[i]) if i in nb or i == pid else b"" for i in range(n)],
                "macs": [bytes.fromhex(macs[i][pid]) if i in nb else b"" for i in range(n)],
                "present": sorted(adv)})  # VD 核對公鑰和名單一致，並把名單綁進一致性證明
            m.content = content
            out.append(m)
        return out

    def revoke(self, pid: int) -> None:
        """應用層撤銷：移除該 VD 的驗證金鑰，之後它（或偷到金鑰的人）送的更新一律拒絕；
        傳輸層的撤銷（flwr supernode unregister）只切斷節點，金鑰仍有效，兩者要一起做。"""
        if not self.verify_updates:
            raise ValueError("revoke 需要 verify-updates=true（沒有驗證時撤銷不會有任何效果）")
        self.vd_keys.pop(pid, None)
        # 只放開「編號 → 節點」（重新配發金鑰後可由新節點綁定）；被撤銷的節點仍綁在這個已無金鑰的編號上，不能改用別的編號
        self._node_of_pid.pop(pid, None)

    def _expire_keys(self) -> None:
        """金鑰有效期限每輪檢查：執行中到期的 VD 金鑰從這輪起移除（和撤銷一樣），不必等伺服器重開。"""
        now = self.clock()
        for pid in [p for p, t in self.key_expiry.items() if now > t]:
            self.vd_keys.pop(pid, None)
            del self.key_expiry[pid]

    def aggregate_train(self, server_round: int, replies: Iterable[Message]
                        ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        self._expire_keys()
        replies = list(replies)
        ok_replies = [m for m in replies if not m.has_error()]
        # 秘密分享的加密份不在 HMAC 範圍（每份有 AEAD），先拿出來，其他檢查照舊只看參數＋指標
        shares_of = {id(m): m.content.pop("secagg-shares") for m in ok_replies
                     if "secagg-shares" in m.content.keys()}
        keep, stats = screen_replies([m.content for m in ok_replies], server_round, self.vd_keys,
                                     self.verify_updates, self.tamper_rate, self.rng,
                                     self.replay_rate, self._last if self.replay_rate > 0 else None,
                                     # 安全聚合上傳的是 mod 2^32 的遮罩整數，一般模式只收浮點數
                                     frozenset("u") if self.secure_agg_clients else frozenset("f"),
                                     run=self._run_id())
        stats["n_dropped"] = len(replies) - len(ok_replies)
        audit = stats.pop("audit")
        if self.verify_updates:
            claims = [(i, int(m.content["metrics"]["partition-id"]), m.metadata.src_node_id)
                      for i, m in enumerate(ok_replies) if keep[i]]
            nodes_of: dict = {}
            first: dict = {}  # 每個節點每輪只算第一份；同一節點多送的不聚合（避免同一份更新被算兩次）
            for i, pid, node in claims:
                first.setdefault(node, i)
            for _, pid, node in claims:
                if self._pid_of_node.get(node, pid) == pid:  # 已綁別的編號的節點不算數，不能拿來擋別人
                    nodes_of.setdefault(pid, set()).add(node)
            for i, pid, node in claims:
                bn, bp = self._node_of_pid.get(pid), self._pid_of_node.get(node)
                # 先檢查兩邊再寫入：被拒絕的訊息不能留下綁定（否則可以搶先綁走別人的編號）；
                # 還沒綁的編號同一輪有多個節點搶時全部拒絕，不讓先到的贏；已綁的只認綁定的節點
                if (first[node] != i or (bn is not None and bn != node) or (bp is not None and bp != pid)
                        or (bn is None and len(nodes_of[pid]) > 1)):
                    keep[i] = audit[i]["accepted"] = False
                    stats["n_rejected"] += 1
                else:
                    self._node_of_pid[pid], self._pid_of_node[node] = node, pid
        kept = [m for m, k in zip(ok_replies, keep) if k]
        if kept and self._global:
            # 可用性：合法金鑰送來的 NaN／inf 或形狀不符的更新會讓全域模型變 NaN 或聚合當掉，一律不聚合
            deltas = {id(m): update_delta(arrays_of(m.content["arrays"]), self._global) for m in kept}
            stats["n_rejected"] += sum(d is None for d in deltas.values())
            kept = [m for m in kept if deltas[id(m)] is not None]
        before = len(kept)
        # 內層平均用的權重欄位一定要有：過半回覆都漏掉時，多數決會留下它們，加權時整輪當掉
        key = getattr(getattr(self.inner, "strategy", self.inner), "weighted_by_key", "num-examples")
        kept = [m for m in kept if key in m.content["metrics"]]
        kept, self._metric_keys["train"] = _majority_metric_keys(kept, self._metric_keys.get("train"))
        stats["n_rejected"] += before - len(kept)
        if len(kept) >= 3:
            # 自報的資料筆數超過這輪中位數 10 倍：FedAvg 下等於一台 VD 蓋過其他所有人
            n = {id(m): float(m.content["metrics"]["num-examples"]) for m in kept}
            cap = 10 * float(np.median(list(n.values())))
            stats["n_rejected"] += sum(v > cap for v in n.values())
            kept = [m for m in kept if n[id(m)] <= cap]
        if self.collusion_filter is not None and kept:
            pid = {id(m): int(m.content["metrics"]["partition-id"]) for m in kept}
            flagged = self.collusion_filter.update({pid[id(m)]: deltas[id(m)] for m in kept})
            kept = [m for m in kept if pid[id(m)] not in flagged]
            stats["flagged"] = ";".join(str(p) for p in sorted(flagged))
        if self.validation_filter is not None and kept:
            # 內容完全相同的重複訊息（例如網路上被重送一份）只留一份，避免被當成「同一編號送兩份」而連帶拒絕誠實 VD
            seen, uniq = set(), []
            for m in kept:
                pid_m = int(m.content["metrics"]["partition-id"])
                d = update_digest(arrays_of(m.content["arrays"]), server_round, pid_m)
                if (pid_m, d) not in seen:
                    seen.add((pid_m, d))
                    uniq.append(m)
            kept = uniq
            # 以每份訊息為單位評分（不用 VD 自報的編號當鍵），同一編號送兩份也會各自被檢查
            invalid = self.validation_filter.screen({i: arrays_of(m.content["arrays"]) for i, m in enumerate(kept)},
                                                    {i: int(m.content["metrics"]["partition-id"]) for i, m in enumerate(kept)})
            stats["val_rejected"] = (f"#{len(invalid)}" if self.validation_filter.secret  # 整組被拒，列編號就洩漏分組
                                     else ";".join(sorted(str(int(kept[i].content["metrics"]["partition-id"]))
                                                          for i in invalid)))
            if not self.validation_filter.secret:  # 分組分數連同編號寫出去就能還原分組
                self.validation_scores.append((server_round, [(int(kept[i].content["metrics"]["partition-id"]), v)
                                                          for i, v in self.validation_filter.last_scores.items()]))
            kept = [m for i, m in enumerate(kept) if i not in invalid]
        if self.norm_cap and self._global:
            # 放在驗證檢查之後：先用原始更新評分，放大的惡意更新整份被擋；縮小只套在通過的更新上
            # 送回全域模型（長度 0）不算進中位數，不然攻擊者可以一直送 0 把中位數往下拉、讓誠實 VD 被縮
            norms = {id(m): float(np.linalg.norm(deltas[id(m)])) for m in kept}
            ref = [v for v in norms.values() if v > 0]
            stats["n_clipped"] = 0
            # shortcut: 少於 3 份非零更新時不縮（沒有可信的中位數）；要更穩可改用前幾輪中位數的移動平均
            limit = self.norm_cap * float(np.median(ref)) if len(ref) >= 3 else float("inf")
            for m in kept:
                if norms[id(m)] > limit:
                    s = limit / norms[id(m)]
                    local = arrays_of(m.content["arrays"])
                    m.content["arrays"] = _array_record(
                        {k: (self._global[k] + s * (local[k] - self._global[k])).astype(np.float32) for k in local})
                    stats["n_clipped"] += 1
            stats["clipped"] = ";".join(sorted(str(int(m.content["metrics"]["partition-id"]))
                                               for m in kept if norms[id(m)] > limit))
        same_keys = _majority_keyset(_this_round(kept, server_round))
        stats["n_rejected"] += len(kept) - len(same_keys)
        kept = same_keys
        if hasattr(self.inner, "clipping_norm") and self._global:
            # Flower 裁剪算 C／範數（同樣的 float32 算法）：送回原封不動的全域模型、或平方後下溢的差值，會除以零讓整輪中止
            nz = [m for m in kept if get_norm([m.content["arrays"][k].numpy() - self._global[k] for k in self._global]) > 0]
            stats["n_rejected"] += len(kept) - len(nz)
            kept = nz
        if self.secure_agg_clients:
            ok = [m for m in kept if _secagg_metrics_ok(m.content)]
            stats["n_rejected"] += len(kept) - len(ok)  # 和 HMAC 不符一樣算被拒絕（復原規則會依此決定能不能交出種子）
            kept = ok
        if self.secure_agg_clients and self.secagg_shamir:
            # 沒附完整份數的 VD 在復原時無法替它還原自我遮罩，當成被拒絕（雙重遮罩下等於斷線）
            def ids(m):
                pid = int(m.content["metrics"]["partition-id"])
                return {str(j) for j in share_holders(pid, self.secure_agg_clients, self.secagg_k, server_round,
                                                         self._run_id()) if j in self._epubs}
            good = {id(m) for m in kept if id(m) in shares_of and set(shares_of[id(m)].keys()) == ids(m)
                    and all(isinstance(v, bytes) and len(v) == SHARE_CT_LEN for v in shares_of[id(m)].values())}
            stats["n_rejected"] += len(kept) - len(good)
            kept = [m for m in kept if id(m) in good]
            self._shares = {int(m.content["metrics"]["partition-id"]): {int(j): v.hex()
                                                                        for j, v in shares_of[id(m)].items()} for m in kept}
            self._self_hash = {int(m.content["metrics"]["partition-id"]):
                               int(float(m.content["metrics"].get("secagg-self-tag", -1))) for m in kept}
        if self.on_audit and self.verify_updates:
            # 所有檢查跑完才寫：HMAC 對、但被格式／筆數／串通／驗證檢查擋掉的，也要記成沒採用
            final = {id(m) for m in kept}
            for i, m in enumerate(ok_replies):
                audit[i]["accepted"] = audit[i]["accepted"] and id(m) in final
            self.on_audit(audit)
        if self.on_round:
            self.on_round(server_round, stats)
        if not kept:
            return None, None  # 這一輪沒有可信的更新：維持原本的全域模型
        if self.secure_agg_clients:
            # 收到了卻被拒絕的 VD（例如 HMAC 不符）不能當成斷線：交出它的種子等於讓伺服器解開它已送達的更新
            rejected = len(ok_replies) > len(kept)
            # 雙重遮罩時每輪都要復原（收自我遮罩種子），沒有就不能還原加總
            # VD 自報有幾個值超出定點範圍被截（指標有 HMAC 保護）
            stats["secagg_clipped"] = sum(int(m.content["metrics"].get("secagg-clipped", 0)) for m in kept)
            need = len(kept) < self.secure_agg_clients or self.secagg_self_mask
            # 雙重遮罩時被拒絕的 VD 可以當成斷線：它的自我遮罩種子不會交出，交出成對種子也解不開它的更新
            ok_to_reveal = self.secagg_self_mask or not rejected
            # VD 和伺服器的雙重遮罩設定不一致時，扣遮罩會默默算錯：整輪放棄
            # VD 數（num-partitions）也要一致：不一致時成對遮罩對不上、定點範圍也可能溢位
            same = all(bool(float(m.content["metrics"].get("secagg-self-mask", 0))) == self.secagg_self_mask
                       and int(float(m.content["metrics"].get("secagg-num-vd", -1))) == self.secure_agg_clients
                       and (int(float(m.content["metrics"].get("secagg-bits", -1))),
                            int(float(m.content["metrics"].get("secagg-frac-bits", -99)))) == self.secagg_ring
                       for m in kept)
            revealed = self._recover(server_round, kept) if need and ok_to_reveal and same else None
            stats["secagg_recovered"] = int(revealed is not None and len(kept) < self.secure_agg_clients)
            arrays = (None if not same or (self.secagg_self_mask and revealed is None)
                      else secure_average([m.content for m in kept], self.secure_agg_clients, revealed,
                                          base=self._global, frac_bits=self.secagg_ring[1],
                                          bits=self.secagg_ring[0]))
            stats["secagg_failed"] = int(arrays is None)
            if self.on_round:
                self.on_round(server_round, stats)
            # 內層只用來彙整指標（它對遮罩後參數的平均沒有意義，直接丟掉）
            _, metrics = self.inner.aggregate_train(server_round, kept)
            return arrays, metrics
        if self._global:
            # 簽章與閘道都依名稱比對，DP 裁剪與聚合卻依位置：照全域模型的鍵順序重排
            for m in kept:
                a = m.content["arrays"]
                m.content["arrays"] = ArrayRecord({k: a[k] for k in self._global})
        if hasattr(self.inner, "num_sampled_clients"):
            # client-level DP 的雜訊是 σ·C／n，加權平均的敏感度是 C×最大權重：n 取「總權重／最大權重」
            # （等權時就是採用人數）。權重要和內層平均用同一欄，否則自報的筆數會改變雜訊量。
            # 被擋掉的回覆不在平均裡，也不能照原定人數算
            w = [float(m.content["metrics"][key]) for m in kept]
            self.inner.num_sampled_clients = sum(w) / max(w)
        return self.inner.aggregate_train(server_round, kept)

    def _seal_pair(self, pid: int):
        spriv, pubs = self.secagg_keys
        return spriv, pubs[pid]

    def _run_id(self) -> int:
        return int(getattr(getattr(self._grid, "run", None), "run_id", 0))

    def _ask(self, rnd: int, dropped: list) -> dict:
        ask = {"dropped": dropped, "round": int(rnd)}
        if self._priv is not None:  # 沒簽的話，沒有 TLS 時中間人可以假造「某台斷線」來解開它已送達的遮罩
            ask["sig"] = sign_recover(self._priv, rnd, dropped, self._run_id())
        return ask

    def _consist(self, rnd: int, dropped: list, alive: dict) -> dict:
        """一致性回合：每台替收到的名單向別台做 MAC，伺服器只負責轉交（改不了、偽造不了）。"""
        macs = {}
        q0 = RecordDict({"secagg": ConfigRecord({**self._ask(rnd, dropped), "phase": "consist"})})
        for r in self._grid.send_and_receive(
                [Message(content=q0, message_type="query", dst_node_id=n) for n in alive.values()], timeout=120):
            try:
                pid0 = int(r.content["secagg"]["pid"])
                raw = list(r.content["secagg"]["macs"])
                if not all(isinstance(x, bytes) and len(x) in (0, MAC_LEN) for x in raw):
                    continue  # 只收二進位、固定長度
                m0 = [_hex(x) for x in raw]
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                continue  # 沒回或回錯：少一份證明，門檻由 VD 自己檢查
            if alive.get(pid0) == r.metadata.src_node_id and len(m0) == self.secure_agg_clients:
                macs[pid0] = m0
        return macs

    def _recover_query(self, rnd: int, dropped: list, owners: list, macs: dict):
        ask = self._ask(rnd, dropped)

        def query(j):
            c = dict(ask)
            if self.secagg_shamir:  # 每台只拿到「別人要給它」的那份密文，加上別人替名單做的證明
                mine = [i for i in owners if j in self._shares[i]]  # 只有 j 持有份的那些
                c["share-owners"] = mine
                c["share-cts"] = [self._shares[i][j] for i in mine]
                emine = [d for d in dropped if j in self._eshares[d]]  # 斷線 VD 的臨時私鑰份
                c["eshare-owners"] = emine
                c["eshare-cts"] = [self._eshares[d][j] for d in emine]
                frm = sorted(i for i in macs if i != j)
                c["attest-from"], c["attest-macs"] = frm, [bytes.fromhex(macs[i][j]) for i in frm]
            return RecordDict({"secagg": ConfigRecord(c)})
        return query

    def _recover(self, rnd: int, kept: list[Message]) -> dict | None:
        """向還在線的 VD 要它們和斷線 VD 之間的成對種子；任何一台沒回應就放棄（回傳 None）。"""
        alive = {int(m.content["metrics"]["partition-id"]): m.metadata.src_node_id for m in kept}
        everyone = set(self._epubs) if self.secagg_shamir and self._epubs else set(range(self.secure_agg_clients))
        if not set(alive) <= everyone:
            return None  # 沒公告的 VD 不該有遮罩過的上傳
        dropped = sorted(everyone - set(alive))  # 公告過、卻沒交上傳的；沒公告的 VD 這輪本來就不在
        if self._grid is None or not (dropped or self.secagg_self_mask):
            return None
        owners = sorted(alive)
        if self.secagg_shamir and not all(d in self._eshares for d in dropped):
            return None  # 斷線 VD 沒公告過臨時金鑰（不該發生：沒公告的 VD 收不到可遮罩的訓練訊息）
        macs = self._consist(rnd, dropped, alive) if self.secagg_shamir else {}
        query = self._recover_query(rnd, dropped, owners, macs)
        replies = list(self._grid.send_and_receive(
            [Message(content=query(pid), message_type="query", dst_node_id=n) for pid, n in alive.items()],
            timeout=120))
        pid_of = {node: pid for pid, node in alive.items()}
        revealed, shares, eshares = {}, {i: {} for i in owners}, {d: {} for d in dropped}
        for r in replies:
            if r.has_error():
                if self.secagg_shamir:
                    continue  # 秘密分享：復原時沉默的 VD 由別人的份還原
                return None
            try:
                c = r.content["secagg"]
                pid, js, seeds = int(c["pid"]), [int(j) for j in c["dropped"]], [str(x) for x in c["seeds"]]
            except (KeyError, TypeError, ValueError, OverflowError):
                return None
            # 回覆要來自它自稱的 VD、涵蓋整份斷線名單；加密的種子要解得開，明文的要是 32 bytes 的十六進位
            # 秘密分享模式不交成對種子（改交斷線 VD 的臨時私鑰份）
            want = [] if self.secagg_shamir else dropped
            if pid_of.get(r.metadata.src_node_id) != pid or sorted(js) != want or len(seeds) != len(js):
                return None
            got = dict(zip(js, seeds))
            if self.secagg_keys is not None:
                spriv, pubs = self.secagg_keys
                got = open_seeds(got, pid, spriv, pubs[pid], rnd, self._run_id()) if pid in pubs else None
                if got is None:
                    return None
            elif not all(re.fullmatch(r"[0-9a-f]{64}", x) for x in seeds):
                return None
            if self.secagg_shamir:
                try:
                    got_owners = [int(i) for i in c["share-owners"]]
                    sealed_list = [str(x) for x in c["shares"]]
                    if len(sealed_list) != len(got_owners):
                        return None
                    sealed = dict(zip(got_owners, sealed_list))
                except (KeyError, TypeError, ValueError, OverflowError):
                    return None
                if sorted(got_owners) != [i for i in owners if pid in self._shares[i]]:
                    return None  # 先核對名單再解密，不替多送的份做白工
                opened = open_shares(sealed, pid, *self._seal_pair(pid), rnd, self._run_id())
                if opened is None:
                    return None
                for i, y in opened.items():
                    shares[i][pid] = y
                try:
                    eo, el = [int(i) for i in c["eshare-owners"]], [str(x) for x in c["eshares"]]
                except (KeyError, TypeError, ValueError, OverflowError):
                    return None
                eopened = (open_shares(dict(zip(eo, el)), pid, *self._seal_pair(pid), rnd, self._run_id(), kind="eshare")
                           if len(eo) == len(el) and sorted(eo) == [d for d in dropped if pid in self._eshares[d]]
                           else None)
                if eopened is None:
                    return None
                for d, y in eopened.items():
                    eshares[d][pid] = y
            elif self.secagg_self_mask:  # 雙重遮罩：每台在線 VD 都要交出自己的自我遮罩種子
                own = (open_seeds({pid: c["self"]}, pid, *self._seal_pair(pid), rnd, self._run_id())
                       if "self" in c and self.secagg_keys is not None else None)
                if own is None:
                    return None
                got = {**got, **own}
            revealed[pid] = got
        if self.secagg_shamir:
            t = share_threshold(self.secure_agg_clients, self.secagg_k)
            if any(len(shares[i]) < t for i in owners) or any(len(eshares[d]) < t for d in dropped):
                return None  # 某台的份不夠門檻
            for d in dropped:
                # 還原斷線 VD 這輪的臨時私鑰，自己算它和每台在線 VD（含沉默的）之間的成對種子
                e = shamir_combine(eshares[d])
                try:
                    ek = X25519PrivateKey.from_private_bytes(e) if e is not None else None
                except ValueError:
                    ek = None
                if ek is None or ek.public_key().public_bytes_raw().hex() != self._epubs.get(d):
                    return None  # 有人交了錯的份：和它公告的公鑰對不上
                for i in owners:
                    if d not in neighbors(i, self.secure_agg_clients, self.secagg_k, rnd, self._run_id()):
                        continue  # 不是鄰居就沒有成對遮罩
                    pub = X25519PublicKey.from_public_bytes(bytes.fromhex(self._epubs[i]))
                    revealed.setdefault(i, {})[d] = pair_seed(ek, pub, d, i, rnd, self._run_id()).hex()
            for i in owners:
                b = shamir_combine(shares[i])
                # 有人交了錯的份：還原出的種子和它上傳時承諾的雜湊對不上，整輪放棄（不默默算錯）
                if b is None or seed_tag(b) != self._self_hash.get(i):
                    return None
                revealed.setdefault(i, {})[i] = b.hex()
            return revealed
        return revealed if set(revealed) == set(alive) else None

    def configure_evaluate(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                           grid: Grid) -> Iterable[Message]:
        self._grid = grid  # 簽章要綁這次執行的編號
        arrays = self._broadcast(arrays)
        return self._sign(self.inner.configure_evaluate(server_round, arrays, config, grid),
                          arrays, server_round)

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]) -> MetricRecord | None:
        self._expire_keys()
        # 評估的 num-examples 是紀錄加權用：NaN 會讓紀錄程式當掉。誤差本身可以是 NaN（模型發散時要照實記錄）
        replies = [m for m in replies if not m.has_error()]
        ok = [m for m in replies if _has_records(m.content, "metrics") and _well_formed_metrics(m.content)]
        if self.verify_updates:
            # 評估指標也要驗：不然中間人改誤差就能讓紀錄（和根據紀錄下的結論）失真。
            # 編號和節點要雙向符合訓練時的綁定，每個節點只算第一份（重送不能讓它多算幾次）
            seen, good = set(), []
            for m in ok:
                node = m.metadata.src_node_id
                if not verify_reply(m.content, server_round, self.vd_keys, self._run_id()) or node in seen:
                    continue
                pid = int(m.content["metrics"]["partition-id"])
                if self._node_of_pid.get(pid, node) == node and self._pid_of_node.get(node, pid) == pid:
                    seen.add(node)
                    good.append(m)
            ok = good
        ok = _this_round(ok, server_round)  # 自報輪次錯的先拿掉，不參與欄位多數決
        ok, self._metric_keys["evaluate"] = _majority_metric_keys(ok, self._metric_keys.get("evaluate"))
        if self.on_round:
            self.on_round(server_round, {"n_eval_rejected": len(replies) - len(ok)})
        return self.inner.aggregate_evaluate(server_round, ok)

    def summary(self) -> None:
        self.inner.summary()
