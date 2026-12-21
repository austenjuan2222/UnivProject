"""應用層安全記錄（對應 Lecture 4 SSL/TLS 的 Record Protocol 與金鑰產生）。

為什麼需要：部署模式（scripts/run_tls_deployment.py）的 TLS 只保護「VD ↔ 伺服器」那一段 gRPC 連線。
VD 改走 LoRaWAN 或 5G 上傳到 MEC 再轉送雲端時，中間沒有 TLS 可用（LoRa 一包只有 51～242 bytes），
HMAC 只管完整性，模型更新仍是明文：路上的人或轉送用的 MEC（誠實但好奇，Lecture 3 p.37）都看得到。
這個模組把 TLS 記錄協定的五個步驟搬到應用層，用在任何小封包鏈路上：

| Lecture 4 記錄協定 | 這裡的做法 |
|---|---|
| Fragmentation：切成 2^14 bytes 以下 | 依鏈路 MTU 切段（LoRa SF7 242、SF12 51；5G 用 16384），每段有訊息編號、段號、總段數 |
| Compression（可選） | 不做：先壓縮再加密會洩漏內容長度（CRIME 類攻擊）；本專案已在上傳前量化（compress.py） |
| Signing（MAC） | AEAD（ChaCha20-Poly1305）的 16 bytes 標籤，標頭（含序號）當附加資料一起認證 |
| Encryption | 同一個 AEAD；nonce = 方向 IV XOR 序號（TLS 1.3 的做法，不會重複） |
| Framing | 9 bytes 標頭：類型、序號、訊息編號、段號、總段數 |
| 序號（MAC 內含 sequence number） | 每個方向 32 位元遞增序號，接收端用滑動視窗擋重送（LoRa 會亂序，所以不是只收更大的序號） |
| Alert（warning／fatal） | RecordError.level；預設照 TLS：MAC 錯就 fatal、整條連線關閉；strict=False 時照 DTLS 只丟掉那包 |

金鑰產生（Lecture 4 p.35–42、p.89–92 的 PRF／data-expansion function）：
master secret（例如 VD 的長期 HMAC 金鑰，或每輪工作金鑰 security.round_mac_key 的輸出）
＋ client random ＋ server random，用 HKDF-SHA256 擴展成 VD→伺服器、伺服器→VD 兩個方向各一把金鑰與 IV
（講義的 6 個秘密是「2 把 MAC 金鑰＋2 把加密金鑰＋2 個 IV」；AEAD 把 MAC 和加密合成一把，所以是 4 個）。
方向分開，中間人把 VD 送出的紀錄反射回 VD 也解不開。

限制：這裡只有記錄層，雙方要先有共同的 master secret（VD 安裝時配發的金鑰），沒有實作憑證與握手；
沒有前向保密（長期金鑰外洩，錄下的舊流量可解）；32 位元序號用完前要重新導出金鑰；
同一組（client random, server random）只能用一次：重用會得到同一把金鑰、序號又從 0 開始，nonce 重複就破功，
所以兩邊的亂數每次都要重新產生（伺服器每輪一個新的 server random）。
在 MEC 兩層聚合裡，MEC 要看到更新才能聚合，記錄層只能一段一段加密（VD→MEC、MEC→雲端）；
要讓 MEC 只轉送、看不到內容，得搭配安全聚合（secagg.py）。LoRaWAN 本身已用 AppSKey 加密到應用伺服器，
這一層的用處是應用伺服器（常由網路業者代管）或 MEC 不等於聯邦學習伺服器時，轉送者仍看不到更新。
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

TYPE_APP = 0x17  # 與 TLS 的 application_data 同值
_HDR = struct.Struct(">BIHBB")  # 類型, 序號, 訊息編號, 段號, 總段數
HEADER_LEN = _HDR.size  # 9
TAG_LEN = 16
OVERHEAD = HEADER_LEN + TAG_LEN  # 每段固定多 25 bytes
MAX_FRAGMENTS = 255
MAX_SEQ = 2**32 - 1
TLS_MAX_FRAGMENT = 2**14  # Lecture 4 p.9：SSL 每段不超過 2^14 bytes


class RecordError(Exception):
    """對應 TLS Alert：level 是 'warning'（只丟這包）或 'fatal'（關閉連線）。"""

    def __init__(self, level: str, description: str):
        super().__init__(f"{level}: {description}")
        self.level = level
        self.description = description


@dataclass(frozen=True)
class KeyMaterial:
    c2s_key: bytes
    s2c_key: bytes
    c2s_iv: bytes
    s2c_iv: bytes


def derive_keys(master: bytes, client_random: bytes, server_random: bytes,
                label: bytes = b"univproject record v1") -> KeyMaterial:
    """master secret ＋ 雙方亂數 → 兩個方向的金鑰與 IV（HKDF-SHA256，對應 TLS 的 PRF）。"""
    if len(master) < 16:
        raise ValueError("master secret 至少 16 bytes")
    if len(client_random) < 16 or len(server_random) < 16:
        raise ValueError("client／server random 至少 16 bytes")
    okm = HKDF(algorithm=hashes.SHA256(), length=32 + 32 + 12 + 12,
               salt=client_random + server_random, info=label + b"|key expansion").derive(master)
    return KeyMaterial(okm[:32], okm[32:64], okm[64:76], okm[76:88])


def _nonce(iv: bytes, seq: int) -> bytes:
    return bytes(a ^ b for a, b in zip(iv, seq.to_bytes(12, "big")))


class RecordSender:
    def __init__(self, key: bytes, iv: bytes):
        self._aead, self._iv = ChaCha20Poly1305(key), iv
        self._seq = 0
        self._msg_id = 0

    def seal(self, message: bytes, mtu: int) -> list[bytes]:
        """把一則訊息切段、加密，回傳每段的位元組（每段 ≤ mtu）。"""
        room = mtu - OVERHEAD
        if room <= 0:
            raise ValueError(f"MTU {mtu} 太小，至少要 {OVERHEAD + 1} bytes")
        room = min(room, TLS_MAX_FRAGMENT)
        count = max(1, -(-len(message) // room))
        if count > MAX_FRAGMENTS:
            raise ValueError(f"訊息要切 {count} 段，超過 {MAX_FRAGMENTS}；請加大 MTU 或先分成多則訊息")
        if self._seq + count - 1 > MAX_SEQ:
            raise ValueError("序號用完，請用新的亂數重新導出金鑰")
        msg_id, self._msg_id = self._msg_id, (self._msg_id + 1) % 65536
        out = []
        for i in range(count):
            hdr = _HDR.pack(TYPE_APP, self._seq, msg_id, i, count)
            chunk = message[i * room:(i + 1) * room]
            out.append(hdr + self._aead.encrypt(_nonce(self._iv, self._seq), chunk, hdr))
            self._seq += 1
        return out


class RecordReceiver:
    def __init__(self, key: bytes, iv: bytes, window: int = 64, max_pending: int = 8, strict: bool = True):
        if window < 1:
            raise ValueError("window 至少 1")
        self._aead, self._iv = ChaCha20Poly1305(key), iv
        self.window, self.max_pending, self.strict = window, max_pending, strict
        self._top = -1   # 收過的最大序號
        self._seen = 0   # 位元 k 代表序號 top-k 已收過
        self._pending: dict[int, dict] = {}
        self.closed = False
        self.alerts: list[RecordError] = []

    def pending(self) -> int:
        return len(self._pending)

    def _alert(self, level: str, desc: str):
        err = RecordError(level, desc)
        self.alerts.append(err)
        if level == "fatal":
            self.closed = True
            self._pending.clear()
        raise err

    def _bad(self, desc: str):
        self._alert("fatal" if self.strict else "warning", desc)

    def open(self, record: bytes) -> bytes | None:
        """收一段；整則訊息收齊時回傳內容，否則回傳 None。驗不過丟 RecordError。"""
        if self.closed:
            raise RecordError("fatal", "connection closed")
        if len(record) < OVERHEAD:
            self._bad("record too short")
        hdr = record[:HEADER_LEN]
        rtype, seq, msg_id, idx, count = _HDR.unpack(hdr)
        # 重送檢查在解密前（省運算），但視窗只在認證成功後才更新：偽造的封包推不動視窗
        if seq <= self._top and (self._top - seq >= self.window or self._seen >> (self._top - seq) & 1):
            self._alert("warning", "replay")
        try:
            chunk = self._aead.decrypt(_nonce(self._iv, seq), record[HEADER_LEN:], hdr)
        except InvalidTag:
            self._bad("bad_record_mac")
        if rtype != TYPE_APP or count == 0 or idx >= count:
            self._alert("fatal", "unexpected_message")  # 標頭已認證，只可能是對方程式錯誤
        if seq > self._top:
            shift = seq - self._top
            self._seen = ((self._seen << shift) | 1) & ((1 << self.window) - 1) if shift < self.window else 1
            self._top = seq
        else:
            self._seen |= 1 << (self._top - seq)
        if count == 1:
            return chunk
        slot = self._pending.get(msg_id)
        if slot is None:
            if len(self._pending) >= self.max_pending:
                # 丟掉最舊、還沒收齊的訊息（LoRa 掉包會留下永遠收不齊的訊息；若改成拒收新訊息，掉幾次包就永遠收不到東西）
                oldest = next(iter(self._pending))
                del self._pending[oldest]
                self.alerts.append(RecordError("warning", f"evicted incomplete message {oldest}"))
            slot = self._pending[msg_id] = {"count": count, "parts": {}}
        if slot["count"] != count:
            self._alert("fatal", "fragment count mismatch")
        slot["parts"][idx] = chunk
        if len(slot["parts"]) < count:
            return None
        del self._pending[msg_id]
        return b"".join(slot["parts"][i] for i in range(count))


def session_pair(master: bytes, client_random: bytes, server_random: bytes, direction: str = "c2s",
                 **receiver_kw) -> tuple[RecordSender, RecordReceiver]:
    """同一組金鑰的送端與收端（模擬與測試用；實際部署兩端各自呼叫 derive_keys）。"""
    km = derive_keys(master, client_random, server_random)
    key, iv = (km.c2s_key, km.c2s_iv) if direction == "c2s" else (km.s2c_key, km.s2c_iv)
    return RecordSender(key, iv), RecordReceiver(key, iv, **receiver_kw)


_ALLOWED_KINDS = set("fiub")


def encode_arrays(arrays: dict) -> bytes:
    """模型參數 → 位元組（不用 pickle：收端解析不會執行任何程式）。"""
    meta, blobs = [], []
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        if a.dtype.kind not in _ALLOWED_KINDS:
            raise ValueError(f"{name}: 不支援的型別 {a.dtype}")
        meta.append([name, a.dtype.str, list(a.shape)])
        blobs.append(a.tobytes())
    head = json.dumps(meta, separators=(",", ":")).encode()
    return struct.pack(">I", len(head)) + head + b"".join(blobs)


def decode_arrays(blob: bytes) -> dict:
    try:
        (n,) = struct.unpack(">I", blob[:4])
        meta = json.loads(blob[4:4 + n])
        off, out = 4 + n, {}
        for name, dt, shape in meta:
            dtype = np.dtype(dt)
            if dtype.kind not in _ALLOWED_KINDS or any(int(s) < 0 for s in shape):
                raise ValueError(f"{name}: 不支援的型別或形狀")
            size = dtype.itemsize * int(np.prod(shape, dtype=np.int64))
            if off + size > len(blob):
                raise ValueError("資料被截斷")
            out[name] = np.frombuffer(blob[off:off + size], dtype=dtype).reshape(shape).copy()
            off += size
    except (struct.error, json.JSONDecodeError, TypeError, UnicodeDecodeError) as e:
        raise ValueError(f"格式錯誤：{e}") from None
    if off != len(blob):
        raise ValueError("多出的資料")
    return out
