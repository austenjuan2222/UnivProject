"""快速引擎：不經 Ray，在同一個行程裡跑完整個聯邦學習實驗。

  python scripts/run_experiments.py --engine fast        # 用法和原本一樣，只多一個選項

伺服器端（server_app、guard、robust_agg）和 VD 端（client_app）都是原本那一份程式，只換掉兩件事：
1. LocalGrid 取代 Flower 的 Ray 模擬：訊息直接呼叫 ClientApp，不用跨行程序列化。
2. 本地訓練與評估改由 fast_kernel 一次算完所有 VD，再交給 client_app 接著做簽章、攻擊、量化、安全聚合等。
   亂數順序和 PyTorch／Opacus 相同，結果只差浮點捨入（tests/test_fast_engine.py 逐項比對）。
fast_kernel 不支援的設定（edge-runtime="numpy"）照走原本的本地訓練，只省下 Ray 的時間。
"""
from __future__ import annotations

import logging
import math
import random
import secrets
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import fast_kernel as K  # 要在 torch／scipy 之前：裡面設定了 BLAS 執行緒數
import numpy as np
import torch
from flwr.app import Array, ArrayRecord, Context, Error, Message, RecordDict
from flwr.common.config import flatten_dict, fuse_dicts, get_project_config, parse_config_args
from flwr.common.constant import SType
from flwr.serverapp import Grid

import client_app
import server_app
from data import load_client_arrays, n_calendar
from guard import arrays_of, npy_header
from task import JAM_KMH

ROOT = Path(__file__).resolve().parent


_HEADERS: dict[bytes, tuple] = {}  # npy 標頭 → (型別, 形狀, 總長度)
_array_numpy = Array.numpy


def _fast_numpy(self) -> np.ndarray:
    """Array.numpy() 每次都用 np.load 重新解析標頭；同樣的標頭成功讀過一次後，直接取後面的資料。
    標頭或總長度有任何不同都走原本的 np.load，所以格式錯誤的更新照樣會被拒絕。"""
    data = self.data
    end = 10 + int.from_bytes(data[8:10], "little")
    known = _HEADERS.get(data[:end]) if type(data) is bytes else None
    if known is not None and self.stype == SType.NUMPY and len(data) == known[2]:
        return np.frombuffer(data, known[0], offset=end).reshape(known[1]).copy()
    a = _array_numpy(self)
    if type(data) is bytes and data[6:7] == b"\x01" and a.size and npy_header(data) and len(_HEADERS) < 256:
        _HEADERS[data[:end]] = (a.dtype, a.shape, len(data))
    return a


def _to_record(params: np.ndarray, shapes: dict) -> ArrayRecord:
    """攤平的參數 → ArrayRecord。位元組和 np.save 寫的一樣，但同樣形狀的標頭只產生一次。"""
    out, o = {}, 0
    for k, shape in shapes.items():
        n = math.prod(shape)
        out[k] = Array(dtype="float32", shape=shape, stype=SType.NUMPY,
                       data=_npy_head(shape) + params[o:o + n].tobytes())
        o += n
    return ArrayRecord(out)


@lru_cache(maxsize=64)
def _npy_head(shape: tuple) -> bytes:
    data = Array(np.zeros(shape, np.float32)).data
    return data[:len(data) - 4 * math.prod(shape)]


def _once_per_message(check):
    """同一輪所有 VD 收到的是同一個 RecordDict 物件，簽章驗過一次就不重驗；沒通過的不記，每台照樣拒絕。"""
    passed = set()

    def wrapper(cfg, msg, rnd, run):
        key = id(msg.content), rnd, run
        if key not in passed:
            check(cfg, msg, rnd, run)
            passed.add(key)
    return wrapper


class _ById(tuple):
    """以物件身分當 lru_cache 的鍵（陣列本身不能雜湊）；快取握著這些陣列，編號不會被重複使用。"""

    def __hash__(self):
        return hash(tuple(map(id, self)))

    def __eq__(self, other):
        return len(self) == len(other) and all(a is b for a, b in zip(self, other))


@lru_cache(maxsize=4)
def _stack(parts: _ById) -> np.ndarray:
    """輸入視窗接成一條；每輪、每個 seed 都一樣，不必重接。"""
    return np.ascontiguousarray(np.concatenate(parts))


class LocalGrid(Grid):
    """在同一個行程裡執行 ClientApp 的 Grid；每台 VD 有自己的 Context（跨輪的 DP 歷史、安全聚合狀態）。"""

    def __init__(self, run_config: dict, num_clients: int, run_id: int, batched: bool = True):
        """batched=False：每台 VD 照原本的 PyTorch／Opacus 各自訓練（測試時拿來比對）。"""
        self.batched = batched
        self._run = SimpleNamespace(run_id=run_id)
        self.contexts = {
            pid + 1: Context(run_id=run_id, node_id=pid + 1, state=RecordDict(), run_config=run_config,
                             node_config={"partition-id": pid, "num-partitions": num_clients})
            for pid in range(num_clients)}  # 節點編號 = VD 編號 + 1（0 留給伺服器）
        self.cfg = client_app._cfg(self.contexts[1])
        self.shapes = client_app._param_shapes(self.cfg["lookback"], self.cfg["hidden"],
                                               n_calendar(self.cfg["calendar"]) + int(self.cfg["lag_day"]))

    def set_run(self, run_id: int) -> None:
        self._run = SimpleNamespace(run_id=run_id)

    @property
    def run(self):
        return self._run

    def create_message(self, content, message_type, dst_node_id, group_id="", ttl=None):
        return Message(content, dst_node_id, message_type, ttl=ttl, group_id=group_id)

    def get_node_ids(self):
        return list(self.contexts)

    def push_messages(self, messages):
        raise NotImplementedError("LocalGrid 只支援 send_and_receive")

    pull_messages = push_messages

    def send_and_receive(self, messages, *, timeout=None):
        messages = list(messages)
        # VD 端的 set_seed 會重設全域亂數；真正部署（和 Ray）時 VD 是別的行程，不能動到伺服器的亂數
        # （client-level DP 的雜訊、抽哪些 VD 都用它）
        saved = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with mock.patch.multiple(client_app, PRECOMPUTED=self._precompute(messages), _cfg=lambda _: self.cfg,
                                 _check_global_signature=_once_per_message(client_app._check_global_signature)):
            replies = [self._deliver(i, m) for i, m in enumerate(messages)]
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.set_rng_state(saved[2])
        return replies

    def _deliver(self, i: int, msg: Message) -> Message:
        msg.metadata.__dict__.update(_run_id=self._run.run_id, _message_id=str(i))
        try:
            return client_app.app(msg, self.contexts[msg.metadata.dst_node_id])
        except Exception as e:  # noqa: BLE001  和 Flower 一樣：VD 端出錯＝伺服器收到錯誤回覆（例如模擬斷線）
            return Message(Error(code=0, reason=f"{type(e).__name__}: {e}"), reply_to=msg)

    # ---- 整批先算好 ----

    def _client_arrays(self) -> list[dict]:
        c, n = self.cfg, len(self.contexts)
        return [load_client_arrays(c["data_dir"], pid, n, c["lookback"], c["train_frac"], c["horizon"],
                                   c["calendar"], c["lag_day"]) for pid in range(n)]  # 讀過的 load_client_arrays 會記住

    def _pick(self, part: str, pids: tuple) -> tuple:
        """這些 VD 的資料接成一條：(X, y, 各台起訖)。part 是 "train"、"finetune" 或 "test"；
        只有 "train" 用攻擊者竄改過的標籤，微調用原本的，和 client_app 相同。"""
        ds, n = self._client_arrays(), len(self.contexts)
        split = "test" if part == "test" else "train"
        ys = tuple(client_app._train_labels(self.cfg, ds[p], p, n) if part == "train" else ds[p][f"y_{split}"]
                   for p in pids)
        return (_stack(_ById(ds[p][f"X_{split}"] for p in pids)), np.concatenate(ys).astype(np.float32),
                np.cumsum([0] + [len(y) for y in ys]))

    def _evaluate(self, P: np.ndarray, pids: tuple) -> list[dict]:
        ds = self._client_arrays()
        out = K.eval_many(P, *self._pick("test", pids), np.array([ds[p]["mean"] for p in pids]),
                          np.array([ds[p]["std"] for p in pids]), JAM_KMH, self.cfg["hidden"], self.cfg["residual"])
        return [{**dict(zip(K.EVAL_KEYS, map(float, row))), "n_jam": int(row[4])} for row in out]

    def _fit(self, g: np.ndarray, pids: tuple, suffix: int, epochs: int, lr: float, part: str) -> list[dict]:
        """part："train" 或 "finetune"。train_fn 設完種子會先建模型（用掉一段亂數）才訓練，微調沒有這一步。"""
        c = self.cfg
        P = np.repeat(g[None], len(pids), axis=0)
        seeds = np.array([c["seed"] + 1000 * p + suffix for p in pids], dtype=np.int64)
        loss, steps, q = K.fit_many(P, *self._pick(part, pids), seeds, seeds, len(g) if part == "train" else 0,
                                    c["hidden"], c["residual"], K.LOSS_KINDS[c["loss"]], lr, c["sigma"], c["clip"],
                                    c["use_dp"], 0.0 if c["use_dp"] else c["nodp_grad_clip"], c["batch_size"], epochs)
        return [{"params": P[i], "arrays": _to_record(P[i], self.shapes) if part == "train" else None, "loss": float(loss[i]), "steps": int(steps[i]), "q": float(q[i]), "eval": e}
                for i, e in enumerate(self._evaluate(P, pids))]

    def _precompute(self, messages: list[Message]) -> dict:
        c = self.cfg
        if not self.batched or not messages or messages[0].metadata.message_type not in ("train", "evaluate"):
            return {}
        phase, content = messages[0].metadata.message_type, messages[0].content  # 同一輪所有訊息的模型相同
        if c["edge_runtime"] == "numpy" and c["use_dp"]:
            return {}
        rnd = int(content["config"]["server-round"])
        pids = tuple(m.metadata.dst_node_id - 1 for m in messages)
        arrays = arrays_of(content["arrays"])
        g = np.concatenate([arrays[k].ravel() for k in self.shapes])
        if phase == "train":
            return {("train", p, rnd): r for p, r in zip(pids, self._fit(g, pids, rnd, c["epochs"], c["lr"], phase))}
        out = {("evaluate", p, rnd): {"eval": e}
               for p, e in zip(pids, self._evaluate(np.repeat(g[None], len(pids), axis=0), pids))}
        if c["ft_epochs"] > 0 and rnd == c["rounds"]:
            out.update({("finetune", p, rnd): r
                        for p, r in zip(pids, self._fit(g, pids, 999, c["ft_epochs"], c["ft_lr"], "finetune"))})
        return out


def load_run_config(overrides: str) -> dict:
    """pyproject 的預設值＋--run-config 字串，用 Flower 自己的解析，型別與檢查規則一致。"""
    defaults = flatten_dict(get_project_config(ROOT)["tool"]["flwr"]["app"]["config"])
    return fuse_dicts(defaults, parse_config_args([overrides]))


def run(overrides: str, batched: bool = True) -> None:
    """等同 flwr run . --run-config "<overrides>"。"""
    cfg = load_run_config(overrides)
    if not K.rng_matches_torch():
        raise RuntimeError(f"這一版 torch（{torch.__version__}）的亂數順序和快速引擎不同，結果會對不上；"
                           "請改用 --engine flower")
    logging.getLogger("flwr").setLevel(logging.WARNING)  # 逐輪訊息都在 metrics.csv
    run_id = secrets.randbits(63)  # 和 Flower 一樣每次不同：簽章綁這個編號，舊的訊息不能重送
    with mock.patch.object(Array, "numpy", _fast_numpy):
        server_app.app(LocalGrid(cfg, int(cfg["num-clients"]), run_id, batched),
                       Context(run_id=run_id, node_id=0, node_config={}, state=RecordDict(), run_config=cfg))
