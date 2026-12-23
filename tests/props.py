"""屬性測試共用的小工具（每個過去修過的 bug 對應哪個測試，見 docs/bug_property_tests.md）。

屬性測試：不是寫死一組輸入，而是由 Hypothesis 隨機產生大量輸入，檢查「不管輸入是什麼都要成立」的性質；
找到反例時會自動縮成最小的例子印出來。
"""
import contextlib
import io
import tempfile
import warnings

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from guard import GuardedStrategy, attach_update_tag
from results_log import RunLogger

# deadline=None：這些測試會算密碼學、跑小模型，單次時間在不同電腦差很多，不拿來當失敗條件
settings.register_profile("props", deadline=None, max_examples=100,
                          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
settings.load_profile("props")

GLOBAL = {"a": np.zeros((2, 3), np.float32), "b": np.zeros(2, np.float32)}

# 惡意或壞掉的 VD 可能回報的「數字」：NaN、±inf、小數、負數、天文數字、列表
weird_numbers = st.one_of(
    st.sampled_from([float("nan"), float("inf"), float("-inf"), 1e308, -1e308, -1, 0.5, 31.5, 2.0**53 + 2, 2**62, -0.0]),
    st.floats(), st.integers(-2**62, 2**62),
    st.lists(st.floats(), min_size=1, max_size=3), st.lists(st.integers(-5, 5), min_size=1, max_size=3))


def key_of(pid: int) -> bytes:
    return bytes([pid + 1]) * 32


def array_record(arrays: dict) -> ArrayRecord:
    return ArrayRecord({k: Array(np.ascontiguousarray(v)) for k, v in arrays.items()})


def update(value: float, dtype=np.float32) -> dict:
    return {k: np.full(v.shape, value, dtype) for k, v in GLOBAL.items()}


def to_reply(content: RecordDict, node: int, kind: str = "train") -> Message:
    return Message(content=content, reply_to=Message(content=RecordDict(), dst_node_id=node, message_type=kind))


def train_metrics(pid: int, rnd: int = 1, **extra) -> dict:
    return {"partition-id": pid, "num-examples": 10, "unit-weight": 1, "round": rnd, "diverged": 0,
            "train-loss": 1.0, "local-mae-kmh": 2.0, "num-test": 5, "epsilon": 1.0, "dp-steps": 7, **extra}


def eval_metrics(pid: int, rnd: int = 1, **extra) -> dict:
    return {"partition-id": pid, "num-examples": 10, "unit-weight": 1, "round": rnd, "eval-loss": 1.0,
            "mae-kmh": 2.0, "mse-kmh": 4.0, "naive-mae-kmh": 2.0, "num-jam": 3, "jam-mae-kmh": 5.0,
            "jam-bias-kmh": 1.0, **extra}


def train_reply(pid: int, arrays: dict | None = None, metrics: dict | None = None, rnd: int = 1, node: int | None = None,
                key: bytes | None = None, run: int = 0, sign: bool = True) -> Message:
    c = RecordDict({"arrays": array_record(update(1.0) if arrays is None else arrays),
                    "metrics": MetricRecord(train_metrics(pid, rnd) if metrics is None else metrics)})
    if sign:
        attach_update_tag(c, key or key_of(pid), rnd, pid, run)
    return to_reply(c, 100 + pid if node is None else node)


def eval_reply(pid: int, metrics: dict | None = None, rnd: int = 1, node: int | None = None) -> Message:
    c = RecordDict({"metrics": MetricRecord(eval_metrics(pid, rnd) if metrics is None else metrics)})
    attach_update_tag(c, key_of(pid), rnd, pid)
    return to_reply(c, 100 + pid if node is None else node, "evaluate")


class Server:
    """真的 FedAvg＋真的紀錄程式＋安全閘道，只有網路是假的。log：每輪寫進 metrics.csv 的數字；used：這輪進到平均的 VD。"""

    def __init__(self, pids, inner=None, weight_key="num-examples", glob=None, wrap=lambda s: s, vd_keys="hmac", **kw):
        self.tmp = tempfile.TemporaryDirectory()
        self.logger = RunLogger(self.tmp.name, {})
        self.logger._flush = lambda: None  # 不必每次都寫檔
        self.used, self.stats, self.audit = [], {}, []
        srv = self

        class Inner(inner or FedAvg):
            def configure_train(self, rnd, arrays, config, grid):
                return []

            def aggregate_train(self, rnd, replies):
                replies = list(replies)
                srv.used = [int(m.content["metrics"]["partition-id"]) for m in replies]
                return super().aggregate_train(rnd, replies)

        base = Inner(weighted_by_key=weight_key,
                     train_metrics_aggr_fn=lambda rs, _k: MetricRecord(self.logger.on_train([dict(r["metrics"]) for r in rs])),
                     evaluate_metrics_aggr_fn=lambda rs, _k: MetricRecord(self.logger.on_eval([dict(r["metrics"]) for r in rs])))

        def on_round(rnd, stats):
            self.stats.update(stats)
            self.logger.on_security(rnd, stats)
        self.g = GuardedStrategy(wrap(base), None, {p: key_of(p) for p in pids} if vd_keys == "hmac" else vd_keys,
                                 on_round=on_round, on_audit=lambda a: self.audit.extend(a), **kw)
        self.start(1, glob)

    def start(self, rnd: int, glob: dict | None = None):
        self.g.configure_train(rnd, array_record(GLOBAL if glob is None else glob), ConfigRecord(), None)

    def train(self, replies, rnd: int = 1):
        """回傳新的全域模型（dict）或 None；這輪進到平均的 VD 在 self.used。"""
        self.used = []
        with quiet():
            arrays, _ = self.g.aggregate_train(rnd, list(replies))
        return None if arrays is None else {k: v.numpy() for k, v in arrays.items()}

    def evaluate(self, replies, rnd: int = 1):
        with quiet():
            return self.g.aggregate_evaluate(rnd, list(replies))


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def assert_sane(model: dict, glob: dict = GLOBAL):
    """全域模型永遠是有限的 float32、名稱與形狀不變。"""
    assert list(model) == list(glob)
    for k, v in model.items():
        assert v.dtype == np.float32 and v.shape == glob[k].shape and np.isfinite(v).all(), k
