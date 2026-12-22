"""可用性：持有合法金鑰的 VD 送 NaN／形狀不對的更新，不能讓全域模型變 NaN 或讓聚合當掉（沒開串通偵測時也要擋）。"""
import io
import math
import unittest

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict

from guard import GuardedStrategy, attach_update_tag, npy_header, verify_reply


def huge_npy_header() -> bytes:
    import io
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "<f4", "fortran_order": False, "shape": (2 ** 40,)})
    return buf.getvalue() + b"\0" * 8


def raw_npy(shape, body: int) -> bytes:
    import io
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "<f4", "fortran_order": False, "shape": shape})
    return buf.getvalue() + b"\0" * body


class NpyHeaderTest(unittest.TestCase):
    def test_headers_np_load_would_reject_are_rejected_up_front(self):
        # 負的維度、乘積溢位成 0 都能讓「長度相符」成立，接著 np.load 丟 ValueError，讓伺服器整輪當掉
        bad_version = bytearray(raw_npy((2,), 8))
        bad_version[6] = 9
        for data in (raw_npy((-1, -1), 4), raw_npy((-2, -3), 24), raw_npy((2 ** 32, 2 ** 32), 0), bytes(bad_version)):
            self.assertIsNone(npy_header(data))

    def test_non_numeric_dtype_is_rejected(self):
        # 形狀對、型別是字串或結構：轉 float64 時丟例外，伺服器整輪當掉
        for a in (np.array(["ab", "cd"], dtype="<U8"), np.zeros(2, dtype=[("a", "<f4"), ("b", "<i4")])):
            buf = io.BytesIO(); np.save(buf, a)
            self.assertIsNone(npy_header(buf.getvalue()))

    def test_valid_header_still_parses(self):
        self.assertEqual(npy_header(raw_npy((2, 3), 24)), ((2, 3), np.dtype("<f4")))


class EvalReplyArraysTest(unittest.TestCase):
    def test_eval_reply_whose_arrays_is_not_an_array_record_is_rejected(self):
        c = RecordDict({"metrics": MetricRecord({"partition-id": 0, "num-examples": 10}),
                        "arrays": ConfigRecord({"x": 1}), "auth": ConfigRecord({"tag": "00"})})
        self.assertFalse(verify_reply(c, 1, {0: b"k" * 32}))

    def test_eval_reply_with_lying_array_header_is_rejected_without_loading(self):
        a = Array(np.zeros(2, np.float32))
        c = RecordDict({"metrics": MetricRecord({"partition-id": 0, "num-examples": 10}),
                        "arrays": ArrayRecord({"x": Array(dtype=a.dtype, shape=a.shape, stype=a.stype, data=huge_npy_header())}),
                        "auth": ConfigRecord({"tag": "00"})})
        self.assertFalse(verify_reply(c, 1, {0: b"k" * 32}))


def eval_reply(keys, pid, drop=(), **extra):
    m = {"partition-id": pid, "num-examples": 10, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 9.0}
    m.update(extra)
    for k in drop:
        del m[k]
    c = RecordDict({"metrics": MetricRecord(m)})
    attach_update_tag(c, keys[pid], 1, pid)
    return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid, message_type="evaluate"))


class InconsistentMetricKeysTest(unittest.TestCase):
    """round-08 high：合法簽章但指標欄位和別人不同，Flower 的 FedAvg 會丟 InconsistentMessageReplies 讓整輪當掉。"""
    def setUp(self):
        from flwr.serverapp.strategy import FedAvg
        self.keys = {p: bytes([p + 1]) * 32 for p in range(3)}
        class Grid:
            def get_node_ids(self):
                return [100, 101, 102]
        self.g = GuardedStrategy(FedAvg(), None, dict(self.keys))
        self.g.configure_train(1, ArrayRecord({"s": Array(np.zeros(2, np.float32))}), ConfigRecord(), Grid())

    def train_reply(self, pid, **extra):
        c = RecordDict({"arrays": ArrayRecord({"s": Array(np.ones(2, np.float32))}),
                        "metrics": MetricRecord({"partition-id": pid, "num-examples": 10, "train-loss": 0.4, **extra})})
        attach_update_tag(c, self.keys[pid], 1, pid)
        return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid, message_type="train"))

    def test_signed_extra_metric_does_not_abort_train(self):
        arrays, metrics = self.g.aggregate_train(1, [self.train_reply(0), self.train_reply(1, extra=0), self.train_reply(2)])
        np.testing.assert_allclose(arrays["s"].numpy(), [1, 1])
        self.assertNotIn("extra", metrics)

    def test_signed_missing_metric_does_not_abort_evaluate(self):
        out = self.g.aggregate_evaluate(1, [eval_reply(self.keys, 0), eval_reply(self.keys, 1, drop=("mse-kmh",)),
                                            eval_reply(self.keys, 2)])
        self.assertIn("mse-kmh", out)

    def test_tie_between_key_sets_skips_round(self):
        # 還沒有聚合過、不知道該有哪些欄位時，同票整輪不聚合
        self.assertIsNone(self.g.aggregate_evaluate(1, [eval_reply(self.keys, 0), eval_reply(self.keys, 1, extra=0)]))

    def test_tie_breaks_toward_key_set_of_last_accepted_round(self):
        # 安全檢查：只剩 2 份回覆、其中 1 份是攻擊者時，不能讓它拖垮整輪；選上一輪聚合過的欄位集合
        self.g.aggregate_evaluate(1, [eval_reply(self.keys, p) for p in range(3)])
        out = self.g.aggregate_evaluate(1, [eval_reply(self.keys, 0), eval_reply(self.keys, 1, extra=0)])
        self.assertIsNotNone(out)
        self.assertNotIn("extra", out)

    def test_plurality_without_majority_does_not_set_last(self):
        # 安全檢查：攻擊者只靠「最多但沒過半」的集合不能改掉之後同票時參考的欄位集合
        from types import SimpleNamespace
        from guard import _majority_metric_keys
        msg = lambda *k: SimpleNamespace(content={"metrics": dict.fromkeys(k, 0)})
        a = frozenset({"x"})
        kept, last = _majority_metric_keys([msg("x", "evil"), msg("x", "evil"), msg("x"), msg("x", "y")], a)
        self.assertEqual(len(kept), 2)  # 這輪仍照最多的集合聚合
        self.assertEqual(last, a)
        _, last = _majority_metric_keys([msg("x", "y"), msg("x", "y"), msg("x")], a)
        self.assertEqual(last, frozenset({"x", "y"}))  # 過半才更新

    def test_zero_num_test_does_not_divide_by_zero(self):
        # Codex 第 10 回合：只剩一份合法回覆且 num-test=0 時，本地 MAE 除以零讓整輪當掉
        from results_log import aggregate_train
        out = aggregate_train([{"num-examples": 10, "train-loss": 0.4, "num-test": 0, "local-mae-kmh": 2.0}])
        self.assertNotIn("local_mae_kmh", out)  # 沒有分母就不寫這欄（合併 codex-review-loop 後統一為略過）

    def _logged_train(self, bad):
        # 接上真的紀錄回呼（server_app 的接法），_flush 換掉不寫檔
        import tempfile
        from flwr.serverapp.strategy import FedAvg
        from results_log import RunLogger
        log = RunLogger(tempfile.mkdtemp(), {})
        log._flush = lambda: None
        self.g.inner = FedAvg(train_metrics_aggr_fn=lambda r, _k: MetricRecord(log.on_train([dict(x["metrics"]) for x in r])))
        base = {"round": 1, "dp-steps": 50, "diverged": 0}
        replies = [self.train_reply(p, **{**base, **(bad if p == 1 else {})}) for p in range(3)]
        arrays, metrics = self.g.aggregate_train(1, replies)
        np.testing.assert_allclose(arrays["s"].numpy(), [1, 1])
        return log

    def test_signed_nan_dp_steps_does_not_abort_train(self):
        log = self._logged_train({"dp-steps": float("nan")})
        self.assertEqual(sorted(p for _, p in log.clients), [0, 2])

    def test_signed_infinite_diverged_does_not_abort_train(self):
        for bad in (float("inf"), 0.5, -1):
            log = self._logged_train({"diverged": bad})
            self.assertEqual(sorted(p for _, p in log.clients), [0, 2], bad)


class MalformedUpdateTest(unittest.TestCase):
    def setUp(self):
        self.keys = {p: bytes([p + 1]) * 32 for p in range(3)}
        self.seen, self.stats = [], {}
        outer = self

        class Inner:
            def configure_train(self, rnd, arrays, config, grid):
                return []

            def aggregate_train(self, rnd, replies):
                outer.seen.append(sorted(int(m.content["metrics"]["partition-id"]) for m in replies))
                return None, None

        self.g = GuardedStrategy(Inner(), None, dict(self.keys), on_round=lambda r, s: self.stats.update(s))
        self.g.configure_train(1, ArrayRecord({"s": Array(np.zeros(2, np.float32))}), ConfigRecord(), None)

    def reply(self, pid, value, n=10, dtype=np.float32, after_tag=None, extra=None):
        sent = Message(content=RecordDict(), dst_node_id=100 + pid, message_type="train")
        c = RecordDict({"arrays": ArrayRecord({"s": Array(np.asarray(value, dtype))}),
                        "metrics": MetricRecord({"partition-id": pid, "num-examples": n, **(extra or {})})})
        attach_update_tag(c, self.keys[pid], 1, pid)
        if after_tag:
            after_tag(c)
        return Message(content=c, reply_to=sent)

    def test_npy_header_claiming_a_huge_shape_does_not_crash_the_round(self):
        # np.load 照資料裡 npy 標頭的形狀先配置記憶體：一百多 bytes 就能要 4 TB；這發生在 HMAC 之前
        import io
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(buf, {"descr": "<f4", "fortran_order": False, "shape": (2 ** 40,)})
        buf.write(b"\0" * 8)

        def lie(c):
            a = c["arrays"]["s"]
            c["arrays"]["s"] = Array(dtype=a.dtype, shape=a.shape, stype=a.stype, data=buf.getvalue())
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], after_tag=lie), self.reply(2, [1, 1])])
        self.assertEqual(self.seen[-1], [0, 2])
        self.assertEqual(self.stats["n_rejected"], 1)

    def test_nan_update_with_valid_hmac_is_rejected(self):
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [np.nan, 1]), self.reply(2, [1, 1])])
        self.assertEqual(self.seen[-1], [0, 2])
        self.assertEqual(self.stats["n_rejected"], 1)

    def test_wrong_shape_update_is_rejected(self):
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1, 1]), self.reply(2, [np.inf, 0])])
        self.assertEqual(self.seen[-1], [0])
        self.assertEqual(self.stats["n_rejected"], 2)

    def test_bad_num_examples_with_valid_hmac_is_rejected(self):
        # FedAvg 用 num-examples 加權：NaN／inf 讓全域模型變 NaN，總和為 0 會除以零，非整數也不合理
        for bad in (float("nan"), float("inf"), 0, -20, 1.5, 2**62):
            self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], n=bad), self.reply(2, [1, 1])])
            self.assertEqual(self.seen[-1], [0, 2], bad)

    def test_unit_weight_other_than_one_is_rejected(self):
        # client-level DP 用 unit-weight 等權平均：自報 1000 等於把自己裁剪過的更新放大 1000 倍，ε 的前提就破了
        # 被入侵的 VD 有合法金鑰，HMAC 照樣對，所以要看數值本身
        sent = Message(content=RecordDict(), dst_node_id=101, message_type="train")
        c = RecordDict({"arrays": ArrayRecord({"s": Array(np.ones(2, np.float32))}),
                        "metrics": MetricRecord({"partition-id": 1, "num-examples": 10, "unit-weight": 1000})})
        attach_update_tag(c, self.keys[1], 1, 1)
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), Message(content=c, reply_to=sent), self.reply(2, [1, 1])])
        self.assertEqual(self.seen[-1], [0, 2])

    def test_signed_list_train_loss_is_rejected_without_aborting_round(self):
        # canonical_metrics 允許列表，合法金鑰簽得了 train-loss=[0.5]；紀錄時 float([0.5]) 會讓伺服器整輪當掉
        from results_log import aggregate_train
        def loss(v, pid):
            def f(c):
                c["metrics"]["train-loss"] = v
                attach_update_tag(c, self.keys[pid], 1, pid)
            return f
        captured = []
        self.g.inner.aggregate_train = lambda rnd, replies: captured.append(replies) or (None, None)
        self.g.aggregate_train(1, [self.reply(p, [1, 1], after_tag=loss([0.5] if p == 1 else 0.4, p)) for p in range(3)])
        kept = captured[-1]
        self.assertEqual(sorted(int(m.content["metrics"]["partition-id"]) for m in kept), [0, 2])
        aggregate_train([dict(m.content["metrics"]) for m in kept])  # 不能丟例外

    def test_signed_list_eval_metric_is_rejected_without_aborting_round(self):
        got = []
        self.g.inner.aggregate_evaluate = lambda rnd, replies: got.append(len(replies))
        self.g.aggregate_evaluate(1, [eval_reply(self.keys, 0), eval_reply(self.keys, 1, **{"mae-kmh": [2.0]}),
                                      eval_reply(self.keys, 2, **{"mse-kmh": [9.0, 1.0]})])
        self.assertEqual(got, [1])

    def test_inflated_num_examples_rejected_even_in_small_round(self):
        # 只有 2 份更新時沒有中位數可比，仍要有絕對上限
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], n=10**12)])
        self.assertEqual(self.seen[-1], [0])

    def test_audit_reflects_final_decision(self):
        # 可歸責性：HMAC 對但後面的檢查擋掉的（這裡是 NaN、筆數灌水），稽核紀錄不能寫成「採用」
        audits = []
        self.g.on_audit = audits.extend
        self.keys[3] = bytes([4]) * 32
        self.g.vd_keys[3] = self.keys[3]
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [np.nan, 1]), self.reply(2, [1, 1], n=10**6),
                                   self.reply(3, [1, 1])])
        self.assertEqual([(a["pid"], a["accepted"]) for a in audits], [(0, True), (1, False), (2, False), (3, True)])

    def test_malformed_audit_keeps_vd_id(self):
        audits = []
        self.g.on_audit = audits.extend
        def to_str(c):
            c["arrays"] = ArrayRecord({"s": Array(np.array(["a", "b"]))})
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], after_tag=to_str)])
        self.assertEqual([(a["pid"], a["accepted"]) for a in audits], [(0, True), (1, False)])

    def test_inflated_num_examples_is_rejected(self):
        # 自報 10 億筆資料等於一台 VD 取代整個模型
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], n=10**9), self.reply(2, [1, 1])])
        self.assertEqual(self.seen[-1], [0, 2])

    def test_num_examples_is_covered_by_hmac(self):
        # 中間人改 num-examples、參數不動：HMAC 要驗不過
        def bump(c):
            c["metrics"]["num-examples"] = 30
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], after_tag=bump), self.reply(2, [1, 1])])
        self.assertEqual(self.seen[-1], [0, 2])

    def test_float64_overflowing_float32_is_rejected(self):
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1e300, 1], dtype=np.float64), self.reply(2, [1, 1])])
        self.assertEqual(self.seen[-1], [0, 2])

    def test_non_float_dtype_does_not_crash(self):
        # 沒有合法金鑰也能送：字串或 datetime 陣列不能讓伺服器在驗證時當掉
        def to_str(c):
            c["arrays"] = ArrayRecord({"s": Array(np.array(["a", "b"]))})
        def to_complex(c):
            c["arrays"] = ArrayRecord({"s": Array(np.array([1 + 1j, 1], np.complex64))})
        self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], after_tag=to_str),
                                   self.reply(2, [1, 1], after_tag=to_complex)])
        self.assertEqual(self.seen[-1], [0])
        self.assertEqual(self.stats["n_rejected"], 2)

    def test_eval_reply_with_bad_num_examples_is_dropped(self):
        got = []
        self.g.inner.aggregate_evaluate = lambda rnd, replies: got.append(len(replies))
        def ev(n):
            c = RecordDict({"metrics": MetricRecord({"partition-id": 0, "num-examples": n, "eval-loss": float("nan")})})
            attach_update_tag(c, self.keys[0], 1, 0)
            return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100, message_type="evaluate"))
        self.g.aggregate_evaluate(1, [ev(10), ev(float("nan")), ev(0)])
        self.assertEqual(got, [1])  # 誤差是 NaN 的照樣留（模型發散要記錄），只擋加權壞掉的

    def test_signed_list_train_loss_is_rejected_without_aborting_round(self):
        # HMAC 只證明來源：合法金鑰簽的 train-loss=[0.5] 之後在紀錄的 float() 會讓整輪當掉
        self.g.aggregate_train(1, [self.reply(0, [1, 1], extra={"train-loss": 0.5}),
                                   self.reply(1, [1, 1], extra={"train-loss": [0.5]}),
                                   self.reply(2, [1, 1], extra={"train-loss": float("nan")})])
        self.assertEqual(self.seen[-1], [0, 2])  # NaN 損失照留（發散要照實記錄）
        self.assertEqual(self.stats["n_rejected"], 1)

    def test_signed_list_eval_metric_is_rejected_without_aborting_round(self):
        got = []
        self.g.inner.aggregate_evaluate = lambda rnd, replies: got.append(len(replies))
        def ev(pid, **bad):  # 每台 VD 各自的節點：同一節點只算第一份，會讓測試失去意義
            m = {"partition-id": pid, "num-examples": 10, "eval-loss": 1.0, "mae-kmh": 1.0, "mse-kmh": 1.0, **bad}
            c = RecordDict({"metrics": MetricRecord(m)})
            attach_update_tag(c, self.keys[pid], 1, pid)
            return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid,
                                                       message_type="evaluate"))
        self.g.aggregate_evaluate(1, [ev(0, **{"mae-kmh": [1.0]}), ev(1, **{"mse-kmh": [1.0, 2.0]}), ev(2)])
        self.assertEqual(got, [1])

    def test_signed_nan_or_inf_count_metrics_are_rejected(self):
        # 損失可以是 NaN，但之後要 int() 的計數欄位不行：diverged=NaN、dp-steps=inf 會讓紀錄當掉
        for bad in ({"diverged": float("nan")}, {"dp-steps": float("inf")}, {"diverged": 2},
                    {"dp-steps": 1.5}, {"num-test": -1}, {"round": float("nan")}):
            self.g.aggregate_train(1, [self.reply(0, [1, 1]), self.reply(1, [1, 1], extra=bad), self.reply(2, [1, 1])])
            self.assertEqual(self.seen[-1], [0, 2], bad)

    def test_signed_nan_ft_diverged_eval_is_dropped(self):
        got = []
        self.g.inner.aggregate_evaluate = lambda rnd, replies: got.append(len(replies))
        def ev(pid, **bad):
            m = {"partition-id": pid, "num-examples": 10, "eval-loss": 1.0, "ft-diverged": 0, **bad}
            c = RecordDict({"metrics": MetricRecord(m)})
            attach_update_tag(c, self.keys[pid], 1, pid)
            return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid,
                                                       message_type="evaluate"))
        self.g.aggregate_evaluate(1, [ev(0, **{"ft-diverged": float("nan")}), ev(1, **{"num-jam": float("inf")}), ev(2)])
        self.assertEqual(got, [1])


class MetricKeysetTest(unittest.TestCase):
    """真正的 FedAvg 要求所有回覆指標鍵相同，否則拋例外讓整次訓練中止：合法簽章多一個或少一個欄位的回覆要先擋掉。"""
    def setUp(self):
        from flwr.serverapp.strategy import FedAvg
        self.keys = {p: bytes([p + 1]) * 32 for p in range(3)}
        self.stats = {}

        class Inner(FedAvg):
            def configure_train(self, rnd, arrays, config, grid):
                return []

        self.g = GuardedStrategy(Inner(), None, dict(self.keys), on_round=lambda r, s: self.stats.update(s))
        self.g.configure_train(1, ArrayRecord({"s": Array(np.zeros(2, np.float32))}), ConfigRecord(), None)

    def reply(self, pid, extra=None, drop=(), dtype=np.float32):
        m = {"partition-id": pid, "num-examples": 10, "train-loss": 1.0, "round": 1, **(extra or {})}
        for k in drop:
            m.pop(k)
        c = RecordDict({"arrays": ArrayRecord({"s": Array(np.ones(2, dtype))}), "metrics": MetricRecord(m)})
        attach_update_tag(c, self.keys[pid], 1, pid)
        return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid, message_type="train"))

    def test_extra_or_missing_train_metric_key_is_rejected(self):
        for bad in (self.reply(1, extra={"extra": 1}), self.reply(1, drop=("train-loss",))):
            arrays, _ = self.g.aggregate_train(1, [self.reply(0), bad, self.reply(2)])
            self.assertIsNotNone(arrays)
            self.assertEqual(self.stats["n_rejected"], 1)

    def test_float64_update_does_not_turn_global_model_float64(self):
        # FedAvg 用第一份更新的型別當累加器：float64 排第一，全域模型就變 float64，所有 VD 拒收（client_app 只收 float32）
        for order in ((1, 0, 2), (0, 2, 1)):
            rs = {0: self.reply(0), 1: self.reply(1, dtype=np.float64), 2: self.reply(2)}
            arrays, _ = self.g.aggregate_train(1, [rs[p] for p in order])
            self.assertEqual(arrays["s"].numpy().dtype, np.float32, order)
            self.assertEqual(self.stats["n_rejected"], 1)

    def test_metric_round_must_match_server_round(self):
        # 合法簽章（簽的是伺服器的第 1 輪）但指標自報 round=0：紀錄會以第一份回覆的輪次寫進錯的那一輪
        for pos in (0, 2):
            rs = [self.reply(0), self.reply(1)]
            rs.insert(pos, self.reply(2, extra={"round": 0}))
            arrays, metrics = self.g.aggregate_train(1, rs)
            self.assertIsNotNone(arrays)
            self.assertEqual(self.stats["n_rejected"], 1, pos)

    def test_extra_eval_metric_key_is_dropped(self):
        def ev(pid, **extra):
            c = RecordDict({"metrics": MetricRecord({"partition-id": pid, "num-examples": 10, "mae-kmh": 1.0, **extra})})
            attach_update_tag(c, self.keys[pid], 1, pid)
            return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid,
                                                       message_type="evaluate"))
        out = self.g.aggregate_evaluate(1, [ev(0), ev(1, extra=1), ev(2)])
        self.assertIsNotNone(out)
        self.assertEqual(self.stats["n_eval_rejected"], 1)


class ClientDpCalibrationTest(unittest.TestCase):
    """client-level DP 的雜訊是 σ·C／人數：閘道剔掉一半回覆後，平均裡每台的影響加倍，雜訊也要照實際人數算。"""
    def test_noise_uses_accepted_count_not_planned_count(self):
        from unittest import mock
        from flwr.serverapp.strategy import DifferentialPrivacyServerSideFixedClipping, FedAvg
        from flwr.serverapp.strategy import dp_fixed_clipping

        class Inner(FedAvg):
            def configure_train(self, rnd, arrays, config, grid):
                return []

        keys = {p: bytes([p + 1]) * 32 for p in range(4)}
        dp = DifferentialPrivacyServerSideFixedClipping(Inner(), noise_multiplier=1.0, clipping_norm=1.0,
                                                        num_sampled_clients=4)
        g = GuardedStrategy(dp, None, keys)
        g.configure_train(1, ArrayRecord({"s": Array(np.zeros(2, np.float32))}), ConfigRecord(), None)

        def reply(pid, value=1.0):
            c = RecordDict({"arrays": ArrayRecord({"s": Array(np.full(2, value, np.float32))}),
                            "metrics": MetricRecord({"partition-id": pid, "num-examples": 10, "round": 1})})
            attach_update_tag(c, keys[pid], 1, pid)
            return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid, message_type="train"))

        seen = []
        real = dp_fixed_clipping.compute_stdv
        with mock.patch.object(dp_fixed_clipping, "compute_stdv",
                               side_effect=lambda s, c, n: seen.append(n) or real(s, c, n)):
            g.aggregate_train(1, [reply(0), reply(1), reply(2, np.nan), reply(3, np.nan)])  # 兩份被閘道擋掉
        self.assertEqual(seen, [2])

    def _dp_guard(self, n_vd, weighted_by_key="num-examples"):
        from flwr.serverapp.strategy import DifferentialPrivacyServerSideFixedClipping, FedAvg

        class Inner(FedAvg):
            def configure_train(self, rnd, arrays, config, grid):
                return []

        self.keys = {p: bytes([p + 1]) * 32 for p in range(n_vd)}
        dp = DifferentialPrivacyServerSideFixedClipping(Inner(weighted_by_key=weighted_by_key), noise_multiplier=1.0,
                                                        clipping_norm=1.0, num_sampled_clients=n_vd)
        g = GuardedStrategy(dp, None, self.keys)
        g.configure_train(1, ArrayRecord({"a": Array(np.zeros(2, np.float32)), "b": Array(np.zeros(3, np.float32))}),
                          ConfigRecord(), None)
        return g

    def _reply(self, pid, n=10, order=("a", "b"), v=0.1, drop=()):
        vals = {"a": np.full(2, v, np.float32), "b": np.full(3, v, np.float32)}
        c = RecordDict({"arrays": ArrayRecord({k: Array(vals[k]) for k in order}),
                        "metrics": MetricRecord({"partition-id": pid, "num-examples": n,
                                                 "unit-weight": 1, "round": 1})})
        for k in drop:
            del c["metrics"][k]
        attach_update_tag(c, self.keys[pid], 1, pid)
        return Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + pid, message_type="train"))

    def test_reordered_array_keys_do_not_break_dp_clipping(self):
        # 簽章依名稱排序、閘道依名稱比對，DP 包裝器卻依位置裁剪：只重排鍵（不同形狀）會讓相減當掉
        g = self._dp_guard(3)
        arrays, _ = g.aggregate_train(1, [self._reply(0), self._reply(1, order=("b", "a")), self._reply(2)])
        self.assertEqual(list(arrays.keys()), ["a", "b"])

    def test_zero_norm_update_does_not_abort_dp_round(self):
        # Flower 的裁剪算 C／範數：送回原封不動的全域模型（或 1e-30 這種平方後下溢的差值）會除以零、整輪中止
        for v in (0.0, 1e-30):
            g = self._dp_guard(3)
            stats = {}
            g.on_round = lambda r, st: stats.update(st)
            arrays, _ = g.aggregate_train(1, [self._reply(0), self._reply(1, v=v), self._reply(2)])
            self.assertIsNotNone(arrays, v)
            self.assertEqual(stats["n_rejected"], 1)

    def test_unequal_weights_calibrate_noise_to_largest_weight(self):
        # FedAvg 依樣本數加權：10／90 時第二台佔 0.9，敏感度是 C×0.9，雜訊不能照等權的 C／2 算
        from unittest import mock
        from flwr.serverapp.strategy import dp_fixed_clipping
        g, seen = self._dp_guard(2), []
        real = dp_fixed_clipping.compute_stdv
        with mock.patch.object(dp_fixed_clipping, "compute_stdv",
                               side_effect=lambda s, c, n: seen.append(n) or real(s, c, n)):
            g.aggregate_train(1, [self._reply(0, n=10), self._reply(1, n=90)])
        self.assertAlmostEqual(seen[0], 100 / 90)

    def test_equal_weight_average_ignores_self_reported_example_count(self):
        # client-level DP 實際用 unit-weight 等權平均：雜訊只看採用人數，謊報筆數不能把雜訊放大
        from unittest import mock
        from flwr.serverapp.strategy import dp_fixed_clipping
        g, seen = self._dp_guard(3, "unit-weight"), []
        real = dp_fixed_clipping.compute_stdv
        with mock.patch.object(dp_fixed_clipping, "compute_stdv",
                               side_effect=lambda s, c, n: seen.append(n) or real(s, c, n)):
            g.aggregate_train(1, [self._reply(0, n=10), self._reply(1, n=12), self._reply(2, n=15)])
        self.assertEqual(seen, [3])

    def test_replies_missing_the_weight_key_do_not_abort_round(self):
        g, stats = self._dp_guard(3, "unit-weight"), {}
        g.on_round = lambda r, st: stats.update(st)
        drop = ("unit-weight",)
        arrays, _ = g.aggregate_train(1, [self._reply(0, drop=drop), self._reply(1, drop=drop), self._reply(2)])
        self.assertIsNotNone(arrays)
        self.assertEqual(stats["n_rejected"], 2)


if __name__ == "__main__":
    unittest.main()
