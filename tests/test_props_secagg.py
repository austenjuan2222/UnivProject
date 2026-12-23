"""過去修過的 bug 的屬性測試（四）：安全聚合。方括號是當初修正的 commit。

World 是一個小型聯邦：真的 VD 端程式（公告、一致性、復原回合）＋真的伺服器閘道，只有網路是假的，
可以在任何一步讓 VD 斷線、或改掉回覆的內容。
"""
import unittest
import tempfile

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from flwr.app import ConfigRecord, Context, Error, Message, MetricRecord, RecordDict
try:
    import hypothesis  # noqa: F401
except ImportError as e:  # 沒裝 Hypothesis 的電腦：略過屬性測試，其他測試照跑
    raise unittest.SkipTest("要先 pip install hypothesis") from e
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import secagg as sa
from client_app import (ADV_KEY, SECAGG_STATE_KEY, claim_mask_round, pair_keys_from_config, secagg_recover_fn,
                        use_advertised_round)
from guard import GuardedStrategy, attach_update_tag, secure_average
from security import (load_server_secrets, provision_keys, sign_recover, tamper, verify_recover, verify_update, sign_update)
from tests.props import array_record, assert_sane, train_metrics

MAX = 10
_DIR = tempfile.TemporaryDirectory()
sa.provision_agreement_keys(_DIR.name, MAX)
provision_keys(_DIR.name, MAX)
SIGN, HMAC_KEYS = load_server_secrets(_DIR.name)
PUBS = sa.load_agreement_pubs(_DIR.name)
PRIV = [sa.load_agreement_keys(_DIR.name, i)[0] for i in range(MAX)]
SERVER = sa.load_server_agreement_key(_DIR.name)
GLOB = {"w": np.zeros((2, 3), np.float32), "b": np.zeros(2, np.float32)}

rounds, runs = st.integers(1, 10**6), st.integers(0, 2**63)
bad_numbers = st.sampled_from([float("inf"), float("-inf"), float("nan"), 1e308, -1.0, 99.0, 2**60])


class World:
    def __init__(self, n=6, k=0, vd_keys=None):
        self.n, self.k, self.rnd = n, k, 1
        self.ctxs = [Context(run_id=0, node_id=100 + i, node_config={"partition-id": i, "num-partitions": n}, state=RecordDict(),
                             run_config={"key-dir": _DIR.name, "secagg-shamir": True, "secagg-neighbors": k}) for i in range(n)]
        self.silent = {"advertise": set(), "consist": set(), "": set()}
        self.edit = lambda phase, pid, c: None  # 惡意 VD 改自己的回覆
        self.stats, self.asked = {}, []
        world = self

        class Inner:
            weighted_by_key = "num-examples"

            def configure_train(self, rnd, arrays, config, grid):
                return [Message(content=RecordDict({"config": ConfigRecord({"server-round": rnd})}), dst_node_id=100 + i,
                                message_type="train") for i in range(n)]

            def aggregate_train(self, rnd, replies):
                return None, None

        class Grid:
            def send_and_receive(self, messages, timeout=None):
                out = []
                for m in messages:
                    pid = m.metadata.dst_node_id - 100
                    q = m.content["secagg"]
                    phase = str(q["phase"]) if "phase" in q else ""
                    world.asked.append(q)
                    if pid in world.silent[phase]:
                        continue
                    try:
                        r = secagg_recover_fn(m, world.ctxs[pid])
                    except RuntimeError as e:
                        out.append(Message(Error(code=0, reason=str(e)), reply_to=m))
                        continue
                    c = dict(r.content["secagg"])
                    if world.edit(phase, pid, c) is not False:
                        out.append(Message(content=RecordDict({"secagg": ConfigRecord(c)}), reply_to=m))
                return out
        self.g = GuardedStrategy(Inner(), SIGN, vd_keys, secure_agg_clients=n, secagg_self_mask=True, secagg_shamir=True,
                                 secagg_neighbors=k, secagg_keys=(SERVER, PUBS), on_round=lambda r, s: self.stats.update(s))
        self.grid = Grid()

    def configure(self) -> dict:
        msgs = self.g.configure_train(self.rnd, array_record(GLOB), ConfigRecord(), self.grid)
        return {m.metadata.dst_node_id - 100: m for m in msgs}

    def upload(self, pid, msg, delta, n_ex, edit_shares=lambda s: s, **metrics):
        """VD 端：驗公鑰、遮罩、切份、簽章（和 client_app.train_fn 同樣的順序）。收不到公鑰的這輪不上傳。"""
        if "secagg-eph" not in msg.content.keys():
            return None
        eph, epubs = pair_keys_from_config(PRIV[pid], PUBS, pid, self.n, self.rnd, 0, msg.content["secagg-eph"], k=self.k)
        masked = sa.mask_update(delta, n_ex, pid, sorted(epubs), PRIV[pid], PUBS, self.rnd, 0, self_mask=True, pair_priv=eph,
                                pair_pubs=epubs, num_vd=self.n)
        claim_mask_round(self.ctxs[pid], self.rnd, adv=[int(i) for i in msg.content["secagg-eph"]["present"]])
        b = sa.self_seed(PRIV[pid], pid, self.rnd, 0)
        hold = [j for j in sa.share_holders(pid, self.n, self.k, self.rnd, 0) if j == pid or j in epubs]
        shares = edit_shares(sa.encrypt_shares(b, pid, hold, PRIV[pid], PUBS, self.rnd, 0, t=sa.share_threshold(self.n, self.k)))
        m = {**train_metrics(pid, self.rnd), "num-examples": n_ex, "secagg-clipped": 0, "secagg-self-tag": sa.seed_tag(b),
             "secagg-num-vd": self.n, "secagg-bits": 32, "secagg-frac-bits": 12, "secagg-self-mask": 1, **metrics}
        c = RecordDict({"arrays": array_record(masked), "metrics": MetricRecord(m)})
        c["secagg-shares"] = ConfigRecord({str(j): bytes.fromhex(x) for j, x in shares.items()})
        attach_update_tag(c, HMAC_KEYS[pid], self.rnd, pid)
        return Message(content=c, reply_to=msg)

    def round(self, vals, n_ex, dropped=(), **kw):
        msgs = self.configure()
        deltas = {i: {k: np.full(v.shape, vals[i]) for k, v in GLOB.items()} for i in range(self.n)}
        ups = {i: self.upload(i, msgs[i], deltas[i], n_ex[i], **kw.get("vd", {}).get(i, {})) for i in range(self.n) if i not in dropped}
        ups = {i: m for i, m in ups.items() if m is not None}
        arrays, _ = self.g.aggregate_train(self.rnd, list(ups.values()))
        return None if arrays is None else {k: v.numpy() for k, v in arrays.items()}, set(ups)

    def expect(self, got, vals, n_ex, used):
        assert_sane(got, GLOB)
        want = sum(vals[i] * n_ex[i] for i in used) / sum(n_ex[i] for i in used)
        for v in got.values():
            np.testing.assert_allclose(v, want, atol=2e-3)


vd_values = st.lists(st.floats(-0.5, 0.5), min_size=MAX, max_size=MAX)
vd_counts = st.lists(st.integers(1, 500), min_size=MAX, max_size=MAX)


# ---- 整輪 ----

@given(vals=vd_values, n_ex=vd_counts, k=st.sampled_from([0, 4, 6]), absent=st.sets(st.integers(0, 9), max_size=2),
       dropped=st.sets(st.integers(0, 9), max_size=2), mute=st.sets(st.integers(0, 9), max_size=2))
def test_any_mix_of_dropouts_gives_the_exact_average_or_nothing(vals, n_ex, k, absent, dropped, mute):
    """[4b46bab／9cd68bd／12b4a7b] 斷線、缺席、復原沉默混在一起時，只能是「正確的平均」或「這輪作廢」，不能默默算錯。"""
    w = World(MAX, k)
    w.silent = {"advertise": absent, "consist": set(), "": mute}
    got, used = w.round(vals, n_ex, dropped)
    # 自報筆數超過中位數 10 倍的更新會被擋，雙重遮罩下等同斷線
    over = {i for i in used if n_ex[i] > 10 * np.median([n_ex[j] for j in used])}
    if got is not None:
        w.expect(got, vals, n_ex, used - over)
    if k == 0 and len(absent | dropped | mute | over) <= 3:  # 不到三分之一的 VD 出狀況：一定要算得出來
        assert got is not None


@given(where=st.sampled_from([("pid", "advertise"), ("pid", "consist"), ("pid", ""), ("share-owners", ""), ("eshare-owners", ""), ("dropped", "")]),
       who=st.integers(0, 5), value=bad_numbers, drop=st.booleans())
def test_nonfinite_ids_in_any_phase_never_crash(where, who, value, drop):
    """[e70bb24／a02a355] 公告／一致性／復原回覆的編號放 inf：int() 丟 OverflowError，整輪當掉。"""
    field, phase = where
    w = World()

    def edit(ph, pid, c):
        if ph == phase and pid == who and field in c:
            c[field] = value if field == "pid" else [float(value), *map(float, c[field])]
    w.edit = edit
    vals, n_ex = [0.1] * 6, [10] * 6
    got, used = w.round(vals, n_ex, {5} if drop and who != 5 else ())
    if got is not None:
        w.expect(got, vals, n_ex, used)


@given(field=st.sampled_from(["epub", "epub-macs", "eshares"]), size=st.integers(0, 200), who=st.integers(0, 5),
       text=st.booleans(), one=st.booleans())
def test_odd_sized_advertise_messages_are_ignored(field, size, who, text, one):
    """[46c714a] 公告的欄位沒限制長度：一台 VD 塞超大內容，伺服器存下來再轉發給所有人；字串型別則讓伺服器當掉。"""
    right = {"epub": 32, "epub-macs": sa.MAC_LEN, "eshares": sa.SHARE_CT_LEN}[field]
    assume(text or size not in (right, 0))
    w = World()

    def edit(ph, pid, c):
        if ph == "advertise" and pid == who:
            new = "zz" * size if text else b"\1" * size
            if field == "epub":
                c[field] = new
            elif text or not one:
                c[field] = [new] * 6
            else:
                c[field] = [new, *c[field][1:]] if who != 0 else [*c[field][:-1], new]
    w.edit = edit
    vals, n_ex = [0.1] * 6, [10] * 6
    got, used = w.round(vals, n_ex)
    assert who not in w.g._epubs and used == set(range(6)) - {who}
    w.expect(got, vals, n_ex, used)


@given(who=st.integers(0, 5), size=st.integers(0, 200).filter(lambda s: s not in (0, sa.MAC_LEN)))
def test_odd_sized_consistency_macs_are_ignored(who, size):
    """[46c714a] 一致性回合的 MAC 長度不對也要忽略那台，不能轉發。"""
    w = World()

    def edit(ph, pid, c):
        if ph == "consist" and pid == who:
            c["macs"] = [b"\1" * size] * 6
    w.edit = edit
    got, used = w.round([0.1] * 6, [10] * 6)
    assert {len(x) for q in w.asked if "attest-macs" in q for x in q["attest-macs"]} == {sa.MAC_LEN}
    w.expect(got, [0.1] * 6, [10] * 6, used)


@given(valid=st.sets(st.integers(0, 5), min_size=5), thief=st.integers(0, 5), victim=st.integers(0, 5), bound=st.booleans())
def test_advertise_admits_only_valid_and_correctly_bound_vds(valid, thief, victim, bound):
    """[5ad2d34] 金鑰到期的 VD 仍列進公告名單，每輪被當成斷線白做復原；冒用別人編號搶先公告，真的那台拿不到公鑰。"""
    w = World(vd_keys={p: HMAC_KEYS[p] for p in valid})
    if bound:
        w.g._node_of_pid = {i: 100 + i for i in range(6)}
        w.g._pid_of_node = {100 + i: i for i in range(6)}

    def edit(ph, pid, c):
        if ph == "advertise" and pid == thief != victim:  # 連欄位的形狀都照 victim 的樣子做
            c.update({"pid": victim, "epub-macs": [b"" if j == victim else b"\1" * sa.MAC_LEN for j in range(6)]})
    w.edit = edit
    w.configure()
    assert set(w.g._epubs) <= valid
    if bound and thief != victim:
        assert thief not in w.g._epubs
        real = sa.ephemeral_key(PRIV[victim], victim, 1, 0).public_key().public_bytes_raw().hex()
        assert w.g._epubs.get(victim, real) == real  # 不能換成冒用者的公鑰
        assert (victim in w.g._epubs) == (victim in valid and len(valid - {thief}) >= sa.share_threshold(6))


@given(who=st.integers(0, 5), field=st.sampled_from(["shares", "eshares"]), mode=st.sampled_from(["flip", "short", "swap", "lie", "shift", "shift"]), at=st.integers(0, 80),
       drop=st.integers(0, 5))
def test_wrong_recovery_shares_never_give_a_wrong_model(who, field, mode, at, drop):
    """[4b46bab] 有人在復原時交錯的份：還原出錯的種子，全域模型被默默加上一大坨雜訊。"""
    assume(who != drop)
    w = World()

    def edit(ph, pid, c):
        if ph == "" and pid == who and c.get(field):
            x = [str(v) for v in c[field]]
            if mode == "flip":
                raw = bytearray.fromhex(x[0])
                raw[at % len(raw)] ^= 1
                x[0] = raw.hex()
            elif mode == "short":
                x = x[:-1]
            elif mode == "swap":
                x = x[1:] + x[:1] if len(x) > 1 else ["00"]
            c[field] = x
            if mode == "lie":  # 持合法金鑰、照規矩加密，但份的內容是亂寫的
                owners = [int(i) for i in c[field[:-1] + "-owners"]]
                sealed = sa.seal_shares({i: at + 1 for i in owners}, who, PRIV[who], PUBS["server"], 1, 0, kind=field[:-1])
                c[field] = [sealed[i] for i in owners]
            if mode == "shift" and field == "shares":  # 算好偏移量，讓還原出的種子剛好差 1：範圍合法、內容是錯的
                num = den = 1
                for j in set(range(6)) - {drop, who}:
                    num, den = num * -(j + 1) % sa.SHAMIR_P, den * (who - j) % sa.SHAMIR_P
                y = {i: sa.shamir_split(sa.self_seed(PRIV[i], i, 1, 0), range(6), sa.share_threshold(6))[who] for i in map(int, c["share-owners"])}
                sealed = sa.seal_shares({i: (v + den * pow(num, -1, sa.SHAMIR_P)) % sa.SHAMIR_P for i, v in y.items()}, who, PRIV[who], PUBS["server"], 1, 0)
                c[field] = [sealed[int(i)] for i in c["share-owners"]]
    w.edit = edit
    vals, n_ex = [0.1 * i - 0.2 for i in range(6)], [10] * 6
    got, used = w.round(vals, n_ex, {drop})
    if got is not None:
        w.expect(got, vals, n_ex, used)


@given(name=st.sampled_from(["secagg-num-vd", "secagg-bits", "secagg-frac-bits", "secagg-self-mask", "secagg-self-tag"]),
       value=st.integers(0, 40), who=st.integers(0, 5))
def test_mismatched_settings_void_the_round(name, value, who):
    """[2ffedcd] VD 和伺服器的 VD 數、環寬度、小數位數不一致：遮罩對不上或溢位，得到錯的模型。"""
    right = {"secagg-num-vd": 6, "secagg-bits": 32, "secagg-frac-bits": 12, "secagg-self-mask": 1}.get(name)
    assume(value != right and (name != "secagg-self-mask" or value == 0))  # 這一欄是開關，非 0 都算開
    w = World()
    got, _ = w.round([0.1] * 6, [10] * 6, vd={who: {name: value}})
    assert got is None


# ---- 種子與簽章的綁定 ----

@given(a=st.tuples(runs, rounds), b=st.tuples(runs, rounds), i=st.integers(0, 4), j=st.integers(5, 9))
def test_every_seed_is_unique_to_its_run_and_round(a, b, i, j):
    """[9075699] 種子沒綁執行編號：上一次執行交出的種子能解開這次同一輪的遮罩。"""
    def seeds(run, rnd):
        assert sa.pair_seed(PRIV[i], PUBS[j], i, j, rnd, run) == sa.pair_seed(PRIV[j], PUBS[i], j, i, rnd, run)
        return (sa.pair_seed(PRIV[i], PUBS[j], i, j, rnd, run), sa.self_seed(PRIV[i], i, rnd, run),
                sa.eph_bytes(sa.ephemeral_key(PRIV[i], i, rnd, run)))
    x, y = seeds(*a), seeds(*b)
    assert (x == y) == (a == b)
    if a != b:
        assert not set(x) & set(y)


@given(rnd=rounds, run=runs, dropped=st.sets(st.integers(0, 9)), rnd2=rounds, run2=runs, dropped2=st.sets(st.integers(0, 9)))
def test_recovery_signature_binds_round_run_and_list(rnd, run, dropped, rnd2, run2, dropped2):
    """[0a19d5d／9075699] 復原請求沒簽章（或沒綁執行編號）：中間人假造「某台斷線」就能解開它已送達的遮罩。"""
    sig, pub = sign_recover(SIGN, rnd, dropped, run), SIGN.public_key()
    assert verify_recover(pub, rnd, sorted(dropped, reverse=True), sig, run)
    for args in ((rnd2, dropped, run), (rnd, dropped2, run), (rnd, dropped, run2)):
        assert verify_recover(pub, args[0], args[1], sig, args[2]) == (args == (rnd, dropped, run))


@given(sig=st.one_of(st.none(), st.text(max_size=20), st.binary(min_size=64, max_size=64).map(bytes.hex)), dropped=st.sets(st.integers(1, 5), min_size=1, max_size=2))
def test_vd_answers_only_requests_signed_by_the_server(sig, dropped):
    """[0a19d5d] VD 收到沒有伺服器簽章的復原請求，一律不交出任何種子，也不能耗掉這輪唯一一次回答。"""
    ctx = Context(run_id=0, node_id=1, node_config={"partition-id": 0, "num-partitions": 6}, state=RecordDict(), run_config={"key-dir": _DIR.name})
    claim_mask_round(ctx, 3)

    def ask(s):
        q = {"round": 3, "dropped": sorted(dropped), **({} if s is None else {"sig": s})}
        return secagg_recover_fn(Message(content=RecordDict({"secagg": ConfigRecord(q)}), dst_node_id=1, message_type="query"), ctx)
    with pytest.raises(RuntimeError):
        ask(sig)
    assert sorted(ask(sign_recover(SIGN, 3, dropped)).content["secagg"]["dropped"]) == sorted(dropped)


@given(rnd=rounds, run=runs, me=st.integers(0, 4), j=st.integers(5, 9), at=st.integers(0, 47), bit=st.integers(0, 7),
       what=st.sampled_from(["byte", "round", "run", "owner", "cut", "text"]))
def test_sealed_seed_tampering_is_always_noticed(rnd, run, me, j, at, bit, what):
    """[ee47b54] 復原種子明文上傳、沒有完整性：改一個位元就默默算錯遮罩，毀掉全域模型。"""
    seed = sa.pair_seed(PRIV[me], PUBS[j], me, j, rnd, run).hex()
    sealed = sa.seal_seeds({j: seed}, me, PRIV[me], PUBS["server"], rnd, run)
    assert seed not in sealed[j]
    assert sa.open_seeds(sealed, me, SERVER, PUBS[me], rnd, run) == {j: seed}
    raw = bytearray.fromhex(sealed[j])
    raw[at % len(raw)] ^= 1 << bit
    bad = {"byte": ({j: raw.hex()}, me, rnd, run), "round": (sealed, me, rnd + 1, run), "run": (sealed, me, rnd, run + 1),
           "owner": ({(j + 1) % 10: sealed[j]}, me, rnd, run), "cut": ({j: sealed[j][:-2]}, me, rnd, run), "text": ({j: "zz"}, me, rnd, run)}[what]
    assert sa.open_seeds(bad[0], bad[1], SERVER, PUBS[me], bad[2], bad[3]) is None


@given(status=st.lists(st.sampled_from(["ok", "drop", "badsig", "nan"]), min_size=4, max_size=6))
def test_seeds_are_never_requested_for_a_received_but_rejected_update(status):
    """[ade4709] 收到卻被拒絕的更新被當成斷線：基本版交出它的成對種子，等於讓伺服器解開它。"""
    n, asked = len(status), []
    g = GuardedStrategy(type("I", (), {"aggregate_train": lambda s, r, k: (None, None), "configure_train": lambda s, *a: []})(), SIGN,
                        {i: HMAC_KEYS[i] for i in range(n)}, secure_agg_clients=n, secagg_keys=(SERVER, PUBS))

    class Grid:
        def send_and_receive(self, messages, timeout=None):
            asked.extend(messages)
            return []
    g.configure_train(1, array_record(GLOB), ConfigRecord(), Grid())
    msgs = []
    for i, s in enumerate(status):
        if s == "drop":
            continue
        masked = sa.mask_update({k: np.zeros(v.shape) for k, v in GLOB.items()}, 10, i, range(n), PRIV[i], PUBS, 1)
        m = {**train_metrics(i), "secagg-num-vd": n, "secagg-bits": 32, "secagg-frac-bits": 12, "secagg-self-mask": 0,
             "secagg-clipped": float("nan") if s == "nan" else 0}
        c = RecordDict({"arrays": array_record(masked), "metrics": MetricRecord(m)})
        attach_update_tag(c, b"x" * 32 if s == "badsig" else HMAC_KEYS[i], 1, i)
        msgs.append(Message(content=c, reply_to=Message(content=RecordDict(), dst_node_id=100 + i, message_type="train")))
    arrays, _ = g.aggregate_train(1, msgs)
    if {"badsig", "nan"} & set(status):
        assert not asked and arrays is None
    assert (arrays is not None) == (set(status) == {"ok"})


# ---- 遮罩與整數環 ----

def masked_contents(n, vals, bits=32, frac=12):
    return [RecordDict({"arrays": array_record(sa.mask_update({k: np.full(v.shape, vals[i]) for k, v in GLOB.items()}, 10, i, range(n), PRIV[i],
                                                              PUBS, 1, bits=bits, frac_bits=frac)),
                        "metrics": MetricRecord({"num-examples": 10})}) for i in range(n)]


@given(n=st.integers(2, 6), vals=vd_values, bits=st.sampled_from([16, 32]), who=st.integers(0, 5),
       how=st.sampled_from(["ok", "float", "width", "signed", "shape", "name", "extra"]))
def test_only_the_configured_ring_and_layout_is_unmasked(n, vals, bits, who, how):
    """[2ffedcd／f7b463b] 浮點數硬轉、寬度由上傳方決定、少一個陣列或形狀不同被廣播：都會默默得到錯的平均。"""
    frac = 12 if bits == 32 else 4
    cs = masked_contents(n, vals, bits, frac)
    a = {k: v.numpy() for k, v in cs[who % n]["arrays"].items()}
    a = {"ok": lambda: a, "float": lambda: {k: v.astype(np.float32) for k, v in a.items()},
         "width": lambda: {k: v.astype(np.uint16 if bits == 32 else np.uint32) for k, v in a.items()},
         "signed": lambda: {k: v.astype(np.int32 if bits == 32 else np.int16) for k, v in a.items()},
         "shape": lambda: {**a, "b": a["b"][:1]}, "name": lambda: {"w": a["w"], "c": a["b"]}, "extra": lambda: {**a, "z": a["b"]}}[how]()
    cs[who % n]["arrays"] = array_record(a)
    got = secure_average(cs, n, frac_bits=frac, bits=bits)
    if how != "ok":
        assert got is None
    else:
        np.testing.assert_allclose(got["w"].numpy(), np.mean(vals[:n]), atol=0.1 if bits == 16 else 1e-3)


@given(st.data())
def test_integer_hmac_covers_every_bit_and_the_type(data):
    """[f7b463b] HMAC 先把整數轉 float32：uint32 的低位元、uint16／uint32 的差別都沒簽到，中間人能改。"""
    dt = data.draw(st.sampled_from([np.uint32, np.uint16]))
    size = np.iinfo(dt).max
    v = np.array(data.draw(st.lists(st.integers(0, size), min_size=1, max_size=4)), dt)
    tag = sign_update(b"k" * 32, {"w": v}, 1, 0)
    assert verify_update(b"k" * 32, {"w": v.copy()}, 1, 0, tag)
    i, bit = data.draw(st.integers(0, len(v) - 1)), data.draw(st.integers(0, dt(0).itemsize * 8 - 1))
    flipped = v.copy()
    flipped[i] ^= dt(1 << bit)
    others = [flipped, v.astype(np.uint64), v.astype(np.float32), v.astype(np.uint16 if dt is np.uint32 else np.uint32), v[None]]
    assert not any(verify_update(b"k" * 32, {"w": o}, 1, 0, tag) for o in others)


@given(dt=st.sampled_from([np.uint32, np.uint16]), n=st.integers(1, 50), seed=st.integers(0, 99))
def test_simulated_tampering_keeps_the_ring_type(dt, n, seed):
    """[2ffedcd] 竄改模擬把 uint32 變成 float32 又用錯單位：攻擊實驗測到的是「型別不符」，不是竄改被 HMAC 擋下。"""
    a = {"w": np.arange(n, dtype=dt)}
    out = tamper(a, 0.5, np.random.default_rng(seed))
    assert out["w"].dtype == dt and out["w"].shape == (n,) and (a["w"] == np.arange(n)).all()
    moved = (out["w"] - a["w"]).view(np.int32 if dt is np.uint32 else np.int16).astype(float)
    assert np.abs(moved).max() < 0.5 * 2**12 * 7  # 偏移量是定點單位的 0.5 個標準差等級，不是 2^32


# ---- 每輪一次、連續輪次 ----

@given(st.lists(st.integers(1, 12), min_size=1, max_size=12))
def test_each_round_is_masked_at_most_once(asks):
    """[4b46bab] 重送同一輪的訓練請求會重設「每輪只回答一次復原」：惡意伺服器能拿兩份名單問兩次。"""
    ctx = Context(run_id=0, node_id=1, node_config={}, state=RecordDict(), run_config={})
    done = 0
    for r in asks:
        if r > done:
            claim_mask_round(ctx, r)
            done = r
        else:
            with pytest.raises(RuntimeError):
                claim_mask_round(ctx, r)
        assert int(ctx.state[SECAGG_STATE_KEY]["masked-round"]) == done


@given(asks=st.lists(st.sampled_from([1, 1, 1, 2, 2, 3, 4, 0, -1]), min_size=4, max_size=16).map(lambda steps: [max(1, int(x)) for x in np.cumsum(steps)]),
       max_skips=st.integers(0, 3), window=st.integers(3, 6))
def test_advertise_rounds_only_move_forward(asks, max_skips, window):
    """[1470ea1／eda21e4／45b9d12] 伺服器跳著選輪次，就能挑一張對它有利的鄰居圖。"""
    w = World(5)
    ctx = w.ctxs[0]
    ctx.node_config.update({"secagg-max-skips": max_skips, "secagg-skip-window": window})
    last, skipped = 0, []
    for r in asks:
        q = Message(content=RecordDict({"secagg": ConfigRecord({"round": r, "phase": "advertise"})}), dst_node_id=100, message_type="query")
        now = [x for x in [*skipped, *range(last + 1, r)] if x > r - window]
        if last < r <= last + 3 and len(now) <= max_skips:
            secagg_recover_fn(q, ctx)
            last, skipped = r, now
        else:
            with pytest.raises(RuntimeError):
                secagg_recover_fn(q, ctx)
        for t in range(1, 45):  # 只能訓練剛公告的那一輪
            if t == last:
                use_advertised_round(ctx, t)
            else:
                with pytest.raises(RuntimeError):
                    use_advertised_round(ctx, t)


# ---- 秘密分享 ----

@given(secret=st.binary(min_size=32, max_size=32), n=st.integers(3, 12), data=st.data())
def test_shares_need_the_threshold_and_wrong_ones_are_noticed(secret, n, data):
    """[4b46bab] 份不夠或被換過時要發現（None 或和承諾的雜湊對不上），不能回傳看似正常的錯種子。"""
    t = sa.shamir_threshold(n)
    shares = sa.shamir_split(secret, range(n), t)
    pick = data.draw(st.permutations(range(n)))
    assert sa.shamir_combine({j: shares[j] for j in pick[:t]}) == secret
    tag = sa.seed_tag(secret)
    assert int(float(tag)) == tag < 2**48  # 指標會經過 float，不能失真
    few = sa.shamir_combine({j: shares[j] for j in pick[:t - 1]})
    wrong = {j: shares[j] for j in pick[:t]}
    wrong[pick[0]] = (wrong[pick[0]] + data.draw(st.integers(1, sa.SHAMIR_P - 1))) % sa.SHAMIR_P
    for got in (few, sa.shamir_combine(wrong)):
        assert got is None or sa.seed_tag(got) != tag


@given(rnd=rounds, run=runs, owner=st.integers(0, 5), holder=st.integers(0, 5), other=st.integers(0, 5))
def test_the_two_kinds_of_shares_are_not_interchangeable(rnd, run, owner, holder, other):
    """[546d60e] 自我遮罩種子的份冒充臨時私鑰的份：伺服器兩種都拿到，就能解開遲到的更新。"""
    secret = sa.self_seed(PRIV[owner], owner, rnd, run)
    ct = sa.encrypt_shares(secret, owner, range(6), PRIV[owner], PUBS, rnd, run)
    y = sa.open_share(ct[holder], owner, holder, PRIV[holder], PUBS, rnd, run)
    assert y == sa.shamir_split(secret, range(6), 4)[holder]
    assert sa.open_share(ct[holder], owner, holder, PRIV[holder], PUBS, rnd, run, kind="eshare") is None
    assert sa.open_share(ct[holder], owner, holder, PRIV[holder], PUBS, rnd + 1, run) is None
    if other != holder:
        assert sa.open_share(ct[holder], owner, other, PRIV[other], PUBS, rnd, run) is None
    sealed = sa.seal_shares({owner: y}, holder, PRIV[holder], PUBS["server"], rnd, run)
    assert sa.open_shares(sealed, holder, SERVER, PUBS[holder], rnd, run) == {owner: y}
    assert sa.open_shares(sealed, holder, SERVER, PUBS[holder], rnd, run, kind="eshare") is None


P25519 = 2**255 - 19
LOW_ORDER = [0, 1, P25519 - 1, P25519, P25519 + 1, 325606250916557431795983626356110631294008115727848805560023387167927233504,
             39382357235489614581723060781553021112529911719440698176882885853963445705823]


@given(point=st.sampled_from(LOW_ORDER), evil=st.integers(1, 5), rnd=rounds)
def test_low_order_public_keys_are_refused_not_crashed_on(point, evil, rnd):
    """[546d60e] 惡意 VD 公告低階點（例如全零）公鑰：別台算共享金鑰時丟 ValueError，一台就讓所有誠實 VD 當掉。"""
    epubs, macs = [], []
    for i in range(6):
        e = sa.ephemeral_key(PRIV[i], i, rnd, 0).public_key().public_bytes_raw().hex()
        if i == evil:
            e = point.to_bytes(32, "little").hex()
        epubs.append(e)
        macs.append(sa.epub_mac(PRIV[i], PUBS[0], i, 0, rnd, 0, e) if i else "")
    rec = ConfigRecord({"epubs": epubs, "macs": macs, "present": list(range(6))})
    with pytest.raises(RuntimeError):
        pair_keys_from_config(PRIV[0], PUBS, 0, 6, rnd, 0, rec)


@given(data=st.data(), k=st.sampled_from([0, 4]))
def test_forged_or_inconsistent_key_lists_are_refused(data, k):
    """[72c398d／9cd68bd] 伺服器調包公鑰、給某台較小的 k、或謊稱它的鄰居都沒公告，讓它只剩一兩個成對遮罩。"""
    w = World(8, k)
    rec = w.configure()[0].content["secagg-eph"]
    assert pair_keys_from_config(PRIV[0], PUBS, 0, 8, 1, 0, rec, k=k)
    epubs, macs, present = list(rec["epubs"]), list(rec["macs"]), list(rec["present"])
    nb = sa.neighbors(0, 8, k, 1, 0)
    i = data.draw(st.sampled_from(nb))
    how = data.draw(st.sampled_from(["swap", "hide", "absent", "k", "round", "run", "few"]))
    kw = {"k": k, "rnd": 1, "run": 0}
    if how == "swap":
        epubs[i] = X25519PrivateKey.generate().public_key().public_bytes_raw()
    elif how == "hide":  # 名單說在場，公鑰卻沒給
        epubs[i] = b""
    elif how == "absent":  # 名單說不在場，公鑰卻有給
        present.remove(i)
    elif how == "few":  # 謊稱大多數 VD 都沒公告
        keep = {0, i}
        present, epubs = sorted(keep), [e if j in keep else b"" for j, e in enumerate(epubs)]
    else:
        kw = {**kw, "k": 6, "rnd": 1} if how == "k" else {**kw, "rnd": 2} if how == "round" else {**kw, "run": 5}
    with pytest.raises(RuntimeError):
        pair_keys_from_config(PRIV[0], PUBS, 0, 8, kw["rnd"], kw["run"], ConfigRecord({"epubs": epubs, "macs": macs, "present": present}), k=kw["k"])


# ---- 名單一致性與鄰居圖 ----

lists = st.sets(st.integers(0, 9), max_size=4)
statement = st.tuples(st.integers(1, 3), st.integers(0, 2), lists, st.sampled_from([0, 4, 8]), lists)


@given(a=statement, other=statement, change=st.one_of(st.integers(0, 4).map(lambda i: {i}), st.sets(st.integers(0, 4))))
def test_consistency_proof_binds_everything_it_claims(a, other, change):
    """[527afb9／9cd68bd] 伺服器對不同 VD 說不同的斷線（或在場）名單，同時拿到某台的兩種種子。"""
    b = tuple(o if i in change else x for i, (x, o) in enumerate(zip(a, other)))

    def mac(s, frm=0, to=1):
        rnd, run, dropped, k, present = s
        return sa.consist_mac(PRIV[frm], PUBS[to], frm, to, rnd, run, dropped, k=k, present=present)
    assert (mac(a) == mac(b)) == (a == b)
    assert mac(a) != sa.consist_mac(PRIV[1], PUBS[0], 1, 0, a[0], a[1], a[2], k=a[3], present=a[4])  # 不能反射回去


@given(lie_to=st.sets(st.integers(0, 6), min_size=1, max_size=6), victim=st.integers(0, 6))
def test_split_view_of_the_dropout_list_reveals_nothing(lie_to, victim):
    """[527afb9] 分裂名單攻擊：跟一部分 VD 說「某台斷線」、跟其他的說「它在線」。至少一邊湊不滿證明，拿不到兩種份。"""
    n = 7
    w = World(n)
    w.round([0.1] * n, [10] * n, dropped=set(range(n)))  # 只跑到公告
    for i in range(n):
        claim_mask_round(w.ctxs[i], 1, adv=range(n))
        w.g._shares[i] = sa.encrypt_shares(sa.self_seed(PRIV[i], i, 1, 0), i, range(n), PRIV[i], PUBS, 1, 0)
    others = [i for i in range(n) if i != victim]
    says_dropped = {i for i in others if i in lie_to}
    macs = {}
    for group, dropped in ((says_dropped, [victim]), (set(others) - says_dropped, [])):
        macs.update(w.g._consist(1, dropped, {i: 100 + i for i in group}))
    got = {"eshare": 0, "share": 0}
    for i in others:
        dropped = [victim] if i in says_dropped else []
        q = w.g._recover_query(1, dropped, [j for j in range(n) if j not in dropped], macs)(i)
        for r in w.grid.send_and_receive([Message(content=q, dst_node_id=100 + i, message_type="query")]):
            if not r.has_error():
                got["eshare" if dropped else "share"] += 1
    t = sa.share_threshold(n)
    assert not (got["eshare"] >= t and got["share"] >= t)
    assert min(got.values()) == 0  # 兩份名單最多一份湊得滿 2n/3+1


@given(n=st.integers(2, 24), k=st.one_of(st.integers(-2, 26), st.sampled_from([1, 2, 3, 4])), rnd=rounds, run=runs)
def test_neighbor_graph_is_symmetric_and_regular(n, k, rnd, run):
    """[72c398d] 鄰居圖不對稱時成對遮罩抵銷不掉；k=2 時斷一台就整輪失敗，不合法的 k 要直接拒絕。"""
    if k and (k % 2 or not 4 <= k < n):
        with pytest.raises(ValueError):
            sa.neighbors(0, n, k, rnd, run)
        return
    g = {i: sa.neighbors(i, n, k, rnd, run) for i in range(n)}
    assert all(i not in g[i] and len(set(g[i])) == len(g[i]) == (k or n - 1) for i in g)
    assert all(i in g[j] for i in g for j in g[i])


@given(run=runs, start=st.integers(1, 1000))
def test_neighbor_graph_changes_every_round(run, start):
    """[72c398d] 鄰居固定不變：攻擊者只要收買某台固定的 k 個鄰居。"""
    graphs = {tuple(tuple(sa.neighbors(i, 16, 4, r, run)) for i in range(16)) for r in range(start, start + 5)}
    assert len(graphs) == 5
    assert sa.neighbors(0, 64, 8, start, run) != sa.neighbors(0, 64, 8, start, run + 1) or sa.neighbors(1, 64, 8, start, run) != sa.neighbors(1, 64, 8, start, run + 1)


@given(present=st.sets(st.integers(0, 15)), k=st.sampled_from([0, 4, 6, 8]), rnd=rounds)
def test_pruning_leaves_only_vds_that_can_be_recovered(present, k, rnd):
    """[9cd68bd] 在場鄰居不夠門檻的 VD 會拒絕遮罩，卻仍算在場：它的份湊不滿，整輪作廢。"""
    t = sa.share_threshold(16, k)

    def held(i, a):
        return len({j for j in sa.share_holders(i, 16, k, rnd) if j in a})  # k > 0 時持有者只有鄰居，不含自己
    left = sa.prune_present(present, 16, k, rnd)
    assert left <= present and all(held(i, left) >= t for i in left)
    # 而且不多剔除：任何「大家都夠門檻」的子集合都還在（逐一剔除法得到的最大解）
    a = set(present)
    while (weak := next((i for i in sorted(a) if held(i, a) < t), None)) is not None:
        a.discard(weak)
    assert left == a
