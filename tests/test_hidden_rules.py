"""程式裡沒寫明、但一直默默依賴的規則：每條一個測試。說明與修法建議見 docs/hidden_rules.md（編號相同）。

- test_holds_*：規則成立（程式結構保證，或在這個專案實際用到的範圍內逐一檢查過）。
- test_broken_*：規則不成立。測試寫的是「規則本身」，所以標 xfail(strict)：現在一定失敗；
  哪天程式修好了，strict 會讓測試變紅，提醒把標記拿掉。
"""
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

broken = pytest.mark.xfail(strict=True, raises=AssertionError)


# ---------- A. 亂數與統計 ----------

def _train_fn_seeds(monkeypatch, tmp_path, seed, pid, rnd):
    """真的呼叫 client_app.train_fn，攔下它傳給 set_seed 與 make_loader 的種子。"""
    import client_app as ca
    from types import SimpleNamespace
    seen = []
    monkeypatch.setattr(ca, "_client_data", lambda c, cfg: (pid, {"y_train": np.zeros(1), "X_train": np.zeros((1, 1))}))
    monkeypatch.setattr(ca, "_check_global_signature", lambda *a: None)
    monkeypatch.setattr(ca, "_model", lambda *a: __import__("torch").nn.Linear(1, 1))
    monkeypatch.setattr(ca, "set_seed", seen.append)

    class Stop(Exception):
        pass

    def loader(*a, seed, **k):
        seen.append(seed)
        raise Stop
    monkeypatch.setattr(ca, "make_loader", loader)
    import tomllib
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["flwr"]["app"]["config"]
    ctx = SimpleNamespace(run_config={**cfg, "seed": seed}, run_id=0, node_config={"partition-id": pid, "num-partitions": 32})
    with pytest.raises(Stop):
        ca.train_fn.__wrapped__(SimpleNamespace(content={"config": {"server-round": rnd}}), ctx) \
            if hasattr(ca.train_fn, "__wrapped__") else ca.train_fn(SimpleNamespace(content={"config": {"server-round": rnd}}), ctx)
    return tuple(seen)


@broken
def test_broken_A1_different_seeds_use_different_randomness(monkeypatch, tmp_path):
    """規則：seed 1、2、3 是三次獨立重複（配對 t 檢定的前提）。
    反例：seed=1 第 3 輪和 seed=2 第 2 輪的種子相同，批次與 DP 雜訊整輪一模一樣。"""
    assert _train_fn_seeds(monkeypatch, tmp_path, 1, 5, 3) != _train_fn_seeds(monkeypatch, tmp_path, 2, 5, 2)


def test_holds_A2_within_one_run_every_vd_round_has_its_own_seed():
    """規則：同一次執行裡，每台 VD 每輪的雜訊都不同。輪數 < 999 時成立（999 留給微調）；預設 20 輪、實驗最多 60 輪。"""
    s = [1000 * p + r for p in range(471) for r in [*range(1, 999), 999]]
    assert len(set(s)) == len(s)


@broken
def test_broken_A2_more_than_1000_rounds():
    """同一條規則，輪數 ≥ 1001 時的反例：VD 0 第 1001 輪＝VD 1 第 1 輪。"""
    assert 1000 * 0 + 1001 != 1000 * 1 + 1


def test_holds_A3_numpy_trainers_use_independent_streams():
    """規則：numpy 版實驗（全線、弱點、連假、鄰居）各 seed 獨立。成立：種子是 [seed, VD, 輪] 清單，不是相加。"""
    first = {tuple(np.random.default_rng([s, p, r]).integers(0, 2**63, 2)) for s in range(1, 11) for p in range(32) for r in range(1, 21)}
    assert len(first) == 10 * 32 * 20


# ---------- B. 隱私帳本 ----------

def _windows_changed(series, i, **kw):
    """改動第 i 筆原始 5 分鐘車速後，有幾個訓練樣本變了（先補缺口、再切視窗，同正式流程；標準化固定不變）。"""
    from data import make_windows
    from vd_preprocess import fill_short_gaps

    def windows(s):
        x = fill_short_gaps(pd.Series(s), 3).to_numpy()
        n = len(x) - 12
        return x[np.arange(13)[None, :] + np.arange(n)[:, None]], make_windows(x, 12)
    other = series.copy()
    other[i] += 7
    a, (Xa, _) = windows(series)
    b, _ = windows(other)
    ok = ~np.isnan(a).any(1)
    assert ok.sum() == len(Xa)
    return int((a[ok] != b[ok]).any(1).sum())


def test_holds_B1_one_record_touches_13_windows_without_gaps():
    s = np.random.default_rng(0).uniform(40, 100, 200)
    assert max(_windows_changed(s, i) for i in range(20, 180)) == 13


def _most_windows(lag_day: bool) -> int:
    """一筆紀錄兩側缺口長度 0～5 的所有組合（≤3 才會補），取影響樣本數的最大值。"""
    from data import split_series
    from vd_preprocess import fill_short_gaps
    base = np.random.default_rng(0).uniform(40, 100, 700)
    worst = 0
    for left in range(6):
        for right in range(6):
            s = base.copy()
            s[320 - left:320] = s[321:321 + right] = np.nan
            t = s.copy()
            t[320] += 7
            a, b = (split_series(fill_short_gaps(pd.Series(x), 3).to_numpy(), train_frac=0.95, lag_day=lag_day) for x in (s, t))
            raw = [np.c_[d["X_train"], d["y_train"]] * d["std"] + d["mean"] for d in (a, b)]   # 還原，不看標準化的影響
            worst = max(worst, int((np.abs(raw[0] - raw[1]) > 1e-3).any(1).sum()))
    return worst


def test_holds_B1_one_record_touches_at_most_19_windows():
    """規則（README 第 4 節，2026-12-23 更正）：有補值時最多 19 個樣本，開 lag-day 時 26 個。原本寫 13 個，不成立。"""
    s = np.random.default_rng(0).uniform(40, 100, 200)
    s[97:100] = s[101:104] = np.nan
    assert _windows_changed(s, 100) == 19
    assert (_most_windows(False), _most_windows(True)) == (19, 26)


FILTERS = {"validation-dir": "ref", "collusion-filter": True, "norm-cap": 1.0, "aggregator": "median"}


@pytest.mark.parametrize("extra", [{}, *({k: v} for k, v in FILTERS.items())], ids=["none", *FILTERS])
def test_holds_B2_server_reports_client_epsilon_only_when_it_holds(monkeypatch, tmp_path, extra):
    """規則：會讓一台 VD 影響別台更新的設定開著時，伺服器不回報 client-level ε。真的跑 server_app.main，攔下寫進 meta 的內容。"""
    import server_app as sa
    from types import SimpleNamespace
    got = {}

    class Stop(Exception):
        pass

    def logger(run_dir, cfg, extra, **k):
        got.update(extra["client_level_dp"])
        raise Stop
    monkeypatch.setattr(sa, "RunLogger", logger)
    monkeypatch.setattr(sa, "_manifest", lambda d: {})
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["flwr"]["app"]["config"]
    cfg |= {"results-dir": str(tmp_path), "client-dp-noise": 1.0, **extra}
    with pytest.raises(Stop):
        getattr(sa.main, "__wrapped__", sa.main)(None, SimpleNamespace(run_config=cfg, run_id=1))
    assert (got["epsilon"] is None) == bool(extra)
    assert ("不成立" in got.get("epsilon_note", "")) == bool(extra)


@pytest.mark.parametrize("guard_cfg", ["validation", "norm-cap"])
def test_holds_B2_the_filters_really_break_the_sensitivity(guard_cfg):
    """為什麼要取消：多一台 VD 最多該讓平均移動 C／n，但它會移動門檻或中位數，連帶改變別台的份量，移動量超過 C／n。
    collusion-filter 同樣看別台決定去留，但沒有做反例，保守取消。"""
    from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.serverapp.strategy import DifferentialPrivacyServerSideFixedClipping, FedAvg
    from guard import GuardedStrategy, ValidationFilter

    def average(updates):
        n = len(updates)
        dp = DifferentialPrivacyServerSideFixedClipping(
            FedAvg(weighted_by_key="unit-weight"), noise_multiplier=1e-9, clipping_norm=1.0, num_sampled_clients=n)
        kw = ({"validation_filter": ValidationFilter(lambda a: float(abs(a["w"][0])))} if guard_cfg == "validation"
              else {"norm_cap": 1.0})
        g = GuardedStrategy(dp, None, None, **kw)

        class Grid:
            def get_node_ids(self):
                return list(range(1, n + 1))
        g.configure_train(1, ArrayRecord({"w": Array(np.zeros(2, np.float32))}), ConfigRecord(), Grid())
        msgs = [Message(content=RecordDict({
            "arrays": ArrayRecord({"w": Array(np.asarray(u, np.float32))}),
            "metrics": MetricRecord({"partition-id": i, "num-examples": 10, "unit-weight": 1, "train-loss": 0.1})}),
            reply_to=Message(content=RecordDict(), dst_node_id=i + 1, message_type="train")) for i, u in enumerate(updates)]
        return g.aggregate_train(1, msgs)[0]["w"].numpy()
    if guard_cfg == "validation":
        base, new = [(1.0, 0.0)] * 4 + [(0.0, 0.01)] * 4, (0.0, 0.01)      # 長度都 ≤ C = 1
    else:
        base, new = [(1.0, 0.0)] * 5 + [(0.01, 0.0)] * 4, (0.01, 0.0)      # 多一台短的，中位數從 1 掉到約 0.5
    moved = np.linalg.norm(average(base + [new]) - average(base))
    assert moved > 1.0 / len(base) + 0.05, moved


@broken
def test_broken_B3_last_round_epsilon_max_covers_every_vd(tmp_path):
    """規則：最後一輪的 epsilon_max（summary.csv 的 final_epsilon）是所有 VD 的最大 ε。
    反例：它只看最後一輪有回覆的 VD；花最多預算的那台最後一輪斷線，報出來的 ε 就偏低。"""
    from privacy import compute_epsilon
    from results_log import RunLogger
    log = RunLogger(tmp_path, {})
    joined, spent = {1: [0], 2: [0], 3: [1]}, {0: 0, 1: 0}
    for rnd, pids in joined.items():
        for p in pids:
            spent[p] += 100
        log.on_train([{"round": rnd, "partition-id": p, "num-examples": 10, "train-loss": 0.1,
                       "epsilon": compute_epsilon([(1.1, 0.01, spent[p])], 1e-5)} for p in pids])
    assert log.rounds[3]["epsilon_max"] >= max(r["epsilon"] for r in log.clients.values())


def test_holds_B4_every_sample_contributes_at_most_C():
    """規則：裁剪後每筆樣本的貢獻 ≤ C（numpy 版 DP 的前提）。車速 0～200 km/h、標準差 ≥ 0.5 的範圍內隨機試 2,000 筆。"""
    from edge_numpy import B0, B1, B2, W0, W1, W2, grad_sum
    rng = np.random.default_rng(0)
    for _ in range(2000):
        s = rng.choice([0.1, 1, 10])
        p = {W0: rng.normal(0, s, (8, 14)), B0: rng.normal(0, s, 8), W1: rng.normal(0, s, (8, 8)),
             B1: rng.normal(0, s, 8), W2: rng.normal(0, s, (1, 8)), B2: rng.normal(0, s, 1)}
        p = {k: v.astype(np.float32) for k, v in p.items()}
        g = grad_sum(p, rng.uniform(-400, 400, (1, 14)).astype(np.float32), rng.uniform(-400, 400, 1).astype(np.float32), clip=1.0)
        assert np.sqrt(sum((v.astype(float) ** 2).sum() for v in g.values())) <= 1 + 1e-5


def test_holds_B5_step_count_and_batch_size_match_opacus():
    """規則：numpy 版的 q、每輪步數、期望批次和 Opacus 相同，ε 才能用同一本帳。n＝1～20,000 逐一檢查。"""
    from edge_numpy import sampling
    from opacus.utils.uniform_sampler import UniformWithReplacementSampler
    for n in range(1, 20001):
        batches = -(-n // 64)
        q, steps, expected = sampling(n, 64)
        assert (q, expected) == (1 / batches, int(n * (1 / batches)))
        assert steps == len(UniformWithReplacementSampler(num_samples=n, sample_rate=1 / batches))


@broken
def test_broken_B5_one_epoch_walks_every_batch():
    """規則：一個 epoch 走滿「資料量÷批次大小」步。反例：int(1/q) 有浮點誤差，93、99、105… 批時少走一步。
    Opacus 也一樣；ε 用實際步數算，所以帳本沒錯，只是少訓練 1%。"""
    from edge_numpy import sampling
    short = [b for b in range(1, 1000) if sampling(64 * b, 64)[1] != b]
    assert not short, short


# ---------- C. 簽章與加密 ----------

@broken
def test_broken_C1_model_signature_pins_the_round():
    """規則：第 1 輪的全域模型簽章不能當成別輪的。
    反例：簽章內容是「…|輪次」直接接參數名稱，沒有分隔；參數名以數字開頭時，(第 1 輪, "0w") 和 (第 10 輪, "w") 是同一串。"""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from security import sign_model, verify_model
    k, a = Ed25519PrivateKey.generate(), np.ones(3, np.float32)
    assert not verify_model(k.public_key(), {"w": a}, 10, sign_model(k, {"0w": a}, 1))


@broken
def test_broken_C2_different_contents_have_different_digests():
    """規則：內容不同，簽的雜湊就不同。反例：名稱沒有寫長度，兩個陣列可以併成一個名稱很長的陣列。"""
    import struct
    from security import _payload
    a, b = np.zeros(2, np.float32), np.ones(2, np.float32)
    merged = "a" + struct.pack("<2q", 1, 2).decode() + a.tobytes().decode() + "b"
    assert _payload({"a": a, "b": b}, "h|") != _payload({merged: b}, "h|")


def test_holds_C1_C2_for_the_real_model():
    """上面兩個反例打不到現在的模型：參數名固定以 net. 開頭，簽章前後都會比對名稱、形狀、型別。"""
    from task import TrafficModel
    names = list(TrafficModel(12, 32, True, 2).state_dict())
    assert names and all(n.startswith("net.") for n in names)


@broken
def test_broken_C3_fragments_of_different_messages_never_mix():
    """規則：安全記錄層拼回來的一定是送出去的某一則訊息。
    反例：訊息編號 16 位元會繞回。第 0 則掉了後半包，65,536 則之後編號又是 0，舊的前半和新的後半被拼成一則，每包驗證都過。"""
    from secure_record import OVERHEAD, session_pair
    tx, rx = session_pair(b"m" * 32, b"c" * 32, b"s" * 32)
    mtu = OVERHEAD + 4
    rx.open(tx.seal(b"OLD1old2", mtu)[0])                    # 後半包遺失
    for _ in range(65535):
        rx.open(tx.seal(b"x", mtu)[0])
    first, second = tx.seal(b"NEW1new2", mtu)
    got = rx.open(second)                                    # 亂序：後半先到
    assert got in (None, b"NEW1new2"), got


def test_holds_C4_secagg_sum_never_overflows():
    """規則：安全聚合的定點數加總不會溢位。成立：每台截在 (2^(b−1)−1)//N，N 台加起來 ≤ 2^(b−1)−1。"""
    from secagg import _RING, _encode, _limit
    rng = np.random.default_rng(0)
    for bits in (16, 32):
        for n in [*range(1, 600), 5000]:
            assert n * _limit(n, bits) <= 2 ** (bits - 1) - 1
            for sign in (1, -1):
                q = _encode(np.array([sign * 1e30, sign * rng.exponential(1e6)]), n, bits)
                total = (q.astype(object) * n) % 2 ** bits
                signed = np.array([int(t) for t in total], dtype=np.uint64).astype(_RING[bits][0]).view(_RING[bits][1])
                assert (np.sign(signed) * sign >= 0).all()


# ---------- D. 車速資料 ----------

def _vd_xml(vdid="VD-N1-N-1.000-M-LOOP", speed="80", volume="5", occ="10", status="0"):
    return (f"<VDLive><VDID>{vdid}</VDID><LinkFlows><LinkFlow><Lanes><Lane><Speed>{speed}</Speed><Occupancy>{occ}</Occupancy>"
            f"<Vehicles><Vehicle><Volume>{volume}</Volume></Vehicle></Vehicles></Lane></Lanes></LinkFlow></LinkFlows>"
            f"<Status>{status}</Status><DataCollectTime>2024-03-29T08:00:00+08:00</DataCollectTime></VDLive>")


def _parse(*vds):
    from vd_parse import parse_vdlive_xml
    return parse_vdlive_xml(f"<VDLiveList><VDLives>{''.join(vds)}</VDLives></VDLiveList>".encode())


@broken
def test_broken_D1_missing_speed_means_sensor_problem():
    """規則：車速缺值代表偵測器壞掉，和路況無關。
    反例：車陣完全停住（車速 0、占有率 95%、設備正常）也會變成缺值；最塞的時刻從訓練與評分裡消失。"""
    assert _parse(_vd_xml(speed="0", volume="0", occ="95"))[0]["speed"] is not None


@broken
@pytest.mark.parametrize("bad", [{"status": "NaN"}, {"volume": "1e999"}])
def test_broken_D2_one_bad_detector_does_not_lose_the_minute(bad):
    """規則：一台偵測器格式錯，只影響它自己。反例：Status 是 NaN 或流量是無限大時，整分鐘所有 VD 都解析失敗。"""
    good = _vd_xml()
    try:
        rows = _parse(good, _vd_xml("VD-N1-N-2.000-M-LOOP", **bad))
    except (ValueError, OverflowError) as e:
        rows = e
    assert isinstance(rows, list) and rows[0]["speed"] == 80, rows


@broken
def test_broken_D3_overlapping_files_do_not_double_count(tmp_path):
    """規則：同一分鐘只會出現在一個原始檔（所以各檔的部分和可以直接相加）。
    反例：00:00 的檔案常帶前一天 23:5x 的資料；兩個日檔都有 23:55、23:56 時，流量加倍，2 分鐘被當成 4 分鐘而通過「至少 3 分鐘」。"""
    from vd_preprocess import aggregate_files
    rows = pd.DataFrame([{"vdid": "VD-N1-N-1", "time": f"2024-03-03T23:{m}:00+08:00", "speed": 80, "volume": 5, "occupancy": 1}
                         for m in (55, 56)])
    files = [tmp_path / "vd_minute_20240303.csv", tmp_path / "vd_minute_20240304.csv"]
    for f in files:
        rows.to_csv(f, index=False)
    one, two = (aggregate_files(fs)["VD-N1-N-1"] for fs in (files[:1], files))
    pd.testing.assert_frame_equal(one, two)


@broken
def test_broken_D4_partition_field_matches_list_order(tmp_path):
    """規則：manifest 裡 clients 的順序就是 partition 編號（VD 用順序取資料，伺服器用欄位寫紀錄）。
    反例：順序和欄位不同時沒有任何檢查，紀錄會掛到別台 VD 名下。現有產生 manifest 的程式都照順序寫，所以目前沒發生。"""
    from data import client_info
    m = {"clients": [{"partition": 1, "vdid": "B"}, {"partition": 0, "vdid": "A"}]}
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    server = {c["partition"]: c["vdid"] for c in m["clients"]}
    assert client_info(tmp_path, 0, 2)["vdid"] == server[0]


def test_holds_D5_all_vds_split_at_the_same_moment(tmp_path):
    """規則：所有 VD 的訓練／測試切點是同一個時刻，別台的訓練段才不會包含這台的測試時段。
    成立：preprocess 替每台寫出完整共同時間軸（缺值留空），不管各台資料從哪天開始。"""
    from data import load_client_arrays, read_vd_csv
    from vd_preprocess import preprocess
    rows = []
    for vd, start in (("VD-N1-N-1", 0), ("VD-N1-N-2", 700)):   # 第二台晚 700 分鐘才有資料
        for k in range(start, 2880):
            t = pd.Timestamp("2024-03-04") + pd.Timedelta(minutes=k)
            rows.append({"vdid": vd, "time": f"{t:%Y-%m-%dT%H:%M:%S}+08:00", "speed": 80 + k % 7, "volume": 5, "occupancy": 1})
    (tmp_path / "raw").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "raw" / "vd_minute_20240304.csv", index=False)
    m = preprocess(tmp_path / "raw", tmp_path / "out", n=2, min_valid_ratio=0.5)
    cut = {str(read_vd_csv(tmp_path / "out" / c["file"])["time"][load_client_arrays(str(tmp_path / "out"), i, 2)["split_index"]])
           for i, c in enumerate(m["clients"])}
    assert len(cut) == 1


# ---------- E. 路段與方向 ----------

def test_holds_E1_neighbours_are_on_the_same_road():
    """規則：同方向、里程最近的就是上下游。2026-12-23 前會選到另一條國道的 VD，已修。"""
    from weak_spot_v2 import neighbors
    ids = ["VD-N1-S-50.000-M-LOOP", "VD-N3-S-50.500-M-LOOP", "VD-N1-S-52.000-M-LOOP"]
    down, _ = neighbors(ids)[0]
    assert ids[down] == "VD-N1-S-52.000-M-LOOP"


def test_holds_E2_mec_groups_do_not_mix_roads():
    """規則：MEC 分組裡都是沿線相鄰的 VD。2026-12-23 前 size:2 會把國道 1 號和 3 號混在一起，已修。"""
    from mec import assign_mec
    ids = ["VD-N1-S-50.000-M-LOOP", "VD-N3-S-50.500-M-LOOP", "VD-N1-S-52.000-M-LOOP", "VD-N3-S-52.500-M-LOOP"]
    assert all(len({ids[i][:6] for i in g}) == 1 for mode in ("size:2", "size:3", "direction") for g in assign_mec(ids, mode))
    assert sorted(i for g in assign_mec(ids, "size:3") for i in g) == [0, 1, 2, 3]


@broken
def test_broken_E3_every_vd_is_north_or_south():
    """規則：不是北向就是南向。反例：東西向國道（2、4、6、8、10 號）全部被記成「南向、南段」。"""
    from nationwide_eval import errors_frame
    d = {"vdid": "VD-N2-E-10.000-M-LOOP", "X_test": np.zeros((1, 14), np.float32), "y_test": np.zeros(1, np.float32),
         "mean": 80.0, "std": 5.0, "t_test": np.array(["2024-03-29T08:00"], "datetime64[ns]")}
    from nationwide_eval import init_params
    row = errors_frame(init_params(14, 4, np.random.default_rng(0)), [d]).iloc[0]
    assert (row["dir"], row["region"]) != ("南向", "南段")


# ---------- F. 線上預測 ----------

@pytest.fixture
def cloud():
    """載入線上版 forecast_core（和桌機版 scripts/forecast_live.py 不同檔）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fc_hidden", ROOT / "taiwan-cloud-run" / "forecast_core.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


END = dt.datetime(2024, 3, 29, 8, 0)


def _rows(vd, last_minutes_ago, tz="+08:00", shift=0):
    return [{"vdid": vd, "time": f"{END - dt.timedelta(minutes=k) + dt.timedelta(hours=shift):%Y-%m-%dT%H:%M:%S}{tz}",
             "speed": 80.0, "volume": 5, "occupancy": 10.0} for k in range(76, last_minutes_ago - 1, -1)]


def _predict(fc, rows, vds=("A", "B")):
    cfg = {"lookback": 12, "calendar": "tod"}
    return {v["vdid"]: v for v in fc.predict_all(lambda x: float(x[-1]), cfg, dict.fromkeys(vds, (80.0, 5.0)), list(vds), END, rows)["vds"]}


@broken
def test_broken_F1_predictions_are_about_the_future(cloud):
    """規則：網頁給的三格是未來 5／10／15 分鐘。
    反例：某台最後一個完整時段在 15 分鐘前結束（仍算新鮮），從那裡往後推三格，三格全部已經過去。"""
    r = _predict(cloud, _rows("A", 1) + _rows("B", 16))
    if not r["B"]["preds"]:
        pytest.fail("情境沒有成立：B 應該有預測", pytrace=False)
    assert all(p["ahead_min"] >= 0 for p in r["B"]["preds"]), [p["ahead_min"] for p in r["B"]["preds"]]


@broken
def test_broken_F2_all_vds_share_the_same_target_times(cloud):
    """規則：網頁欄頭（拿第一台的時間）適用每一台。反例：各台從自己最後的完整時段起算，時間可以差 15 分鐘。"""
    r = _predict(cloud, _rows("A", 1) + _rows("B", 16))
    assert [p["at"] for p in r["A"]["preds"]] == [p["at"] for p in r["B"]["preds"]]


@broken
def test_broken_F3_latest_time_is_the_largest_string(cloud):
    """規則：時間字串最大的就是最新的。反例：來源混用 +08:00 和 Z 時，新資料（Z）字串比較小。兩個來源目前都固定 +08:00。"""
    rows = _rows("A", 30) + _rows("B", 1, tz="Z", shift=-8)
    assert cloud.data_cutoff(rows, pd.Timestamp(END)) == pd.Timestamp(END)


@broken
def test_broken_F4_one_bad_timestamp_does_not_stop_everything(cloud):
    """規則：一筆時間格式錯，只少那一筆。反例：32 台的預測全部失敗（丟 ValueError）。"""
    try:
        r = _predict(cloud, _rows("A", 1) + [{**_rows("B", 1)[0], "time": "N/A"}])
    except ValueError as e:
        r = e
    assert isinstance(r, dict) and r["A"]["preds"], r


def test_holds_F5_cloud_copies_are_identical():
    """規則：雲端資料夾裡的共用檔和主程式同一版。目前逐位元組相同。"""
    for f, dirs in {"data.py": ("taiwan-cloud-run", "web-vercel/api/_lib"), "vd_preprocess.py": ("taiwan-cloud-run", "web-vercel/api/_lib"),
                    "vd_parse.py": ("taiwan-cloud-run",)}.items():
        for d in dirs:
            assert (ROOT / f).read_bytes() == (ROOT / d / f).read_bytes(), (f, d)
    a, b = (ROOT / d / "forecast_core.py" for d in ("taiwan-cloud-run", "web-vercel/api/_lib"))
    assert a.read_bytes() == b.read_bytes()


def test_holds_F6_cloud_model_equals_the_training_model(cloud):
    """規則：雲端 numpy 模型和訓練用的 PyTorch 模型算出同樣的數字。隨機 500 組輸入，差距 < 0.001 km/h。"""
    import torch
    from task import TrafficModel
    model, _, stats, b = cloud.load_bundle(ROOT / "taiwan-cloud-run" / "model_bundle.json")
    t = TrafficModel(12, 32, True, 2)
    t.load_state_dict({k: torch.tensor(v["data"], dtype=torch.float32).reshape(v["shape"]) for k, v in b["state_dict"].items()})
    X = np.random.default_rng(0).uniform(-12, 4, (500, 14)).astype(np.float32)
    with torch.no_grad():
        ref = t(torch.from_numpy(X)).numpy()
    assert max(abs(model(x.astype(float)) - r) for x, r in zip(X, ref)) * max(s for _, s in stats.values()) < 1e-3
