"""5G MEC 兩層聚合（mec.py）。"""
import numpy as np
import pytest

from mec import (assign_mec, backhaul, fedavg, group_f, hierarchical_round, multikrum, secure_cloud_average,
                 vd_direction, vd_km)

VDS = ["VD-N1-N-10.000-M-LOOP", "VD-N1-S-12.500-M-LOOP", "VD-N1-N-5.000-M-LOOP", "VD-N1-S-3.000-M-LOOP",
       "VD-N1-N-20.000-M-LOOP", "VD-N1-S-30.000-M-LOOP"]


def test_parse_vdid():
    assert vd_direction(VDS[0]) == "N" and vd_direction(VDS[1]) == "S"
    assert vd_km(VDS[1]) == 12.5
    assert vd_direction("VD-X") == "" and vd_km("VD-X") == float("inf")


def test_assign_direction_groups_by_heading_sorted_by_km():
    g = assign_mec(VDS, "direction")
    assert g == [[2, 0, 4], [3, 1, 5]]


def test_assign_size_chunks_neighbours_and_covers_all():
    g = assign_mec(VDS, "size:2")
    assert g == [[2, 0], [4, 3], [1, 5]]
    assert sorted(i for x in g for i in x) == list(range(len(VDS)))
    assert assign_mec(VDS, "none") == [list(range(6))]
    with pytest.raises(ValueError):
        assign_mec(VDS, "size:0")
    with pytest.raises(ValueError):
        assign_mec(VDS, "ring")


def test_two_level_fedavg_equals_flat_fedavg():
    """兩層都依樣本數加權時，結果和單層 FedAvg 一樣：沒有攻擊、沒有防禦時準確度不會因分層改變。"""
    rng = np.random.default_rng(0)
    U = rng.normal(size=(6, 50))
    w = rng.integers(100, 1000, size=6)
    for mode in ("direction", "size:2", "size:4"):
        out, info = hierarchical_round(U, w, assign_mec(VDS, mode))
        np.testing.assert_allclose(out, fedavg(U, w), rtol=1e-12, atol=1e-12)
        assert info["cloud_uploads"] == len(assign_mec(VDS, mode))


def test_secure_cloud_average_matches_plain_and_hides_each_mec():
    rng = np.random.default_rng(1)
    vecs = [rng.normal(0, 0.05, 200) for _ in range(3)]
    wts = [5000.0, 7000.0, 3000.0]
    avg, masked, clipped = secure_cloud_average(vecs, wts, rnd=3)
    assert clipped == 0
    np.testing.assert_allclose(avg, fedavg(np.stack(vecs), np.array(wts)), atol=1e-3)
    # 雲端收到的單份上傳和該 MEC 的真實值無關（看起來像均勻亂數）
    plain = np.rint(vecs[0] * wts[0] * 2 ** 12).astype(np.int64).astype(np.uint32)
    assert np.mean(masked[0]["delta"] == plain) < 0.01


def test_hierarchical_secagg_equals_plain_two_level():
    rng = np.random.default_rng(2)
    U = rng.normal(0, 0.05, size=(6, 40))
    w = rng.integers(100, 1000, size=6).astype(float)
    groups = assign_mec(VDS, "direction")
    a, _ = hierarchical_round(U, w, groups, cloud="fedavg")
    b, info = hierarchical_round(U, w, groups, cloud="secagg", rnd=1)
    np.testing.assert_allclose(a, b, atol=1e-3)
    assert info["secagg_clipped"] == 0


def test_multikrum_drops_outliers():
    rng = np.random.default_rng(3)
    U = rng.normal(0, 0.01, size=(9, 30))
    U[[1, 7]] = -10 * U[[1, 7]] + 5
    out, sel = multikrum(U, np.ones(9), f=2)
    assert 1 not in sel and 7 not in sel and len(sel) == 7
    with pytest.raises(ValueError):
        multikrum(U[:6], np.ones(6), f=2)


def test_group_f_shrinks_to_feasible():
    assert group_f(16, 3) == 3
    assert group_f(8, 3) == 2
    assert group_f(4, 3) == 0


def test_mec_multikrum_isolates_attackers_in_their_group():
    """MEC 層 Multi-Krum：攻擊者在哪一台 MEC 轄區，就在那裡被剔除，其他 MEC 的結果不受影響；雲端只合併 MEC 的結果。"""
    vds = [f"VD-N1-{'N' if i < 9 else 'S'}-{i:.3f}-M-L" for i in range(18)]
    rng = np.random.default_rng(4)
    U = rng.normal(0, 0.01, size=(18, 20)) + 0.1
    U[[3, 5]] = -20.0
    out, info = hierarchical_round(U, np.ones(18), assign_mec(vds, "direction"), mec_agg="multikrum", f=2,
                                   cloud="secagg")
    used = [i for g in info["used"] for i in g]
    assert 3 not in used and 5 not in used
    assert info["f_per_mec"] == [2, 2]
    assert np.all(np.abs(out - 0.1) < 0.05)


def test_backhaul_counts():
    b = backhaul(32, assign_mec([f"VD-N1-{'N' if i % 2 else 'S'}-{i}.0-M" for i in range(32)], "size:8"), 1569)
    assert b["flat_uploads"] == 32 and b["mec_uploads"] == 4
    assert b["reduction"] == pytest.approx(0.875)


def _toy_data(tmp_path, n=6, steps=600):
    import json

    import pandas as pd
    rng = np.random.default_rng(0)
    t = pd.date_range("2024-03-04", periods=steps, freq="5min")
    clients = []
    for i in range(n):
        vdid = f"VD-N1-{'N' if i % 2 else 'S'}-{10 + i:.3f}-M-TOY"
        speed = 90 - 30 * np.exp(-((t.hour - 8) ** 2) / 2) + rng.normal(0, 3, steps)
        pd.DataFrame({"time": t.astype(str), "speed": speed, "volume": 10, "occupancy": 5}).to_csv(
            tmp_path / f"{vdid}.csv", index=False)
        clients.append({"partition": i, "vdid": vdid, "file": f"{vdid}.csv", "valid_ratio": 1.0})
    (tmp_path / "manifest.json").write_text(json.dumps({"clients": clients}), encoding="utf-8")
    return tmp_path


def test_mec_sim_script_runs_and_two_level_fedavg_matches_flat(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mec_sim", Path(__file__).parents[1] / "scripts" / "mec_sim.py")
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    (tmp_path / "data_toy").mkdir()
    data = _toy_data(tmp_path / "data_toy")
    out = tmp_path / "out"
    sim.main(["--data-dir", str(data), "--out", str(out), "--rounds", "2", "--seeds", "1",
              "--configs", "flat-fedavg", "mec:direction-fedavg", "mec:direction-multikrum-secagg",
              "--byzantine-f", "0"])
    import csv
    rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    mae = {r["config"]: float(r["mae_kmh"]) for r in rows}
    assert abs(mae["flat-fedavg"] - mae["mec:direction-fedavg"]) < 1e-4
    assert {r["cloud_uploads_per_round"] for r in rows} == {"6", "2"}
    assert "回程流量" in (out / "summary.md").read_text(encoding="utf-8")


def test_cap_norms_bounds_long_updates():
    from mec import cap_norms
    U = np.array([[1.0, 0], [0, 1.0], [0, 1.2], [30.0, 40.0]])
    out, n = cap_norms(U, 2.0)
    assert n == 1
    med = np.median(np.linalg.norm(U, axis=1))
    assert np.linalg.norm(out[3]) == pytest.approx(2 * med)
    np.testing.assert_allclose(out[3] / np.linalg.norm(out[3]), [0.6, 0.8])  # 方向不變
    np.testing.assert_array_equal(out[:3], U[:3])
    assert cap_norms(U, 0)[1] == 0
    with pytest.raises(ValueError):
        cap_norms(U, 0.5)


def test_norm_cap_limits_damage_when_attackers_exceed_group_f():
    """3 台壞 VD 擠在同一個 8 台的轄區（Multi-Krum 只能假設 f=2），漏一台；加長度上限後傷害有上限。"""
    vds = [f"VD-N1-{'N' if i < 8 else 'S'}-{i:.3f}-M-L" for i in range(16)]
    rng = np.random.default_rng(5)
    U = rng.normal(0, 0.01, size=(16, 20)) + 0.1
    U[[0, 1, 2]] = -50.0
    groups = assign_mec(vds, "direction")
    bad, _ = hierarchical_round(U, np.ones(16), groups, "multikrum", f=3)
    capped, _ = hierarchical_round(U, np.ones(16), groups, "multikrum", f=3, norm_cap=2.0)
    assert np.abs(bad - 0.1).max() > 1.0
    assert np.abs(capped - 0.1).max() < np.abs(bad - 0.1).max() / 5


def test_offline_mec_is_skipped():
    U = np.ones((4, 3))
    out, info = hierarchical_round(U, np.ones(4), [[0, 1], [], [2, 3]])
    assert info["cloud_uploads"] == 2
    np.testing.assert_allclose(out, 1.0)
    with pytest.raises(ValueError):
        hierarchical_round(U, np.ones(4), [[], []])


def test_mec_sim_with_5g_loss_runs(tmp_path):
    import csv
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mec_sim", Path(__file__).parents[1] / "scripts" / "mec_sim.py")
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    (tmp_path / "d").mkdir()
    data = _toy_data(tmp_path / "d")
    out = tmp_path / "o"
    sim.main(["--data-dir", str(data), "--out", str(out), "--rounds", "3", "--seeds", "1",
              "--configs", "flat-fedavg", "mec:direction-fedavg", "--vd-loss", "0.3", "--cell-outage", "0.2",
              "--cells", "size:2"])
    rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    mae = {r["config"]: float(r["mae_kmh"]) for r in rows}
    # 同樣的遺失樣式下，兩層 FedAvg 仍等於單層
    assert abs(mae["flat-fedavg"] - mae["mec:direction-fedavg"]) < 1e-4


def test_multikrum_group_with_too_few_vds_falls_back_to_average():
    U = np.array([[1.0, 1.0], [3.0, 3.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    out, info = hierarchical_round(U, np.ones(5), [[0, 1], [2, 3, 4]], "multikrum", f=1)
    assert info["fallback_groups"] == 1
    np.testing.assert_allclose(out, [0.8, 0.8])


def test_noniid_script_runs_and_iid_partition_keeps_sizes(tmp_path):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).parents[1] / "scripts"
    import sys
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("noniid_divergence", root / "noniid_divergence.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "d").mkdir()
    data = _toy_data(tmp_path / "d")
    from data import load_client_arrays
    real = [load_client_arrays(str(data.resolve()), i, 6, 12, 0.8, 1, "tod") for i in range(6)]
    iid = mod.iid_partition(real, np.random.default_rng(0))
    assert [len(d["y_train"]) for d in iid] == [len(d["y_train"]) for d in real]
    assert all(np.array_equal(a["y_test"], b["y_test"]) for a, b in zip(iid, real))
    mod.main(["--data-dir", str(data), "--out", str(tmp_path / "o"), "--rounds", "3", "--seeds", "1",
              "--snapshots", "1", "2"])
    text = (tmp_path / "o" / "summary.md").read_text(encoding="utf-8")
    assert "安全降級" in text and "divergence" in text
