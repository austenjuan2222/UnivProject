"""5G 導入估算（scripts/fiveg_budget.py）。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fiveg_budget as fb  # noqa: E402
from lpwan_budget import downlink_round_s  # noqa: E402


def test_transfer_time_adds_latency():
    assert fb.transfer_s(1250, 1e6, 4.0) == pytest.approx(0.010 + 0.004)


def test_unicast_download_scales_with_vd_count_multicast_does_not():
    prof = "5G eMBB（ITU-R M.2410 最低需求）"
    one = fb.fiveg_round(100, 1000, 1, prof)["download_s"]
    uni = fb.fiveg_round(100, 1000, 32, prof)["download_s"]
    multi = fb.fiveg_round(100, 1000, 32, prof, unicast=False)["download_s"]
    assert multi == pytest.approx(one)
    lat = fb.PROFILES[prof][2] / 1000
    assert uni - lat == pytest.approx(32 * (one - lat))


def test_lora_download_matches_lpwan_budget():
    r = fb.lora_round(fb.UPLOAD["4 位元"], fb.DOWNLOAD["4 位元差值"], 12)
    assert r["download_s"] == pytest.approx(downlink_round_s(fb.DOWNLOAD["4 位元差值"], 12, 32))


def test_5g_round_fits_in_five_minutes_lora_sf12_does_not():
    ub, db = fb.UPLOAD["32 位元"], fb.DOWNLOAD["32 位元"]
    assert all(fb.fiveg_round(ub, db, 32, p)["total_s"] < 300 for p in fb.PROFILES)
    assert fb.lora_round(ub, db, 12)["total_s"] > 300


def test_model_size_matches_param_count():
    assert fb.N_PARAMS * 4 == 6276


def test_main_runs(capsys):
    assert fb.main() == 0
    assert "MEC 回程" in capsys.readouterr().out


def test_federated_upload_is_larger_than_raw_five_minute_speeds():
    # 不能拿「省流量」當聯邦學習的理由：5 分鐘車速比 20 輪的模型更新還小
    v = fb.data_vs_model()
    assert v["原始車速，1 B／筆"] == 6451
    assert v["原始車速，1 B／筆"] < v["模型更新，4 位元"] < v["原始車速，float32"] < v["模型更新，32 位元"]
