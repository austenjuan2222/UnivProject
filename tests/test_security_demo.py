"""資安 Demo 與記錄層成本腳本：正常情境沒有任何警示；每一種攻擊都留下對應的事件。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import security_demo  # noqa: E402
from lpwan_budget import upload_cost  # noqa: E402
from record_overhead import record_cost  # noqa: E402
from security import provision_keys  # noqa: E402


def _run(tmp_path, scen):
    provision_keys(tmp_path, security_demo.N_VD)
    return security_demo.run(scen, tmp_path)


def test_normal_scenario_only_accepts(tmp_path):
    log, acc = _run(tmp_path, "normal")
    assert log.counts() == {"accepted": security_demo.N_VD * security_demo.ROUNDS}
    assert acc == [security_demo.N_VD] * security_demo.ROUNDS


def test_attack_scenario_events(tmp_path):
    log, acc = _run(tmp_path, "attack")
    c = log.counts()
    assert c["bad_record_mac"] == 5          # 竄改 1＋冒用節點 3（之後被鎖）＋上一輪重送 1
    assert c["replay"] == 1
    assert c["lockout"] == 1 and c["blocked_while_locked"] == 3
    assert c["duplicate_from_node"] == 5     # 灌 6 份只收 1 份
    assert c["bad_shape"] == 1 and c["id_binding_mismatch"] == 1
    assert c["bad_model_signature"] == 1
    assert c["unknown_node"] == 7 and c["flood"] == 2
    assert acc == [8, 7, 8, 8, 7, 8]
    # 被偷金鑰的節點 77 和冒用的 99 一份都沒被收
    assert not any(e.kind == "accepted" and e.node in (77, 99) for e in log.events)


def test_main_writes_summary(tmp_path):
    assert security_demo.main(["--out", str(tmp_path)]) == 0
    s = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| bad_record_mac | fatal | 0 | 5 |" in s
    assert (tmp_path / "events_attack.jsonl").exists()


def test_record_cost_never_cheaper_and_small_messages_same_packets():
    for n in (100, 841, 1629, 6308):
        for sf in (7, 9, 12):
            p0, t0 = upload_cost(n, sf)
            p1, t1 = record_cost(n, sf)
            assert p1 >= p0 and t1 > t0
    assert record_cost(100, 7)[0] == 1
