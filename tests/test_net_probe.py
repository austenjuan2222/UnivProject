"""手機 5G 實測工具（scripts/net_probe.py），在本機連線上驗證。"""
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fiveg_budget as fb  # noqa: E402
import net_probe as p  # noqa: E402


@pytest.fixture()
def url():
    s = p.Server(("127.0.0.1", 0), p.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()
    s.server_close()


def test_sizes_match_model_messages():
    assert p.SIZES["4bit"] == (fb.UPLOAD["4 位元"], fb.DOWNLOAD["4 位元差值"])
    assert p.SIZES["32bit"] == (fb.UPLOAD["32 位元"], fb.DOWNLOAD["32 位元"])


def test_run_writes_csv_and_summary(url, tmp_path, capsys):
    out = tmp_path / "r.csv"
    args = ["run", "--url", url, "--label", "本機", "--rounds", "2", "--pause", "0", "--out", str(out)]
    assert p.main(args) == 0 and p.main(args) == 0  # 第二次接著寫，不重複表頭
    assert len(out.read_text(encoding="utf-8-sig").splitlines()) == 1 + 2 * 4
    assert "| 本機 | 4bit | 32 | 4 |" in capsys.readouterr().out


def test_server_rejects_large_or_odd_requests(url):
    assert p.exchange(url, None, 100, 5) is not None
    assert p.exchange(url, None, p.MAX_BYTES + 1, 5) is None
    assert p.exchange(url, p.MAX_BYTES + 1, None, 5) is None


def test_unreachable_server_is_reported(capsys):
    assert p.main(["run", "--url", "http://127.0.0.1:9", "--label", "x", "--timeout", "2"]) == 1
    assert "連不上" in capsys.readouterr().out
