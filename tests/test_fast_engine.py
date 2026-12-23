"""快速引擎要和原本的 PyTorch／Opacus 訓練得到同樣的結果（同一串亂數，只差浮點捨入）。"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("flwr")
pytest.importorskip("opacus")
torch = pytest.importorskip("torch")

import fast_kernel as K  # noqa: E402
import client_app  # noqa: E402
import fast_engine  # noqa: E402
from task import TrafficModel, evaluate, make_loader, set_seed, train, unwrap  # noqa: E402


def _flat(model):
    return np.concatenate([v.detach().numpy().ravel() for v in unwrap(model).state_dict().values()])


def _toy(n, d, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    return X, (X[:, -1] + 0.3 * rng.standard_normal(n)).astype(np.float32)


def test_rng_order_matches_this_torch():
    assert K.rng_matches_torch()


@pytest.mark.parametrize("sizes", [(448, 32, 1024, 32, 32, 1) * 3, (17, 15, 1, 31, 16, 3)])
def test_normal_draws_match_torch(sizes):
    g = torch.Generator().manual_seed(7)
    for n, mine in zip(sizes, K.torch_draws(7, sizes)):
        np.testing.assert_allclose(mine, torch.normal(0.0, 1.0, (n,), generator=g).numpy(), rtol=0, atol=3e-6)


@pytest.mark.parametrize("dp,loss,epochs,grad_clip,residual,n,hidden,d", [
    (True, "mse", 1, 0.0, True, 1000, 32, 14),
    (True, "huber", 2, 0.0, False, 333, 8, 13),   # 批次數不整除、權重個數不是 16 的倍數
    (True, "l1", 2, 0.0, True, 640, 32, 15),
    (True, "mse", 3, 0.0, True, 50, 32, 14),      # 少於一批：取樣率 1
    (False, "mse", 1, 0.0, True, 1000, 32, 14),
    (False, "huber", 3, 0.5, True, 333, 16, 12),
])
def test_training_matches_pytorch_and_opacus(dp, loss, epochs, grad_clip, residual, n, hidden, d):
    X, y = _toy(n, d)
    seed, sigma, clip, lr = 1234, 1.1, 1.0, 0.1
    set_seed(3)
    start = TrafficModel(d, hidden, residual).state_dict()
    set_seed(seed)
    model = TrafficModel(d, hidden, residual)
    model.load_state_dict(start)
    p0 = _flat(model)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loader = make_loader(X, y, 64, shuffle=True, seed=seed)
    if dp:
        cfg = {"sigma": sigma, "clip": clip, "loss": loss, "delta": 1e-5}
        model, ref_loss, _, _, ref_steps, ref_q = client_app._dp_train(model, opt, loader, cfg, None, epochs)
    else:
        ref_loss, ref_steps = train(model, loader, opt, epochs, loss=loss, grad_clip=grad_clip)
    P, s = p0[None].copy(), np.array([seed])
    got_loss, steps, q = K.fit_many(P, X, y, np.array([0, n]), s, s, len(p0), hidden, residual, K.LOSS_KINDS[loss],
                                    lr, sigma, clip, dp, grad_clip, 64, epochs)
    assert steps[0] == ref_steps
    if dp:
        assert q[0] == ref_q
    assert got_loss[0] == pytest.approx(ref_loss, rel=1e-4)
    assert np.abs(_flat(model) - p0).max() > 1e-2  # 真的有訓練到
    np.testing.assert_allclose(P[0], _flat(model), rtol=0, atol=2e-4)


@pytest.mark.parametrize("mean", [80.0, 300.0])  # 300：完全沒有塞車樣本
def test_evaluation_matches_task_evaluate(mean):
    X, y = _toy(700, 14)
    set_seed(1)
    model = TrafficModel(14, 32, True)
    ref = evaluate(model, X, y, mean, 15.0)
    got = K.eval_many(_flat(model)[None], X, y, np.array([0, 700]), np.array([mean]), np.array([15.0]), 60.0, 32, True)
    for k, v in zip(K.EVAL_KEYS, got[0]):
        assert v == pytest.approx(ref[k], rel=1e-4, abs=1e-6), k


def test_divergence_is_reported_as_non_finite():
    X, y = _toy(640, 14)
    X[5] = 1e30
    P = np.ones((1, K.n_params(14, 32)), np.float32)
    s = np.array([1])
    K.fit_many(P, X, y, np.array([0, 640]), s, s, 0, 32, True, 0, 0.2, 0.0, 1.0, False, 0.0, 64, 1)
    assert not np.isfinite(P).all()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    import pandas as pd

    root = tmp_path_factory.mktemp("vd")
    rng, clients = np.random.default_rng(0), []
    for p in range(5):
        n = 288 * 4 + 40 * p  # 各台資料量不同，加權平均才測得到
        t = np.arange(n)
        speed = 75 + 20 * np.sin(2 * np.pi * t / 288 + p) + rng.normal(0, 4, n)
        pd.DataFrame({"time": pd.date_range("2024-03-04", periods=n, freq="5min"), "speed": speed}).to_csv(
            root / f"VD-{p}.csv", index=False)
        clients.append({"partition": p, "vdid": f"VD-{p}", "file": f"VD-{p}.csv"})
    (root / "manifest.json").write_text(json.dumps({"clients": clients}), encoding="utf-8")
    return root


def _rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("extra", [
    "",
    "use-dp=false nodp-grad-clip=1.0",
    "update-auth='ed25519' upload-bits=8 download-bits=8",
    "attack-clients=1 attack-type='hidejam' aggregator='median'",
    "attack-clients=1 attack-type='flip' dropout-rate=0.3 lag-day=true",
    "client-dp-noise=1.0 client-fraction=0.6",
    "secure-agg=true",
    "secure-agg=true secagg-shamir=true",
])
def test_whole_run_matches_original_client_code(extra, data_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keys/ 寫在工作資料夾
    monkeypatch.setattr(fast_engine.secrets, "randbits", lambda _: 4242)  # 兩次的執行編號相同
    for name, batched in (("ref", False), ("fast", True)):
        fast_engine.run(f"num-clients=5 num-server-rounds=3 data-dir='{data_dir.as_posix()}' "
                        f"results-dir='{tmp_path.as_posix()}' run-name='{name}' {extra}", batched=batched)
    for f in ("metrics.csv", "clients.csv"):
        ref, got = _rows(tmp_path / "ref" / f), _rows(tmp_path / "fast" / f)
        assert len(ref) == len(got) > 0
        for a, b in zip(ref, got):
            for k in a.keys() - {"train_seconds_max"}:
                if a[k] == "" or b[k] == "" or ";" in a[k]:
                    assert a[k] == b[k], (f, k)
                else:
                    want = pytest.approx(float(a[k]), rel=2e-3, abs=2e-3) if _is_num(a[k]) else a[k]
                    assert (float(b[k]) if _is_num(b[k]) else b[k]) == want, (extra, f, k)


def _is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def test_clients_do_not_touch_server_random_state(data_dir, tmp_path, monkeypatch):
    """VD 端每次訓練都重設亂數種子；伺服器的 client-level DP 雜訊用全域亂數，被重設的話每輪雜訊會重複。"""
    cfg = fast_engine.load_run_config(f"num-clients=5 data-dir='{data_dir.as_posix()}' sign-models=false "
                                      "verify-updates=false")
    grid = fast_engine.LocalGrid(cfg, 5, 1, batched=False)
    arrays = fast_engine.client_app.ArrayRecord(TrafficModel(12, 32, True, 2).state_dict())
    msg = fast_engine.Message(fast_engine.RecordDict(
        {"arrays": arrays, "config": client_app.ConfigRecord({"server-round": 1})}), 1, "train")
    set_seed(9)
    want = random.random(), np.random.random(), torch.rand(1).item()
    set_seed(9)
    reply, = grid.send_and_receive([msg])
    assert not reply.has_error(), reply.error
    assert (random.random(), np.random.random(), torch.rand(1).item()) == want


def test_fast_array_decoding_still_rejects_wrong_length():
    a = fast_engine.Array(np.arange(6, dtype=np.float32).reshape(2, 3))
    for _ in range(2):  # 第二次走記住的標頭
        np.testing.assert_array_equal(fast_engine._fast_numpy(a), np.arange(6).reshape(2, 3))
    got = fast_engine._fast_numpy(a)
    got[0, 0] = 9  # 可寫，而且不影響原本的資料
    assert fast_engine._fast_numpy(a)[0, 0] == 0
    a.data = a.data[:-4]
    with pytest.raises(ValueError):
        fast_engine._fast_numpy(a)


def test_upload_bytes_are_what_np_save_writes():
    p = np.arange(10, dtype=np.float32)
    rec = fast_engine._to_record(p, {"w": (2, 4), "b": (2,)})
    assert rec["w"].data == fast_engine.Array(p[:8].reshape(2, 4)).data
    assert rec["b"].data == fast_engine.Array(p[8:]).data


def test_unknown_torch_random_order_is_refused(monkeypatch):
    monkeypatch.setattr(K, "rng_matches_torch", lambda: False)
    with pytest.raises(RuntimeError, match="--engine flower"):
        fast_engine.run("num-clients=5")


def test_engine_choice(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_experiments
    monkeypatch.setattr(run_experiments.importlib.util, "find_spec", lambda _: None)
    assert run_experiments.pick_engine("auto") == "flower"
    monkeypatch.setattr(run_experiments.importlib.util, "find_spec", lambda _: object())
    assert run_experiments.pick_engine("auto") == "fast"
    assert run_experiments.pick_engine("flower") == "flower"
