"""快速引擎的數值核心（numba）：很多台 VD 的 DP-SGD 一次平行算完。

和 client_app 原本的 PyTorch＋Opacus 訓練是同一個演算法、吃同一串亂數：這裡重做了 torch CPU 亂數產生器
（mt19937、randperm、normal_）的取數順序，所以抽到的批次相同、雜訊相同，結果只差浮點捨入。
逐樣本梯度範數用「‖δ‖²(‖a‖²+1)」直接算（線性層的逐樣本梯度是外積），不必真的展開每個樣本的梯度。

torch 改版後亂數順序若不同，rng_matches_torch() 會回傳 False，呼叫端就不能用快速引擎。
"""
from __future__ import annotations

import math
import os

# 平行的是外層（每台 VD 一個工作），每次矩陣乘法都很小；BLAS 自己再開執行緒只會互搶。要在 BLAS 載入前設定
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from numba import njit, prange  # noqa: E402

# 不開 nnan／ninf：發散（NaN、inf）要照實傳出去，呼叫端才判斷得到
FM = {"reassoc", "contract", "arcp", "nsz"}
LOSS_KINDS = {"mse": 0, "huber": 1, "l1": 2}
_OPT = dict(cache=True, error_model="numpy", nogil=True)


# ---- torch CPU 亂數 ----
# st：624 個狀態＋[624] 下一個要取的位置；gauss：[0] 有沒有存著下一個常態值、[1] 那個值


@njit(**_OPT)
def _seed(st, seed):
    st[0] = seed & 0xFFFFFFFF
    for i in range(1, 624):
        prev = np.uint64(st[i - 1])
        st[i] = np.uint32((np.uint64(1812433253) * (prev ^ (prev >> np.uint64(30))) + np.uint64(i))
                          & np.uint64(0xFFFFFFFF))
    st[624] = 624


@njit(**_OPT)
def _twist(st):
    up, lo, mag = np.uint32(0x80000000), np.uint32(0x7FFFFFFF), np.uint32(0x9908B0DF)
    one, zero = np.uint32(1), np.uint32(0)
    for k in range(227):
        y = np.uint32((st[k] & up) | (st[k + 1] & lo))
        st[k] = st[k + 397] ^ (y >> one) ^ (mag if y & one else zero)
    for k in range(227, 623):
        y = np.uint32((st[k] & up) | (st[k + 1] & lo))
        st[k] = st[k - 227] ^ (y >> one) ^ (mag if y & one else zero)
    y = np.uint32((st[623] & up) | (st[0] & lo))
    st[623] = st[396] ^ (y >> one) ^ (mag if y & one else zero)
    st[624] = 0


@njit(**_OPT)
def _temper(src, out, m):
    for j in range(m):
        y = src[j]
        y = np.uint32(y ^ (y >> np.uint32(11)))
        y = np.uint32(y ^ ((y << np.uint32(7)) & np.uint32(0x9D2C5680)))
        y = np.uint32(y ^ ((y << np.uint32(15)) & np.uint32(0xEFC60000)))
        out[j] = np.uint32(y ^ (y >> np.uint32(18)))


@njit(**_OPT)
def _fill(st, out, n):
    """取 n 個 32 位元亂數。"""
    i = 0
    while i < n:
        if st[624] >= 624:
            _twist(st)
        p = np.int64(st[624])
        m = min(624 - p, n - i)
        _temper(st[p:p + m], out[i:i + m], m)
        st[624] = p + m
        i += m


@njit(**_OPT)
def _uniform53(st, raw):
    _fill(st, raw, 2)
    r = (np.uint64(raw[0]) << np.uint64(32)) | np.uint64(raw[1])
    return np.float64(r & np.uint64((1 << 53) - 1)) * 2.0 ** -53


@njit(fastmath=FM, **_OPT)
def _box_muller(raw, out, n):
    """n 是 16 的倍數；每 16 個一組：前 8 個決定半徑、後 8 個決定角度（和 torch 的 normal_fill 相同）。
    ln、sin、cos 用 Cephes 單精度多項式（torch 的向量化版本也是），每一步都是能 SIMD 的長迴圈。"""
    f, i32 = np.float32, np.int32
    m24, half, scale = i32((1 << 24) - 1), n // 2, f(2.0 ** -24)
    r, u = np.empty(half, np.float32), np.empty(half, np.int32)
    rb, src = r.view(np.int32), raw.view(np.int32)
    for b in range(0, half, 8):
        for j in range(8):
            r[b + j] = f(1.0) - f(src[2 * b + j] & m24) * scale  # (0, 1]
            u[b + j] = src[2 * b + 8 + j] & m24
    s, c = np.empty(half, np.float32), np.empty(half, np.float32)
    for j in range(half):  # ln：拆成 2^k × m，m ∈ [√½, √2)
        q = i32(i32(rb[j] - i32(0x3F3504F3)) >> i32(23))
        s[j] = f(q)
        rb[j] = i32(rb[j] - i32(q << i32(23)))
    for j in range(half):
        k, x = s[j], r[j] - f(1.0)
        z = x * x
        y = f(7.0376836292e-2)
        y = y * x + f(-1.1514610310e-1)
        y = y * x + f(1.1676998740e-1)
        y = y * x + f(-1.2420140846e-1)
        y = y * x + f(1.4249322787e-1)
        y = y * x + f(-1.6668057665e-1)
        y = y * x + f(2.0000714765e-1)
        y = y * x + f(-2.4999993993e-1)
        y = y * x + f(3.3333331174e-1)
        ln = x * z * y + k * f(-2.12194440e-4) - f(0.5) * z + x + k * f(0.693359375)
        r[j] = np.sqrt(f(-2.0) * ln)
    for j in range(half):  # sin／cos(2πu)：最近的 1/4 圈直接從 u 的位元拿，沒有誤差
        q = i32(i32(u[j] + i32(1 << 21)) >> i32(22))
        x = f(i32(u[j] - i32(q << i32(22)))) * f(2.0 * math.pi * 2.0 ** -24)
        z = x * x
        sn = ((f(-1.9515295891e-4) * z + f(8.3321608736e-3)) * z + f(-1.6666654611e-1)) * z * x + x
        cs = ((f(2.443315711809948e-5) * z + f(-1.388731625493765e-3)) * z
              + f(4.166664568298827e-2)) * z * z - f(0.5) * z + f(1.0)
        odd = i32(q & i32(1))
        a, e = (cs if odd else sn), (sn if odd else cs)
        s[j] = r[j] * (a * f(i32(i32(1) - i32(q & i32(2)))))  # 第 2、3 象限變號
        c[j] = r[j] * (e * f(i32(i32(1) - i32(i32(q + i32(1)) & i32(2)))))
    for b in range(0, half, 8):
        for j in range(8):
            out[2 * b + j] = c[b + j]
            out[2 * b + 8 + j] = s[b + j]


@njit(**_OPT)
def _normal(st, gauss, raw, out, n):
    """標準常態 n 個，取數順序同 torch.normal(size=n 個元素)。"""
    if n >= 16:
        full = n - n % 16
        _fill(st, raw, n)
        _box_muller(raw, out, full)
        if n % 16:  # 尾巴：最後 16 個重抽
            _fill(st, raw, 16)
            _box_muller(raw, out[n - 16:n], 16)
        return
    for i in range(n):
        if gauss[0]:
            gauss[0] = 0.0
            out[i] = gauss[1]
            continue
        u1 = _uniform53(st, raw)
        u2 = _uniform53(st, raw)
        rad = math.sqrt(-2.0 * math.log1p(-u2))
        gauss[0], gauss[1] = 1.0, rad * math.sin(2.0 * math.pi * u1)
        out[i] = rad * math.cos(2.0 * math.pi * u1)


@njit(**_OPT)
def _randperm(st, raw, idx, n):
    _fill(st, raw, n - 1)
    for i in range(n):
        idx[i] = i
    for i in range(n - 1):
        z = i + np.int64(raw[i]) % (n - i)
        idx[i], idx[z] = idx[z], idx[i]


@njit(**_OPT)
def _poisson(st, raw, hit, idx, n, thr):
    """每個樣本以固定機率抽中：torch.rand(n) < q。命中很少，沒有命中的每 8 個一組跳過。hit 長度要是 8 的倍數且 ≥ n。"""
    _fill(st, raw, n)
    r, m24, t = raw.view(np.int32), np.int32((1 << 24) - 1), np.int32(min(thr, 1 << 24))
    for i in range(n):
        hit[i] = np.int32(r[i] & m24) < t
    any8, k = hit.view(np.uint64), 0
    for b in range((n + 7) // 8):
        if any8[b]:
            for i in range(8 * b, min(8 * b + 8, n)):
                idx[k] = i
                k += hit[i]
    return k


# ---- 模型：Linear(d,h)-ReLU-Linear(h,h)-ReLU-Linear(h,1)，參數攤平成 state_dict 的順序 ----


def n_params(d: int, h: int) -> int:
    return d * h + h + h * h + h + h + 1


@njit(**_OPT)
def _unpack(p, d, h, W1, b1, W2, b2, w3):
    """權重轉置成 [輸入, 輸出]，內層迴圈才能對 h 個輸出做 SIMD。回傳 b3。"""
    k = 0
    for j in range(h):
        for i in range(d):
            W1[i, j] = p[k + i]
        k += d
    b1[:] = p[k:k + h]
    k += h
    for j in range(h):
        for i in range(h):
            W2[i, j] = p[k + i]
        k += h
    b2[:] = p[k:k + h]
    w3[:] = p[k + h:k + 2 * h]
    return p[k + 2 * h]


@njit(**_OPT)
def _pack(p, d, h, W1, b1, W2, b2, w3, b3):
    k = 0
    for j in range(h):
        for i in range(d):
            p[k + i] = W1[i, j]
        k += d
    p[k:k + h] = b1
    k += h
    for j in range(h):
        for i in range(h):
            p[k + i] = W2[i, j]
        k += h
    p[k:k + h] = b2
    p[k + h:k + 2 * h] = w3
    p[k + 2 * h] = b3


@njit(fastmath=FM, **_OPT)
def _forward(Xb, W1, b1, W2, b2, w3, b3, residual, A1, A2, out):
    """一批的前向：A1、A2 是 ReLU 後的隱藏層。ReLU 後 > 0 就是有啟動，反向時不必另存。"""
    zero = np.float32(0)
    m, d = Xb.shape
    h = len(b1)
    for inp, W, b, A in ((Xb, W1, b1, A1), (A1, W2, b2, A2)):
        np.dot(inp, W, A)
        for t in range(m):
            for j in range(h):
                z = A[t, j] + b[j]
                A[t, j] = z if z > zero else z * zero  # 乘 0：NaN 照樣傳下去
    for t in range(m):
        v = b3
        for j in range(h):
            v += w3[j] * A2[t, j]
        out[t] = v + Xb[t, d - 1] if residual else v


@njit(fastmath=FM, inline="always", **_OPT)
def _sq(v, n):
    s = np.float32(0)
    for j in range(n):
        s += v[j] * v[j]
    return s


@njit(fastmath=FM, **_OPT)
def _loss_grad(out, y, idx, dl, m, kind):
    """每個樣本的損失對輸出的微分寫進 dl，回傳損失總和。"""
    f = np.float32
    total = 0.0
    for t in range(m):
        e = out[t] - y[idx[t]]
        ae = abs(e)
        sg = f(1) if e > f(0) else (f(-1) if e < f(0) else e)
        if kind == 0:
            total += np.float64(e * e)
            dl[t] = f(2) * e
        elif kind == 1:
            total += np.float64(f(0.5) * e * e if ae < f(1) else ae - f(0.5))
            dl[t] = e if ae < f(1) else sg
        else:
            total += np.float64(ae)
            dl[t] = sg
    return total


@njit(fastmath=FM, **_OPT)
def _grads(Xb, A1, A2, dl, W2, w3, use_dp, clip, D1, D2, g):
    """反向；use_dp 時每個樣本先縮到範數 ≤ clip。梯度總和依 state_dict 的順序寫進 g（權重為 [輸入, 輸出]）。"""
    f = np.float32
    zero, one = f(0), f(1)
    m, d = Xb.shape
    h = len(w3)
    for t in range(m):
        for j in range(h):
            D2[t, j] = dl[t] * w3[j] if A2[t, j] > zero else zero
    np.dot(D2, W2.T, D1)
    for t in range(m):
        for j in range(h):
            D1[t, j] = D1[t, j] if A1[t, j] > zero else zero
    if use_dp:
        for t in range(m):
            norm = np.sqrt(dl[t] * dl[t] * (_sq(A2[t], h) + one) + _sq(D2[t], h) * (_sq(A1[t], h) + one)
                           + _sq(D1[t], h) * (_sq(Xb[t], d) + one))
            c = f(clip) / (norm + f(1e-6))
            if not c >= one:  # NaN 也要乘進去
                dl[t] *= c
                for j in range(h):
                    D1[t, j] *= c
                    D2[t, j] *= c
    g[:] = zero
    o1, o2 = d * h, d * h + h + h * h
    np.dot(Xb.T, D1, g[:o1].reshape(d, h))
    np.dot(A1.T, D2, g[o1 + h:o2].reshape(h, h))
    g1, g2, g3, gb = g[o1:o1 + h], g[o2:o2 + h], g[o2 + h:o2 + 2 * h], zero
    for t in range(m):
        for j in range(h):
            g1[j] += D1[t, j]
            g2[j] += D2[t, j]
            g3[j] += dl[t] * A2[t, j]
        gb += dl[t]
    g[o2 + 2 * h] = gb


@njit(fastmath=FM, **_OPT)
def _add_noise(sn, gauss, raw, noise, g, std, d, h):
    """依 Opacus 的順序逐個參數抽雜訊加進 g；權重的雜訊是 [輸出, 輸入] 排列，要轉置。"""
    o = 0
    for fan_in in (d, h):
        _normal(sn, gauss, raw, noise, h * fan_in)
        G = g[o:o + h * fan_in].reshape(fan_in, h)
        for i in range(fan_in):
            for j in range(h):
                G[i, j] += std * noise[j * fan_in + i]
        o += h * fan_in
        _normal(sn, gauss, raw, noise, h)
        for j in range(h):
            g[o + j] += std * noise[j]
        o += h
    for size in (h, 1):
        _normal(sn, gauss, raw, noise, size)
        for j in range(size):
            g[o + j] += std * noise[j]
        o += size


@njit(fastmath=FM, **_OPT)
def _fit_one(p, X, y, loader_seed, noise_seed, skip, h, residual, loss_kind, lr, sigma, clip, use_dp, grad_clip,
             batch, epochs):
    f = np.float32
    n, d = X.shape
    st, sn = np.empty(625, np.uint32), np.empty(625, np.uint32)
    gauss = np.zeros(2)
    _seed(st, loader_seed)
    _seed(sn, noise_seed)
    npar = d * h + h + h * h + h + h + 1
    raw = np.empty(max(n, npar, 16) + 16, np.uint32)
    _fill(sn, raw, skip)  # 建模型時的初始化用掉的亂數
    idx, hit = np.empty(n + 1, np.int64), np.zeros(n + 8 - n % 8, np.uint8)
    noise, g = np.empty(npar + 16, np.float32), np.empty(npar, np.float32)
    w = np.empty(npar, np.float32)  # 參數，排列同 g：權重為 [輸入, 輸出]
    o1, o2 = d * h, d * h + h + h * h
    W1, b1 = w[:o1].reshape(d, h), w[o1:o1 + h]
    W2, b2, w3 = w[o1 + h:o2].reshape(h, h), w[o2:o2 + h], w[o2 + h:o2 + 2 * h]
    w[npar - 1] = _unpack(p, d, h, W1, b1, W2, b2, w3)
    # 批次大小是隨機的，最多 n；沒用到的部分不會真的佔記憶體
    XB, dl, out = np.empty((n, d), np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    A1, A2 = np.empty((n, h), np.float32), np.empty((n, h), np.float32)
    D1, D2 = np.empty((n, h), np.float32), np.empty((n, h), np.float32)
    nb = (n + batch - 1) // batch
    q = 1.0 / nb
    thr = np.int64(math.ceil(np.float64(f(q)) * 2.0 ** 24))
    expected = int(n * q)  # Opacus 的 expected_batch_size
    n_steps = int(1.0 / q) if use_dp else nb
    total, count, steps = 0.0, 0, 0
    for _ in range(epochs):
        _fill(st, raw, 2)  # DataLoader 每個 epoch 先抽一個 base_seed
        if not use_dp:
            _randperm(st, raw, idx, n)
        for s in range(n_steps):
            if use_dp:
                m, pick = _poisson(st, raw, hit, idx, n, thr), idx
            else:
                m, pick = min(batch, n - s * batch), idx[s * batch:]
            if m:
                Xb = XB[:m]
                for t in range(m):
                    row = X[pick[t]]
                    for i in range(d):
                        Xb[t, i] = row[i]
                _forward(Xb, W1, b1, W2, b2, w3, w[npar - 1], residual, A1[:m], A2[:m], out)
                total += _loss_grad(out, y, pick, dl, m, loss_kind)
                count += m
                _grads(Xb, A1[:m], A2[:m], dl, W2, w3, use_dp, clip, D1[:m], D2[:m], g)
            else:
                g[:] = f(0)  # Poisson 抽到空批次：只加雜訊，仍算一步
            if use_dp:
                if sigma * clip != 0.0:
                    _add_noise(sn, gauss, raw, noise, g, f(sigma * clip), d, h)
                scale = f(lr / expected)
            else:
                scale = f(lr) / f(m)
                if grad_clip > 0:
                    c = f(grad_clip) / (np.sqrt(_sq(g, npar)) / f(m) + f(1e-6))
                    if not c >= f(1):
                        scale *= c
            for i in range(npar):
                w[i] -= scale * g[i]
            steps += 1
        if not use_dp:
            _randperm(st, raw, idx, n)  # RandomSampler 結尾多抽一次（取 0 個），下一個 epoch 的順序受它影響
    _pack(p, d, h, W1, b1, W2, b2, w3, w[npar - 1])
    return (total / count if count else np.nan), steps, q


@njit(parallel=True, **_OPT)
def fit_many(P, X, y, off, loader_seeds, noise_seeds, skip, h, residual, loss_kind, lr, sigma, clip, use_dp,
             grad_clip, batch, epochs):
    """P[c] 是第 c 台 VD 的起始參數，就地更新；X、y 是所有 VD 接在一起的訓練資料，off 是各台的起訖。
    回傳每台的（平均訓練 loss, 步數, 取樣率）。"""
    C = len(P)
    loss, steps, rate = np.empty(C), np.empty(C, np.int64), np.empty(C)
    for c in prange(C):
        loss[c], steps[c], rate[c] = _fit_one(P[c], X[off[c]:off[c + 1]], y[off[c]:off[c + 1]], loader_seeds[c],
                                              noise_seeds[c], skip, h, residual, loss_kind, lr, sigma, clip,
                                              use_dp, grad_clip, batch, epochs)
    return loss, steps, rate


@njit(fastmath=FM, **_OPT)
def _eval_one(p, X, y, mean, std, jam_kmh, h, residual, res):
    f = np.float32
    n, d = X.shape
    W1, W2 = np.empty((d, h), np.float32), np.empty((h, h), np.float32)
    b1, b2, w3 = np.empty(h, np.float32), np.empty(h, np.float32), np.empty(h, np.float32)
    b3 = _unpack(p, d, h, W1, b1, W2, b2, w3)
    A1, A2, out = np.empty((128, h), np.float32), np.empty((128, h), np.float32), np.empty(n, np.float32)
    for lo in range(0, n, 128):  # 分段：留在快取裡，也不會大到讓 BLAS 自己開執行緒
        m = min(128, n - lo)
        _forward(X[lo:lo + m], W1, b1, W2, b2, w3, b3, residual, A1[:m], A2[:m], out[lo:lo + m])
    res[:] = 0.0
    sd, mu = f(std), f(mean)
    for t in range(n):
        e = out[t] - y[t]
        k = e * sd
        res[0] += np.float64(e * e)
        res[1] += np.float64(abs(k))
        res[2] += np.float64(k * k)
        res[3] += np.float64(abs((X[t, d - 1] - y[t]) * sd))
        if y[t] * sd + mu < f(jam_kmh):
            res[4] += 1.0
            res[5] += np.float64(abs(k))
            res[6] += np.float64(k)
    for i in range(4):
        res[i] /= n
    if res[4]:
        res[5] /= res[4]
        res[6] /= res[4]


@njit(parallel=True, **_OPT)
def eval_many(P, X, y, off, mean, std, jam_kmh, h, residual):
    """每台 VD 用自己那份參數 P[c] 評估；欄位順序見 EVAL_KEYS（和 task.evaluate 相同的指標）。"""
    out = np.empty((len(P), 7))
    for c in prange(len(P)):
        _eval_one(P[c], X[off[c]:off[c + 1]], y[off[c]:off[c + 1]], mean[c], std[c], jam_kmh, h, residual, out[c])
    return out


EVAL_KEYS = ("loss", "mae_kmh", "mse_kmh", "naive_mae_kmh", "n_jam", "jam_mae_kmh", "jam_bias_kmh")


def torch_draws(seed: int, sizes) -> list[np.ndarray]:
    """用這裡的產生器依序抽 torch.normal(size=…)（測試與自我檢查用）。"""
    st, gauss = np.empty(625, np.uint32), np.zeros(2)
    _seed(st, seed)
    out = []
    for n in sizes:
        buf = np.empty(n + 16, np.float32)
        _normal(st, gauss, np.empty(n + 16, np.uint32), buf, n)
        out.append(buf[:n].copy())
    return out


def rng_matches_torch() -> bool:
    """這一版 torch 的亂數順序和這裡重做的是否一致：常態、均勻、洗牌、base_seed 各比一次。"""
    import torch

    sizes, seed = (448, 32, 37, 1, 1, 1), 20261
    torch_gen = torch.Generator().manual_seed(seed)
    for n, mine in zip(sizes, torch_draws(seed, sizes)):
        ref = torch.normal(0.0, 1.0, (n,), generator=torch_gen).numpy()
        if not np.allclose(ref, mine, rtol=0, atol=3e-6):
            return False
    g = torch.Generator().manual_seed(seed)
    st, raw, idx = np.empty(625, np.uint32), np.empty(2000, np.uint32), np.empty(2001, np.int64)
    _seed(st, seed)
    torch.empty((), dtype=torch.int64).random_(generator=g)
    _fill(st, raw, 2)
    perm = torch.randperm(1000, generator=g).numpy()
    _randperm(st, raw, idx, 1000)
    if not np.array_equal(perm, idx[:1000]):
        return False
    q = 1 / 7
    hit = (torch.rand(1500, generator=g) < q).nonzero().reshape(-1).numpy()
    k = _poisson(st, raw, np.zeros(1504, np.uint8), idx, 1500, math.ceil(float(np.float32(q)) * 2.0 ** 24))
    return np.array_equal(hit, idx[:k])
