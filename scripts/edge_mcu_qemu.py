#!/usr/bin/env python3
"""把 int8 模型真的編譯成微控制器韌體，在 QEMU 模擬的 Cortex-M 上跑（系展提問：「怎麼測試能放到 Edge 小設備」）。

做什麼：聯邦訓練（numpy 版 DP-SGD）→ int8 量化 → edge_int8_c 輸出 C → arm-none-eabi-gcc 編成裸機韌體 →
QEMU 執行，把每筆預測和 Python 版逐位元比對，並量程式大小、堆疊用量和每次預測的指令數。
QEMU 只模擬指令行為，不模擬時脈週期、快取或耗電：指令數是量到的，換算成毫秒是估計。

需要 arm-none-eabi-gcc（含 newlib）和 qemu-system-arm：
  apt install gcc-arm-none-eabi libnewlib-arm-none-eabi qemu-system-arm
  python scripts/edge_mcu_qemu.py --data-dir data/processed_28d_32 --out results/edge_mcu
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_int8 import OUT_FRAC, _q, predict_int8, quantize  # noqa: E402
from edge_int8_c import to_c  # noqa: E402

CC = "arm-none-eabi-gcc"
QEMU = "qemu-system-arm"
# 名稱: (gcc 旗標, QEMU 機器, flash 起點, RAM 起點, RAM bytes)
BOARDS = {
    "Cortex-M0": (["-mcpu=cortex-m0", "-mthumb"], "microbit", 0x0, 0x20000000, 16 * 1024),
    "Cortex-M3": (["-mcpu=cortex-m3", "-mthumb"], "mps2-an385", 0x0, 0x20000000, 64 * 1024),
}
REPEAT = 20  # 每筆輸入重複預測幾次再除，沖掉計時本身的指令

STARTUP = r"""
#include <stdint.h>
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
int main(void);
void Reset_Handler(void) {
    for (uint32_t *s = &_sidata, *d = &_sdata; d < &_edata;) *d++ = *s++;
    for (uint32_t *d = &_sbss; d < &_ebss;) *d++ = 0;
    main();
    for (;;) {}
}
static int semi(int op, const void *arg) {
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}
static void put(const char *s) { semi(4, s); }
static void fail(void) { put("FAULT\n"); semi(0x18, (void *)0x20023); for (;;) {} }
__attribute__((section(".vec"), used)) const void *vectors[16] = {
    &_estack, Reset_Handler, fail, fail, fail, fail, fail, 0, 0, 0, 0, fail, fail, 0, fail, fail};
static void put_int(int32_t v) {
    char b[13]; int i = 12; uint32_t u = v < 0 ? -(uint32_t)v : (uint32_t)v;
    b[i] = 0; b[--i] = '\n';
    do { b[--i] = (char)('0' + u % 10); u /= 10; } while (u);
    if (v < 0) b[--i] = '-';
    put(b + i);
}
#define SYST_CSR (*(volatile uint32_t *)0xE000E010)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018)
"""

MAIN = r"""
static void nothing(void) { __asm__ volatile(""); }
int main(void) {
    volatile int32_t sink = 0;
    uint32_t *lo = &_ebss, *sp;
    __asm__ volatile("mov %0, sp" : "=r"(sp));
    for (uint32_t *p = lo; p < sp - 8; p++) *p = 0xA5A5A5A5u;   /* 塗堆疊，之後看最深用到哪 */
    sink = vd_predict(XS);
    uint32_t *p = lo; while (p < sp && *p == 0xA5A5A5A5u) p++;
    put("S "); put_int((int32_t)((char *)sp - (char *)p));
    SYST_RVR = 0xFFFFFF; SYST_CVR = 0; SYST_CSR = 5;
    uint32_t t0 = SYST_CVR;
    for (int i = 0; i < N_X; i++) for (int r = 0; r < REPEAT; r++) sink = vd_predict(XS + i * N_IN);
    uint32_t t1 = SYST_CVR;
    uint32_t wrapped = SYST_CSR & 0x10000u;
    put("T "); put_int(wrapped ? -1 : (int32_t)((t0 - t1) & 0xFFFFFF));
    /* 校正：已知長度的指令迴圈，換算一個 tick 等於幾個指令 */
    SYST_CVR = 0; t0 = SYST_CVR;
    { uint32_t n = CAL_N; __asm__ volatile(".syntax unified\n1: subs %0, %0, #1\n bne 1b" : "+l"(n) : : "cc"); }
    t1 = SYST_CVR;
    put("C "); put_int((int32_t)((t0 - t1) & 0xFFFFFF));
    for (int i = 0; i < N_X; i++) put_int(vd_predict(XS + i * N_IN));
    (void)sink; nothing();
    semi(0x18, (void *)0x20026);
    for (;;) {}
}
"""

LINK = """
MEMORY {{ FLASH (rx) : ORIGIN = {flash:#x}, LENGTH = 256K
          RAM (rwx) : ORIGIN = {ram:#x}, LENGTH = {ram_len} }}
_estack = ORIGIN(RAM) + LENGTH(RAM);
SECTIONS {{
  .text : {{ KEEP(*(.vec)) *(.text*) *(.rodata*) . = ALIGN(4); }} > FLASH
  .ARM.exidx : {{ *(.ARM.exidx*) }} > FLASH
  _sidata = LOADADDR(.data);
  .data : {{ . = ALIGN(4); _sdata = .; *(.data*) . = ALIGN(4); _edata = .; }} > RAM AT > FLASH
  .bss : {{ . = ALIGN(4); _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; }} > RAM
}}
"""

CAL_N = 200_000


def available() -> bool:
    return bool(shutil.which(CC) and shutil.which(QEMU))


def model_size(q: dict, board: str) -> dict:
    """只有模型和推論程式（不含測試資料、開機碼）編出來的大小。"""
    with tempfile.TemporaryDirectory() as d:
        c, o = Path(d) / "vd.c", Path(d) / "vd.o"
        c.write_text(to_c(q), encoding="utf-8")
        subprocess.run([CC, *BOARDS[board][0], "-Os", "-c", str(c), "-o", str(o)], check=True, capture_output=True)
        out = subprocess.run(["arm-none-eabi-size", str(o)], check=True, capture_output=True, text=True).stdout
    text, data, bss = map(int, out.splitlines()[1].split()[:3])
    return {"flash_bytes": text + data, "static_ram_bytes": data + bss}


def run_board(q: dict, X: np.ndarray, board: str, opt: str = "-O2", repeat: int = REPEAT) -> dict:
    flags, machine, flash, ram, ram_len = BOARDS[board]
    xi = _q(X, q["s_x"]).astype(np.int8)
    src = (STARTUP + to_c(q) + f"#define N_X {len(xi)}\n#define REPEAT {repeat}\n#define CAL_N {CAL_N}u\n"
           + "static const int8_t XS[] = {" + ",".join(map(str, xi.ravel().tolist())) + "};\n" + MAIN)
    with tempfile.TemporaryDirectory() as d:
        c, ld, elf = Path(d) / "fw.c", Path(d) / "fw.ld", Path(d) / "fw.elf"
        c.write_text(src, encoding="utf-8")
        ld.write_text(LINK.format(flash=flash, ram=ram, ram_len=ram_len), encoding="utf-8")
        subprocess.run([CC, *flags, opt, "-ffreestanding", "-fno-tree-loop-distribute-patterns", "-nostartfiles",
                        "-T", str(ld), str(c), "-o", str(elf), "-lgcc"], check=True, capture_output=True, text=True)
        # -icount shift=0：每個指令推進 1 ns 虛擬時間，SysTick 就能換算成指令數，而且每次都一樣
        r = subprocess.run([QEMU, "-M", machine, "-nographic", "-monitor", "none", "-serial", "none",
                            "-semihosting-config", "enable=on,target=native", "-icount", "shift=0",
                            "-kernel", str(elf)], capture_output=True, text=True, timeout=120)
    lines = (r.stdout + r.stderr).split("\n")
    stat = {m.group(1): int(m.group(2)) for ln in lines if (m := re.fullmatch(r"([STC]) (-?\d+)", ln.strip()))}
    got = [int(ln) for ln in lines if re.fullmatch(r"-?\d+", ln.strip())]
    if r.returncode or len(got) != len(xi) or set(stat) != {"S", "T", "C"} or stat["T"] < 0:
        raise RuntimeError(f"{board} 韌體沒有正常跑完（rc={r.returncode}, {len(got)}/{len(xi)} 筆, {stat}）：{lines[:3]}")
    instr_per_tick = 2 * CAL_N / stat["C"]
    expect = predict_int8(q, X)
    return {"board": board, "n": len(xi), "mismatch": int((np.array(got) * (q["s_x"] / OUT_FRAC) != expect).sum()),
            "instructions": stat["T"] * instr_per_tick / (len(xi) * repeat), "stack_bytes": stat["S"], **model_size(q, board)}


def train_global(data_dir: str, n_vd: int, rounds: int, seed: int, sigma: float = 1.1):
    """numpy 版聯邦訓練（FedAvg、record-level DP），設定和 mec_sim 的單層基準相同。"""
    from data import load_client_arrays
    from edge_numpy import dp_train
    from mec_sim import flat, init_params, unflat
    data = [load_client_arrays(data_dir, i, n_vd, 12, 0.8, 1, "tod", False) for i in range(n_vd)]
    g = init_params(data[0]["X_train"].shape[1], 32, np.random.default_rng([seed, 0]))
    w = np.array([len(d["y_train"]) for d in data], float)
    for rnd in range(1, rounds + 1):
        gv = flat(g)
        U = [flat(dp_train(dict(g), d["X_train"], d["y_train"], 1, 64, 0.2, sigma, 1.0,
                           np.random.default_rng([seed, pid, rnd]))[0]) - gv for pid, d in enumerate(data)]
        g = unflat(gv + np.average(U, axis=0, weights=w), g)
    return g, data


def _job(a):
    data_dir, n_vd, rounds, seed, n_mcu = a
    from edge_numpy import predict
    g, data = train_global(data_dir, n_vd, rounds, seed)
    q = quantize(g, np.concatenate([d["X_train"] for d in data[:4]]))
    e = {"f": [], "i": [], "n": []}
    for d in data:
        for k, p in (("f", predict(g, d["X_test"])), ("i", predict_int8(q, d["X_test"])), ("n", d["X_test"][:, -1])):
            e[k].append(np.abs(p - d["y_test"]) * d["std"])
    mae = {k: float(np.concatenate(v).mean()) for k, v in e.items()}
    # 每台 VD 都抽幾筆真實測試視窗，另加極端值，確認飽和時也一致
    rng = np.random.default_rng(seed)
    X = np.concatenate([d["X_test"][rng.choice(len(d["X_test"]), n_mcu // n_vd, replace=False)] for d in data]
                       + [np.full((1, 14), v) for v in (-50.0, 0.0, 50.0)])
    return [{"seed": seed, "mae_float32": mae["f"], "mae_int8": mae["i"], "naive": mae["n"], **run_board(q, X, b)}
            for b in BOARDS]


def main() -> int:
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--num-vd", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n", type=int, default=320, help="送進模擬器的真實測試視窗數")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not available():
        raise SystemExit(f"需要 {CC} 和 {QEMU}，見檔頭說明")
    with Pool(min(len(a.seeds), 4)) as pool:
        rows = sum(pool.map(_job, [(a.data_dir, a.num_vd, a.rounds, s, a.n) for s in a.seeds]), [])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("| seed | 晶片 | 逐位元不同 | 指令數／次 | flash | 堆疊 | MAE float32／int8 | naive |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seed']} | {r['board']} | {r['mismatch']}／{r['n']} | {r['instructions']:.0f} | {r['flash_bytes']} B "
              f"| {r['stack_bytes']} B | {r['mae_float32']:.4f}／{r['mae_int8']:.4f} | {r['naive']:.4f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
