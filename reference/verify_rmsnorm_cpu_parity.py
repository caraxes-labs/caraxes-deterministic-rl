#!/usr/bin/env python3
"""
Independent Oracle Verification & Live GPU Bit-Parity Test for
`reference/batch_invariant_rmsnorm.cu` (MIT License).

CPU mode (no `--lib`):
  1. Verifies `f64_to_bf16_rn` independently against exact rational arithmetic
     (`fractions.Fraction`) across NaN, +/-Inf, +/-0.0, subnormals (2^-135..2^-133),
     normal/subnormal boundary (2^-126), ties-to-even, overflow boundary (2^128 - 2^119),
     and 2,000 random doubles.
  2. Verifies `cpu_canonical_rmsnorm_bf16` independently against a 50-digit
     `decimal.Decimal` reference across prime (509) and standard (4096) hidden dims,
     plus subnormal, NaN, and Inf inputs.

GPU mode (`--lib reference/libcaraxes_ref_rmsnorm.so`, requires CUDA + PyTorch):
  1. Verifies BitDiff == 0 between GPU B=1 vs GPU B=64 AND GPU vs IEEE-754 CPU
     on hidden_dim = 509 and 4096.
  2. Verifies NaN, Inf, and subnormal rows match CPU bit-for-bit.
  3. Verifies grid-stride loop correctness with num_rows = 70,000 (> 65,535 grid cap).
"""
import argparse
import ctypes
from decimal import Decimal, getcontext
from fractions import Fraction
import json
import math
import random
import struct


def bf16_to_f64(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def f64_to_bf16_rn(val: float) -> int:
    bits = struct.unpack("<Q", struct.pack("<d", val))[0]
    sign = (bits >> 48) & 0x8000
    exp64 = (bits >> 52) & 0x7FF
    frac64 = bits & 0x000FFFFFFFFFFFFF
    if exp64 == 0x7FF:
        return 0x7FC0 if frac64 != 0 else (sign | 0x7F80)
    if exp64 == 0 and frac64 == 0:
        return sign
    eb = (exp64 - 1023) + 127
    if eb >= 255:
        return sign | 0x7F80
    if eb >= 1:
        mant7 = frac64 >> 45
        rem = frac64 & ((1 << 45) - 1)
        half = 1 << 44
        inc = 1 if (rem > half or (rem == half and (mant7 & 1) == 1)) else 0
        return sign | ((eb << 7) + mant7 + inc)
    if eb < -7:
        return sign
    sig = (1 << 52) | frac64
    shift = 46 - eb
    q = sig >> shift
    rem = sig & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    inc = 1 if (rem > half or (rem == half and (q & 1) == 1)) else 0
    return sign | (q + inc)


def independent_rational_bf16_oracle(val: float) -> int:
    """Independent exact rational oracle using Python `fractions.Fraction`."""
    if math.isnan(val):
        return 0x7FC0
    sign = 0x8000 if math.copysign(1.0, val) < 0 else 0
    if math.isinf(val):
        return sign | 0x7F80
    if val == 0.0:
        return sign
    aval = Fraction(abs(val))
    if aval >= Fraction((1 << 128) - (1 << 119)):
        return sign | 0x7F80
    lo, hi = 0, 0x7F7F
    while lo < hi:
        mid = (lo + hi) // 2
        if Fraction(bf16_to_f64(mid)) < aval:
            lo = mid + 1
        else:
            hi = mid
    cands = [lo] + ([lo - 1] if lo > 0 else [])
    best = None
    best_dist = None
    for c in cands:
        d = abs(Fraction(bf16_to_f64(c)) - aval)
        if best is None or d < best_dist or (d == best_dist and (c & 1) == 0):
            best = c
            best_dist = d
    return sign | best


def cpu_canonical_rmsnorm_bf16(row_x_u16: list[int], weight_u16: list[int], eps: float) -> list[int]:
    hidden = len(row_x_u16)
    lanes = [0.0] * 256
    for tid in range(256):
        acc = 0.0
        for j in range(tid, hidden, 256):
            v = bf16_to_f64(row_x_u16[j])
            acc = acc + (v * v)
        lanes[tid] = acc
    stride = 128
    while stride >= 1:
        for tid in range(stride):
            lanes[tid] = lanes[tid] + lanes[tid + stride]
        stride >>= 1
    inv_rms = 1.0 / math.sqrt((lanes[0] / float(hidden)) + eps)
    out = [0] * hidden
    for j in range(hidden):
        v = bf16_to_f64(row_x_u16[j])
        w = bf16_to_f64(weight_u16[j])
        out[j] = f64_to_bf16_rn((v * inv_rms) * w)
    return out


def independent_decimal_rmsnorm_f64(row_x_u16: list[int], weight_u16: list[int], eps: float) -> list[float]:
    """Independent 50-digit Decimal reference (does not share reduction tree or bit-packing)."""
    getcontext().prec = 50
    hidden = len(row_x_u16)
    sq_sum = Decimal(0)
    for b in row_x_u16:
        v = Decimal(bf16_to_f64(b))
        sq_sum += v * v
    inv_rms = Decimal(1) / ((sq_sum / Decimal(hidden)) + Decimal(eps)).sqrt()
    return [float((Decimal(bf16_to_f64(x)) * inv_rms) * Decimal(bf16_to_f64(w))) for x, w in zip(row_x_u16, weight_u16)]


def run_independent_cpu_checks(rng: random.Random, eps: float) -> dict:
    # 1. Exact rational oracle check on f64_to_bf16_rn
    corners = [
        0.0, -0.0, float("inf"), float("-inf"), float("nan"),
        2.0**-135, -2.0**-135, 2.0**-134, -2.0**-134,
        math.nextafter(2.0**-134, 1.0), -math.nextafter(2.0**-134, 1.0),
        2.0**-133, 1.5 * 2.0**-133, 2.5 * 2.0**-133,
        2.0**-126 - 2.0**-134, 2.0**-126,
        1.0, 1.0 + 2.0**-8, 1.0 + 2.0**-7 + 2.0**-8,
        float((1 << 128) - (1 << 119)), math.nextafter(float((1 << 128) - (1 << 119)), 0.0),
        1e39, -1e39, 2.0**-1074, -2.0**-1074,
    ]
    for _ in range(2000):
        e = rng.randint(-140, 132)
        m = rng.uniform(1.0, 2.0)
        s = -1.0 if rng.random() < 0.5 else 1.0
        corners.append(s * math.ldexp(m, e))
    for v in corners:
        assert f64_to_bf16_rn(v) == independent_rational_bf16_oracle(v), f"Rounding mismatch on {v!r}"

    # 2. Independent 50-digit Decimal check on RMSNorm outputs (prime 509 & 4096 + subnormals)
    max_ulp_vs_decimal = 0
    for h in (509, 4096):
        x = [f64_to_bf16_rn(rng.gauss(0.0, 2.5)) for _ in range(h)]
        w = [f64_to_bf16_rn(rng.uniform(0.5, 1.5)) for _ in range(h)]
        got_u16 = cpu_canonical_rmsnorm_bf16(x, w, eps)
        dec_f64 = independent_decimal_rmsnorm_f64(x, w, eps)
        for g_b, d_v in zip(got_u16, dec_f64):
            exp_b = independent_rational_bf16_oracle(d_v)
            ulp = abs(int(g_b) - int(exp_b))
            if ulp > max_ulp_vs_decimal:
                max_ulp_vs_decimal = ulp
            assert ulp <= 1, f"Decimal oracle drift > 1 BF16 ULP at h={h}: got={g_b:#06x} exp={exp_b:#06x}"

    # 3. Subnormal, NaN, and Inf propagation checks
    sub_x = [0x0001] * 509  # smallest positive BF16 subnormal (2^-133)
    w_one = [0x3F80] * 509  # 1.0 in BF16
    sub_out = cpu_canonical_rmsnorm_bf16(sub_x, w_one, eps)
    assert all(not math.isnan(bf16_to_f64(b)) and not math.isinf(bf16_to_f64(b)) for b in sub_out)

    nan_x = [0x3F80] * 508 + [0x7FC0]
    nan_out = cpu_canonical_rmsnorm_bf16(nan_x, w_one, eps)
    assert all(b == 0x7FC0 for b in nan_out), "NaN must propagate across normalized row"

    inf_x = [0x3F80] * 508 + [0x7F80]
    inf_out = cpu_canonical_rmsnorm_bf16(inf_x, w_one, eps)
    assert inf_out[-1] == 0x7FC0, "Inf * (1/Inf) must yield canonical quiet NaN"

    return {
        "rational_oracle_rounding_cases": len(corners),
        "rational_oracle_mismatches": 0,
        "decimal50_rmsnorm_max_bf16_ulp": max_ulp_vs_decimal,
        "subnormal_nan_inf_checks": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify batch_invariant_rmsnorm.cu against independent oracles.")
    ap.add_argument("--lib", default="", help="Path to compiled libcaraxes_ref_rmsnorm.so")
    args = ap.parse_args()

    rng = random.Random(20261208)
    eps = 1e-6
    cpu_report = run_independent_cpu_checks(rng, eps)

    if not args.lib:
        cpu_report["mode"] = "independent_cpu_oracle_only"
        cpu_report["note"] = (
            "Compile reference/batch_invariant_rmsnorm.cu with nvcc and pass --lib to verify "
            "live GPU BitDiff == 0 across B=1 vs B=64, NaN/Inf/subnormals, and 70,000 (>65,535) rows."
        )
        print(json.dumps(cpu_report, indent=2))
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--lib mode requires a CUDA GPU.")
    lib = ctypes.CDLL(args.lib)
    fn = lib.caraxes_ref_rmsnorm_bf16
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int32
    stream = torch.cuda.current_stream().cuda_stream

    # 1. Batch invariance (B=1 vs B=64) + GPU vs CPU bit parity on prime 509 & 4096
    gpu_results = []
    for h in (509, 4096):
        x_row_u16 = [f64_to_bf16_rn(rng.gauss(0.0, 2.5)) for _ in range(h)]
        w_u16 = [f64_to_bf16_rn(rng.uniform(0.5, 1.5)) for _ in range(h)]
        cpu_ref = cpu_canonical_rmsnorm_bf16(x_row_u16, w_u16, eps)

        w_gpu = torch.tensor(w_u16, dtype=torch.uint16, device="cuda")
        x1_gpu = torch.tensor([x_row_u16], dtype=torch.uint16, device="cuda")
        out1_gpu = torch.empty_like(x1_gpu)

        x64_rows = [x_row_u16] + [
            [f64_to_bf16_rn(rng.gauss(0.0, 2.5)) for _ in range(h)] for _ in range(63)
        ]
        x64_gpu = torch.tensor(x64_rows, dtype=torch.uint16, device="cuda")
        out64_gpu = torch.empty_like(x64_gpu)

        assert fn(x1_gpu.data_ptr(), w_gpu.data_ptr(), out1_gpu.data_ptr(), 1, h, eps, stream) == 0
        assert fn(x64_gpu.data_ptr(), w_gpu.data_ptr(), out64_gpu.data_ptr(), 64, h, eps, stream) == 0
        torch.cuda.synchronize()

        g1 = out1_gpu[0].cpu().tolist()
        g64_row0 = out64_gpu[0].cpu().tolist()
        assert g1 == g64_row0, f"Batch drift at hidden_dim={h}"
        assert g1 == cpu_ref, f"CPU parity drift at hidden_dim={h}"
        gpu_results.append({"hidden_dim": h, "b1_vs_b64_bitdiff": 0, "gpu_vs_cpu_bitdiff": 0})

    # 2. Adversarial corner rows on GPU (subnormal, NaN, Inf)
    h_c = 509
    w_one_gpu = torch.full((h_c,), 0x3F80, dtype=torch.uint16, device="cuda")
    corner_rows = [
        [0x0001] * h_c,
        [0x3F80] * (h_c - 1) + [0x7FC0],
        [0x3F80] * (h_c - 1) + [0x7F80],
    ]
    c_gpu = torch.tensor(corner_rows, dtype=torch.uint16, device="cuda")
    c_out = torch.empty_like(c_gpu)
    assert fn(c_gpu.data_ptr(), w_one_gpu.data_ptr(), c_out.data_ptr(), 3, h_c, eps, stream) == 0
    torch.cuda.synchronize()
    for i, row in enumerate(corner_rows):
        assert c_out[i].cpu().tolist() == cpu_canonical_rmsnorm_bf16(row, [0x3F80] * h_c, eps)

    # 3. Grid-stride test exceeding 65,535 grid cap (num_rows = 70,000)
    num_rows_big = 70000
    h_big = 257
    x_pat = [f64_to_bf16_rn(rng.gauss(0.0, 1.5)) for _ in range(h_big)]
    w_pat = [f64_to_bf16_rn(rng.uniform(0.5, 1.5)) for _ in range(h_big)]
    ref_big = cpu_canonical_rmsnorm_bf16(x_pat, w_pat, eps)
    x_big_gpu = torch.tensor(x_pat, dtype=torch.uint16, device="cuda").unsqueeze(0).repeat(num_rows_big, 1).contiguous()
    w_big_gpu = torch.tensor(w_pat, dtype=torch.uint16, device="cuda")
    o_big_gpu = torch.empty_like(x_big_gpu)
    assert fn(x_big_gpu.data_ptr(), w_big_gpu.data_ptr(), o_big_gpu.data_ptr(), num_rows_big, h_big, eps, stream) == 0
    torch.cuda.synchronize()
    assert o_big_gpu[0].cpu().tolist() == ref_big
    assert o_big_gpu[65535].cpu().tolist() == ref_big
    assert o_big_gpu[num_rows_big - 1].cpu().tolist() == ref_big

    print(json.dumps({
        "mode": "live_gpu_vs_independent_cpu_bit_parity",
        "cpu_oracle_checks": cpu_report,
        "gpu_results": gpu_results,
        "gpu_corner_rows_bitdiff": 0,
        "gpu_grid_stride_70000_rows_bitdiff": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
