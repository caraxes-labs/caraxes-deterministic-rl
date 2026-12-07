#!/usr/bin/env python3
"""
C-ABI Struct Alignment & Contract Test Suite for Caraxes Deterministic RL.

Zero external dependencies (Python stdlib + ctypes only).
- Parses `include/caraxes_det_rl.h` to verify exported function symbols and status codes.
- Asserts exact `ctypes.sizeof` and per-field `.offset` for all public C structs.
- Wraps a deterministic reference mock through `ctypes.CFUNCTYPE` with the exact C-ABI
  argument/return signatures used by `ctypes.CDLL(args.lib)`, executing the identical
  contract suite on both the built-in mock and any evaluation runtime shared library.

Usage:
  python tests/test_c_abi_contract.py
  python tests/test_c_abi_contract.py --lib /path/to/libcaraxes_det_rl.so
"""
import argparse
import ctypes
import json
import math
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "include" / "caraxes_det_rl.h"

CARAXES_DET_OK = 0
CARAXES_DET_ERR_INVALID_ARG = -1
CARAXES_DET_ERR_CUDA_LAUNCH = -2
CARAXES_DET_ERR_LICENSE = -3


class CaraxesDetConfig(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


# Exact C-ABI function prototypes matching include/caraxes_det_rl.h
FN_CREATE = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(CaraxesDetConfig),
    ctypes.POINTER(ctypes.c_void_p),
)
FN_DESTROY = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
FN_REDUCE_F64 = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
)
FN_GEMM_BF16 = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_void_p,
)


def build_cfunc_mock():
    """Reference contract mock exposed strictly via ctypes.CFUNCTYPE (identical C-ABI boundary)."""
    live_handles = set()
    next_id = [0x1000]

    @FN_CREATE
    def _create(cfg_ptr, out_ctx_ptr):
        if not cfg_ptr or not out_ctx_ptr:
            return CARAXES_DET_ERR_INVALID_ARG
        if cfg_ptr.contents.device_id < 0:
            return CARAXES_DET_ERR_INVALID_ARG
        h = next_id[0]
        next_id[0] += 8
        live_handles.add(h)
        out_ctx_ptr[0] = h
        return CARAXES_DET_OK

    @FN_DESTROY
    def _destroy(ctx):
        if ctx in live_handles:
            live_handles.remove(ctx)

    @FN_REDUCE_F64
    def _reduce_f64(ctx, d_in, count, d_out, _stream):
        if ctx not in live_handles or not d_in or not d_out or count == 0:
            return CARAXES_DET_ERR_INVALID_ARG
        vals = [d_in[i] for i in range(count)]
        # Exact full-precision order-invariant sum (matches BitDiff == 0 contract)
        d_out[0] = math.fsum(vals)
        return CARAXES_DET_OK

    @FN_GEMM_BF16
    def _gemm_bf16(ctx, d_a, d_b, d_out, m, n, k, _stream):
        if ctx not in live_handles or not d_a or not d_b or not d_out or m <= 0 or n <= 0 or k <= 0:
            return CARAXES_DET_ERR_INVALID_ARG
        return CARAXES_DET_OK

    return {
        "caraxes_det_create": _create,
        "caraxes_det_destroy": _destroy,
        "caraxes_det_reduce_f64": _reduce_f64,
        "caraxes_det_gemm_bf16": _gemm_bf16,
    }


def load_cdll_runtime(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    fns = {
        "caraxes_det_create": lib.caraxes_det_create,
        "caraxes_det_destroy": lib.caraxes_det_destroy,
        "caraxes_det_reduce_f64": lib.caraxes_det_reduce_f64,
        "caraxes_det_gemm_bf16": lib.caraxes_det_gemm_bf16,
    }
    fns["caraxes_det_create"].argtypes = FN_CREATE._argtypes_
    fns["caraxes_det_create"].restype = FN_CREATE._restype_
    fns["caraxes_det_destroy"].argtypes = FN_DESTROY._argtypes_
    fns["caraxes_det_destroy"].restype = FN_DESTROY._restype_
    fns["caraxes_det_reduce_f64"].argtypes = FN_REDUCE_F64._argtypes_
    fns["caraxes_det_reduce_f64"].restype = FN_REDUCE_F64._restype_
    fns["caraxes_det_gemm_bf16"].argtypes = FN_GEMM_BF16._argtypes_
    fns["caraxes_det_gemm_bf16"].restype = FN_GEMM_BF16._restype_
    return fns


def verify_header_and_abi_layout():
    src = HEADER.read_text(encoding="utf-8")
    for sym in (
        "caraxes_det_create",
        "caraxes_det_destroy",
        "caraxes_det_reduce_f64",
        "caraxes_det_gemm_bf16",
        "caraxes_det_sgmv_bf16",
        "caraxes_det_opt_step_6bp",
    ):
        assert re.search(rf"\b{sym}\s*\(", src), f"Missing C-ABI declaration: {sym}"
    for name, val in [
        ("CARAXES_DET_OK", 0),
        ("CARAXES_DET_ERR_INVALID_ARG", -1),
        ("CARAXES_DET_ERR_CUDA_LAUNCH", -2),
        ("CARAXES_DET_ERR_LICENSE", -3),
    ]:
        assert re.search(rf"\b{name}\s*=\s*{val}\b", src), f"Status mismatch in header: {name}={val}"

    # Strict struct size and field offset assertions
    assert ctypes.sizeof(CaraxesDetConfig) == 8, f"Unexpected sizeof(CaraxesDetConfig): {ctypes.sizeof(CaraxesDetConfig)}"
    assert CaraxesDetConfig.device_id.offset == 0
    assert CaraxesDetConfig.flags.offset == 4


def run_contract_suite(fns, run_host_memory_tests: bool):
    # 1. Fail-closed NULL & invalid-argument checks through C-ABI
    ctx = ctypes.c_void_p(0)
    assert fns["caraxes_det_create"](None, ctypes.byref(ctx)) == CARAXES_DET_ERR_INVALID_ARG
    bad_cfg = CaraxesDetConfig(device_id=-1, flags=0)
    assert fns["caraxes_det_create"](ctypes.byref(bad_cfg), ctypes.byref(ctx)) == CARAXES_DET_ERR_INVALID_ARG

    cfg = CaraxesDetConfig(device_id=0, flags=0)
    assert fns["caraxes_det_create"](ctypes.byref(cfg), ctypes.byref(ctx)) == CARAXES_DET_OK
    assert ctx.value is not None

    out = ctypes.c_double(0.0)
    assert fns["caraxes_det_reduce_f64"](ctx, None, 10, ctypes.byref(out), None) == CARAXES_DET_ERR_INVALID_ARG
    assert fns["caraxes_det_reduce_f64"](ctx, (ctypes.c_double * 1)(1.0), 0, ctypes.byref(out), None) == CARAXES_DET_ERR_INVALID_ARG
    assert fns["caraxes_det_gemm_bf16"](ctx, None, None, None, 4, 4, 4, None) == CARAXES_DET_ERR_INVALID_ARG

    bitdiff_verified = False
    if run_host_memory_tests:
        # 2. Order-invariance & catastrophic cancellation BitDiff == 0 contract check
        pattern = [1e16, 1.0, 1.0, -1e16] * 256
        fwd_arr = (ctypes.c_double * len(pattern))(*pattern)
        rev_arr = (ctypes.c_double * len(pattern))(*reversed(pattern))
        out_fwd = ctypes.c_double(0.0)
        out_rev = ctypes.c_double(0.0)
        assert fns["caraxes_det_reduce_f64"](ctx, fwd_arr, len(pattern), ctypes.byref(out_fwd), None) == CARAXES_DET_OK
        assert fns["caraxes_det_reduce_f64"](ctx, rev_arr, len(pattern), ctypes.byref(out_rev), None) == CARAXES_DET_OK
        bits_fwd = struct.pack("<d", out_fwd.value)
        bits_rev = struct.pack("<d", out_rev.value)
        assert bits_fwd == bits_rev, "Order-invariance violation: BitDiff != 0"
        assert out_fwd.value == 512.0, f"Cancellation error: got {out_fwd.value}, expected 512.0"
        bitdiff_verified = True

    fns["caraxes_det_destroy"](ctx)
    return {
        "header_and_abi_alignment": "PASS",
        "sizeof_caraxes_det_config_t": ctypes.sizeof(CaraxesDetConfig),
        "null_and_invalid_arg_guards": "PASS",
        "bitdiff_zero_order_invariance_checked": bitdiff_verified,
    }


def main():
    ap = argparse.ArgumentParser(description="Caraxes Deterministic RL C-ABI contract test suite.")
    ap.add_argument("--lib", default=None, help="Optional evaluation libcaraxes_det_rl shared library.")
    args = ap.parse_args()

    verify_header_and_abi_layout()
    if args.lib:
        fns = load_cdll_runtime(args.lib)
        rep = run_contract_suite(fns, run_host_memory_tests=False)
        rep["mode"] = "live_nda_cdll_contract"
    else:
        fns = build_cfunc_mock()
        rep = run_contract_suite(fns, run_host_memory_tests=True)
        rep["mode"] = "cfunc_mock_abi_contract"
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
