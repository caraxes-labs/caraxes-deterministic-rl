#!/usr/bin/env python3
"""
C-ABI Header & Struct Layout Verification for Caraxes Deterministic RL.

Without `--lib`: verifies ONLY C-ABI header declarations, status codes, and 64-bit
`ctypes.sizeof` / field offsets (`caraxes_det_config_t`). No GPU runtime logic is mocked
in Python. Pass `--lib /path/to/libcaraxes_det_rl.so` to execute live C-ABI contract
checks against a compiled evaluation shared library.
"""
import argparse
import ctypes
import json
import re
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


def verify_header_and_abi_layout() -> dict:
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

    assert ctypes.sizeof(CaraxesDetConfig) == 8
    assert CaraxesDetConfig.device_id.offset == 0
    assert CaraxesDetConfig.flags.offset == 4
    return {
        "header_symbols": "PASS",
        "sizeof_caraxes_det_config_t": ctypes.sizeof(CaraxesDetConfig),
    }


def run_live_cdll_checks(lib_path: str) -> dict:
    lib = ctypes.CDLL(lib_path)
    lib.caraxes_det_create.argtypes = [ctypes.POINTER(CaraxesDetConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.caraxes_det_create.restype = ctypes.c_int32
    lib.caraxes_det_destroy.argtypes = [ctypes.c_void_p]
    lib.caraxes_det_destroy.restype = None
    lib.caraxes_det_reduce_f64.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double), ctypes.c_void_p,
    ]
    lib.caraxes_det_reduce_f64.restype = ctypes.c_int32
    lib.caraxes_det_gemm_bf16.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.caraxes_det_gemm_bf16.restype = ctypes.c_int32

    ctx = ctypes.c_void_p(0)
    assert lib.caraxes_det_create(None, ctypes.byref(ctx)) == CARAXES_DET_ERR_INVALID_ARG
    bad_cfg = CaraxesDetConfig(device_id=-1, flags=0)
    assert lib.caraxes_det_create(ctypes.byref(bad_cfg), ctypes.byref(ctx)) == CARAXES_DET_ERR_INVALID_ARG

    cfg = CaraxesDetConfig(device_id=0, flags=0)
    assert lib.caraxes_det_create(ctypes.byref(cfg), ctypes.byref(ctx)) == CARAXES_DET_OK
    out = ctypes.c_double(0.0)
    assert lib.caraxes_det_reduce_f64(ctx, None, 10, ctypes.byref(out), None) == CARAXES_DET_ERR_INVALID_ARG
    assert lib.caraxes_det_gemm_bf16(ctx, None, None, None, 4, 4, 4, None) == CARAXES_DET_ERR_INVALID_ARG
    lib.caraxes_det_destroy(ctx)
    return {"live_cdll_null_and_bounds_guards": "PASS"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Caraxes Deterministic RL C-ABI header & live library checker.")
    ap.add_argument("--lib", default="", help="Path to compiled evaluation libcaraxes_det_rl.so")
    args = ap.parse_args()

    rep = verify_header_and_abi_layout()
    if args.lib:
        rep.update(run_live_cdll_checks(args.lib))
        rep["mode"] = "live_cdll_contract"
    else:
        rep["mode"] = "header_and_abi_layout_only"
        rep["note"] = (
            "No deterministic kernels are mocked in Python. Compile reference/batch_invariant_rmsnorm.cu "
            "for live GPU BitDiff==0 testing, or pass --lib <compiled_binary> for full runtime verification."
        )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
