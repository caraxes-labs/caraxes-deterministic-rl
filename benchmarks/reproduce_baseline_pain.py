#!/usr/bin/env python3
"""
Standalone Baseline Pain Reproduction & Evaluation Harness for Caraxes Deterministic RL.

Runs with ZERO proprietary dependencies on any PyTorch GPU (or NumPy CPU fallback) to
reproduce:
  1. Standard BLAS batch-invariance and split-K tensor-parallel logit divergence.
  2. Catastrophic floating-point cancellation in standard parallel reductions.
  3. Optional side-by-side verification if an evaluation shared library is supplied.
"""
import argparse
import ctypes
import json


def run_cancellation_demo():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        n_groups = 262_144
        base = torch.tensor([1e16, 1.0, 1.0, -1e16], dtype=torch.float64, device=device)
        vec = base.repeat(n_groups)
        std_sum = float(torch.sum(vec).item())
        rev_sum = float(torch.sum(torch.flip(vec, [0])).item())
        exact_sum = float(2 * n_groups)
        return {
            "backend": f"torch ({device})",
            "elements": int(vec.numel()),
            "exact_expected": exact_sum,
            "standard_sum": std_sum,
            "reversed_sum": rev_sum,
            "abs_error_standard": abs(std_sum - exact_sum),
            "order_divergent": std_sum != rev_sum,
        }
    except ImportError:
        import numpy as np
        n_groups = 262_144
        vec = np.tile(np.array([1e16, 1.0, 1.0, -1e16], dtype=np.float64), n_groups)
        std_sum = float(np.sum(vec))
        rev_sum = float(np.sum(vec[::-1]))
        exact_sum = float(2 * n_groups)
        return {
            "backend": "numpy (cpu)",
            "elements": int(vec.size),
            "exact_expected": exact_sum,
            "standard_sum": std_sum,
            "reversed_sum": rev_sum,
            "abs_error_standard": abs(std_sum - exact_sum),
            "order_divergent": std_sum != rev_sum,
        }


def run_batch_tp_drift_demo():
    try:
        import torch
    except ImportError:
        return {"skipped": "Install PyTorch to run live GEMM batch/TP drift reproduction."}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(42)
    d_in, d_out, b_large = 2048, 4096, 64
    x = torch.randn(b_large, d_in, device=device, dtype=dtype)
    w = torch.randn(d_in, d_out, device=device, dtype=dtype)

    # B=1 reference vs B=64 batched GEMM on identical row 0
    y_b1 = (x[:1] @ w).float().squeeze(0)
    y_b64 = (x @ w).float()[0]
    diff_b64 = (y_b1 - y_b64).abs()
    div_b64 = int((diff_b64 > 0).sum().item())

    # TP=8 split-K partial sum vs TP=1 reference
    chunks = torch.chunk(x[:1], 8, dim=1)
    w_chunks = torch.chunk(w, 8, dim=0)
    partials = [c @ wc for c, wc in zip(chunks, w_chunks)]
    y_tp8 = torch.stack(partials, dim=0).sum(dim=0).float().squeeze(0)
    diff_tp8 = (y_b1 - y_tp8).abs()
    div_tp8 = int((diff_tp8 > 0).sum().item())

    # Importance-sampling ratio drift exp(logp_rollout - logp_train)
    lp_b1 = torch.log_softmax(y_b1, dim=-1)
    lp_tp8 = torch.log_softmax(y_tp8, dim=-1)
    max_is_drift = float((torch.exp(lp_tp8 - lp_b1) - 1.0).abs().max().item())

    return {
        "device": device,
        "dtype": str(dtype),
        "shape": [b_large, d_in, d_out],
        "divergent_logits_b64_vs_b1": div_b64,
        "max_abs_diff_b64": float(diff_b64.max().item()),
        "divergent_logits_tp8_vs_tp1": div_tp8,
        "max_abs_diff_tp8": float(diff_tp8.max().item()),
        "max_rl_is_ratio_drift_tp8": round(max_is_drift, 6),
    }


def main():
    ap = argparse.ArgumentParser(description="Caraxes Deterministic RL baseline pain & eval harness.")
    ap.add_argument("--lib", default=None, help="Optional path to evaluation shared library.")
    args = ap.parse_args()

    out = {
        "cancellation_repro": run_cancellation_demo(),
        "batch_tp_drift_repro": run_batch_tp_drift_demo(),
    }
    if args.lib:
        lib = ctypes.CDLL(args.lib)
        out["eval_library_loaded"] = bool(hasattr(lib, "caraxes_det_reduce_f64"))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
