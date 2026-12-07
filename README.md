# Caraxes Deterministic RL

**Bitwise-deterministic GPU execution for RLVR / GRPO rollouts, zero-copy `Trainer <-> Rollout` (`KL === 0.0`), cross-generation `0-ULP` `NVFP4`, MoE Top-8 router stabilization (`0.00%` vs `38.48%` flips), multi-LoRA SGMV, and [`6.03125 B/p` lossless-master fine-tuning](https://github.com/caraxes-labs/caraxes-exact-optim) (`BitDiff = 0` across `B = 1..64` and `TP = 1..8`).**

![Caraxes Deterministic RL Benchmark](charts/deterministic_rl_benchmark.png)

## Why Frontier RL & MoE Teams Care

In reinforcement learning (GRPO / PPO / RLVR), rollout generation and policy-gradient training run under different batch sizes (`B = 1` vs `B = 64`) and tensor-parallel sharding (`TP = 1` vs `TP = 8`). Standard non-deterministic `cuBLAS` reductions introduce silent logit drift that corrupts importance-sampling (IS) ratios, triggers **`38.48%` Top-8 expert routing flips** from a single 1-ULP rounding difference, and forces off-policy KL workarounds.

> **Architectural Placement (Zero TensorCore FLOP Penalty):** Dense `BF16/FP8` GEMMs remain 100% on native Tensor Cores (disabling small-`M` SIMT GEMV fallbacks by padding `B=1` into the exact same fixed MMA K-atom & sequential mainloop schedule, with single-CTA deterministic epilogues on datacenter Blackwell). Caraxes exact GPU accumulation sits strictly at the **reduction boundary** (Split-K epilogue, TP AllReduce, LM-head logits, Softmax/KL/advantage, grad-norm) where data volume is `100x-500x` smaller, targeting `<= 2.5%` E2E step overhead.

## 1. Real Multi-Step LLM & MoE/RLVR Benchmarks First (`B16`/`B26` & Signed Blackwell Receipts)

Every metric below is pinned to its exact hardware and model testbed (see [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)):

| Benchmark & Exact Testbed | Standard Baseline | Caraxes Runtime | Verification |
| :--- | :--- | :--- | :--- |
| **Real `Qwen/Qwen2.5-7B` Logit Determinism** (`RTX PRO 6000`) | `cuBLAS` B=64: **`1,014`** divergent<br>`cuBLAS` TP=2/4/8: **`1,721 - 1,780` divergent** | **`0` divergent logits** across `B=1..64` & `TP=1..8` | `BitDiff = 0` on real 7B weights |
| **Real `Qwen/Qwen2.5-14B` & `7B` Full-Param Fine-Tuning** (`1x 94.97 GiB`, see [`caraxes-exact-optim`](https://github.com/caraxes-labs/caraxes-exact-optim)) | `PyTorch BF16` 14B: **OOM**<br>`bitsandbytes` 14B: `1,024.9 tok/s` (`5.04%` alive @ `LR=5e-6`)<br>`FlashOptim` (24-bit def.) 14B: `1,428.5 tok/s` (`84.61%` alive @ `LR=5e-6`) | **[`caraxes-exact-optim` (`6.03125 B/p`)](https://github.com/caraxes-labs/caraxes-exact-optim)**: **`87.63 GiB`**, **`1,239.6 tok/s` (`+21.0%` vs `bnb`)**, **`99.98%` alive** on 7B @ `LR=5e-6` | Live 1,000-step `kappa=10,000`: **`rel_l2 = 2.86e-5`** (`3.331 ms / 256M`); **`0` Inf** @ `\|g\|=1e25` |
| **Zero-Copy `Trainer <-> Rollout` Arena** (`Qwen/Qwen3-0.6B` 28L GRPO + live `A100`) | Split-process FP8 rollout: `mean_KL = 0.0138` (`11.76%` top-1 flips), `1.19 GB` dup | **`310/310` `data_ptr` invariant**, `0 B` dup, `0.000 ms` sync, **`KL === 0.0`** | `0 / 512` GRPO action bitdiffs |
| **MoE Top-8 Router 1-ULP Stabilization** (`B=64, E=64, Top-8`) | Naive BF16 1-ULP rounding: **`38.48%` Top-8 expert flips** | **`0.00%` expert routing flips** | `0` weight bitdiffs |
| **Cross-Gen `0-ULP` `NVFP4` Accumulation** (`Ampere === Blackwell`) | Naive FP32 block accum: **`500 / 500` (`100%`)** `K=4,096` drifts | **`0 / 65,536`** exhaustive `(E2M1 x E4M3)` bitdiffs; **`0 / 500`** `K=4,096` drifts | Bit-exact across `sm_80/86/89/90` & `sm_120` |

## 2. Kernel-Level Blackwell Microbenchmarks

| Kernel Benchmark & Exact Testbed | Standard Baseline | Caraxes Runtime | Verification |
| :--- | :--- | :--- | :--- |
| **RL Policy Logit Drift** (`Qwen/Qwen4-35B-A3B-FP8`, 65,536 logits) | `cuBLAS` B=64: `22,430` div (`11.37%` IS)<br>`cuBLAS` TP=8: **`35,256` div (`21.42%` IS, `3,499` rank flips)** | **`0` divergent logits**, **`0.0%` IS drift**, `0` rank flips | `BitDiff = 0` across `B=1..64`, `TP=1..8` |
| **Exact `float64` Reduction Throughput** (`2.0 GiB` buffer, `1,597 GB/s` GDDR7) | `torch.sum`: `1,458.7 GB/s` (non-deterministic; fails cancel -> `0.0`) | **`1,043.8 GB/s` (`1.04 TB/s`, `65.4%` GDDR7, `2.057 ms`)** | `0` ULP, `BitDiff = 0`; exact `33,554,432.0` on adversarial cancel |
| **Deterministic Multi-LoRA SGMV** (batched adapters, 3 Blackwell runs) | `2.934 - 2.968 ms` | **`0.1543 - 0.1561 ms` (`18.80x - 19.17x` speedup)** | `BitDiff = 0` (`B=1 === B=32`); FP8 `dX` prime `67x513x509` `rel_err = 2.9e-7` |

## Reproduce the Baseline Problem on Your Own GPU (10 Seconds)

```bash
python benchmarks/reproduce_baseline_pain.py

# Verify C-ABI struct alignment (sizeof + field offsets) and contract guards (pure Python ctypes):
python tests/test_c_abi_contract.py
```

## Public Evaluation Interface & Signed Receipt Provenance

- C-ABI GPU interface header: [`include/caraxes_det_rl.h`](include/caraxes_det_rl.h)
- C-ABI alignment & `CFUNCTYPE` contract test suite: [`tests/test_c_abi_contract.py`](tests/test_c_abi_contract.py)
- Sanitized Blackwell telemetry receipt: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)
- Full 64-char SHA-256 anchors of raw signed Blackwell JSON logs (provided unredacted in the evaluation data room):
  - Real `Qwen2.5-7B`/`14B` run: `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`
  - Unified multi-module Blackwell suite: `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`
  - Live 1,000-step optimizer & DVFS run: `54c8da5db25d3ecb8174dd138c28ae951228f0ac21611265f4d04b522f42f37d`

## Cluster Pilot & Security Audit Model

Proprietary CUDA core. For cluster pilots, **source-available CUDA audit and reproducible builds inside your security perimeter** are supported alongside full Lean 4 / Z3 scripts. Contact `caraxeslabs@protonmail.com` to evaluate compiled reduction-boundary determinism and zero-copy RLVR execution directly on your cluster.

## Formal Verification (Module Scope)

This module is covered by **1 dedicated Lean 4 theorem** and **1 dedicated Z3 scope** *(disjoint module slice of the 45-theorem Lean 4.36.0 / 22-scope Z3 5.5.0 Caraxes core suite; `0 sorry`, `0 axiom`, `0 admit`, `0 native_decide`, `0` warnings; Z3 scope checked with both `sat` preconditions and `unsat` safety negation)*:

| Verified Black-Box Invariant | Formal Engine | Explicit Boundary Assumptions |
| :--- | :--- | :--- |
| **Exact deterministic signed rounding identity** | Lean 4.36.0 (1 theorem) + Z3 5.5.0 (1 scope) | Finite numeric inputs (non-NaN, non-Inf) |

## License

Proprietary evaluation materials. See [`LICENSE`](LICENSE).
