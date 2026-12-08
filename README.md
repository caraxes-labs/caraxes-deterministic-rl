# Caraxes Deterministic RL

Bitwise-deterministic GPU execution for RLVR / GRPO rollouts, partitioned `TP=1..8` invariance, cross-generation `0-ULP` `NVFP4`, MoE Top-8 router stabilization (`0.00%` vs `38.48%` flips), and deterministic multi-LoRA SGMV (`BitDiff = 0` across `B = 1..64`).

![Caraxes Deterministic RL Benchmark](charts/deterministic_rl_benchmark.png)

## Context & Direct Comparison with 2025-2026 Deterministic Stacks

In reinforcement learning (GRPO / PPO / RLVR), rollout generation and policy-gradient training run under different batch sizes (`B = 1` vs `B = 64`) and tensor-parallel sharding (`TP = 1` vs `TP = 8`). Non-deterministic `cuBLAS` reductions introduce silent logit drift that alters importance-sampling (IS) ratios and can trigger `38.48%` Top-8 MoE routing flips from a single 1-ULP rounding difference.

Open and published deterministic inference systems address different slices of this stack:

| Stack / Paper | Mechanism & Published Scope | Published Overhead / Status |
| :--- | :--- | :--- |
| **Thinking Machines Lab (Sept 2025)** | Batch-invariant RMSNorm, attention, and matmul kernels | `61.5%` overhead in initial implementation (as measured by [SGLang team](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic)) |
| **[SGLang Deterministic](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic) + [TBIK (`arXiv:2511.17826`)](https://arxiv.org/abs/2511.17826)** | Batch-invariant backends; `TBIK` integrates tree-based invariant matmul kernels into **`vLLM`, `FSDP`, and `SGLang`** for multi-GPU `TP=1..N` parity | `34.35%` overhead reported in SGLang deterministic blog; `TBIK` eliminates `TP` mismatch across FSDP vs TP on real multi-GPU setups |
| **[vLLM (`VLLM_BATCH_INVARIANT=1`)](https://docs.vllm.ai/en/stable/features/batch_invariance/)** | Batch-invariant kernels across NVIDIA and **AMD Instinct** (intra-vendor) | `> 2x` latency overhead measured in [`BlockLock` (`arXiv:2611.06977`)](https://arxiv.org/abs/2611.06977) |
| **[BlockLock (`arXiv:2611.06977`)](https://arxiv.org/abs/2611.06977)** | Fixed batch geometry (`BlockLock-Rows` / `BlockLock-Pack`) avoiding full custom kernel rewrites | `5.4% - 6.9%` overhead on dense models |
| **[EigenAI (`arXiv:2602.00182`)](https://arxiv.org/pdf/2602.00182)** | Custom deterministic GEMM kernels and fixed-tree reductions | `~1.8%` latency overhead vs `cuBLAS` on H100; **cross-generation `A100` vs `H100` logits diverged by `~10^-7`** |
| **Caraxes Deterministic RL (Commercial Core + Open Ref)** | Fixed K-atom Tensor Core schedules + exact reduction-boundary accumulation, MoE Top-8 router lock, cross-gen `0-ULP` `NVFP4`, deterministic SGMV | **Design target: `<= 2.5%` E2E overhead (end-to-end `vLLM`/`SGLang` `tok/s` comparison pending).** Primary thesis in active R&D: **cross-generation (`Ampere === Blackwell`) & cross-vendor (`NVIDIA === AMD`) `BitDiff = 0`** on Tensor Core GEMMs (AMD Instinct run pending hardware grant). |

## Open Reference CUDA Kernel (Compile & Verify Against Independent Oracles)

[`reference/batch_invariant_rmsnorm.cu`](reference/batch_invariant_rmsnorm.cu) is an MIT-licensed, self-contained CUDA kernel implementing a canonical 256-lane binary-tree BF16 RMSNorm using explicit IEEE-754 RNE intrinsics (`__dadd_rn`, `__dmul_rn`, `__dsqrt_rn`, `__ddiv_rn`) and single-step `double -> bf16` rounding (zero proprietary Caraxes core code). Because RMSNorm is row-independent, batch invariance follows by construction; the kernel serves as an inspectable code-quality and IEEE-754 rounding reference (not a proof of our closed GEMM or reduction throughput):

```bash
# 1. Verify CPU rounding & RMSNorm against independent fractions.Fraction and 50-digit Decimal oracles:
python reference/verify_rmsnorm_cpu_parity.py

# 2. Compile on any NVIDIA GPU (sm_80 / sm_89 / sm_90 / sm_120) and inspect register/spill stats:
make -C reference ARCH=sm_89

# 3. Verify live GPU BitDiff == 0 across B=1 vs B=64, NaN/Inf/subnormals, and 70,000 (>65,535) rows:
python reference/verify_rmsnorm_cpu_parity.py --lib reference/libcaraxes_ref_rmsnorm.so

# 4. Reproduce baseline cuBLAS batch/TP logit drift on your own GPU:
python benchmarks/reproduce_baseline_pain.py

# 5. Verify C-ABI header declarations and 64-bit struct layout (header/layout only without --lib):
python tests/test_c_abi_contract.py
```

## Single-GPU Blackwell Benchmarks (`NVIDIA RTX PRO 6000 Server Edition`, `sm_120`)

All measurements below are single-GPU physical Blackwell runs. **`TP = 2/4/8` columns are partitioned reduction simulations on 1 GPU** (not multi-GPU NCCL runs; see [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)):

| Benchmark & Scope | Reference Baseline | Caraxes Runtime | Verification |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-7B` Logit Determinism** (`RTX PRO 6000`) | `cuBLAS` B=64: **`1,014`** divergent<br>`cuBLAS` partitioned TP=2/4/8 (1-GPU sim): **`1,721 - 1,780`** | **`0` divergent logits** across `B=1..64` & partitioned `TP=1..8` | `BitDiff = 0` on real 7B weights |
| **`Qwen/Qwen4-35B-A3B-FP8` Policy Logit Drift** (`65,536` logits) | `cuBLAS` B=64: `22,430` div (`11.37%` IS)<br>`cuBLAS` partitioned TP=8 (1-GPU sim): **`35,256` div (`21.42%` IS, `3,499` rank flips)** | **`0` divergent logits**, **`0.0%` IS drift**, `0` rank flips | `BitDiff = 0` across `B=1..64`, partitioned `TP=1..8` |
| **In-Process Shared-Weight Arena** (`Qwen/Qwen3-0.6B` 28L GRPO, `A100`) | Split-process FP8 rollout: `1.19 GB` weight duplication (`mean_KL = 0.0138` vs BF16 trainer due to FP8 precision gap) | **`310/310` shared `data_ptr`**, `0 B` weight duplication, `0.000 ms` IPC weight copy *(same-process BF16 tensor; equal-precision baseline is `KL = 0` by construction)* | `0 / 512` GRPO action bitdiffs |
| **MoE Top-8 Router 1-ULP Stabilization** (`B=64, E=64, Top-8`) | Naive BF16 1-ULP rounding: **`38.48%` Top-8 expert flips** | **`0.00%` expert routing flips** | `0` weight bitdiffs |
| **Cross-Gen `0-ULP` `NVFP4` Accumulation** (`Ampere === Blackwell`) | Naive FP32 block accum: **`500 / 500` (`100%`)** `K=4,096` drifts | **`0 / 65,536`** exhaustive `(E2M1 x E4M3)` bitdiffs; **`0 / 500`** `K=4,096` drifts | Bit-exact across `sm_80..sm_90` & `sm_120` |
| **Exact `float64` Reduction** (`2.0 GiB` buffer, `1,597 GB/s` GDDR7) | `torch.sum`: `1,458.7 GB/s` (non-deterministic; fails cancel -> `0.0`) | **`1,043.8 GB/s` (`65.4%` GDDR7, `2.057 ms`)** | `0` ULP, `BitDiff = 0`; exact `33,554,432.0` on cancellation pair |
| **Deterministic Multi-LoRA SGMV** (batched adapters, 3 runs) | `2.934 - 2.968 ms` (un-hoisted loop) | **`0.1543 - 0.1561 ms` (`18.80x - 19.17x`)** | `BitDiff = 0` (`B=1 === B=32`); FP8 `dX` prime `67x513x509` `rel_err = 2.9e-7` |

*(For companion `6.03125 B/p` full-parameter fine-tuning results on `Qwen2.5-14B` / `7B`, see [`caraxes-exact-optim`](https://github.com/caraxes-labs/caraxes-exact-optim).)*

## Interfaces, Provenance & Evaluation

- Open reference CUDA kernel (MIT): [`reference/batch_invariant_rmsnorm.cu`](reference/batch_invariant_rmsnorm.cu), [`reference/verify_rmsnorm_cpu_parity.py`](reference/verify_rmsnorm_cpu_parity.py)
- Commercial runtime C-ABI header: [`include/caraxes_det_rl.h`](include/caraxes_det_rl.h)
- Header/layout & live `--lib` contract checker: [`tests/test_c_abi_contract.py`](tests/test_c_abi_contract.py)
- Sanitized Blackwell telemetry: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)
- Raw Blackwell log SHA-256 anchors (unredacted files available in pilot evaluation):
  - `Qwen2.5-7B`/`14B` run: `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`
  - Unified Blackwell suite: `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`
  - 1,000-step optimizer & NVML run: `54c8da5db25d3ecb8174dd138c28ae951228f0ac21611265f4d04b522f42f37d`

## Formal Verification Scope

The rounding arithmetic specification for this module is checked by **1 Lean 4.36.0 theorem** and **1 non-vacuous Z3 5.5.0 scope** (`0 sorry`, `0 axiom`, `0 admit`, `0 native_decide`). Formal proofs cover the mathematical rounding model on finite inputs, not CUDA pointer/memory safety.

## Pilot Evaluation & License

`reference/` is MIT-licensed. The full commercial CUDA runtime (`include/caraxes_det_rl.h`) is proprietary; challenge-response evaluations on customer-supplied prompts/tensors and source-available security audits inside the customer's perimeter are available via `caraxeslabs@protonmail.com`. See [`LICENSE`](LICENSE).
