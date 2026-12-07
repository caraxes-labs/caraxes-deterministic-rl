/* Public C-ABI GPU interface header (CUDA Linguist classification). */
#ifndef CARAXES_DET_RL_H
#define CARAXES_DET_RL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle to Caraxes deterministic execution runtime (commercial binary). */
typedef struct caraxes_det_ctx caraxes_det_ctx_t;

typedef enum {
    CARAXES_DET_OK = 0,
    CARAXES_DET_ERR_INVALID_ARG = -1,
    CARAXES_DET_ERR_CUDA_LAUNCH = -2,
    CARAXES_DET_ERR_LICENSE = -3
} caraxes_det_status_t;

typedef struct {
    int32_t device_id;
    uint32_t flags;
} caraxes_det_config_t;

/* Lifecycle */
caraxes_det_status_t caraxes_det_create(
    const caraxes_det_config_t *cfg,
    caraxes_det_ctx_t **out_ctx
);
void caraxes_det_destroy(caraxes_det_ctx_t *ctx);

/*
 * Order-invariant exact floating-point reduction (BitDiff == 0 across batching,
 * stream scheduling, and tensor-parallel sharding).
 */
caraxes_det_status_t caraxes_det_reduce_f64(
    caraxes_det_ctx_t *ctx,
    const double *d_input,
    size_t count,
    double *d_output,
    void *cuda_stream
);

/*
 * Batch-invariant and TP-invariant BF16 GEMM (0 divergent logits across B=1..64, TP=1..8).
 */
caraxes_det_status_t caraxes_det_gemm_bf16(
    caraxes_det_ctx_t *ctx,
    const uint16_t *d_a,
    const uint16_t *d_b,
    uint16_t *d_out,
    int32_t m,
    int32_t n,
    int32_t k,
    void *cuda_stream
);

/*
 * Deterministic multi-adapter SGMV for batched LoRA RL rollouts (BitDiff == 0).
 */
caraxes_det_status_t caraxes_det_sgmv_bf16(
    caraxes_det_ctx_t *ctx,
    const uint16_t *d_x,
    const uint16_t *d_lora_a,
    const uint16_t *d_lora_b,
    const int32_t *d_adapter_ids,
    uint16_t *d_out,
    int32_t batch_tokens,
    int32_t hidden_dim,
    int32_t rank,
    void *cuda_stream
);

/*
 * Low-memory exact-master optimizer step (6.03 B/param footprint, prevents low-LR underflow).
 */
caraxes_det_status_t caraxes_det_opt_step_6bp(
    caraxes_det_ctx_t *ctx,
    void *d_packed_state,
    const uint16_t *d_grads_bf16,
    size_t num_params,
    float lr,
    float weight_decay,
    uint32_t step_index,
    void *cuda_stream
);

#ifdef __cplusplus
}
#endif

#endif /* CARAXES_DET_RL_H */
