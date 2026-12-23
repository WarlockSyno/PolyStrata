// engine/src/poly/sycl_dg2_fused.hpp - DG2-only fused SYCL decode kernels for strata-poly.
// Keeps engine/include/ untouched (zero-byte diff on upstream Strata core).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Fused MoE gate_up (Q4_K, L8 uint4) + SwiGLU + Q8_1 quantization (engine/sycl/src/poly/mmvq.cpp).
// Returns false on Xe2/Battlemage, disabled DG2 path, unsupported types/shapes, or unaligned offsets.
bool sycl_dg2_mmvq_ids_gu_swiglu_q8(int ggml_type, const void* const* table, const int32_t* ids,
                                    std::size_t gate_offset, std::size_t up_offset,
                                    const void* x_q8_1, std::size_t x_stride, int x_every,
                                    void* q8_out, int count, int n_in, int n_ff, void* stream);

// Fused router F32 GEMV + sigmoid route_rows (engine/sycl/src/poly/basic.cpp).
// Uses n_expert work-groups + a self-resetting device int32 counter (cnt_buf must start at 0).
// Returns false on Xe2/Battlemage, disabled DG2 path, or unsupported shape/gate.
bool sycl_dg2_gemv_f32_route_rows(const float* w, const float* x, float* logits_scratch, int32_t* cnt_buf,
                                  int n_in, int n_expert, int n_used, int gate, float in_scale,
                                  const float* bias, bool norm, float w_scale,
                                  int32_t* ids, float* w_out, void* stream);

// Fused shortconv Q4_K in_proj (3*C) + shortconv (rows=1, no snaps) + Q8_1 quantization (mmvq.cpp).
// Returns false on Xe2/Battlemage, disabled DG2 path, or unsupported shape/alignment.
bool sycl_dg2_conv_in_shortconv_q8(int ggml_type, const void* w_in_proj, const void* x_q8_1,
                                   float* state, const float* conv_w,
                                   void* q8_out, int n_embd, void* stream);

}  // namespace strata::poly
