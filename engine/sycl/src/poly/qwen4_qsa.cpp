// engine/sycl/src/poly/qwen4_qsa.cpp - Qwen4's Query-Sparse Attention kernels of src/poly/qwen4_kernels.hpp on SYCL:
// the indexer's key ring and pooled block keys (q4_idx_store_pool, q4_idx_store_pool_seqs), the block scores
// (q4_qsa_score), the exact radix top-k of blocks (q4_qsa_topk) and the sparse GQA attention over the selected cells,
// fp16 or Q8_0 cache (q4_qsa_attend: the split-K decode kernel and its merge for up to 16 rows, else the single-pass
// batch kernel, with its eight-heads-a-KV-head instance).  Each kernel is a translation of src/poly/qwen4.cu's of the
// same name, a CUDA block a work-group and a warp a sub-group of 32, with the sums, maxima and softmax steps in the
// same order.  The top-k selects the same cells in the same order as CUDA's (its histogram counts are order-free).
//
// CUDA's float4 reads of the queries and weights in local memory are scalar reads here, of the same values in the
// same expression; nvcc contracts a statement's multiply-adds into fmas by default, and icpx at -fp-model=precise may
// contract differently within a statement, so a score need not have CUDA's last bit (the results are checked against
// llama.cpp and against the host references of qwen4_test.cu, not CUDA's bits).
#include "dev.hpp"
#include "xe.hpp"

#include "qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;
constexpr float kFltMax = std::numeric_limits<float>::max();

unsigned groups(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

// a launch whose work-groups need `floats` floats and `ints` ints of local memory (CUDA's __shared__ arrays)
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, size_t ints, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lf(sycl::range<1>(std::max<size_t>(floats, 1)), h);
        sycl::local_accessor<int, 1> li(sycl::range<1>(std::max<size_t>(ints, 1)), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, lf.get_multi_ptr<sycl::access::decorated::no>().get(),
              li.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// attend_batch's eight-head value loop loads kVAhead cells' values before it takes them, the same fmas in the same
// order (poly_tests/pattn_test.cpp holds the bits): about a fifth less time for a prompt on an Arc B390.
// STRATA_SYCL_Q4_ATTN_VAHEAD=0 loads a cell's value as it takes it; q4_attn_vahead_force() (the tests) wins.
constexpr int kVAhead = 8;
int g_vahead_force = -1;
bool attn_v_ahead_host() {
    if (g_vahead_force >= 0) return g_vahead_force == 1;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_ATTN_VAHEAD");
        if (v && *v) return v[0] != '0';
        return strata::poly::xe::has_2d_block_io(strata::gpu::sycl_queue(nullptr).get_device());
    }();
    return on;
}

// ---- the indexer's pooled keys ----

// pool_and_rope_block(): the mean of a block's idx_block raw keys, RMS-normed and rotated (IMRoPE) into its pool row.
// Work-group: idx_dim items (a multiple of 32, up to 256); s_vec 256 floats, s_part 8.
inline void pool_and_rope_block(const sycl::nd_item<3>& it, const float* raw_cur, const float* raw_ring,
                                const float* w_k_norm, float* dst_pool, int idx_dim, int idx_block, int n_rot,
                                float theta_scale, int sections, long long p_end, long long p0, long long turn_first,
                                const int32_t* block_axis3, float eps, float* s_vec, float* s_part) {
    const int d = (int) it.get_local_id(2);
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0) ? (raw_cur + (size_t) (pk - p0) * idx_dim)
                                      : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    sync_block(it);
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = sycl::rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    sync_block(it);

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * sycl::pow(theta_scale, float(d));
        const float c = sycl::cos(theta), s = sycl::sin(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// ---- the sparse attention's cache reads (fp16 or Q8_0) ----

template <bool IS_Q8>
inline void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv, int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = half_to_float(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(cp[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = half_to_float(kp[j]);
    }
}

template <bool IS_Q8>
inline float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv, int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = half_to_float(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]);
        return float(code) * sc;
    } else {
        return half_to_float(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]);
    }
}

// a key's 8 dimensions d0..d0+7 against query head h's (local sq, rows of 256): CUDA's expression, left to right
inline float dot8(const float* k8, const float* qh) {
    return k8[0] * qh[0] + k8[1] * qh[1] + k8[2] * qh[2] + k8[3] * qh[3] + k8[4] * qh[4] + k8[5] * qh[5] +
           k8[6] * qh[6] + k8[7] * qh[7];
}

// q4_qsa_attend_split_kernel: a chunk of 64 selected cells of one KV head and one row; partial sums, maxima and
// totals for the merge.  Local floats: sq [G_MAX][256], sp [G_MAX][64], spt [64][G_MAX]; ints: scell [64].
template <bool IS_Q8, int G_MAX>
void attend_split(void* stream, const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* part_acc, float* part_m,
                  float* part_l, int n_chunks, int dim, int n_head, int n_kv, int rows, float scale, int ring) {
    constexpr size_t kSq = 0, kSp = kSq + size_t(G_MAX) * 256, kSpt = kSp + size_t(G_MAX) * kQsaChunk;
    constexpr size_t kFloats = kSpt + size_t(kQsaChunk) * G_MAX;
    with_local(stream, grid(n_chunks, n_kv, rows, 256), kFloats, kQsaChunk,
               [=](const sycl::nd_item<3>& it, float* lf, int* scell) {
        float* sq = lf + kSq;     // [G_MAX][256]
        float* sp = lf + kSp;     // [G_MAX][kQsaChunk]
        float* spt = lf + kSpt;   // [kQsaChunk][G_MAX]
        const Cu cu{it};
        const int chunk = cu.bx();
        const int kvh = cu.by();
        const int qi = cu.bz();
        const int G = n_head / n_kv;
        const int tid = cu.tx();
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int n_ids = sel_count[qi];
        const int c0 = chunk * kQsaChunk;
        const int n_here = sycl::min(kQsaChunk, n_ids - c0);

        const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
        if (n_here <= 0) {
            if (tid < G) {
                part_m[ml_base + (size_t) tid * n_chunks] = -kFltMax;
                part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
            }
            return;
        }

        const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int i = tid; i < G * dim; i += 256) sq[(i / dim) * 256 + (i % dim)] = q_base[i];
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        sync_block(it);

        // Phase 1: scores (8 sub-groups across cells; 32 lanes read 8 consecutive dims each)
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                for (int h = 0; h < G_MAX; ++h)
                    if (h < G) dot[h] += dot8(k8, sq + h * 256 + d0);
            }
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h * kQsaChunk + c] = s * scale;
                }
            }
        }
        sync_block(it);

        // Phase 2: the chunk's softmax (a sub-group a query head), weights also by key in spt
        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h * kQsaChunk + lane] : -kFltMax;
            const float s1 = (lane + 32 < n_here) ? sp[h * kQsaChunk + lane + 32] : -kFltMax;
            const float m = warp_max(sycl::fmax(s0, s1));
            const float w0 = (lane < n_here) ? sycl::exp(s0 - m) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? sycl::exp(s1 - m) : 0.0f;
            const float l = warp_sum(w0 + w1);
            if (lane < n_here) spt[lane * G_MAX + h] = w0;
            if (lane + 32 < n_here) spt[(lane + 32) * G_MAX + h] = w1;
            if (lane == 0) {
                part_m[ml_base + (size_t) h * n_chunks] = m;
                part_l[ml_base + (size_t) h * n_chunks] = l;
            }
        }
        sync_block(it);

        // Phase 3: the weighted V sum, an item an output dimension (CUDA's float4 and scalar paths: the same fmas)
        if (tid < dim) {
            float acc[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
            for (int c = 0; c < n_here; ++c) {
                const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
#pragma unroll
                for (int h = 0; h < G_MAX; ++h)
                    if (h < G) acc[h] = sycl::fma(spt[c * G_MAX + h], v, acc[h]);
            }
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
                    part_acc[slot * dim + tid] = acc[h];
                }
            }
        }
    });
}

// q4_qsa_merge_kernel: the chunks of a head and row merged; grid (n_head, rows), 256 items
void attend_merge(void* stream, const float* part_acc, const float* part_m, const float* part_l, float* out,
                  int n_chunks, int dim, int n_head, int rows) {
    q(stream).parallel_for(grid(n_head, rows, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int h = cu.bx();
        const int qi = cu.by();
        const int d = cu.tx();
        if (d >= dim) return;
        const size_t base = ((size_t) qi * n_head + h) * n_chunks;
        float m_max = -kFltMax;
        for (int k = 0; k < n_chunks; ++k) {
            const float mk = part_m[base + k];
            if (mk > m_max) m_max = mk;
        }
        float l_sum = 0.0f;
        float acc = 0.0f;
        for (int k = 0; k < n_chunks; ++k) {
            const float lk = part_l[base + k];
            if (lk > 0.0f) {
                const float alpha = sycl::exp(part_m[base + k] - m_max);
                l_sum = sycl::fma(lk, alpha, l_sum);
                acc = sycl::fma(part_acc[(base + k) * dim + d], alpha, acc);
            }
        }
        out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    });
}

// q4_qsa_attend_batch_kernel: all selected cells of one KV head and one row in one pass, online softmax over chunks
// of 64.  G8: eight query heads a KV head with the queries in registers and the transposed sub-group reduction.
// Local floats: sq [G_MAX][256], sp [G_MAX][64], spt [64][G_MAX], s_m, s_l, s_alpha [G_MAX]; ints: scell [64].
template <bool IS_Q8, int G_MAX, bool G8>
void attend_batch(void* stream, const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* out, int dim, int n_head,
                  int n_kv, int rows, float scale, int ring) {
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr size_t kSq = 0, kSp = kSq + size_t(G_MAX) * 256, kSpt = kSp + size_t(G_MAX) * kQsaChunk;
    constexpr size_t kSm = kSpt + size_t(kQsaChunk) * G_MAX, kSl = kSm + G_MAX, kSa = kSl + G_MAX;
    constexpr size_t kFloats = kSa + G_MAX;
    const bool vahead = attn_v_ahead_host();
    auto body = [=](const sycl::nd_item<3>& it, float* lf, int* scell) {
        auto attn_v_ahead = [vahead] { return vahead; };
        float* sq = lf + kSq;
        float* sp = lf + kSp;
        float* spt = lf + kSpt;
        float* s_m = lf + kSm;
        float* s_l = lf + kSl;
        float* s_alpha = lf + kSa;
        const Cu cu{it};
        const int kvh = cu.bx();
        const int qi = cu.by();
        const int G = n_head / n_kv;
        const int tid = cu.tx();
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int n_ids = sel_count[qi];

        const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int i = tid; i < G * dim; i += 256) sq[(i / dim) * 256 + (i % dim)] = q_base[i];
        if (tid < G) {
            s_m[tid] = -kFltMax;
            s_l[tid] = 0.0f;
        }
        sync_block(it);

        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

        // Eight query heads a KV head: each lane keeps its eight dimensions of the eight queries in registers, and the
        // eight dot products are summed across the sub-group in one transposed reduction whose pairs are the ones
        // warp_sum() adds (xor 16, 8, 4, 2, 1), so every score has the general instance's bits.
        float qr[8][8];
        if constexpr (G8) {
            const int d0 = lane * 8;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
#pragma unroll
                for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h * 256 + d0 + j] : 0.0f;
            }
        }

        for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
            const int n_here = sycl::min(kQsaChunk, n_ids - c0);
            if (tid < kQsaChunk) {
                int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
                if (cell >= 0 && ring > 0) cell %= ring;
                scell[tid] = cell;
            }
            sync_block(it);

            if constexpr (G8) {
                for (int c = warp; c < n_here; c += 8) {
                    const size_t row = (size_t) scell[c];
                    float dot[8];
#pragma unroll
                    for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                    const int d0 = lane * 8;
                    if (d0 < dim) {
                        float k8[8];
                        load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                        for (int h = 0; h < 8; ++h) dot[h] += dot8(k8, qr[h]);
                    }
                    const bool b16 = (lane & 16) != 0;
                    float r4[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float keep = b16 ? dot[j + 4] : dot[j];
                        const float send = b16 ? dot[j] : dot[j + 4];
                        r4[j] = keep + shfl_xor(send, 16);
                    }
                    const bool b8 = (lane & 8) != 0;
                    float r2[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float keep = b8 ? r4[j + 2] : r4[j];
                        const float send = b8 ? r4[j] : r4[j + 2];
                        r2[j] = keep + shfl_xor(send, 8);
                    }
                    const bool b4 = (lane & 4) != 0;
                    const float t = (b4 ? r2[1] : r2[0]) + shfl_xor(b4 ? r2[0] : r2[1], 4);
                    // CUDA's last two steps (t += xor 2, then t += xor 1) are (t0 + t2) + (t1 + t3) over the four lanes
                    // of a head.  Written as two shuffle-and-add steps, the device compiler takes them for a clustered
                    // reduction and adds the four in another order (on an Arc B390, 1,478 of 4,096 test sums differed
                    // from the butterfly); gathered first and added as written, they give warp_sum()'s bits.
                    const int l0 = lane & ~3;
                    const float t0 = shfl(t, l0), t1 = shfl(t, l0 + 1), t2 = shfl(t, l0 + 2), t3 = shfl(t, l0 + 3);
                    if ((lane & 3) == 0)
                        sp[((b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)) * kQsaChunk + c] = ((t0 + t2) + (t1 + t3)) * scale;
                }
            } else {
                for (int c = warp; c < n_here; c += 8) {
                    const size_t row = (size_t) scell[c];
                    float dot[G_MAX];
#pragma unroll
                    for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                    for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                        float k8[8];
                        load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                        for (int h = 0; h < G_MAX; ++h)
                            if (h < G) dot[h] += dot8(k8, sq + h * 256 + d0);
                    }
#pragma unroll
                    for (int h = 0; h < G_MAX; ++h) {
                        if (h < G) {
                            const float s = warp_sum(dot[h]);
                            if (lane == 0) sp[h * kQsaChunk + c] = s * scale;
                        }
                    }
                }
            }
            sync_block(it);

            for (int h = warp; h < G; h += 8) {
                const float s0 = (lane < n_here) ? sp[h * kQsaChunk + lane] : -kFltMax;
                const float s1 = (lane + 32 < n_here) ? sp[h * kQsaChunk + lane + 32] : -kFltMax;
                const float m_chunk = warp_max(sycl::fmax(s0, s1));
                const float m_old = s_m[h];
                const float m_new = sycl::fmax(m_old, m_chunk);
                const float alpha = (m_old > -kFltMax * 0.5f) ? sycl::exp(m_old - m_new) : 0.0f;
                const float w0 = (lane < n_here) ? sycl::exp(s0 - m_new) : 0.0f;
                const float w1 = (lane + 32 < n_here) ? sycl::exp(s1 - m_new) : 0.0f;
                const float l_chunk = warp_sum(w0 + w1);
                if (lane < n_here) {
                    sp[h * kQsaChunk + lane] = w0;
                    spt[lane * G_MAX + h] = w0;
                }
                if (lane + 32 < n_here) {
                    sp[h * kQsaChunk + lane + 32] = w1;
                    spt[(lane + 32) * G_MAX + h] = w1;
                }
                if (lane == 0) {
                    s_alpha[h] = alpha;
                    s_m[h] = m_new;
                    s_l[h] = sycl::fma(s_l[h], alpha, l_chunk);
                }
            }
            sync_block(it);

            if (tid < dim) {
#pragma unroll
                for (int h = 0; h < G_MAX; ++h)
                    if (h < G) acc[h] *= s_alpha[h];
                if constexpr (G8) {
                    int c = 0;
                    if (attn_v_ahead()) {   // kVAhead cells' values loaded first, then taken in order
                        for (; c + kVAhead <= n_here; c += kVAhead) {
                            float v[kVAhead];
#pragma unroll
                            for (int u = 0; u < kVAhead; ++u)
                                v[u] = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c + u], kvh, n_kv, dim, tid);
#pragma unroll
                            for (int u = 0; u < kVAhead; ++u) {
#pragma unroll
                                for (int h = 0; h < 8; ++h) acc[h] = sycl::fma(spt[(c + u) * 8 + h], v[u], acc[h]);
                            }
                        }
                    }
                    for (; c < n_here; ++c) {
                        const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
#pragma unroll
                        for (int h = 0; h < 8; ++h) acc[h] = sycl::fma(spt[c * 8 + h], v, acc[h]);
                    }
                } else {
                    for (int c = 0; c < n_here; ++c) {
                        const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
#pragma unroll
                        for (int h = 0; h < G_MAX; ++h)
                            if (h < G) acc[h] = sycl::fma(sp[h * kQsaChunk + c], v, acc[h]);
                    }
                }
            }
            sync_block(it);
        }

        if (tid < dim) {
            float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const float l = s_l[h];
                    o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
                }
            }
        }
    };
    with_local(stream, grid(n_kv, rows, 1, 256), kFloats, kQsaChunk, body);
}

// ---- the prompt's sparse attention on the fp16 dpas (STRATA_SYCL_Q4_PATTN=1, opt-in) ----
//
// attend_prompt_tile(): fp16 cache, 8 query heads a KV head, 256 dimensions, cells by sel_ids without a ring.  A
// work-group of 4 sub-groups of 16 per (4 rows, KV head) takes the union of the 4 rows' selections, so each K and V
// row read serves the four (at 4K the union of 4 rows is 1.10-1.29 times a row's cells, measured in the model).  The
// cells go in windows of 2,048: each row's selected cells of the window as a bitmap (local atomics, any order of
// sel_ids), their union as a list, 64 of its cells a step.
//  * Q.K: A = 8 heads x 16 dimensions of Q as fp16 hi + lo (x = hi + lo to ~22 bits), from a device buffer by 2D
//    block loads, which give the dpas's A in its registers (out of local memory each A took 8 moves); B = 16
//    dimensions x 16 cells of K (lane = cell: 32 contiguous bytes of its row), read once for the 4 rows; sums in
//    float.  A row's score of a cell is kept where the cell is in its bitmap.
//  * Softmax by column (one of the 4 rows' 8 heads, 32): the scores through local memory, [column][cell], two lanes
//    a column, 32 cells each, read 8 at a time; p = exp(s - m) rounded to fp16; the totals of those rounded p.
//  * P.V as O^T = V^T P^T: A = 8 dimensions x 16 cells of V (lane = cell: 16 contiguous bytes), B = 16 cells x 16
//    columns (two rows' 8 heads); sub-group s owns dimensions 64 s .. 64 s + 63, 2 x 8 float tiles in registers
//    (the 256-register mode).  The p and rescale buffers alternate between two halves, two barriers a step.
// Not the bits of attend_batch (fp16 p and products, another summation order): poly_tests/pattn_test.cpp holds it
// against a double reference (5.9e-5 and 8.8e-5 of the output's magnitude); STRATA_SYCL_Q4_PATTN=1 turns it on.
int g_pattn_force = -1;   // q4_sycl_pattn_force(): the tests' choice over the environment
bool pattn_on(void* stream) {
    // Opt-in on both Xe2 and DG2 (FP16 XMX changes logits bits vs FP32); STRATA_SYCL_Q4_PATTN=1 enables it.
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_PATTN");
        return v && v[0] == '1';
    }();
    if (!(g_pattn_force >= 0 ? g_pattn_force != 0 : on)) return false;
    const sycl::device dev = q(stream).q.get_device();
    return strata::poly::xe::has_2d_block_io(dev) || strata::poly::xe::has_xmx_fp16_n8(dev);
}

// pattn_q16(): Q's fp16 hi and lo, [row][KV head][hi, lo][head][dim], in a device buffer of this file's own (grown
// when a launch needs more; the prompt's launches are not in graphs)
void q16_convert(void* stream, const float* qp, uint16_t* dst, int n_head, int n_kv, int rows);
const uint16_t* pattn_q16(void* stream, const float* qp, int n_head, int n_kv, int rows) {
    constexpr int D = 256;
    static uint16_t* buf = nullptr;
    static size_t cap = 0;
    const size_t need = (size_t) rows * n_head * D * 2;
    sycl::queue& qq = q(stream).q;
    if (need > cap) {
        if (buf) {
            qq.wait();
            sycl::free(buf, qq);
        }
        buf = sycl::malloc_device<uint16_t>(need, qq);
        if (!buf) throw std::runtime_error("pattn_q16: out of device memory");
        cap = need;
    }
    q16_convert(stream, qp, buf, n_head, n_kv, rows);
    return buf;
}

void q16_convert(void* stream, const float* qp, uint16_t* dst, int n_head, int n_kv, int rows) {
    constexpr int D = 256;
    const int G = n_head / n_kv;
    q(stream).parallel_for(sycl::range<1>((size_t) rows * n_head * D), [=](sycl::id<1> i) {
        const size_t e = i[0];
        const int d = int(e % D), h = int((e / D) % n_head);
        const size_t row = e / ((size_t) D * n_head);
        const int kvh = h / G, hd = h % G;
        const float x = qp[e];
        const sycl::half hi = sycl::half(x);
        const sycl::half lo = sycl::half(x - float(hi));
        const size_t at = (((row * n_kv + kvh) * 2) * G + hd) * D + d;
        dst[at] = sycl::bit_cast<uint16_t>(hi);
        dst[at + (size_t) G * D] = sycl::bit_cast<uint16_t>(lo);
    });
}

// the kernel with 256 registers a thread and sub-groups of 16, as its properties (get(properties_tag))
template <class F> struct PattnKernel {
    F f;
    void operator()(sycl::nd_item<1> it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
template <class F> void pattn_launch(sycl::handler& h, size_t groups, F body) {
    h.parallel_for(sycl::nd_range<1>(groups * 64, 64), PattnKernel<F>{body});
}

// RT rows a tile: 4 for a prompt (a work-group takes the union of the 4 rows' cells), 1 for the decode tile (a row's
// sums then depend on its own cells only, as in attend_split).
// PART (STRATA_SYCL_Q4_DEC_TILE=1, decode rows <= 16, opt-in): the cells split n_split ways by position, a work-group
// a part (span = the tile's largest cell / n_split, rounded up to 32), each writing its columns' unnormalized
// sums, maxima and totals for attend_merge() instead of the output; q16 is the caller's (decode: a buffer of its own).
template <bool PART, int RT = 4>
void attend_tile_impl(void* stream, const uint16_t* q16, const uint16_t* keys, const uint16_t* vals,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* out, int n_head,
                      int n_kv, int rows, float scale, float* part_acc, float* part_m, float* part_l, int n_split) {
    constexpr int D = 256, G = 8, R = 4, NC = R * G, SS = 64, HC = SS / 2, WC = 2048, WW = WC / 32;
    constexpr int NP = (RT * G + 15) / 16;   // column pairs (dpas N = 16 columns) with a row of this tile in them
    if constexpr (!PART) n_split = 1;
    const size_t tiles = size_t((rows + RT - 1) / RT);
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> l_sc(sycl::range<1>(NC * SS), h);         // [column][cell] scores
        sycl::local_accessor<uint16_t, 1> l_pt(sycl::range<1>(2 * NC * SS), h);  // [half][column][cell] fp16 p
        sycl::local_accessor<float, 1> l_al(sycl::range<1>(2 * NC), h);          // [half][column] rescale
        sycl::local_accessor<uint32_t, 1> l_bm(sycl::range<1>(R * WW), h);       // [row][word] the window's cells
        sycl::local_accessor<uint16_t, 1> l_ls(sycl::range<1>(WC), h);           // the union, window offsets
        sycl::local_accessor<int, 1> l_n(sycl::range<1>(1), h);
        pattn_launch(h, tiles * n_kv * (size_t) n_split, [=](sycl::nd_item<1> it) {
            auto sg = it.get_sub_group();
            auto wg = it.get_group();
            const int s = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int tid = int(it.get_local_id(0));
            const int part = int(it.get_group(0)) % n_split, tk = int(it.get_group(0)) / n_split;
            const int tile = tk / n_kv, kvh = tk % n_kv;
            const int qi0 = tile * RT;
            float* sc = l_sc.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* pt_all = l_pt.get_multi_ptr<sycl::access::decorated::no>().get();
            float* al_all = l_al.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* bm = l_bm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* ls = l_ls.get_multi_ptr<sycl::access::decorated::no>().get();
            int* n_s = l_n.get_multi_ptr<sycl::access::decorated::no>().get();

            int cnt[R];
            int top = -1;   // the largest selected cell of the 4 rows
#pragma unroll
            for (int r = 0; r < R; ++r) {
                cnt[r] = (r < RT && qi0 + r < rows) ? sel_count[qi0 + r] : 0;
                for (int i = tid; i < cnt[r]; i += 64) top = sycl::max(top, (int) sel_ids[(size_t) (qi0 + r) * sel_cap + i]);
            }
            top = sycl::reduce_over_group(wg, top, sycl::maximum<int>());
            int lo = 0, hi = top + 1;   // this work-group's cells
            if constexpr (PART) {
                const int span = ((top + 1 + n_split - 1) / n_split + 31) & ~31;
                lo = part * span;
                hi = sycl::min(top + 1, lo + span);
            }
            const size_t kv_row = (size_t) n_kv * D;
            const int col = tid >> 1, hf = tid & 1;   // softmax: this lane's column and half of the step's cells
            float m_c = -kFltMax, l_c = 0.0f;
            xe::f8v acc_o[2][8];
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int t = 0; t < 8; ++t) acc_o[p][t] = 0.0f;
            int buf = 0;

            for (int w0 = lo; w0 < hi; w0 += WC) {
                sycl::group_barrier(wg);   // the last window's list and bitmaps are read
                for (int i = tid; i < R * WW; i += 64) bm[i] = 0u;
                sycl::group_barrier(wg);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    for (int i = tid; i < cnt[r]; i += 64) {
                        const int o = sel_ids[(size_t) (qi0 + r) * sel_cap + i] - w0;
                        if (o >= 0 && o < WC && w0 + o < hi) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                a(bm[r * WW + (o >> 5)]);
                            a.fetch_or(1u << (o & 31));
                        }
                    }
                sycl::group_barrier(wg);
                static_assert(WW == 64, "a lane a bitmap word");
                const uint32_t u = bm[0 * WW + tid] | bm[1 * WW + tid] | bm[2 * WW + tid] | bm[3 * WW + tid];
                int at = sycl::exclusive_scan_over_group(wg, (int) sycl::popcount(u), sycl::plus<int>());
                for (uint32_t x = u; x != 0u; x &= x - 1u) ls[at++] = uint16_t(tid * 32 + sycl::ctz(x));
                if (tid == 63) n_s[0] = at;
                sycl::group_barrier(wg);
                const int n_u = n_s[0];

                for (int u0 = 0; u0 < n_u; u0 += SS, buf ^= 1) {
                    uint16_t* pt = pt_all + buf * (NC * SS);
                    float* al = al_all + buf * NC;
                    {   // Q.K: this sub-group's 16 cells for the 4 rows
                        const int j = u0 + s * 16 + lane;
                        const int o = j < n_u ? int(ls[j]) : -1;
                        const uint16_t* kp = keys + (size_t) (w0 + (o < 0 ? 0 : o)) * kv_row + (size_t) kvh * D;
                        xe::f8v acc[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 1
                        for (int k2 = 0; k2 < D / 32; ++k2) {   // two k steps a 2D load
                            const xe::i8v b0 = *reinterpret_cast<const xe::i8v*>(kp + k2 * 32);
                            const xe::i8v b1 = *reinterpret_cast<const xe::i8v*>(kp + k2 * 32 + 16);
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                if (r >= RT) continue;   // (the decode tile: one row a work-group)
                                const int qr = sycl::min(qi0 + r, rows - 1);
#pragma unroll
                                for (int lv = 0; lv < 2; ++lv) {
                                    const uint16_t* base = q16 + (((size_t) qr * n_kv + kvh) * 2 + lv) * (G * D);
                                    xe::i2v co;
                                    co.x = k2 * 32;
                                    co.y = 0;
                                    xe::u16x16 a;
                                    __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, base, D * 2, G, D * 2, co, &a);
                                    acc[r] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.lo), b0, acc[r], xe::kFp16AB);
                                    acc[r] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.hi), b1, acc[r], xe::kFp16AB);
                                }
                            }
                        }
                        float* scr = sc + s * 16 + lane;
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const bool in = o >= 0 && ((bm[r * WW + (o >> 5)] >> (o & 31)) & 1u);
#pragma unroll
                            for (int hd = 0; hd < G; ++hd) scr[(r * G + hd) * SS] = in ? acc[r][hd] * scale : -kFltMax;
                        }
                    }
                    sycl::group_barrier(wg);
                    if (col < NP * 16) {   // softmax of column col over cells HC hf .. HC hf + HC - 1 (whole sub-groups)
                        float xs[HC];
#pragma unroll
                        for (int c = 0; c < HC; c += 8) {
                            const sycl::vec<float, 8> v = *reinterpret_cast<const sycl::vec<float, 8>*>(sc + col * SS + hf * HC + c);
#pragma unroll
                            for (int e = 0; e < 8; ++e) xs[c + e] = v[e];
                        }
                        float mx = -kFltMax;
#pragma unroll
                        for (int c = 0; c < HC; ++c) mx = sycl::fmax(mx, xs[c]);
                        mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                        const float m_new = sycl::fmax(m_c, mx);
                        const float a = (m_c > -kFltMax * 0.5f) ? sycl::exp(m_c - m_new) : 0.0f;
                        float sum = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; c += 8) {
                            sycl::vec<uint16_t, 8> pv;
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float x = xs[c + e];
                                const sycl::half ph = sycl::half(x > -kFltMax * 0.5f ? sycl::exp(x - m_new) : 0.0f);
                                pv[e] = sycl::bit_cast<uint16_t>(ph);
                                sum += float(ph);
                            }
                            *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pt + col * SS + hf * HC + c) = pv;
                        }
                        const float other = sycl::permute_group_by_xor(sg, sum, 1);
                        sum = hf == 0 ? sum + other : other + sum;   // (first half) + (second half) in both lanes
                        l_c = l_c * a + sum;
                        m_c = m_new;
                        if (hf == 0) al[col] = a;
                    }
                    sycl::group_barrier(wg);
                    // P.V: this sub-group's 64 dimensions, both column pairs
#pragma unroll
                    for (int p = 0; p < NP; ++p) {
                        const float a = al[p * 16 + lane];
#pragma unroll
                        for (int t = 0; t < 8; ++t) acc_o[p][t] *= a;
                    }
#pragma unroll 1
                    for (int kc = 0; kc < SS / 16; ++kc) {
                        const int j = u0 + kc * 16 + lane;
                        const int o = j < n_u ? int(ls[j]) : 0;
                        const uint16_t* vp = vals + (size_t) (w0 + o) * kv_row + (size_t) kvh * D + s * 64;
                        xe::i8v b[2];
#pragma unroll
                        for (int p = 0; p < NP; ++p) b[p] = *reinterpret_cast<const xe::i8v*>(pt + (p * 16 + lane) * SS + kc * 16);
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const xe::s8v a = *reinterpret_cast<const xe::s8v*>(vp + t * 8);
#pragma unroll
                            for (int p = 0; p < NP; ++p)
                                acc_o[p][t] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, a, b[p], acc_o[p][t], xe::kFp16AB);
                        }
                    }
                }
            }

            if constexpr (PART) {   // the part's columns: maxima, totals and sums for attend_merge()
                if (hf == 0) {
                    const int r = col / G, hd = col % G;
                    if (r < RT && qi0 + r < rows) {
                        const size_t slot = ((size_t) (qi0 + r) * n_head + (size_t) kvh * G + hd) * n_split + part;
                        part_m[slot] = m_c;
                        part_l[slot] = l_c;
                    }
                }
#pragma unroll
                for (int p = 0; p < NP; ++p) {
                    const int c = p * 16 + lane, r = c / G, hd = c % G;
                    if (r >= RT || qi0 + r >= rows) continue;
                    const size_t slot = ((size_t) (qi0 + r) * n_head + (size_t) kvh * G + hd) * n_split + part;
                    float* o = part_acc + slot * D + s * 64;
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        *reinterpret_cast<sycl::vec<float, 8>*>(o + t * 8) =
                            sycl::vec<float, 8>(acc_o[p][t][0], acc_o[p][t][1], acc_o[p][t][2], acc_o[p][t][3],
                                                acc_o[p][t][4], acc_o[p][t][5], acc_o[p][t][6], acc_o[p][t][7]);
                }
                return;
            }
            // the totals by column through local memory (the score buffer, free after this barrier)
            sycl::group_barrier(wg);
            if (hf == 0) sc[col] = l_c;
            sycl::group_barrier(wg);
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                const int c = p * 16 + lane, r = c / G, hd = c % G;
                if (r >= RT || qi0 + r >= rows) continue;
                const float l = sc[c];
                const float inv = l > 0.0f ? 1.0f / l : 0.0f;
                float* o = out + ((size_t) (qi0 + r) * n_head + (size_t) kvh * G + hd) * D + s * 64;
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    *reinterpret_cast<sycl::vec<float, 8>*>(o + t * 8) =
                        sycl::vec<float, 8>(acc_o[p][t][0] * inv, acc_o[p][t][1] * inv, acc_o[p][t][2] * inv, acc_o[p][t][3] * inv,
                                            acc_o[p][t][4] * inv, acc_o[p][t][5] * inv, acc_o[p][t][6] * inv, acc_o[p][t][7] * inv);
            }
        });
    });
}

void attend_prompt_tile(void* stream, const float* qp, const uint16_t* keys, const uint16_t* vals,
                        const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* out, int n_head,
                        int n_kv, int rows, float scale) {
    const uint16_t* q16 = pattn_q16(stream, qp, n_head, n_kv, rows);
    attend_tile_impl<false>(stream, q16, keys, vals, sel_ids, sel_cap, sel_count, out, n_head, n_kv, rows, scale,
                            nullptr, nullptr, nullptr, 1);
}

// The decode rows' tile (STRATA_SYCL_Q4_DEC_TILE=1, opt-in; a row a work-group, kDecTileSplits parts): Q's fp16
// hi and lo in a 16-row buffer of its own made at the first call (outside the prompt's growing one: decode calls are
// recorded in graphs), then the parts, then attend_merge().
int g_dec_tile_force = -1;
bool dec_tile_on(void* stream) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_DEC_TILE");
        return v && v[0] == '1';
    }();
    if (!(g_dec_tile_force >= 0 ? g_dec_tile_force != 0 : on)) return false;
    return strata::poly::xe::has_2d_block_io(q(stream).q.get_device());
}
// 16 rows of Q's hi and lo, made once (a host call; graphs record only the convert into it)
uint16_t* dec_q16_buf(void* stream, int n_head) {
    static uint16_t* buf = nullptr;
    static size_t cap = 0;
    const size_t need = (size_t) 16 * n_head * 256 * 2;
    if (need > cap) {
        sycl::queue& qq = q(stream).q;
        if (buf) {
            qq.wait();
            sycl::free(buf, qq);
            buf = nullptr;
            cap = 0;
        }
        buf = sycl::malloc_device<uint16_t>(need, qq);
        if (!buf) throw std::runtime_error("q4_qsa_attend: out of device memory");
        cap = need;
    }
    return buf;
}
// parts a launch: the same for every number of rows, so a row's sums do not depend on how many rows a call has
// (guesses give the text of no guesses). 8: on an Arc B390 (poly_tests/qsa_dec_test.cpp, 4K cache) the fastest of
// 8/16/32 at 4 to 16 rows; 16 was faster at 1 or 2 rows (43 against 55 us).
constexpr int kDecTileSplits = 8;

// DG2 / Alchemist (sub-group 8, 8x8x16 fp16 joint_matrix) equivalent of attend_prompt_tile() without 2D block I/O.
// Uses 8 sub-groups x 8 lanes = 64 work-items per 4-row tile and KV head, grf_size<256>, and ~29 KiB SLM (2 WGs/Xe-core).
template <class F> struct PattnSg8Kernel {
    F f;
    void operator()(sycl::nd_item<1> it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<8>};
    }
};
template <class F> void pattn_sg8_launch(sycl::handler& h, size_t groups, F body) {
    h.parallel_for(sycl::nd_range<1>(groups * 64, 64), PattnSg8Kernel<F>{body});
}

inline uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}

template <bool IS_Q8>
void attend_prompt_tile_sg8(void* stream, const float* qp, const uint16_t* keys, const uint16_t* vals,
                            Kvq8 kq8, Kvq8 vq8, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                            float* out, int n_head, int n_kv, int rows, float scale) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    constexpr int D = 256, G = 8, R = 4, NC = R * G, SS = 64, HC = SS / 2, WC = 2048, WW = WC / 32;
    using TA = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major>;
    using TB = mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 8, mx::layout::col_major>;
    using TC = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8>;
    const uint16_t* q16 = pattn_q16(stream, qp, n_head, n_kv, rows);
    const size_t tiles = size_t((rows + R - 1) / R);
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> l_sc(sycl::range<1>(NC * SS), h);
        sycl::local_accessor<uint16_t, 1> l_pt(sycl::range<1>(NC * SS), h);
        sycl::local_accessor<float, 1> l_al(sycl::range<1>(NC), h);
        sycl::local_accessor<uint32_t, 1> l_bm(sycl::range<1>(R * WW), h);
        sycl::local_accessor<uint16_t, 1> l_ls(sycl::range<1>(WC), h);
        sycl::local_accessor<int, 1> l_n(sycl::range<1>(1), h);
        sycl::local_accessor<sycl::half, 1> l_bk(sycl::range<1>(8 * 128), h);
        sycl::local_accessor<sycl::half, 1> l_sv(sycl::range<1>(8 * 512), h);
        sycl::local_accessor<float, 1> l_tmp(sycl::range<1>(8 * 64), h);
        pattn_sg8_launch(h, tiles * n_kv, [=](sycl::nd_item<1> it) {
            auto sg = it.get_sub_group();
            auto wg = it.get_group();
            const int s = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int tid = int(it.get_local_id(0));
            const int tile = int(it.get_group(0)) / n_kv, kvh = int(it.get_group(0)) % n_kv;
            const int qi0 = tile * R;
            float* sc = l_sc.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* pt = l_pt.get_multi_ptr<sycl::access::decorated::no>().get();
            float* al = l_al.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* bm = l_bm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* ls = l_ls.get_multi_ptr<sycl::access::decorated::no>().get();
            int* n_s = l_n.get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::half* bk = l_bk.get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::half* sv = l_sv.get_multi_ptr<sycl::access::decorated::no>().get();
            float* tmp = l_tmp.get_multi_ptr<sycl::access::decorated::no>().get();
            auto lp_h = [](sycl::half* p) {
                return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
            };
            auto lp_f = [](float* p) {
                return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
            };
            auto gp_h = [](const sycl::half* p) {
                return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                    const_cast<sycl::half*>(p));
            };

            int cnt[R];
            int top = -1;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                cnt[r] = (qi0 + r < rows) ? sel_count[qi0 + r] : 0;
                for (int i = tid; i < cnt[r]; i += 64)
                    top = sycl::max(top, (int) sel_ids[(size_t) (qi0 + r) * sel_cap + i]);
            }
            top = sycl::reduce_over_group(wg, top, sycl::maximum<int>());
            const size_t kv_row = (size_t) n_kv * D;
            const size_t k_cs = IS_Q8 ? (kq8.rs ? kq8.rs : kv_row) : kv_row;
            const size_t k_ss = k_cs >> 5;
            const size_t v_cs = IS_Q8 ? (vq8.rs ? vq8.rs : kv_row) : kv_row;
            const size_t v_ss = v_cs >> 5;
            const int col = tid >> 1, hf = tid & 1;
            float m_c = -kFltMax, l_c = 0.0f;
            bool first_step = true;
            TC acc_o[4][4];
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) mx::joint_matrix_fill(sg, acc_o[p][dt], 0.0f);

            for (int w0 = 0; w0 <= top; w0 += WC) {
                sycl::group_barrier(wg);
                for (int i = tid; i < R * WW; i += 64) bm[i] = 0u;
                sycl::group_barrier(wg);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    for (int i = tid; i < cnt[r]; i += 64) {
                        const int o = sel_ids[(size_t) (qi0 + r) * sel_cap + i] - w0;
                        if (o >= 0 && o < WC) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                a(bm[r * WW + (o >> 5)]);
                            a.fetch_or(1u << (o & 31));
                        }
                    }
                sycl::group_barrier(wg);
                static_assert(WW == 64, "a lane a bitmap word");
                const uint32_t u = bm[0 * WW + tid] | bm[1 * WW + tid] | bm[2 * WW + tid] | bm[3 * WW + tid];
                int at = sycl::exclusive_scan_over_group(wg, (int) sycl::popcount(u), sycl::plus<int>());
                for (uint32_t x = u; x != 0u; x &= x - 1u) ls[at++] = uint16_t(tid * 32 + sycl::ctz(x));
                if (tid == 63) n_s[0] = at;
                sycl::group_barrier(wg);
                const int n_u = n_s[0];

                for (int u0 = 0; u0 < n_u; u0 += SS) {
                    {   // Q.K: sub-group s handles 8 cells (j = u0 + s * 8 + lane)
                        const int j = u0 + s * 8 + lane;
                        const int o = j < n_u ? int(ls[j]) : -1;
                        const size_t k_row = (size_t) (w0 + (o < 0 ? 0 : o));
                        sycl::half* my_bk = bk + s * 128;
                        float* my_t = tmp + s * 64;
                        if constexpr (IS_Q8) {
                            const int8_t* kcp = kq8.codes + k_row * k_cs + (size_t) kvh * D;
                            const uint16_t* ksp = kq8.scales + k_row * k_ss + (size_t) kvh * (D >> 5);
                            float qscore[R][G];
#pragma unroll
                            for (int r = 0; r < R; ++r)
#pragma unroll
                                for (int hd = 0; hd < G; ++hd) qscore[r][hd] = 0.0f;
#pragma unroll 1
                            for (int b = 0; b < D / 32; ++b) {
                                // Factor sc_k out per 32-dim Q8_0 block: int8 codes [-127, 127] are exact in FP16.
                                const float sc_k = half_to_float(kv_q8_finite_hbits(ksp[b]));
                                TC bacc[R];
#pragma unroll
                                for (int r = 0; r < R; ++r) mx::joint_matrix_fill(sg, bacc[r], 0.0f);
#pragma unroll
                                for (int sub = 0; sub < 2; ++sub) {
                                    const int k = b * 2 + sub;
                                    const sycl::vec<int8_t, 8> c0 =
                                        *reinterpret_cast<const sycl::vec<int8_t, 8>*>(kcp + k * 16);
                                    const sycl::vec<int8_t, 8> c1 =
                                        *reinterpret_cast<const sycl::vec<int8_t, 8>*>(kcp + k * 16 + 8);
                                    sycl::vec<uint16_t, 8> h0, h1;
#pragma unroll
                                    for (int e = 0; e < 8; ++e) {
                                        h0[e] = sycl::bit_cast<uint16_t>(sycl::half(float(c0[e])));
                                        h1[e] = sycl::bit_cast<uint16_t>(sycl::half(float(c1[e])));
                                    }
                                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(reinterpret_cast<uint16_t*>(my_bk + lane * 16)) = h0;
                                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(reinterpret_cast<uint16_t*>(my_bk + lane * 16 + 8)) = h1;
                                    sycl::group_barrier(sg);
                                    TB mb;
                                    mx::joint_matrix_load(sg, mb, lp_h(my_bk), 16);
#pragma unroll
                                    for (int r = 0; r < R; ++r) {
                                        const int qr = sycl::min(qi0 + r, rows - 1);
#pragma unroll
                                        for (int lv = 0; lv < 2; ++lv) {
                                            const sycl::half* base =
                                                reinterpret_cast<const sycl::half*>(q16 + (((size_t) qr * n_kv + kvh) * 2 + lv) * (G * D));
                                            TA ma;
                                            mx::joint_matrix_load(sg, ma, gp_h(base + k * 16), D);
                                            mx::joint_matrix_mad(sg, bacc[r], ma, mb, bacc[r]);
                                        }
                                    }
                                    sycl::group_barrier(sg);
                                }
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    mx::joint_matrix_store(sg, bacc[r], lp_f(my_t), 8, mx::layout::row_major);
                                    sycl::group_barrier(sg);
#pragma unroll
                                    for (int hd = 0; hd < G; ++hd)
                                        qscore[r][hd] = sycl::fma(my_t[hd * 8 + lane], sc_k, qscore[r][hd]);
                                    sycl::group_barrier(sg);
                                }
                            }
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const bool in = o >= 0 && ((bm[r * WW + (o >> 5)] >> (o & 31)) & 1u);
#pragma unroll
                                for (int hd = 0; hd < G; ++hd)
                                    sc[(r * G + hd) * SS + s * 8 + lane] = in ? qscore[r][hd] * scale : -kFltMax;
                            }
                        } else {
                            const uint16_t* kp = keys + k_row * kv_row + (size_t) kvh * D;
                            TC acc[R];
#pragma unroll
                            for (int r = 0; r < R; ++r) mx::joint_matrix_fill(sg, acc[r], 0.0f);
#pragma unroll 1
                            for (int k = 0; k < D / 16; ++k) {
                                const sycl::vec<uint16_t, 8> v0 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(kp + k * 16);
                                const sycl::vec<uint16_t, 8> v1 = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(kp + k * 16 + 8);
                                *reinterpret_cast<sycl::vec<uint16_t, 8>*>(reinterpret_cast<uint16_t*>(my_bk + lane * 16)) = v0;
                                *reinterpret_cast<sycl::vec<uint16_t, 8>*>(reinterpret_cast<uint16_t*>(my_bk + lane * 16 + 8)) = v1;
                                sycl::group_barrier(sg);
                                TB mb;
                                mx::joint_matrix_load(sg, mb, lp_h(my_bk), 16);
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    const int qr = sycl::min(qi0 + r, rows - 1);
#pragma unroll
                                    for (int lv = 0; lv < 2; ++lv) {
                                        const sycl::half* base =
                                            reinterpret_cast<const sycl::half*>(q16 + (((size_t) qr * n_kv + kvh) * 2 + lv) * (G * D));
                                        TA ma;
                                        mx::joint_matrix_load(sg, ma, gp_h(base + k * 16), D);
                                        mx::joint_matrix_mad(sg, acc[r], ma, mb, acc[r]);
                                    }
                                }
                                sycl::group_barrier(sg);
                            }
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const bool in = o >= 0 && ((bm[r * WW + (o >> 5)] >> (o & 31)) & 1u);
                                mx::joint_matrix_store(sg, acc[r], lp_f(my_t), 8, mx::layout::row_major);
                                sycl::group_barrier(sg);
#pragma unroll
                                for (int hd = 0; hd < G; ++hd)
                                    sc[(r * G + hd) * SS + s * 8 + lane] = in ? my_t[hd * 8 + lane] * scale : -kFltMax;
                                sycl::group_barrier(sg);
                            }
                        }
                    }
                    sycl::group_barrier(wg);
                    {   // softmax of column col over cells HC hf .. HC hf + HC - 1 (lane ^ 1 stays in same 8-lane sg)
                        float xs[HC];
#pragma unroll
                        for (int c = 0; c < HC; c += 8) {
                            const sycl::vec<float, 8> v = *reinterpret_cast<const sycl::vec<float, 8>*>(sc + col * SS + hf * HC + c);
#pragma unroll
                            for (int e = 0; e < 8; ++e) xs[c + e] = v[e];
                        }
                        float mxv = -kFltMax;
#pragma unroll
                        for (int c = 0; c < HC; ++c) mxv = sycl::fmax(mxv, xs[c]);
                        mxv = sycl::fmax(mxv, sycl::permute_group_by_xor(sg, mxv, 1));
                        const float m_new = sycl::fmax(m_c, mxv);
                        const float a = (m_c > -kFltMax * 0.5f) ? sycl::exp(m_c - m_new) : 0.0f;
                        float sum = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; c += 8) {
                            sycl::vec<uint16_t, 8> pv;
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float x = xs[c + e];
                                const sycl::half ph = sycl::half(x > -kFltMax * 0.5f ? sycl::exp(x - m_new) : 0.0f);
                                pv[e] = sycl::bit_cast<uint16_t>(ph);
                                sum += float(ph);
                            }
                            *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pt + col * SS + hf * HC + c) = pv;
                        }
                        const float other = sycl::permute_group_by_xor(sg, sum, 1);
                        sum = hf == 0 ? sum + other : other + sum;
                        l_c = l_c * a + sum;
                        m_c = m_new;
                        if (hf == 0) al[col] = a;
                    }
                    sycl::group_barrier(wg);
                    // P.V: sub-group s owns 32 dims (s*32 .. s*32+31) and all 32 columns (4 x 8)
                    float* my_t = tmp + s * 64;
                    if (!first_step) {
#pragma unroll
                        for (int p = 0; p < 4; ++p)
#pragma unroll
                            for (int dt = 0; dt < 4; ++dt) {
                                mx::joint_matrix_store(sg, acc_o[p][dt], lp_f(my_t), 8, mx::layout::row_major);
                                sycl::group_barrier(sg);
#pragma unroll
                                for (int rl = 0; rl < 8; ++rl) my_t[rl * 8 + lane] *= al[8 * p + rl];
                                sycl::group_barrier(sg);
                                mx::joint_matrix_load(sg, acc_o[p][dt], lp_f(my_t), 8, mx::layout::row_major);
                            }
                    }
                    first_step = false;
                    sycl::half* my_sv = sv + s * 512;
                    sycl::half* my_sv_lo = reinterpret_cast<sycl::half*>(sc) + s * 512;
                    sycl::half* pt_h = reinterpret_cast<sycl::half*>(pt);
#pragma unroll 1
                    for (int kc = 0; kc < SS / 16; ++kc) {
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int cl = cc * 8 + lane;
                            const int j = u0 + kc * 16 + cl;
                            const int o = j < n_u ? int(ls[j]) : 0;
                            const size_t v_row = (size_t) (w0 + o);
                            if constexpr (IS_Q8) {
                                // Sub-group s owns dims s*32 .. s*32+31, which is Q8_0 block s.
                                const int8_t* vcp = vq8.codes + v_row * v_cs + (size_t) kvh * D + s * 32;
                                const float sc_v =
                                    half_to_float(kv_q8_finite_hbits(vq8.scales[v_row * v_ss + (size_t) kvh * (D >> 5) + s]));
#pragma unroll
                                for (int dt = 0; dt < 4; ++dt) {
                                    const sycl::vec<int8_t, 8> cv =
                                        *reinterpret_cast<const sycl::vec<int8_t, 8>*>(vcp + dt * 8);
#pragma unroll
                                    for (int e = 0; e < 8; ++e) {
                                        const float v_f = float(cv[e]) * sc_v;
                                        const sycl::half v_hi = sycl::half(v_f);
                                        const sycl::half v_lo = sycl::half(v_f - float(v_hi));
                                        my_sv[(dt * 8 + e) * 16 + cl] = v_hi;
                                        my_sv_lo[(dt * 8 + e) * 16 + cl] = v_lo;
                                    }
                                }
                            } else {
                                const uint16_t* vp = vals + v_row * kv_row + (size_t) kvh * D + s * 32;
#pragma unroll
                                for (int dt = 0; dt < 4; ++dt) {
                                    const sycl::vec<uint16_t, 8> vv =
                                        *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(vp + dt * 8);
#pragma unroll
                                    for (int e = 0; e < 8; ++e)
                                        my_sv[(dt * 8 + e) * 16 + cl] = sycl::bit_cast<sycl::half>(vv[e]);
                                }
                            }
                        }
                        sycl::group_barrier(sg);
                        TA ma[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            mx::joint_matrix_load(sg, ma[p], lp_h(pt_h + (8 * p) * SS + kc * 16), SS);
#pragma unroll
                        for (int dt = 0; dt < 4; ++dt) {
                            TB mb;
                            mx::joint_matrix_load(sg, mb, lp_h(my_sv + (8 * dt) * 16), 16);
#pragma unroll
                            for (int p = 0; p < 4; ++p)
                                mx::joint_matrix_mad(sg, acc_o[p][dt], ma[p], mb, acc_o[p][dt]);
                            if constexpr (IS_Q8) {
                                TB mb_lo;
                                mx::joint_matrix_load(sg, mb_lo, lp_h(my_sv_lo + (8 * dt) * 16), 16);
#pragma unroll
                                for (int p = 0; p < 4; ++p)
                                    mx::joint_matrix_mad(sg, acc_o[p][dt], ma[p], mb_lo, acc_o[p][dt]);
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                    sycl::group_barrier(wg);
                }
            }

            sycl::group_barrier(wg);
            if (hf == 0) sc[col] = l_c;
            sycl::group_barrier(wg);
            float* my_t = tmp + s * 64;
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    mx::joint_matrix_store(sg, acc_o[p][dt], lp_f(my_t), 8, mx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int rl = 0; rl < 8; ++rl) {
                        const int c = 8 * p + rl, r = c / G, hd = c % G;
                        if (qi0 + r >= rows) continue;
                        const float l = sc[c];
                        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
                        float* o = out + ((size_t) (qi0 + r) * n_head + (size_t) kvh * G + hd) * D + s * 32 + 8 * dt;
                        o[lane] = my_t[rl * 8 + lane] * inv;
                    }
                    sycl::group_barrier(sg);
                }
        });
    });
}

// order_key(): a score's bits as an unsigned key that orders as the floats do (NaN lowest)
inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

bool g_qsa_g8 = true;   // q4_qsa_attend_g8(): tests compare the two batch instances

}  // namespace

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    const long long pos_l = (long long) pos, turn_l = (long long) turn0;
    if (rows <= kIdxRawRing - idx_block) {
        // q4_idx_store_pool_small_kernel: pools completed blocks and writes the raw keys to the ring in one launch
        with_local(stream, grid(rows, 1, 1, idx_dim), 256 + 8, 0, [=](const sycl::nd_item<3>& it, float* lf, int*) {
            float* s_vec = lf;
            float* s_part = lf + 256;
            const Cu cu{it};
            const int t = cu.bx();
            const int d = cu.tx();
            const long long p0 = at ? at[0] : pos_l;
            const long long t0 = at ? at[1] : turn_l;
            const long long p = p0 + t;
            if (p % idx_block == idx_block - 1) {
                const long long b = p / idx_block;
                const long long turn_first = t0 + t - (idx_block - 1);
                const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
                pool_and_rope_block(it, idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim, idx_dim,
                                    idx_block, n_rot, theta_scale, sections, p, p0, turn_first, ax, eps, s_vec, s_part);
            }
            idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
        });
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        // q4_idx_pool_only_kernel: completed blocks, the ring untouched
        with_local(stream, grid(rows, 1, 1, idx_dim), 256 + 8, 0, [=](const sycl::nd_item<3>& it, float* lf, int*) {
            float* s_vec = lf;
            float* s_part = lf + 256;
            const Cu cu{it};
            const int t = cu.bx();
            const long long p = pos_l + t;
            if (p % idx_block != idx_block - 1) return;
            const long long b = p / idx_block;
            const long long turn_first = turn_l + t - (idx_block - 1);
            const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
            pool_and_rope_block(it, idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim, idx_dim,
                                idx_block, n_rot, theta_scale, sections, p, pos_l, turn_first, ax, eps, s_vec, s_part);
        });
        // q4_idx_save_tail_kernel: the last idx_block - 1 raw keys into the ring
        q(stream).parallel_for(grid(1, 1, 1, idx_dim), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const int d = (int) it.get_local_id(2);
            const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
            const int first = rows - keep;
            for (int t = first; t < rows; ++t) {
                const long long p = pos_l + t;
                idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
            }
        });
    }
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    const Q4IdxSeqs sq = seqs;
    with_local(stream, grid(rows, 1, 1, idx_dim), 256 + 8, 0, [=](const sycl::nd_item<3>& it, float* lf, int*) {
        float* s_vec = lf;
        float* s_part = lf + 256;
        const Cu cu{it};
        const int r = cu.bx();
        const int d = cu.tx();
        const long long p = at[2 * r];
        const long long trn = at[2 * r + 1];
        float* ring = pick(sq.raw_ring, r);
        // A sequence in step() has 1 row, or 2 consecutive rows (r-1 and r) with --batch-mtp.
        const bool prev_same = (r > 0 && pick(sq.raw_ring, r > 0 ? r - 1 : 0) == ring);
        const long long p0 = prev_same ? at[2 * (r - 1)] : p;
        const float* raw_cur = idx_kraw + (size_t) (prev_same ? (r - 1) : r) * idx_dim;
        if (p % idx_block == idx_block - 1) {
            const long long b = p / idx_block;
            const long long turn_first = trn - (idx_block - 1);
            pool_and_rope_block(it, raw_cur, ring, w_k_norm, pick(sq.pool, r) + (size_t) b * idx_dim, idx_dim,
                                idx_block, n_rot, theta_scale, sections, p, p0, turn_first, nullptr, eps, s_vec, s_part);
        }
        ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
    });
}

namespace {
// q4_qsa_score_batch_force() (poly_tests/qsa_score_test.cpp): 1 or 0 whatever STRATA_SYCL_Q4_IDX_BATCH says and
// however many rows, -1 follows the switch.  Below 8 rows (a verify window) the 8-token kernel leaves lanes idle and
// is slower on an Arc B390 (2 rows over 8,192 blocks: 149 us against 47), so those keep a sub-group a block and token.
// Unset STRATA_SYCL_Q4_IDX_BATCH defaults on where has_2d_block_io() holds (Xe2+) and off on non-Xe2 (DG2).
int g_idx_batch_force = -1;
bool idx_batch_on(int rows) {
    if (g_idx_batch_force >= 0) return g_idx_batch_force != 0;
    if (rows < 8) return false;
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SYCL_Q4_IDX_BATCH");
        if (e && *e) return e[0] != '0';
        return strata::poly::xe::has_2d_block_io(strata::gpu::sycl_queue(nullptr).get_device());
    }();
    return on;
}
}  // namespace
void q4_qsa_score_batch_force(int v) { g_idx_batch_force = v; }

namespace {
// Opt-in STRATA_SYCL_Q4_IDX_XMX=1: a prompt batch's block scores on the fp16 XMX engines.  The
// queries and the pooled keys as fp16 hi + lo (hi = half(x), lo = half(x - hi)); each dot is hi.hi + lo.hi + hi.lo
// (lo.lo left out), float sums.  A sub-group of 16 takes 16 blocks (a lane a block: dpas B) and 8 tokens (4 dpas A
// tiles of 2 tokens x 4 heads), so a lane ends with each token's 4 head dots in registers and adds their relus in the
// kernels' order of heads; no exchanges and no product in memory.  Other bits than the default kernels.  From 64 rows,
// without a card position.
int g_idx_xmx_force = -1;
bool idx_xmx_on(int rows, const long long* at, void* stream) {
    if (g_idx_batch_force >= 0 || at) return false;
    if (!strata::poly::xe::has_2d_block_io(q(stream).q.get_device())) return false;
    if (g_idx_xmx_force >= 0) return g_idx_xmx_force != 0;
    static const bool env_on = [] {
        const char* e = std::getenv("STRATA_SYCL_Q4_IDX_XMX");
        return e && e[0] == '1';
    }();
    return env_on && rows >= 64;
}

// DG2 (Alchemist) SIMD8 dpas.8x8x16 QSA prompt indexer scorer.
// Gated on !has_2d_block_io(dev) && has_xmx_fp16_n8(dev) && has_xmx_bf16_n8(dev) (leaves Xe2/Battlemage untouched).
// Unset STRATA_SYCL_Q4_IDX_XMX defaults ON on DG2 using 3-term BF16 hi+lo (~3.9e-5 max err, 100% Recall@512, full
// FP32 exponent range with zero overflow/clamping); STRATA_SYCL_Q4_IDX_XMX=0 falls back to exact FP32.
bool idx_xmx_dg2_on(int rows, const float* idx_q, const float* idx_pool, void* stream) {
    if (g_idx_batch_force >= 0) return false;
    if (((reinterpret_cast<uintptr_t>(idx_q) | reinterpret_cast<uintptr_t>(idx_pool)) & 15u) != 0u) return false;
    const sycl::device dev = q(stream).q.get_device();
    if (strata::poly::xe::has_2d_block_io(dev)) return false;
    if (!strata::poly::xe::has_xmx_fp16_n8(dev) || !strata::poly::xe::has_xmx_bf16_n8(dev)) return false;
    if (g_idx_xmx_force >= 0) return g_idx_xmx_force != 0;
    if (rows < 32) return false;
    static const bool env_on = [] {
        const char* e = std::getenv("STRATA_SYCL_Q4_IDX_XMX");
        if (e && *e) return e[0] != '0';
        return true;
    }();
    return env_on;
}

template <int GRF, class F> struct IdxSg8Kernel {
    F f;
    void operator()(sycl::nd_item<2> it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace ex = sycl::ext::oneapi::experimental;
        return ex::properties{sycl::ext::intel::experimental::grf_size<GRF>, ex::sub_group_size<8>};
    }
};

// Branchless round-to-nearest-even float -> bf16 (keeps +/-inf, qNaN, and +/-0; avoids branching in the hot SLM load).
inline uint16_t idx_f2bf_rn(float f) {
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
inline float idx_bf2f(uint16_t b) { return sycl::bit_cast<float>(uint32_t(b) << 16); }

// Q-stationary DG2 SIMD8 dpas.8x8x16 BF16 hi+lo scorer for Qwen4 (idx_heads == 4, idx_dim == 128).
// Each sub-group of 8 lanes owns 2 tokens x 4 heads = 8 rows (one M=8 dpas tile), keeping Q in registers
// across its contiguous range of pooled key blocks. Lane l holds block n = l in C[0..7, l], so all 4 heads
// of each token sit in the same lane with zero cross-lane reductions or score-buffer atomics.
// Each value is split as hi = bf16(x), lo = bf16(x - hi) and summed via hi.hi + lo.hi + hi.lo in FP32
// (~16-bit mantissa, full FP32 exponent range without clamping/scaling). Pooled keys stream through
// XOR-swizzled SLM (BN = TN * 8 blocks/step, bank-conflict-free u4a loads), and uncommitted blocks
// (gb >= hi) are never read from global memory.
template <int SR, int TN, int GRF>
void idx_score_xmx_sg8_bf16_hl(void* stream, const float* idx_q, const float* idx_pool, float* score,
                               int score_stride, int max_blocks, int idx_block, long long pos_l, int rows,
                               const long long* at) {
    constexpr int D = 128, H = 4, KK = 8;
    constexpr int BT = SR * 2;
    constexpr int BN = TN * 8;
    constexpr int N_TILES = TN;
    constexpr int WG_TH = SR * 8;
    static_assert(WG_TH <= 256, "keep DG2 SG8 work-group <= 256 work-items");
    constexpr int B_DW = 2 * KK * N_TILES * 64;
    static_assert(size_t(B_DW) * 4 <= 65536, "SLM exceeds 64 KiB");

    const int tiles = (rows + BT - 1) / BT;
    const int stages = (max_blocks + BN - 1) / BN;
    // Target 112 work-groups (4 WGs/Xe-core on Arc A750) while avoiding empty stripes.
    const int want_stripes = std::min(stages, std::max(1, (112 + tiles - 1) / tiles));
    const int per_st = (stages + want_stripes - 1) / want_stripes;
    const int stripes = (stages + per_st - 1) / per_st;

    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(B_DW), h);
        auto body = [=](sycl::nd_item<2> it) {
            auto sg = it.get_sub_group();
            const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int tid = int(it.get_local_linear_id());
            const int q0 = int(it.get_group(0)) * BT;
            const int q_end = sycl::min(q0 + BT, rows);
            const long long p0 = at ? at[0] : pos_l;
            const long long hi_nv = (p0 + q_end) / idx_block;
            const int hi = int(sycl::clamp<long long>(hi_nv, 0LL, (long long) max_blocks));
            const int g_x = int(it.get_group(1));
            const int first = g_x * per_st * BN;
            const int b_limit = sycl::min(max_blocks, first + per_st * BN);
            const int active_end = sycl::min(b_limit, hi);
            const float inv_sqrt_d = sycl::rsqrt(float(D));
            uint32_t* bs = slm.template get_multi_ptr<sycl::access::decorated::no>().get();

            const int my_t0 = q0 + sgi * 2;
            const int my_t1 = my_t0 + 1;
            const int nv0 = (my_t0 < rows)
                ? int(sycl::clamp<long long>((p0 + my_t0 + 1) / idx_block, 0LL, (long long) max_blocks)) : 0;
            const int nv1 = (my_t1 < rows)
                ? int(sycl::clamp<long long>((p0 + my_t1 + 1) / idx_block, 0LL, (long long) max_blocks)) : 0;
            const int min_nv = sycl::min(nv0, nv1);

            xe::i8v qa_h[KK], qa_l[KK];
#pragma unroll
            for (int k = 0; k < KK; ++k) {
                const int d = k * 16 + lane * 2;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int qt = my_t0 + (r >> 2), qh = r & 3;
                    float x0 = 0.0f, x1 = 0.0f;
                    if (qt < rows) {
                        const sycl::float2 v =
                            *reinterpret_cast<const sycl::float2*>(idx_q + (size_t(qt) * H + qh) * D + d);
                        x0 = v.x();
                        x1 = v.y();
                    }
                    const uint16_t h0 = idx_f2bf_rn(x0), h1 = idx_f2bf_rn(x1);
                    const uint16_t l0 = idx_f2bf_rn(x0 - idx_bf2f(h0)), l1 = idx_f2bf_rn(x1 - idx_bf2f(h1));
                    qa_h[k][r] = int(uint32_t(h0) | (uint32_t(h1) << 16));
                    qa_l[k][r] = int(uint32_t(l0) | (uint32_t(l1) << 16));
                }
            }

            const int flip_l = (lane >> 2) & 1;
            int b0 = first;
            for (; b0 < active_end; b0 += BN) {
                constexpr int N_SEG = BN * KK;
                for (int idx = tid; idx < N_SEG; idx += WG_TH) {
                    const int r = idx / KK, kk = idx % KK;
                    const int gb = b0 + r;
                    uint32_t h8[8], l8[8];
                    if (gb < hi) {
                        const float* kp = idx_pool + size_t(gb) * D + kk * 16;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(kp + j * 4);
                            const uint16_t h0 = idx_f2bf_rn(v.x()), h1 = idx_f2bf_rn(v.y());
                            const uint16_t h2 = idx_f2bf_rn(v.z()), h3 = idx_f2bf_rn(v.w());
                            h8[2 * j] = uint32_t(h0) | (uint32_t(h1) << 16);
                            h8[2 * j + 1] = uint32_t(h2) | (uint32_t(h3) << 16);
                            const uint16_t l0 = idx_f2bf_rn(v.x() - idx_bf2f(h0));
                            const uint16_t l1 = idx_f2bf_rn(v.y() - idx_bf2f(h1));
                            const uint16_t l2 = idx_f2bf_rn(v.z() - idx_bf2f(h2));
                            const uint16_t l3 = idx_f2bf_rn(v.w() - idx_bf2f(h3));
                            l8[2 * j] = uint32_t(l0) | (uint32_t(l1) << 16);
                            l8[2 * j + 1] = uint32_t(l2) | (uint32_t(l3) << 16);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            h8[j] = 0u;
                            l8[j] = 0u;
                        }
                    }
                    const int nt = r >> 3, ri = r & 7, flip = (ri >> 2) & 1;
                    uint32_t* t_h = bs + (kk * N_TILES + nt) * 64;
                    uint32_t* t_l = bs + (KK * N_TILES + kk * N_TILES + nt) * 64;
                    *reinterpret_cast<xe::u4a*>(t_h + (ri * 2 + (0 ^ flip)) * 4) =
                        *reinterpret_cast<const xe::u4a*>(h8 + 0);
                    *reinterpret_cast<xe::u4a*>(t_h + (ri * 2 + (1 ^ flip)) * 4) =
                        *reinterpret_cast<const xe::u4a*>(h8 + 4);
                    *reinterpret_cast<xe::u4a*>(t_l + (ri * 2 + (0 ^ flip)) * 4) =
                        *reinterpret_cast<const xe::u4a*>(l8 + 0);
                    *reinterpret_cast<xe::u4a*>(t_l + (ri * 2 + (1 ^ flip)) * 4) =
                        *reinterpret_cast<const xe::u4a*>(l8 + 4);
                }
                sycl::group_barrier(it.get_group());

                xe::f8v acc[TN];
#pragma unroll
                for (int nt = 0; nt < TN; ++nt) acc[nt] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < KK; ++kk) {
#pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        const uint32_t* th = bs + (kk * N_TILES + nt) * 64;
                        const uint32_t* tl = bs + (KK * N_TILES + kk * N_TILES + nt) * 64;
                        const xe::u4a bh0 = *reinterpret_cast<const xe::u4a*>(th + (lane * 2 + (0 ^ flip_l)) * 4);
                        const xe::u4a bh1 = *reinterpret_cast<const xe::u4a*>(th + (lane * 2 + (1 ^ flip_l)) * 4);
                        const xe::u4a bl0 = *reinterpret_cast<const xe::u4a*>(tl + (lane * 2 + (0 ^ flip_l)) * 4);
                        const xe::u4a bl1 = *reinterpret_cast<const xe::u4a*>(tl + (lane * 2 + (1 ^ flip_l)) * 4);
                        const xe::i8v bvh{int(bh0[0]), int(bh0[1]), int(bh0[2]), int(bh0[3]),
                                          int(bh1[0]), int(bh1[1]), int(bh1[2]), int(bh1[3])};
                        const xe::i8v bvl{int(bl0[0]), int(bl0[1]), int(bl0[2]), int(bl0[3]),
                                          int(bl1[0]), int(bl1[1]), int(bl1[2]), int(bl1[3])};
                        acc[nt] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, qa_h[kk], bvh, acc[nt], xe::kBf16AB);
                        acc[nt] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, qa_l[kk], bvh, acc[nt], xe::kBf16AB);
                        acc[nt] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, qa_h[kk], bvl, acc[nt], xe::kBf16AB);
                    }
                }
                sycl::group_barrier(it.get_group());

                if (b0 + BN <= min_nv) {
                    float* dst0 = score + size_t(my_t0) * score_stride + b0 + lane;
                    float* dst1 = score + size_t(my_t1) * score_stride + b0 + lane;
#pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        float s0 = 0.0f, s1 = 0.0f;
                        s0 += acc[nt][0] > 0.0f ? acc[nt][0] : 0.0f;
                        s0 += acc[nt][1] > 0.0f ? acc[nt][1] : 0.0f;
                        s0 += acc[nt][2] > 0.0f ? acc[nt][2] : 0.0f;
                        s0 += acc[nt][3] > 0.0f ? acc[nt][3] : 0.0f;
                        s1 += acc[nt][4] > 0.0f ? acc[nt][4] : 0.0f;
                        s1 += acc[nt][5] > 0.0f ? acc[nt][5] : 0.0f;
                        s1 += acc[nt][6] > 0.0f ? acc[nt][6] : 0.0f;
                        s1 += acc[nt][7] > 0.0f ? acc[nt][7] : 0.0f;
                        dst0[nt * 8] = s0 * inv_sqrt_d;
                        dst1[nt * 8] = s1 * inv_sqrt_d;
                    }
                    continue;
                }
#pragma unroll
                for (int nt = 0; nt < TN; ++nt) {
                    const int b = b0 + nt * 8 + lane;
                    if (b < max_blocks) {
                        if (my_t0 < rows) {
                            float s0 = 0.0f;
                            s0 += acc[nt][0] > 0.0f ? acc[nt][0] : 0.0f;
                            s0 += acc[nt][1] > 0.0f ? acc[nt][1] : 0.0f;
                            s0 += acc[nt][2] > 0.0f ? acc[nt][2] : 0.0f;
                            s0 += acc[nt][3] > 0.0f ? acc[nt][3] : 0.0f;
                            score[size_t(my_t0) * score_stride + b] =
                                (b >= nv0) ? -std::numeric_limits<float>::infinity() : s0 * inv_sqrt_d;
                        }
                        if (my_t1 < rows) {
                            float s1 = 0.0f;
                            s1 += acc[nt][4] > 0.0f ? acc[nt][4] : 0.0f;
                            s1 += acc[nt][5] > 0.0f ? acc[nt][5] : 0.0f;
                            s1 += acc[nt][6] > 0.0f ? acc[nt][6] : 0.0f;
                            s1 += acc[nt][7] > 0.0f ? acc[nt][7] : 0.0f;
                            score[size_t(my_t1) * score_stride + b] =
                                (b >= nv1) ? -std::numeric_limits<float>::infinity() : s1 * inv_sqrt_d;
                        }
                    }
                }
            }
            for (; b0 < b_limit; b0 += BN) {
                const int nb_here = sycl::min(BN, b_limit - b0);
                const int q_cnt = q_end - q0;
                for (int e = tid; e < q_cnt * nb_here; e += WG_TH) {
                    const int qr = e / nb_here, bc = e - qr * nb_here;
                    score[size_t(q0 + qr) * score_stride + b0 + bc] = -std::numeric_limits<float>::infinity();
                }
            }
        };
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(tiles), size_t(stripes) * WG_TH),
                                         sycl::range<2>(1, WG_TH)),
                       IdxSg8Kernel<GRF, decltype(body)>{body});
    });
}
uint16_t* g_idx_h = nullptr;
size_t g_idx_h_cap = 0;
constexpr int kIdxTok = 8;   // tokens a sub-group

void idx_score_xmx(void* stream, const float* idx_q, const float* idx_pool, float* score, int score_stride,
                   int max_blocks, int idx_block, long long pos, int rows) {
    constexpr int D = 128;
    const int rows_pad = (rows + kIdxTok - 1) / kIdxTok * kIdxTok;
    const int mb_pad = (max_blocks + 15) / 16 * 16;
    const size_t nq = (size_t) rows_pad * 4 * D, nk = (size_t) mb_pad * D;   // halves a level
    const size_t need = 2 * nq + 2 * nk;
    sycl::queue& qq = q(stream).q;
    if (need > g_idx_h_cap) {
        qq.wait();
        if (g_idx_h) sycl::free(g_idx_h, qq);
        g_idx_h = sycl::malloc_device<uint16_t>(need, qq);
        if (!g_idx_h) throw std::runtime_error("q4_qsa_score: no memory for the IDX_XMX halves");
        g_idx_h_cap = need;
    }
    uint16_t* qh = g_idx_h;          // [hi, lo][token * 4 + head][128]
    uint16_t* kh = g_idx_h + 2 * nq; // [hi, lo][block][128]
    const size_t nqv = (size_t) rows * 4 * D, nkv = (size_t) max_blocks * D;
    q(stream).parallel_for(sycl::range<1>(nq + nk), [=](sycl::id<1> i) {
        const size_t e = i[0];
        const bool isq = e < nq;
        const size_t x_at = isq ? e : e - nq;
        const float x = isq ? (x_at < nqv ? idx_q[x_at] : 0.0f) : (x_at < nkv ? idx_pool[x_at] : 0.0f);
        const sycl::half hi = sycl::half(sycl::clamp(x, -65504.0f, 65504.0f));
        const sycl::half lo = sycl::half(x - float(hi));
        uint16_t* dst = isq ? qh : kh;
        const size_t lvl = isq ? nq : nk;
        dst[x_at] = sycl::bit_cast<uint16_t>(hi);
        dst[x_at + lvl] = sycl::bit_cast<uint16_t>(lo);
    });
    const size_t sgs = (size_t) (mb_pad / 16) * (rows_pad / kIdxTok);
    constexpr int kWgSg = 4;
    const size_t wgs = (sgs + kWgSg - 1) / kWgSg;
    const int nbg = mb_pad / 16;
    q(stream).parallel_for(sycl::nd_range<1>(wgs * kWgSg * 16, kWgSg * 16), grf256_sg16<sycl::nd_item<1>>([=](sycl::nd_item<1> it) {
        const int lane = (int) it.get_sub_group().get_local_linear_id();
        const size_t sgid = it.get_global_id(0) / 16;
        if (sgid >= sgs) return;
        const int bg = (int) (sgid % nbg), tg = (int) (sgid / nbg);
        const int b = bg * 16 + lane, t0 = tg * kIdxTok;
        const uint16_t* kp_hi = kh + (size_t) b * D;
        const uint16_t* kp_lo = kp_hi + nk;
        xe::f8v acc[kIdxTok / 2];
#pragma unroll
        for (int p = 0; p < kIdxTok / 2; ++p) acc[p] = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < D / 32; ++k2) {
            const xe::i8v bh0 = *reinterpret_cast<const xe::i8v*>(kp_hi + k2 * 32);
            const xe::i8v bh1 = *reinterpret_cast<const xe::i8v*>(kp_hi + k2 * 32 + 16);
            const xe::i8v bl0 = *reinterpret_cast<const xe::i8v*>(kp_lo + k2 * 32);
            const xe::i8v bl1 = *reinterpret_cast<const xe::i8v*>(kp_lo + k2 * 32 + 16);
#pragma unroll
            for (int p = 0; p < kIdxTok / 2; ++p) {
                xe::i2v co;
                co.x = k2 * 32;
                co.y = (t0 + 2 * p) * 4;
                xe::u16x16 ah, al;
                __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, qh, D * 2, rows_pad * 4, D * 2, co, &ah);
                __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, qh + nq, D * 2, rows_pad * 4, D * 2, co, &al);
                acc[p] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(ah.lo), bh0, acc[p], xe::kFp16AB);
                acc[p] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(ah.hi), bh1, acc[p], xe::kFp16AB);
                acc[p] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(al.lo), bh0, acc[p], xe::kFp16AB);
                acc[p] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(al.hi), bh1, acc[p], xe::kFp16AB);
                acc[p] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(ah.lo), bl0, acc[p], xe::kFp16AB);
                acc[p] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(ah.hi), bl1, acc[p], xe::kFp16AB);
            }
        }
        if (b >= max_blocks) return;
        const float inv_sqrt_d = sycl::rsqrt(float(D));
#pragma unroll
        for (int p = 0; p < kIdxTok / 2; ++p)
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int t = t0 + 2 * p + u;
                if (t >= rows) continue;
                const long long nv = (pos + t + 1) / idx_block;
                float total = 0.0f;
#pragma unroll
                for (int hd = 0; hd < 4; ++hd) {
                    const float d = acc[p][u * 4 + hd];
                    total += d > 0.0f ? d : 0.0f;
                }
                score[(size_t) t * score_stride + b] = b >= nv ? -std::numeric_limits<float>::infinity() : total * inv_sqrt_d;
            }
    }));
}
}  // namespace
void q4_qsa_score_xmx_force(int v) { g_idx_xmx_force = v; }

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    const long long pos_l = (long long) pos;
    if (idx_dim == 128 && idx_heads == 4 && idx_xmx_on(rows, at, stream)) {
        idx_score_xmx(stream, idx_q, idx_pool, score, score_stride, max_blocks, idx_block, pos_l, rows);
        return;
    }
    if (idx_dim == 128 && idx_heads == 4 && idx_xmx_dg2_on(rows, idx_q, idx_pool, stream)) {
        idx_score_xmx_sg8_bf16_hl<32, 8, 256>(stream, idx_q, idx_pool, score, score_stride, max_blocks, idx_block,
                                              pos_l, rows, at);
        return;
    }
    if (idx_dim == 128 && idx_heads == 4 && rows > 1 && idx_batch_on(rows)) {
        // A prompt's scores (Qwen4: 4 heads of 128): a sub-group a block and 8 tokens, the 32 dots of the 8 tokens' 4
        // heads summed at once by warp_sums<32>() (31 exchanges in place of 160).  Each lane's part of a dot is the
        // kernel below's expression, each dot's sum warp_sum()'s additions, a token's heads added in the same order
        // from 0: the same bits as a sub-group a block and token.  On an Arc B390 a 1,024-token batch scored 8,192
        // blocks in 20.9 ms instead of 23.7 (STRATA_SYCL_Q4_IDX_BATCH=0 takes the kernel below).  Keeping 2
        // tokens' queries in registers for 16 blocks instead (a tenth of the loads) took 27.1 ms.
        constexpr int TT = 8;
        q(stream).parallel_for(grid(groups(max_blocks, 8), groups(rows, TT), 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            const int warp = cu.tx() >> 5;
            const int lane = cu.tx() & 31;
            const int b = cu.bx() * 8 + warp;
            const int t0 = cu.by() * TT;
            if (b >= max_blocks) return;
            const float* k4 = idx_pool + (size_t) b * 128 + lane * 4;
            const float kx = k4[0], ky = k4[1], kz = k4[2], kw = k4[3];
            float v[TT * 4];
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                const int t = sycl::min(t0 + tt, rows - 1);
                const float* qt = idx_q + (size_t) t * 4 * 128 + lane * 4;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float* q4 = qt + h * 128;
                    v[tt * 4 + h] = kx * q4[0] + ky * q4[1] + kz * q4[2] + kw * q4[3];
                }
            }
            int col;
            const float d = warp_sums<TT * 4>(v, lane, col);   // col == lane: token lane / 4, head lane % 4
            const float rl = d > 0.0f ? d : 0.0f;
            const int first = lane & ~3;
            const float r0 = shfl(rl, first), r1 = shfl(rl, first + 1), r2 = shfl(rl, first + 2), r3 = shfl(rl, first + 3);
            if ((lane & 3) != 0) return;
            const int t = t0 + (lane >> 2);
            if (t >= rows) return;
            const long long p = (at ? at[0] : pos_l) + t;
            const long long nv = (p + 1) / idx_block;
            float total = 0.0f;
            total += r0;
            total += r1;
            total += r2;
            total += r3;
            score[(size_t) t * score_stride + b] =
                b >= nv ? -std::numeric_limits<float>::infinity() : total * sycl::rsqrt(float(idx_dim));
        });
        return;
    }
    // q4_qsa_score_kernel: a sub-group a block, score = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b])
    q(stream).parallel_for(grid(groups(max_blocks, 8), rows, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int warp = cu.tx() >> 5;
        const int lane = cu.tx() & 31;
        const int b = cu.bx() * 8 + warp;
        const int t = cu.by();
        if (b >= max_blocks) return;
        const long long p = (at ? at[0] : pos_l) + t;
        const long long nv = (p + 1) / idx_block;
        if (b >= nv) {
            if (lane == 0) score[(size_t) t * score_stride + b] = -std::numeric_limits<float>::infinity();
            return;
        }
        const float* kb = idx_pool + (size_t) b * idx_dim;
        const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
        const float inv_sqrt_d = sycl::rsqrt(float(idx_dim));
        float total = 0.0f;
        if (idx_dim == 128) {
            const float* k4 = kb + lane * 4;
            const float kx = k4[0], ky = k4[1], kz = k4[2], kw = k4[3];
            for (int h = 0; h < idx_heads; ++h) {
                const float* q4 = qt + h * 128 + lane * 4;
                float d = kx * q4[0] + ky * q4[1] + kz * q4[2] + kw * q4[3];
                d = warp_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = qt + (size_t) h * idx_dim;
                float d = 0.0f;
                for (int i = lane; i < idx_dim; i += WARP) d = sycl::fma(kb[i], qh[i], d);
                d = warp_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
    });
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    const long long pos_l = (long long) pos;
    // q4_qsa_topk_kernel: a 4-pass 8-bit radix top-k over the complete blocks [0, nv), the selected cells in ascending
    // order, then the tail cells.  Local ints: hist [256], s_a [256], s_b [256], s_digit, s_above.
    with_local(stream, grid(rows, 1, 1, 256), 0, 3 * 256 + 2, [=](const sycl::nd_item<3>& it, float*, int* li) {
        int* hist = li;
        int* s_a = li + 256;
        int* s_b = li + 512;
        int* s_digit = li + 768;
        int* s_above = li + 769;
        const Cu cu{it};
        const int qi = cu.bx();
        const int tid = cu.tx();
        const long long p = (at ? at[0] : pos_l) + qi;
        const int n_kv = (int) (p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = sel_ids + (size_t) qi * sel_cap;

        if (nv <= top_blocks) {
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += 256) out[j] = j;
            return;
        }

        const float* sc = score + (size_t) qi * score_stride;
        const int per = (nv + 255) / 256;
        const int b0 = tid * per;
        const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

        uint32_t prefix = 0u;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            sync_block(it);
            const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
            for (int b = b0; b < b1; ++b) {
                const uint32_t k = order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        h(hist[(k >> shift) & 255u]);
                    h.fetch_add(1);
                }
            }
            sync_block(it);
            if (tid == 0) {
                int cum = above, d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= top_blocks) break;
                    cum += hist[d];
                }
                *s_digit = d;
                *s_above = cum;
            }
            sync_block(it);
            prefix |= (uint32_t) *s_digit << shift;
            above = *s_above;
            sync_block(it);
        }

        const uint32_t thr = prefix;
        const int eq_budget = top_blocks - above;
        int gt = 0, eq = 0;
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
        s_a[tid] = gt;
        s_b[tid] = eq;
        sync_block(it);
        if (tid == 0) {
            int ag = 0, ae = 0;
            for (int i = 0; i < 256; ++i) {
                const int g = s_a[i], e = s_b[i];
                s_a[i] = ag;
                s_b[i] = ae;
                ag += g;
                ae += e;
            }
        }
        sync_block(it);
        int my_eq = eq_budget - s_b[tid];
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel_blocks = gt + my_eq;
        sync_block(it);
        s_a[tid] = sel_blocks;
        sync_block(it);
        if (tid == 0) {
            int a = 0;
            for (int i = 0; i < 256; ++i) {
                const int c = s_a[i];
                s_a[i] = a;
                a += c;
            }
        }
        sync_block(it);
        int wpos = s_a[tid] * idx_block;
        int eq_left = my_eq;
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
        if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
    });
}

void q4_qsa_attend_g8(bool on) { g_qsa_g8 = on; }
// For poly_tests/pattn_test.cpp (declared there): 1 or 0 takes attend_prompt_tile() or not whatever the environment
// says; -1 follows STRATA_SYCL_Q4_PATTN again
void q4_sycl_pattn_force(int v) { g_pattn_force = v; }
// For poly_tests/pattn_test.cpp: 1 or 0 turns attend_batch's value read-ahead on or off; -1 follows the environment
void q4_attn_vahead_force(int v) { g_vahead_force = v; }
// For poly_tests/qsa_dec_test.cpp: 1 or 0 takes the decode tile or not whatever the environment says; -1 follows it
void q4_dec_tile_force(int v) { g_dec_tile_force = v; }

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && !is_q8 && G == 8 && dim == 256 && ring == 0 && dec_tile_on(stream)) {
        const int ns = std::min(kDecTileSplits, n_chunks);
        const size_t acc_t = (size_t) rows * n_head * ns * dim, ml_t = (size_t) rows * n_head * ns;
        if (part_floats >= acc_t + 2 * ml_t) {
            uint16_t* q16 = dec_q16_buf(stream, n_head);
            q16_convert(stream, q, q16, n_head, n_kv, rows);
            attend_tile_impl<true, 1>(stream, q16, keys, vals, sel_ids, sel_cap, sel_count, nullptr, n_head, n_kv,
                                      rows, scale, part_buf, part_buf + acc_t, part_buf + acc_t + ml_t, ns);
            attend_merge(stream, part_buf, part_buf + acc_t, part_buf + acc_t + ml_t, out, ns, dim, n_head, rows);
            return;
        }
    }

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        if (is_q8) {
            if (G <= 8)
                attend_split<true, 8>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, part_acc,
                                      part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
            else
                attend_split<true, 16>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, part_acc,
                                       part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
        } else {
            if (G <= 8)
                attend_split<false, 8>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, part_acc,
                                       part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
            else
                attend_split<false, 16>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, part_acc,
                                        part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
        }
        attend_merge(stream, part_acc, part_m, part_l, out, n_chunks, dim, n_head, rows);
    } else {
        if (G == 8 && dim == 256 && ring == 0 && pattn_on(stream)) {
            const sycl::device dev = strata::sycl_dev::q(stream).q.get_device();
            if (!is_q8 && strata::poly::xe::has_2d_block_io(dev)) {
                attend_prompt_tile(stream, q, keys, vals, sel_ids, sel_cap, sel_count, out, n_head, n_kv, rows, scale);
                return;
            }
            if (!strata::poly::xe::has_2d_block_io(dev) && strata::poly::xe::has_xmx_fp16_n8(dev)) {
                if (is_q8)
                    attend_prompt_tile_sg8<true>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                                 n_head, n_kv, rows, scale);
                else
                    attend_prompt_tile_sg8<false>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                                  n_head, n_kv, rows, scale);
                return;
            }
        }
        if (G == 8 && g_qsa_g8) {
            if (is_q8)
                attend_batch<true, 8, true>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                            dim, n_head, n_kv, rows, scale, ring);
            else
                attend_batch<false, 8, true>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                             dim, n_head, n_kv, rows, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                attend_batch<true, 8, false>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                             dim, n_head, n_kv, rows, scale, ring);
            else
                attend_batch<true, 16, false>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                              dim, n_head, n_kv, rows, scale, ring);
        } else {
            if (G <= 8)
                attend_batch<false, 8, false>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                              dim, n_head, n_kv, rows, scale, ring);
            else
                attend_batch<false, 16, false>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                               dim, n_head, n_kv, rows, scale, ring);
        }
    }
}

void q4_kv_append_f16_steps(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                            int kv_stride, int64_t pos, int rows, int ring, void* stream,
                            const long long* at, uint16_t* h_keys, uint16_t* h_vals) {
    if (rows <= 0 || kv_stride <= 0) return;
    constexpr int kThreads = 256;
    constexpr int kMaxGridY = 32768;
    const unsigned gx = groups(size_t(kv_stride), kThreads);
    const long long pos_base = (long long) pos;
    for (int t0 = 0; t0 < rows; t0 += kMaxGridY) {
        const int n_chunk = (rows - t0 < kMaxGridY) ? (rows - t0) : kMaxGridY;
        q(stream).parallel_for(grid(gx, unsigned(n_chunk), 1, kThreads), [=](sycl::nd_item<3> it) {
            const Cu c{it};
            const int d = c.bx() * c.dx() + c.tx();
            if (d >= kv_stride) return;
            const int t = t0 + c.by();
            const long long p = (at ? *at : pos_base) + (long long) t;
            const long long dst_row = ring > 0 ? (p % ring) : p;
            const size_t src_idx = size_t(t) * size_t(kv_stride) + size_t(d);
            const size_t dst_idx = size_t(dst_row) * size_t(kv_stride) + size_t(d);
            const uint16_t hk = float_to_half(k[src_idx]);
            const uint16_t hv = float_to_half(v[src_idx]);
            keys[dst_idx] = hk;
            vals[dst_idx] = hv;
            if (h_keys && h_vals) {
                const size_t h_idx = size_t(p) * size_t(kv_stride) + size_t(d);
                h_keys[h_idx] = hk;
                h_vals[h_idx] = hv;
            }
        });
    }
}

void q4_kv_append_f16_seqs(const float* k, const float* v, const Q4KvF16Seqs& seqs,
                           const long long* at, int kv_stride, int rows, void* stream) {
    if (rows <= 0 || kv_stride <= 0) return;
    if (rows > Q4KvF16Seqs::kMax) throw std::invalid_argument("q4_kv_append_f16_seqs: too many rows");
    constexpr int kThreads = 256;
    const Q4KvF16Seqs sq = seqs;
    q(stream).parallel_for(grid(groups(size_t(kv_stride), kThreads), unsigned(rows), 1, kThreads),
                           [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int d = c.bx() * c.dx() + c.tx();
        if (d >= kv_stride) return;
        const int t = c.by();
        const long long dst_row = at[2 * t];
        const size_t src_idx = size_t(t) * size_t(kv_stride) + size_t(d);
        const size_t dst_idx = size_t(dst_row) * size_t(kv_stride) + size_t(d);
        pick(sq.keys, t)[dst_idx] = float_to_half(k[src_idx]);
        pick(sq.vals, t)[dst_idx] = float_to_half(v[src_idx]);
    });
}

}  // namespace strata::poly
