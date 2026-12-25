// engine/sycl/src/poly/model_ops.cpp - remaining standalone model ops from strata/poly/kernels.hpp on SYCL:
// Gemma 4 / shared elementwise & norm ops (softcap, layer_norm, scale_rows, mul_softplus, permute_groups),
// Hyper-Connections (hc_pre, hc_post, hc_head, hc_mean), card-far mirror ops (count_picks, far_plan, far_pull),
// and Clover block ops (conv4_block_silu, gdn_block).
//
// Each kernel translates src/poly/kernels.cu (and kernels_dsv4.cu for permute_groups) closely so sums execute in the
// same order.  Built with -fp-model=precise (strata_poly_sycl.cmake).
#include "dev.hpp"

#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr int kHc = 4;        // hyper-connection streams (kernels.cu's HC)
constexpr int kMixMost = 24;  // hc_mix_rows_kernel capacity (kernels.cu's MIX_MOST)

unsigned div_up(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

template <class K>
void with_local(void* stream, sycl::nd_range<3> r, size_t floats, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(floats), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, part.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// Consistent tanh avoiding Alchemist IGC builtin variance across sub-group shapes (mirrors inkling.cpp's ink_tanh).
inline float exact_tanh(float x) {
    const float ax = sycl::fabs(x);
    if (ax < 0.0005f) return x;   // |x^3 / 3| < 4.2e-11 (< 1 ULP in float32)
    if (ax > 10.0f) return sycl::copysign(1.0f, x);
    if (ax < 0.5f) {              // Pade [7/6]: avoids cancellation in 1 - exp(-2|x|) near 0
        const float x2 = x * x;
        const float num = sycl::fma(sycl::fma(sycl::fma(1.0f, x2, 378.0f), x2, 17325.0f), x2, 135135.0f);
        const float den = sycl::fma(sycl::fma(sycl::fma(28.0f, x2, 3150.0f), x2, 62370.0f), x2, 135135.0f);
        return x * (num / den);
    }
    const float e = sycl::exp(-2.0f * ax);
    return sycl::copysign((1.0f - e) / (1.0f + e), x);
}

inline float softplus_ggml(float x) { return x > 20.0f ? x : sycl::log1p(sycl::exp(x)); }

inline void comb_norm_cols(float* comb, float eps) {
    for (int dst = 0; dst < kHc; ++dst) {
        float sum = eps;
        for (int src = 0; src < kHc; ++src) sum += comb[dst + kHc * src];
        const float inv = 1.0f / sum;
        for (int src = 0; src < kHc; ++src) comb[dst + kHc * src] *= inv;
    }
}

inline void comb_norm_rows(float* comb, float eps) {
    for (int src = 0; src < kHc; ++src) {
        float sum = eps;
        for (int dst = 0; dst < kHc; ++dst) sum += comb[dst + kHc * src];
        const float inv = 1.0f / sum;
        for (int dst = 0; dst < kHc; ++dst) comb[dst + kHc * src] *= inv;
    }
}

// mix[o] = fn row o . r for o < n_mix; mix[n_mix] = sum of r^2 (hc_mix_kernel / hc_mix_rows_kernel).
void hc_mix(const float* r, const float* fn, float* mix, int n, int n_mix, int rows, void* stream) {
    if (rows >= 2 && n_mix <= kMixMost && sum_threads(n) == 1024) {
        with_local(stream, grid(unsigned(rows), 1, 1, 1024), 32, [=](sycl::nd_item<3> it, float* part) {
            const Cu c{it};
            const float* rr = r + size_t(c.bx()) * n;
            float* mm = mix + size_t(c.bx()) * (n_mix + 1);
            float acc[kMixMost + 1];
#pragma unroll
            for (int o = 0; o <= kMixMost; ++o) acc[o] = 0.0f;
            for (int i = c.tx(); i < n; i += c.dx()) {
                const float v = rr[i];
#pragma unroll
                for (int o = 0; o < kMixMost; ++o)
                    if (o < n_mix) acc[o] += fn[size_t(o) * n + i] * v;
                acc[kMixMost] += v * v;
            }
#pragma unroll
            for (int o = 0; o <= kMixMost; ++o) {
                if (o < n_mix || o == kMixMost) {
                    const float s = block_sum(acc[o], part, it, c.dx());
                    if (c.tx() == 0) mm[o < n_mix ? o : n_mix] = s;
                }
            }
        });
        return;
    }
    const int threads = sum_threads(n);
    with_local(stream, grid(unsigned(n_mix + 1), unsigned(rows), 1, unsigned(threads)), 32,
               [=](sycl::nd_item<3> it, float* part) {
                   const Cu c{it};
                   const int o = c.bx();
                   const float* rr = r + size_t(c.by()) * n;
                   float* mm = mix + size_t(c.by()) * (n_mix + 1);
                   float acc = 0.0f;
                   if (o < n_mix) {
                       const float* fr = fn + size_t(o) * n;
                       for (int i = c.tx(); i < n; i += c.dx()) acc += fr[i] * rr[i];
                   } else {
                       for (int i = c.tx(); i < n; i += c.dx()) acc += rr[i] * rr[i];
                   }
                   acc = block_sum(acc, part, it, c.dx());
                   if (c.tx() == 0) mm[o] = acc;
               });
}

}  // namespace

// ---- Gemma 4 / shared ops

void softcap(float* x, size_t n, float cap, void* stream) {
    if (n == 0) return;
    const float inv_cap = 1.0f / cap;
    q(stream).parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        x[i] = exact_tanh(x[i] * inv_cap) * cap;
    });
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int rows, float eps, void* stream) {
    if (rows <= 0 || n <= 0) return;
    with_local(stream, grid(unsigned(rows), 1, 1, 128), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const float* xr = x + size_t(c.bx()) * n;
        float* yr = y + size_t(c.bx()) * n;
        float s = 0.0f;
        for (int i = c.tx(); i < n; i += c.dx()) s += xr[i];
        const float mean = block_sum(s, part, it, c.dx()) / float(n);
        float v = 0.0f;
        for (int i = c.tx(); i < n; i += c.dx()) {
            const float d = xr[i] - mean;
            v += d * d;
        }
        const float scale = 1.0f / sycl::sqrt(block_sum(v, part, it, c.dx()) / float(n) + eps);
        for (int i = c.tx(); i < n; i += c.dx()) yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
    });
}

void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream) {
    if (rows <= 0 || width <= 0) return;
    const size_t ldu = size_t(ld);
    for (int r = 0; r < rows; r += 65535) {
        const int nr = std::min(65535, rows - r);
        float* yb = place ? y : y + size_t(r) * ldu;
        const int32_t* pb = place ? place + r : nullptr;
        const float* fb = factor + r;
        q(stream).parallel_for(grid(div_up(size_t(width), 256), unsigned(nr), 1, 256), [=](sycl::nd_item<3> it) {
            const Cu c{it};
            const float f = fb[c.by()];
            if (f == 1.0f) return;
            const int i = c.bx() * c.dx() + c.tx();
            if (i >= width) return;
            float* row = yb + size_t(pb ? pb[c.by()] : c.by()) * ldu;
            row[i] = divide ? row[i] / f : row[i] * f;
        });
    }
}

void mul_softplus(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) {
    if (rows <= 0 || n <= 0) return;
    for (int r = 0; r < rows; r += 65535) {
        const int nr = std::min(65535, rows - r);
        float* ab = acc + size_t(r) * n;
        const float* gb = g + size_t(r) * g_stride;
        q(stream).parallel_for(grid(div_up(size_t(n), 256), unsigned(nr), 1, 256), [=](sycl::nd_item<3> it) {
            const Cu c{it};
            const int i = c.bx() * c.dx() + c.tx();
            if (i >= n) return;
            ab[size_t(c.by()) * n + i] *= softplus_ggml(gb[size_t(c.by()) * g_stride + (one_gate ? 0 : i)]);
        });
    }
}

void permute_groups(const float* x, float* y, int n, int n_groups, int rows, bool back, void* stream) {
    if (rows <= 0 || n_groups <= 0 || n <= 0) return;
    const size_t gy = size_t(n_groups) * size_t(rows);
    for (size_t base = 0; base < gy; base += 65535) {
        const unsigned chunk = unsigned(std::min<size_t>(65535, gy - base));
        q(stream).parallel_for(grid(div_up(size_t(n), 256), chunk, 1, 256), [=](sycl::nd_item<3> it) {
            const Cu c{it};
            const int i = c.bx() * c.dx() + c.tx();
            if (i >= n) return;
            const size_t idx = base + size_t(c.by());
            const int g = int(idx % size_t(n_groups));
            const int t = int(idx / size_t(n_groups));
            const size_t a = (size_t(t) * n_groups + g) * n + i;
            const size_t b = (size_t(g) * rows + t) * n + i;
            if (back) y[a] = x[b];
            else y[b] = x[a];
        });
    }
}

// ---- Hyper-Connections (HC = 4)

void hc_pre(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw,
            float* cur, int n_embd, int rows, float norm_eps, float hc_eps, int sinkhorn_iters, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    constexpr int n_mix = kHc * (2 + kHc);
    hc_mix(r, fn, mix, kHc * n_embd, n_mix, rows, stream);
    with_local(stream, grid(div_up(size_t(n_embd), 256), unsigned(rows), 1, 256), kHc,
               [=](sycl::nd_item<3> it, float* pre) {
                   const Cu c{it};
                   const float* rr = r + size_t(c.by()) * kHc * n_embd;
                   const float* mm = mix + size_t(c.by()) * (n_mix + 1);
                   float* hw = hcw + size_t(c.by()) * (kHc + kHc * kHc);
                   float* cu = cur + size_t(c.by()) * n_embd;
                   if (c.tx() == 0) {
                       const float rs = 1.0f / sycl::sqrt(mm[n_mix] / float(kHc * n_embd) + norm_eps);
                       for (int h = 0; h < kHc; ++h) pre[h] = sigmoid(mm[h] * rs * scale[0] + base[h]) + hc_eps;
                       if (c.bx() == 0) {
                           for (int h = 0; h < kHc; ++h)
                               hw[h] = 2.0f * sigmoid(mm[kHc + h] * rs * scale[1] + base[kHc + h]);
                           float comb[kHc * kHc];
                           for (int src = 0; src < kHc; ++src) {
                               float mx = -INFINITY;
                               for (int dst = 0; dst < kHc; ++dst) {
                                   const int k = dst + kHc * src;
                                   comb[k] = mm[2 * kHc + k] * rs * scale[2] + base[2 * kHc + k];
                                   mx = sycl::fmax(mx, comb[k]);
                               }
                               float sum = 0.0f;
                               for (int dst = 0; dst < kHc; ++dst) {
                                   const int k = dst + kHc * src;
                                   comb[k] = sycl::exp(comb[k] - mx);
                                   sum += comb[k];
                               }
                               const float inv = 1.0f / sum;
                               for (int dst = 0; dst < kHc; ++dst)
                                   comb[dst + kHc * src] = comb[dst + kHc * src] * inv + hc_eps;
                           }
                           comb_norm_cols(comb, hc_eps);
                           for (int si = 1; si < sinkhorn_iters; ++si) {
                               comb_norm_rows(comb, hc_eps);
                               comb_norm_cols(comb, hc_eps);
                           }
                           for (int k = 0; k < kHc * kHc; ++k) hw[kHc + k] = comb[k];
                       }
                   }
                   sync_block(it);
                   const int i = c.bx() * c.dx() + c.tx();
                   if (i >= n_embd) return;
                   float s = 0.0f;
                   for (int h = 0; h < kHc; ++h) s += rr[size_t(h) * n_embd + i] * pre[h];
                   cu[i] = s;
               });
}

void hc_post(const float* x, const float* hcw, float* r, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    q(stream).parallel_for(grid(div_up(size_t(n_embd), 256), unsigned(rows), 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int i = c.bx() * c.dx() + c.tx();
        if (i >= n_embd) return;
        const float* xr = x + size_t(c.by()) * n_embd;
        const float* hw = hcw + size_t(c.by()) * (kHc + kHc * kHc);
        float* rr = r + size_t(c.by()) * kHc * n_embd;
        float in[kHc], out[kHc];
        for (int s = 0; s < kHc; ++s) in[s] = rr[size_t(s) * n_embd + i];
        const float xi = xr[i];
        for (int dst = 0; dst < kHc; ++dst) {
            float v = xi * hw[dst];
            for (int src = 0; src < kHc; ++src) v += in[src] * hw[kHc + dst + kHc * src];
            out[dst] = v;
        }
        for (int s = 0; s < kHc; ++s) rr[size_t(s) * n_embd + i] = out[s];
    });
}

void hc_mean(const float* r, float* y, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    q(stream).parallel_for(grid(div_up(size_t(n_embd), 256), unsigned(rows), 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int i = c.bx() * c.dx() + c.tx();
        if (i >= n_embd) return;
        const float* rr = r + size_t(c.by()) * kHc * n_embd;
        float acc = rr[i];
        for (int s = 1; s < kHc; ++s) acc += rr[size_t(s) * n_embd + i];
        y[size_t(c.by()) * n_embd + i] = acc * (1.0f / float(kHc));
    });
}

void hc_head(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* y,
             int n_embd, int rows, float norm_eps, float hc_eps, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    hc_mix(r, fn, mix, kHc * n_embd, kHc, rows, stream);
    with_local(stream, grid(div_up(size_t(n_embd), 256), unsigned(rows), 1, 256), kHc,
               [=](sycl::nd_item<3> it, float* pre) {
                   const Cu c{it};
                   const float* rr = r + size_t(c.by()) * kHc * n_embd;
                   const float* mm = mix + size_t(c.by()) * (kHc + 1);
                   if (c.tx() == 0) {
                       const float rs = 1.0f / sycl::sqrt(mm[kHc] / float(kHc * n_embd) + norm_eps);
                       for (int h = 0; h < kHc; ++h) pre[h] = sigmoid(mm[h] * rs * scale[0] + base[h]) + hc_eps;
                   }
                   sync_block(it);
                   const int i = c.bx() * c.dx() + c.tx();
                   if (i >= n_embd) return;
                   float s = 0.0f;
                   for (int h = 0; h < kHc; ++h) s += rr[size_t(h) * n_embd + i] * pre[h];
                   y[size_t(c.by()) * n_embd + i] = s;
               });
}

// ---- Mirror / card-far ops

void count_picks(const int32_t* ids, int rr, int n_expert, int32_t* uses, void* stream) {
    if (rr <= 0 || n_expert <= 0) return;
    q(stream).parallel_for(grid(div_up(size_t(rr), 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int k = c.bx() * c.dx() + c.tx();
        if (k >= rr) return;
        const int e = ids[k];
        if (e >= 0 && e < n_expert) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(uses[e])
                .fetch_add(1);
        }
    });
}

void far_plan(const void* const* slots, const void* const* far, const int32_t* ids, int rr, int n_expert,
              uint8_t* stage, size_t stride, void** tab, FarFetch* fetch, int* count, void* stream) {
    q(stream).parallel_for(grid(1, 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        for (int e = c.tx(); e < n_expert; e += c.dx()) tab[e] = const_cast<void*>(slots[e]);
        sync_block(it);
        if (c.tx() != 0) return;
        int nf = 0;
        for (int k = 0; k < rr; ++k) {
            const int e = ids[k];
            if (e < 0 || e >= n_expert || tab[e] != nullptr) continue;
            void* s = stage + size_t(nf) * stride;
            tab[e] = s;
            fetch[nf++] = {far[e], s};
        }
        *count = nf;
    });
}

void far_pull(const FarFetch* fetch, const int* count, int most, size_t bytes, void* stream) {
    if (most <= 0 || bytes == 0) return;
    q(stream).parallel_for(grid(16, unsigned(most), 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        if (c.by() >= *count) return;
        const void* src_p = fetch[c.by()].src;
        void* dst_p = fetch[c.by()].dst;
        const size_t tid = size_t(c.bx()) * size_t(c.dx()) + size_t(c.tx());
        const size_t step = size_t(c.gx()) * size_t(c.dx());
        if (((reinterpret_cast<uintptr_t>(src_p) | reinterpret_cast<uintptr_t>(dst_p)) & 15u) == 0u) {
            const size_t n16 = bytes / 16;
            const auto* src = static_cast<const sycl::uint4*>(src_p);
            auto* dst = static_cast<sycl::uint4*>(dst_p);
            for (size_t k = tid; k < n16; k += step) dst[k] = src[k];
            const size_t done = n16 * 16;
            if (done < bytes) {
                const auto* sb = static_cast<const uint8_t*>(src_p);
                auto* db = static_cast<uint8_t*>(dst_p);
                for (size_t k = done + tid; k < bytes; k += step) db[k] = sb[k];
            }
        } else {
            const auto* sb = static_cast<const uint8_t*>(src_p);
            auto* db = static_cast<uint8_t*>(dst_p);
            for (size_t k = tid; k < bytes; k += step) db[k] = sb[k];
        }
    });
}

// ---- Clover block ops

void conv4_block_silu(const float* x, const float* state, const float* w, const float* right, float* out,
                      int channels, int rows, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    q(stream).parallel_for(grid(div_up(size_t(channels), 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int ch = c.bx() * c.dx() + c.tx();
        if (ch >= channels) return;
        const float* wc = w + 4 * size_t(ch);
        const float* rc = right + 3 * size_t(ch);
        const float* st = state + 3 * size_t(ch);
        const auto in = [&](int row) { return row < 0 ? st[3 + row] : x[size_t(row) * channels + ch]; };
        for (int row = 0; row < rows; ++row) {
            float y = in(row - 3) * wc[0] + in(row - 2) * wc[1] + in(row - 1) * wc[2] + in(row) * wc[3];
            for (int d = 1; d <= 3 && row + d < rows; ++d) y += x[size_t(row + d) * channels + ch] * rc[d - 1];
            out[size_t(row) * channels + ch] = y * sigmoid(y);
        }
    });
}

void gdn_block(float* qkv, float* alpha, float* beta, const float* dt, const float* a, const float* s,
               const float* z, const float* o_norm, const float* logit_scale, const float* hist_b,
               const float* hist_c, float* out, float* w, int dim, int n_head, int k_heads, int rows,
               float norm_eps, void* stream) {
    if (dim % WARP != 0 || dim <= 0 || dim > 256)
        throw std::invalid_argument("gdn_block: a head of 32 to 256 values, in 32s");
    const size_t sh_floats = 2 * size_t(rows) * dim + size_t(rows) * (rows + 1);
    if (rows < 1 || rows > 32 || sh_floats * sizeof(float) > 48 * 1024)
        throw std::invalid_argument("gdn_block: 1 to 32 tokens whose queries and keys fit 48 KiB");
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head;
    const int columns = std::min(dim, 1024 / WARP);

    // 1. Normalize Q and K in place (exact match to gdn_step).
    with_local(stream, grid(unsigned(rows * k_heads), 1, 1, unsigned(dim)), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int hk = c.bx() % k_heads, j = c.tx();
        float* x = qkv + size_t(c.bx() / k_heads) * row_n;
        float* qp = x + size_t(hk) * dim + j;
        float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
        const float qv = *qp, kv = *kp;
        const float qs = block_sum(qv * qv, part, it, dim);
        const float ks = block_sum(kv * kv, part, it, dim);
        *qp = qv / sycl::sqrt(qs + norm_eps) * (1.0f / sycl::sqrt(float(dim)));
        *kp = kv / sycl::sqrt(ks + norm_eps);
    });

    // 2. Compute decay (alpha) and share (beta) gates in place.
    q(stream).parallel_for(grid(div_up(size_t(gates), 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int at = c.bx() * c.dx() + c.tx();
        if (at >= gates) return;
        const int h = at % n_head;
        const float g = alpha[at] + dt[h];
        alpha[at] = sycl::exp(softplus_ggml(g) * a[h]);
        beta[at] = sigmoid(beta[at]);
    });

    // 3. Softmax attention weights over the block + recurrent state (gdn_block_weights_kernel).
    with_local(stream, grid(unsigned(n_head), 1, 1, 256), sh_floats, [=](sycl::nd_item<3> it, float* sh) {
        const Cu c{it};
        float* qs = sh;                       // rows * dim
        float* ks = qs + size_t(rows) * dim;  // rows * dim
        float* sc = ks + size_t(rows) * dim;  // rows * (rows + 1)
        const int h = c.bx(), hk = h % k_heads, wide = rows + 1;
        const size_t keys = size_t(dim) * k_heads, rn = 2 * keys + size_t(dim) * n_head;
        for (int at = c.tx(); at < rows * dim; at += c.dx()) {
            const int r = at / dim, i = at % dim;
            const float* x = qkv + size_t(r) * rn + size_t(hk) * dim;
            qs[at] = x[i];
            ks[at] = x[keys + i];
        }
        sync_block(it);
        const float sc_f = logit_scale[h] * sycl::sqrt(float(dim));
        for (int at = c.tx(); at < rows * rows; at += c.dx()) {
            const int i = at / rows, j = at % rows;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += qs[size_t(i) * dim + d] * ks[size_t(j) * dim + d];
            sc[size_t(i) * wide + j] = dot * sc_f;
        }
        sync_block(it);
        const float past = hist_b[h] + hist_c[h] * sycl::log(float(rows) / 32.0f);
        for (int i = c.tx(); i < rows; i += c.dx()) {
            float* sr = sc + size_t(i) * wide;
            sr[rows] = past;
            float mx = sr[0];
            for (int j = 1; j < wide; ++j) mx = sycl::fmax(mx, sr[j]);
            float sum = 0.0f;
            for (int j = 0; j < wide; ++j) {
                const float e = sycl::exp(sr[j] - mx);
                sr[j] = e;
                sum += e;
            }
            float* o = w + (size_t(h) * rows + i) * wide;
            for (int j = 0; j < wide; ++j) o[j] = sr[j] / sum;
        }
    });

    // 4. Block output before norm, one sub-group of 32 per column (state s is read-only; zero-spill streaming).
    const int blocks = n_head * ((dim + columns - 1) / columns);
    const int threads = columns * WARP;
    const float* decay = alpha;
    q(stream).parallel_for(grid(unsigned(blocks), 1, 1, unsigned(threads)), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu c{it};
        const int per_head = dim / (c.dx() / WARP);
        const int h = c.bx() / per_head, hk = h % k_heads;
        const int j = (c.bx() % per_head) * (c.dx() / WARP) + c.tx() / WARP;
        const int lane = c.tx() & (WARP - 1);
        if (j >= dim) return;
        const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
        const float* col = s + (size_t(h) * dim + j) * dim;
        const int wide = rows + 1;
        for (int row = 0; row < rows; ++row) {
            const float* qn = qkv + size_t(row) * rn + size_t(hk) * dim;
            float o = 0.0f;
            for (int i = lane; i < dim; i += WARP) o += col[i] * qn[i];
            o = warp_sum(o);
            if (lane == 0) {
                const float* wt = w + (size_t(h) * rows + row) * wide;
                float local = 0.0f;
                for (int r = 0; r < rows; ++r)
                    local += wt[r] * qkv[size_t(r) * rn + 2 * keys + size_t(h) * dim + j];
                out[size_t(row) * d_inner + size_t(h) * dim + j] = o * decay[size_t(row) * n_head + h] * wt[rows] + local;
            }
        }
    });

    // 5. Output RMSNorm + SiLU gate (gdn_out_kernel<false>).
    with_local(stream, grid(unsigned(rows * n_head), 1, 1, unsigned(dim)), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const size_t at = size_t(c.bx()) * dim + c.tx();
        const float o = out[at];
        const float os = block_sum(o * o, part, it, dim);
        const float gate = z[at];
        out[at] = o / sycl::sqrt(os / float(dim) + norm_eps) * o_norm[c.tx()] * (gate * sigmoid(gate));
    });
}

void merge_attn_piece(float* acc_out, float* acc_ml, const float* piece_out, const float* piece_ml, int rows,
                      int n_head, int dim, void* stream) {
    if (rows <= 0 || n_head <= 0 || dim <= 0) return;
    q(stream).parallel_for(grid(size_t(rows) * size_t(n_head), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const size_t row = size_t(c.bx());
        const float m0 = acc_ml[2 * row + 0], s0 = acc_ml[2 * row + 1];
        const float m1 = piece_ml[2 * row + 0], s1 = piece_ml[2 * row + 1];
        if (s1 <= 0.0f || m1 == -INFINITY) return;
        sync_block(it);
        if (s0 <= 0.0f || m0 == -INFINITY) {
            for (int i = c.tx(); i < dim; i += c.dx()) acc_out[row * size_t(dim) + i] = piece_out[row * size_t(dim) + i];
            if (c.tx() == 0) {
                acc_ml[2 * row + 0] = m1;
                acc_ml[2 * row + 1] = s1;
            }
            return;
        }
        const float mx = sycl::fmax(m0, m1);
        const float w0 = s0 * sycl::exp(m0 - mx);
        const float w1 = s1 * sycl::exp(m1 - mx);
        const float s = w0 + w1;
        for (int i = c.tx(); i < dim; i += c.dx()) {
            const size_t idx = row * size_t(dim) + i;
            acc_out[idx] = s > 0.0f ? (w0 * acc_out[idx] + w1 * piece_out[idx]) / s : 0.0f;
        }
        if (c.tx() == 0) {
            acc_ml[2 * row + 0] = mx;
            acc_ml[2 * row + 1] = s;
        }
    });
}

}  // namespace strata::poly
