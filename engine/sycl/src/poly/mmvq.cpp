// engine/sycl/src/poly/mmvq.cpp - the quantized matrix-vector products (native_mmvq.hpp) on SYCL.
//
// A sub-group of 32 takes a row; its lanes share each block of the row (Fmt<TYPE>::lane) and their sums are added by
// warp_sum().  The integer formula of each format is llama.cpp's (ggml-cuda/vecdotq.cuh at the pinned commit), the
// order of the float sums is not CUDA's: a row is not the CUDA build's to the last bit.
#include "dev.hpp"

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "strata/quant/strata-quant-common.h"

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "xe.hpp"

#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

using namespace strata::sycl_dev;

constexpr int QUANT_THREADS = 256;
constexpr int ROWS = 4;        // rows a work-group, a sub-group each
constexpr int MAX_COLS = 8;

// ---- Q8_1: llama.cpp's quantize_q8_1 with Strata's finite clamp (q8_1_finite.hpp)
constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

// Value xi, the i-th of the rows, into its Q8_1 block; a sub-group's 32 lanes hold one block.
inline void quantize_value(float xi, block_q8_1* y, int i) {
    const float amax = warp_max(sycl::fabs(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = sycl::round(xi / d);
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = sycl::half2(sycl::half(q8_1_finite(d)), sycl::half(q8_1_finite(sum)));
}
inline void quantize_one(const float* x, block_q8_1* y, int i) { quantize_value(x[i], y, i); }

// ---- a weight row against its Q8_1 input, LPB lanes a block
//
// Each format's lane() takes one lane's share of a block: a few 16- or 32-bit loads of its quants (the GGUF blocks are
// only 2-byte aligned for some formats), the matching 32-bit loads of the input's Q8_1 codes, integer dot products of
// four, and the scales.  A sub-group of 32 takes 32 / LPB blocks of the row at a time, so a step reads 32 / LPB whole
// blocks one after the other.  The integer formula of each format is llama.cpp's (ggml-cuda/vecdotq.cuh).

inline int dp4(int a, int b) { return dot4(a, b); }   // four signed bytes times four signed bytes
inline int ld16x2(const uint8_t* p) {   // 4 bytes at a 2-byte aligned address
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return int(uint32_t(h[0]) | (uint32_t(h[1]) << 16));
}
// bytes of v (each below 128) minus bytes of k, each a signed byte: the high bit set first, so no borrow crosses a byte
inline int sub_bytes(int v, uint32_t k) { return int(((uint32_t(v) | 0x80808080u) - k) ^ 0x80808080u); }
inline int ld32(const void* p) { return *reinterpret_cast<const int*>(p); }
inline float xd(const block_q8_1& y) { return (float) y.ds[0]; }
inline int xq(const block_q8_1& y, int k) { return ld32(y.qs + 4 * k); }   // the input's codes 4k..4k+3

template <int TYPE> struct Fmt;

// Each format splits a lane's share of a block in two: load() reads and decodes the weights (W), dot() takes them
// against one input row's Q8_1 blocks.  A decode step calls one after the other (lane()); a prompt batch's product
// decodes a block once and takes it against many rows.

// Q4_0: 32-value blocks, 18 bytes, split halves (byte k: value k low - 8, value k + 16 high - 8).  4 lanes a block.
template <> struct Fmt<2> {
    static constexpr int QK = 32, BYTES = sizeof(block_q4_0), LPB = 4;
    struct W { int lo, hi, s; float d; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q4_0& b = *reinterpret_cast<const block_q4_0*>(bp);
        const uint32_t q = uint32_t(ld16x2(b.qs + 4 * s));
        W w;
        w.lo = sub_bytes(int(q & 0x0F0F0F0Fu), 0x08080808u);
        w.hi = sub_bytes(int((q >> 4) & 0x0F0F0F0Fu), 0x08080808u);
        w.s = s;
        w.d = (float) b.d;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const int sum = dp4(w.lo, xq(*y, w.s)) + dp4(w.hi, xq(*y, 4 + w.s));
        return w.d * (xd(*y) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// Spread 4 low bits into bit 4 (0x10) of bytes 0..3 (branchless Q5_0 high-bit unpack).
inline uint32_t dg2_spread4_b4(uint32_t bits) {
    return (((bits & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
}

// Q5_0: 32-value blocks, 22 bytes, split halves with 5th bits in qh.  4 lanes a block.
template <> struct Fmt<6> {
    static constexpr int QK = 32, BYTES = sizeof(block_q5_0), LPB = 4;
    struct W { int lo, hi, s; float d; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q5_0& b = *reinterpret_cast<const block_q5_0*>(bp);
        const uint32_t qh = uint32_t(ld16x2(b.qh));
        const uint32_t q = uint32_t(ld16x2(b.qs + 4 * s));
        W w;
        w.lo = sub_bytes(int((q & 0x0F0F0F0Fu) | dg2_spread4_b4(qh >> (4 * s))), 0x10101010u);
        w.hi = sub_bytes(int(((q >> 4) & 0x0F0F0F0Fu) | dg2_spread4_b4(qh >> (16 + 4 * s))), 0x10101010u);
        w.s = s;
        w.d = (float) b.d;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const int sum = dp4(w.lo, xq(*y, w.s)) + dp4(w.hi, xq(*y, 4 + w.s));
        return w.d * (xd(*y) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

template <> struct Fmt<8> {   // Q8_0: 4 lanes a block, 8 values each
    static constexpr int QK = 32, BYTES = sizeof(block_q8_0), LPB = 4;
    struct W { int a0, a1, s; float d; };
    static W load(const uint8_t* b, int s, const uint32_t*) {
        const uint8_t* qs = b + 2 + 8 * s;
        return {ld16x2(qs), ld16x2(qs + 4), s, (float) *reinterpret_cast<const sycl::half*>(b)};
    }
    static float dot(const W& w, const block_q8_1* y) {
        const int* x = reinterpret_cast<const int*>(y->qs);
        const int sum = dp4(w.a0, x[2 * w.s]) + dp4(w.a1, x[2 * w.s + 1]);
        return w.d * (xd(*y) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q4_K / Q5_K: 16 lanes a block; lane s takes the chunks 2p and 2p + 1 (p = s / 4), 8 values of each (quarter s % 4)
struct KW { int a[2][2], sc[2], m[2], p, qt; float d, dmin; };
inline float k_dot(const KW& w, const block_q8_1* y) {
    float sd = 0.0f, sm = 0.0f;
    for (int h = 0; h < 2; ++h) {
        const block_q8_1& yj = y[2 * w.p + h];
        const int x0 = xq(yj, 2 * w.qt), x1 = xq(yj, 2 * w.qt + 1);
        const float d8 = xd(yj);
        sd += d8 * float((dp4(w.a[h][0], x0) + dp4(w.a[h][1], x1)) * w.sc[h]);
        sm += d8 * float((dp4(0x01010101, x0) + dp4(0x01010101, x1)) * w.m[h]);
    }
    return w.d * sd - w.dmin * sm;
}
template <> struct Fmt<12> {
    static constexpr int QK = 256, BYTES = sizeof(block_q4_K), LPB = 16;
    using W = KW;
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q4_K& b = *reinterpret_cast<const block_q4_K*>(bp);
        W w;
        w.p = s / 4, w.qt = s % 4;
        const uint8_t* q = b.qs + 32 * w.p + 8 * w.qt;
        const int v0 = ld32(q), v1 = ld32(q + 4);
        for (int h = 0; h < 2; ++h) {
            w.a[h][0] = (v0 >> (4 * h)) & 0x0F0F0F0F, w.a[h][1] = (v1 >> (4 * h)) & 0x0F0F0F0F;
            scale_min_k4(2 * w.p + h, b.scales, w.sc[h], w.m[h]);
        }
        w.d = (float) b.dm[0], w.dmin = (float) b.dm[1];
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return k_dot(w, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};
template <> struct Fmt<13> {
    static constexpr int QK = 256, BYTES = sizeof(block_q5_K), LPB = 16;
    using W = KW;
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q5_K& b = *reinterpret_cast<const block_q5_K*>(bp);
        W w;
        w.p = s / 4, w.qt = s % 4;
        const uint8_t* q = b.qs + 32 * w.p + 8 * w.qt;
        const int v0 = ld32(q), v1 = ld32(q + 4);
        const int h0 = ld32(b.qh + 8 * w.qt), h1 = ld32(b.qh + 8 * w.qt + 4);
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * w.p + h;
            w.a[h][0] = ((v0 >> (4 * h)) & 0x0F0F0F0F) | (((h0 >> j) & 0x01010101) << 4);
            w.a[h][1] = ((v1 >> (4 * h)) & 0x0F0F0F0F) | (((h1 >> j) & 0x01010101) << 4);
            scale_min_k4(j, b.scales, w.sc[h], w.m[h]);
        }
        w.d = (float) b.dm[0], w.dmin = (float) b.dm[1];
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return k_dot(w, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// Q6_K / Q3_K: 16 lanes a block; lane s takes half s / 8 and the four l of quad s % 8 in each of its four groups of 32
struct GW { int c[4], sc[4], hf, l; float d; };
inline float g_dot(const GW& w, const block_q8_1* y) {
    float sum = 0.0f;
    for (int g = 0; g < 4; ++g) {
        const block_q8_1& yg = y[4 * w.hf + g];
        sum += xd(yg) * float(dp4(w.c[g], xq(yg, w.l / 4)) * w.sc[g]);
    }
    return w.d * sum;
}
template <> struct Fmt<14> {
    static constexpr int QK = 256, BYTES = sizeof(block_q6_K), LPB = 16;
    using W = GW;
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q6_K& b = *reinterpret_cast<const block_q6_K*>(bp);
        W w;
        w.hf = s / 8, w.l = 4 * (s % 8);
        const int lo0 = ld16x2(b.ql + 64 * w.hf + w.l), lo1 = ld16x2(b.ql + 64 * w.hf + 32 + w.l);
        const int hi = ld16x2(b.qh + 32 * w.hf + w.l);
        for (int g = 0; g < 4; ++g) {
            const int lo = ((g & 1) ? lo1 : lo0) >> (4 * (g >> 1));
            const int v = (lo & 0x0F0F0F0F) | (((hi >> (2 * g)) & 0x03030303) << 4);
            w.c[g] = sub_bytes(v, 0x20202020u);   // the codes minus 32
            w.sc[g] = b.scales[8 * w.hf + 2 * g + w.l / 16];
        }
        w.d = (float) b.d;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return g_dot(w, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};
template <> struct Fmt<11> {
    static constexpr int QK = 256, BYTES = sizeof(block_q3_K), LPB = 16;
    using W = GW;
    static int scale(const uint8_t* sc, int is) {
        const int lo = is < 8 ? sc[is] & 0xF : sc[is - 8] >> 4;
        const int hi = (sc[8 + (is % 4)] >> (2 * (is / 4))) & 3;
        return (lo | (hi << 4)) - 32;
    }
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q3_K& b = *reinterpret_cast<const block_q3_K*>(bp);
        W w;
        w.hf = s / 8, w.l = 4 * (s % 8);
        const int q = ld16x2(b.qs + 32 * w.hf + w.l), hm = ld16x2(b.hmask + w.l);
        for (int g = 0; g < 4; ++g) {
            const int v = (q >> (2 * g)) & 0x03030303;
            const int hb = (hm >> (4 * w.hf + g)) & 0x01010101;   // 1: the code as it is; 0: minus 4
            w.c[g] = sub_bytes(v | (hb << 2), 0x04040404u);
            w.sc[g] = scale(b.scales, 8 * w.hf + 2 * g + w.l / 16);
        }
        w.d = (float) b.d;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return g_dot(w, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ4_XS: 16 lanes a block; lane s takes 8 bytes (16 values) of sub-block s / 2.  The codes go through a table in local
// memory: entry b holds the values of byte b's two 4-bit codes, the low one in bits 0-7 and the high one in bits 8-15.
inline uint32_t iq4_entry(int b) {
    return uint32_t(uint8_t(kvalues_iq4nl[b & 0xF])) | (uint32_t(uint8_t(kvalues_iq4nl[b >> 4])) << 8);
}
inline void iq4_bytes(uint32_t q, const uint32_t* tab, int& lo, int& hi) {
    const uint32_t t0 = tab[q & 0xFF], t1 = tab[(q >> 8) & 0xFF], t2 = tab[(q >> 16) & 0xFF], t3 = tab[q >> 24];
    lo = int((t0 & 0xFF) | ((t1 & 0xFF) << 8) | ((t2 & 0xFF) << 16) | ((t3 & 0xFF) << 24));
    hi = int(((t0 >> 8) & 0xFF) | (t1 & 0xFF00) | ((t2 & 0xFF00) << 8) | ((t3 & 0xFF00) << 16));
}
template <> struct Fmt<23> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq4_xs), LPB = 16;
    struct W { int l0, h0, l1, h1, ib, hl; float dl; };
    static W load(const uint8_t* bp, int s, const uint32_t* tab) {
        const block_iq4_xs& b = *reinterpret_cast<const block_iq4_xs*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const int ls = ((b.scales_l[w.ib / 2] >> (4 * (w.ib % 2))) & 0xF) | (((b.scales_h >> (2 * w.ib)) & 3) << 4);
        const uint8_t* q = b.qs + 16 * w.ib + 8 * w.hl;
        iq4_bytes(uint32_t(ld32(q)), tab, w.l0, w.h0);
        iq4_bytes(uint32_t(ld32(q + 4)), tab, w.l1, w.h1);
        w.dl = (float) b.d * float(ls - 32);
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.ib];
        const int sum = dp4(w.l0, xq(yb, 2 * w.hl)) + dp4(w.l1, xq(yb, 2 * w.hl + 1)) + dp4(w.h0, xq(yb, 4 + 2 * w.hl)) +
                        dp4(w.h1, xq(yb, 5 + 2 * w.hl));
        return w.dl * (xd(yb) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ3_XXS: 16 lanes a block; lane s takes half s % 2 (two of the four grid pairs) of sub-block s / 2
inline int ksigns(int i) { return i | ((sycl::popcount(uint32_t(i)) & 1) << 7); }   // ggml's ksigns_iq2xs
inline int signed4(uint32_t grid, int signs) {   // the grid's four values (each below 128), negated where a sign bit is set
    const uint32_t t = uint32_t(signs) & 0xF;
    const uint32_t m = ((t * 0x00204081u) & 0x01010101u) * 0xFFu;   // 0xFF in each byte whose sign bit is set
    return int((grid ^ m) + (m & 0x01010101u));                     // -v = ~v + 1 bytewise, no carry out of a byte
}
template <> struct Fmt<18> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq3_xxs), LPB = 16;
    struct W { int v[4], ib, hl; float db; };
    static W load(const uint8_t* bp, int s, const uint32_t* tab) {
        const block_iq3_xxs& b = *reinterpret_cast<const block_iq3_xxs*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const uint32_t g4 = uint32_t(ld16x2(b.qs + 8 * w.ib + 4 * w.hl));   // the four grid indices, a byte each
        const uint32_t aux = uint32_t(ld16x2(b.qs + 64 + 4 * w.ib));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int signs = ksigns(int((aux >> (7 * (2 * w.hl + k))) & 127));
            w.v[2 * k] = signed4(tab[(g4 >> (16 * k)) & 0xFF], signs);
            w.v[2 * k + 1] = signed4(tab[(g4 >> (16 * k + 8)) & 0xFF], signs >> 4);
        }
        w.db = (float) b.d * (0.5f + (float) (aux >> 28)) * 0.5f;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.ib];
        const int l0 = 2 * w.hl;
        const int sum = dp4(w.v[0], xq(yb, 2 * l0)) + dp4(w.v[1], xq(yb, 2 * l0 + 1)) + dp4(w.v[2], xq(yb, 2 * l0 + 2)) +
                        dp4(w.v[3], xq(yb, 2 * l0 + 3));
        return w.db * (xd(yb) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// Q2_K: 16 lanes a block; lane s takes half s % 2 (16 values, one scale and minimum) of 32-value chunk s / 2
template <> struct Fmt<10> {
    static constexpr int QK = 256, BYTES = sizeof(block_q2_K), LPB = 16;
    struct W { int v[4], ib, hl, scd, scm; float d, dmin; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q2_K& b = *reinterpret_cast<const block_q2_K*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const int n = w.ib / 4, j = w.ib % 4;
        const uint8_t* q = b.qs + 32 * n + 16 * w.hl;
#pragma unroll
        for (int k = 0; k < 4; ++k) w.v[k] = (ld32(q + 4 * k) >> (2 * j)) & 0x03030303;
        const int sc = b.scales[8 * n + 2 * j + w.hl];
        w.scd = sc & 0xF, w.scm = sc >> 4;
        w.d = (float) b.dm[0], w.dmin = (float) b.dm[1];
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.ib];
        int sd = 0, sm = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int x = xq(yb, 4 * w.hl + k);
            sd += dp4(w.v[k], x);
            sm += dp4(0x01010101, x);
        }
        return xd(yb) * (w.d * float(sd * w.scd) - w.dmin * float(sm * w.scm));
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ2_XS: 16 lanes a block; lane s takes half s % 2 of sub-block s / 2: two grid entries of 8 values, one
// 4-bit scale.  The grid (ggml's iq2xs_grid, 4 KB) are read where they lie; the scale is the float
// d (0.5 + ls) / 4 of ggml's dequantize_row (CUDA's integer division drops a remainder).
template <> struct Fmt<17> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq2_xs), LPB = 16;
    struct W { int v[4], ib, hl; float db; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_iq2_xs& b = *reinterpret_cast<const block_iq2_xs*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const uint32_t q2 = uint32_t(ld16x2(reinterpret_cast<const uint8_t*>(b.qs) + 2 * (4 * w.ib + 2 * w.hl)));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t e = (q2 >> (16 * k)) & 0xFFFF;
            const uint64_t g = iq2xs_grid[e & 511];
            const int signs = ksigns(int(e >> 9));
            w.v[2 * k] = signed4(uint32_t(g), signs);
            w.v[2 * k + 1] = signed4(uint32_t(g >> 32), signs >> 4);
        }
        w.db = (float) b.d * (0.5f + float((b.scales[w.ib] >> (4 * w.hl)) & 0xF)) * 0.25f;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.ib];
        const int sum = dp4(w.v[0], xq(yb, 4 * w.hl)) + dp4(w.v[1], xq(yb, 4 * w.hl + 1)) + dp4(w.v[2], xq(yb, 4 * w.hl + 2)) +
                        dp4(w.v[3], xq(yb, 4 * w.hl + 3));
        return w.db * (xd(yb) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};
// NVFP4: 64-value blocks of four 16-value sub-blocks, a UE4M3 scale byte each, then the E2M1 codes split-half as
// Q4_0's (byte k of a sub-block: value k in the low nibble, value k + 8 in the high one).  4 lanes a block; lane s takes
// sub-block s against half s % 2 of Q8_1 block s / 2.  CUDA's vec_dot_nvfp4_q8_1 (iq_kernels.cu): kvalues_fp4's values,
// which are the E2M1 values doubled, and ggml's ue4m3 scale halved (ggml_ue4m3_to_fp32: 0 and 0x7F give 0).
inline float ue4m3_half(uint32_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xF, m = x & 7;   // 2^(e-8) (1 + m/8), or m 2^-10 for e 0: exact in a float
    return e == 0 ? float(m) * 0.0009765625f : sycl::bit_cast<float>(((e + 119u) << 23) | (m << 20));
}
inline int fp4_value(uint32_t c) {   // kvalues_fp4[c]: 0, 1, 2, 3, 4, 6, 8, 12, then the same negated
    const int v = int(((c & 4 ? 0x0C080604u : 0x03020100u) >> (8 * (c & 3))) & 0xFF);
    return c & 8 ? -v : v;
}
// Four codes, one a byte's low nibble, to their kvalues_fp4 values a byte, all four at once: the magnitude m (0..7) gives
// m, plus m - 4 from 5 on (4, 6, 8 for 4, 5, 6), plus 2 more for 7 (12); then the bytes whose sign bit is set negated.
inline uint32_t fp4_nibbles(uint32_t c) {
    const uint32_t m = c & 0x07070707u, b2 = (m >> 2) & 0x01010101u;
    const uint32_t v = m + (m & 0x03030303u & (b2 * 3u)) + ((m & (m >> 1) & b2) << 1);
    const uint32_t s = ((c >> 3) & 0x01010101u) * 0xFFu;
    return (v & ~s) | (uint32_t(sub_bytes(0, int(v))) & s);
}
inline void fp4_bytes(uint32_t q, int& lo, int& hi) {   // 4 code bytes: their low nibbles' values and their high ones'
    lo = int(fp4_nibbles(q & 0x0F0F0F0Fu)), hi = int(fp4_nibbles((q >> 4) & 0x0F0F0F0Fu));
}
template <> struct Fmt<40> {
    static constexpr int QK = 64, BYTES = sizeof(block_nvfp4), LPB = 4;
    struct W { int l0, h0, l1, h1, s; float d; };
    static W load(const uint8_t* b, int s, const uint32_t*) {
        const uint8_t* q = b + 4 + 8 * s;   // 2-byte loads: the blocks of a mixed expert blob may lie 2-byte aligned
        W w;
        fp4_bytes(uint32_t(ld16x2(q)), w.l0, w.h0);       // values 0..3 and 8..11
        fp4_bytes(uint32_t(ld16x2(q + 4)), w.l1, w.h1);   // values 4..7 and 12..15
        w.s = s;
        w.d = ue4m3_half(b[s]);
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.s / 2];
        const int i8 = 4 * (w.s % 2);
        const int sum = dp4(w.l0, xq(yb, i8)) + dp4(w.h0, xq(yb, i8 + 2)) + dp4(w.l1, xq(yb, i8 + 1)) +
                        dp4(w.h1, xq(yb, i8 + 3));
        return w.d * xd(yb) * (float) sum;
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};
// The 256-value i-quants below: 16 lanes a block; lane s takes half s % 2 (16 values, four 32-bit groups of codes) of
// 32-value sub-block s / 2, against the input's codes 4 (s % 2) .. 4 (s % 2) + 3 of Q8_1 block s / 2.  Each scale is
// the float formula of ggml's dequantize_row (as IQ2_XS's above), so the products are the dequantized values'.
inline float i16_dot(const int (&v)[4], int ib, int hl, float db, const block_q8_1* y) {
    const block_q8_1& yb = y[ib];
    const int sum = dp4(v[0], xq(yb, 4 * hl)) + dp4(v[1], xq(yb, 4 * hl + 1)) + dp4(v[2], xq(yb, 4 * hl + 2)) +
                    dp4(v[3], xq(yb, 4 * hl + 3));
    return db * (xd(yb) * (float) sum);
}

// IQ2_XXS: a sub-block's 8 bytes are four 8-bit grid indices (8 values each), then 4 sign groups of 7 bits and the scale
template <> struct Fmt<16> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq2_xxs), LPB = 16;
    struct W { int v[4], ib, hl; float db; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_iq2_xxs& b = *reinterpret_cast<const block_iq2_xxs*>(bp);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(b.qs) + 8 * (s / 2);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const uint32_t g = uint32_t(ld16x2(q)), aux = uint32_t(ld16x2(q + 4));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * w.hl + k;
            const uint64_t e = iq2xxs_grid[(g >> (8 * l)) & 0xFF];
            const int signs = ksigns(int((aux >> (7 * l)) & 127));
            w.v[2 * k] = signed4(uint32_t(e), signs);
            w.v[2 * k + 1] = signed4(uint32_t(e >> 32), signs >> 4);
        }
        w.db = (float) b.d * (0.5f + (float) (aux >> 28)) * 0.25f;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return i16_dot(w.v, w.ib, w.hl, w.db, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ2_S: 10-bit grid indices (a low byte in qs, two high bits a group in qh), a sign byte a group, two 4-bit scales
// a sub-block (one a half)
template <> struct Fmt<22> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq2_s), LPB = 16;
    struct W { int v[4], ib, hl; float db; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_iq2_s& b = *reinterpret_cast<const block_iq2_s*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const uint32_t g = uint32_t(ld16x2(b.qs + 4 * w.ib)), sg = uint32_t(ld16x2(b.qs + 32 + 4 * w.ib));
        const int qh = b.qh[w.ib];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * w.hl + k;
            const uint64_t e = iq2s_grid[((g >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)];
            const int signs = int((sg >> (8 * l)) & 0xFF);
            w.v[2 * k] = signed4(uint32_t(e), signs);
            w.v[2 * k + 1] = signed4(uint32_t(e >> 32), signs >> 4);
        }
        w.db = (float) b.d * (0.5f + float((b.scales[w.ib] >> (4 * w.hl)) & 0xF)) * 0.25f;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return i16_dot(w.v, w.ib, w.hl, w.db, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ3_S: 9-bit grid indices (4 values each; a low byte in qs, the high bit in qh), a sign byte a group of 8, a 4-bit
// scale a sub-block (d (1 + 2 ls))
template <> struct Fmt<21> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq3_s), LPB = 16;
    struct W { int v[4], ib, hl; float db; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_iq3_s& b = *reinterpret_cast<const block_iq3_s*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const uint32_t g = uint32_t(ld16x2(b.qs + 8 * w.ib + 4 * w.hl)), sg = uint32_t(ld16x2(b.signs + 4 * w.ib));
        const int qh = b.qh[w.ib];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * w.hl + k;
            const uint32_t g1 = iq3s_grid[((g >> (16 * k)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = iq3s_grid[((g >> (16 * k + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100)];
            const int signs = int((sg >> (8 * l)) & 0xFF);
            w.v[2 * k] = signed4(g1, signs);
            w.v[2 * k + 1] = signed4(g2, signs >> 4);
        }
        w.db = (float) b.d * float(1 + 2 * ((b.scales[w.ib / 2] >> (4 * (w.ib % 2))) & 0xF));
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) { return i16_dot(w.v, w.ib, w.hl, w.db, y); }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ1_S: 11-bit grid indices (8 values of -1, 0, 1; a low byte in qs, three high bits in qh), a 3-bit scale and a
// shift sign a sub-block: d (2 ls + 1) (v + delta).  The shift's sum is the input codes' own (dp4 by ones), exact.
template <> struct Fmt<19> {
    static constexpr int QK = 256, BYTES = sizeof(block_iq1_s), LPB = 16;
    struct W { int v[4], ib, hl; float dl, delta; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_iq1_s& b = *reinterpret_cast<const block_iq1_s*>(bp);
        W w;
        w.ib = s / 2, w.hl = s % 2;
        const int qh = b.qh[w.ib];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * w.hl + k;
            // iq1s_grid_gpu: value + 1 in 4-bit fields, values 0..3 in the low nibbles, 4..7 in the high ones
            const uint32_t e = iq1s_grid_gpu[b.qs[4 * w.ib + l] | (((qh >> (3 * l)) & 7) << 8)];
            w.v[2 * k] = int(e & 0x0F0F0F0Fu);
            w.v[2 * k + 1] = int((e >> 4) & 0x0F0F0F0Fu);
        }
        w.dl = (float) b.d * float(2 * ((qh >> 12) & 7) + 1);
        w.delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.ib];
        int sum = 0, sq = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int x = xq(yb, 4 * w.hl + k);
            sum += dp4(w.v[k], x);
            sq += dp4(0x01010101, x);
        }
        return w.dl * (xd(yb) * ((float) (sum - sq) + w.delta * (float) sq));   // sum - sq: the values' own (v + 1 - 1)
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// IQ4_NL: 32-value blocks, Q4_0's split halves (byte k: value k low, value k + 16 high) through kvalues_iq4nl (the
// local table IQ4_XS's).  4 lanes a block; lane s takes bytes 4s .. 4s + 3.
template <> struct Fmt<20> {
    static constexpr int QK = 32, BYTES = sizeof(block_iq4_nl), LPB = 4;
    struct W { int lo, hi, s; float d; };
    static W load(const uint8_t* bp, int s, const uint32_t* tab) {
        const block_iq4_nl& b = *reinterpret_cast<const block_iq4_nl*>(bp);
        W w;
        iq4_bytes(uint32_t(ld16x2(b.qs + 4 * s)), tab, w.lo, w.hi);
        w.s = s;
        w.d = (float) b.d;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const int sum = dp4(w.lo, xq(*y, w.s)) + dp4(w.hi, xq(*y, 4 + w.s));
        return w.d * (xd(*y) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// MXFP4: 17-byte blocks (byte loads) of an E8M0 exponent and 32 E2M1 codes in IQ4_NL's split halves; kvalues_fp4's
// doubled values times ggml's E8M0 half (GGML_E8M0_TO_FP32_HALF)
inline float e8m0_half(uint32_t x) { return sycl::bit_cast<float>(x < 2 ? 0x00200000u << x : (x - 1) << 23); }
template <> struct Fmt<39> {
    static constexpr int QK = 32, BYTES = sizeof(block_mxfp4), LPB = 4;
    struct W { int lo, hi, s; float d; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const uint8_t* q = bp + 1 + 4 * s;
        W w;
        fp4_bytes(uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24), w.lo, w.hi);
        w.s = s;
        w.d = e8m0_half(bp[0]);
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const int sum = dp4(w.lo, xq(*y, w.s)) + dp4(w.hi, xq(*y, 4 + w.s));
        return w.d * (xd(*y) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// Q2_0 (Strata's): 64-value blocks of 2-bit codes in order (value j: bits 2 (j % 4) of byte j / 4), code - 1 times d.
// 4 lanes a block; lane s takes 16 values against half s % 2 of Q8_1 block s / 2.
inline uint32_t q2_0_decode4(uint32_t c) {   // a byte's four codes to four signed bytes, code - 1 each
    c &= 255;
    c = (c | (c << 12)) & 0x000F000Fu;
    c = (c | (c << 6)) & 0x03030303u;
    return (c + 0x7F7F7F7Fu) ^ 0x80808080u;
}
template <> struct Fmt<42> {
    static constexpr int QK = 64, BYTES = sizeof(block_q2_0), LPB = 4;
    struct W { int v[4], s; float d; };
    static W load(const uint8_t* bp, int s, const uint32_t*) {
        const block_q2_0& b = *reinterpret_cast<const block_q2_0*>(bp);
        const uint32_t c = uint32_t(ld16x2(b.qs + 4 * s));
        W w;
#pragma unroll
        for (int k = 0; k < 4; ++k) w.v[k] = int(q2_0_decode4(c >> (8 * k)));
        w.s = s;
        w.d = (float) b.d;
        return w;
    }
    static float dot(const W& w, const block_q8_1* y) {
        const block_q8_1& yb = y[w.s / 2];
        const int i8 = 4 * (w.s % 2);
        const int sum = dp4(w.v[0], xq(yb, i8)) + dp4(w.v[1], xq(yb, i8 + 1)) + dp4(w.v[2], xq(yb, i8 + 2)) +
                        dp4(w.v[3], xq(yb, i8 + 3));
        return w.d * (xd(yb) * (float) sum);
    }
    static float lane(const uint8_t* b, int s, const block_q8_1* y, const uint32_t* tab) { return dot(load(b, s, tab), y); }
};

// One row a sub-group; `cols` input columns (Q8_1, n_in / 32 blocks each) into y (n_out a column).
template <int TYPE>
inline void row_dot(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int cols, int row,
                    size_t x_col_blocks, const uint32_t* tab) {
    using F = Fmt<TYPE>;
    constexpr int STEP = WARP / F::LPB, XB = F::QK / 32;
    const int lane = lane_id();
    const int nb = n_in / F::QK, s = lane % F::LPB;
    const uint8_t* wr = w + size_t(row) * size_t(nb) * F::BYTES;
    float acc[MAX_COLS] = {};
    for (int b = lane / F::LPB; b < nb; b += STEP) {
        // the block's share decoded once for all the columns (each column's sum the bits of its own lane())
        const auto wv = F::load(wr + size_t(b) * F::BYTES, s, tab);
        for (int j = 0; j < MAX_COLS; ++j)
            if (j < cols) acc[j] += F::dot(wv, x + size_t(j) * x_col_blocks + size_t(b) * XB);
    }
    warp_sums_store(acc, cols, [&](int j, float sum) { y[size_t(j) * n_out + row] = sum; });   // warp_sum()'s bits
}

// A launch of groups_x x groups_y work-groups of ROWS sub-groups.  The formats that look codes up in a table (IQ3_XXS's
// codebook, IQ4_XS's values a byte) have it copied to the work-group's local memory first.  body(item, table).
template <int TYPE> constexpr bool kTable = TYPE == 18 || TYPE == 23 || TYPE == 20;
template <int TYPE, class B> void run(Q qq, int groups_x, int groups_y, B body) {
    if constexpr (kTable<TYPE>) {
        qq.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> lt(sycl::range<1>(256), h);
            h.parallel_for(grid(groups_x, groups_y, 1, WARP, ROWS), [=](sycl::nd_item<3> it) STRATA_SG32 {
                uint32_t* t = lt.get_multi_ptr<sycl::access::decorated::no>().get();
                for (int i = int(it.get_local_linear_id()); i < 256; i += WARP * ROWS)
                    t[i] = TYPE == 18 ? iq3xxs_grid[i] : iq4_entry(i);
                sycl::group_barrier(it.get_group());
                body(it, t);
            });
        });
    } else {
        qq.parallel_for(grid(groups_x, groups_y, 1, WARP, ROWS), [=](sycl::nd_item<3> it) STRATA_SG32 { body(it, nullptr); });
    }
}

// Rows a sub-group takes one after the other: a row of few blocks leaves the work-group's table copy and its sum
// across the sub-group most of the work otherwise.
inline int rows_per_sg(int n_in) { return n_in <= 1024 ? 4 : 1; }

// row_dot() on RPS rows r0.. at once, their loads one after the other: each row's sums are row_dot()'s (the same
// blocks, lanes and order), so the bits are the same.
template <int TYPE, int RPS>
inline void rows_dot(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int cols, int r0,
                     size_t x_col_blocks, const uint32_t* tab) {
    using F = Fmt<TYPE>;
    constexpr int STEP = WARP / F::LPB, XB = F::QK / 32;
    const int lane = lane_id();
    const int nb = n_in / F::QK, s = lane % F::LPB;
    const size_t row_bytes = size_t(nb) * F::BYTES;
    const uint8_t* wr = w + size_t(r0) * row_bytes;
    float acc[RPS][MAX_COLS] = {};
    for (int b = lane / F::LPB; b < nb; b += STEP) {
        typename F::W wv[RPS];
#pragma unroll
        for (int r = 0; r < RPS; ++r) wv[r] = F::load(wr + size_t(r) * row_bytes + size_t(b) * F::BYTES, s, tab);
#pragma unroll
        for (int j = 0; j < MAX_COLS; ++j)
            if (j < cols) {
                const block_q8_1* xj = x + size_t(j) * x_col_blocks + size_t(b) * XB;
#pragma unroll
                for (int r = 0; r < RPS; ++r) acc[r][j] += F::dot(wv[r], xj);
            }
    }
#pragma unroll
    for (int r = 0; r < RPS; ++r)
        warp_sums_store(acc[r], cols, [&](int j, float sum) { y[size_t(j) * n_out + r0 + r] = sum; });   // warp_sum()'s bits
}

// Rows a sub-group of a product of rows longer than 1024 takes at once (rows_dot), 0 for rows_per_sg()'s loop.  On an
// Arc B390 (Q8_0, Inkling 2 Mini's shapes): 2 rows for 1024 rows (2304 x 1024: 32.6 -> 27.5 us, 8 columns 43.5 ->
// 31.6), 4 for 6 columns or more of 2048 rows or more (2304 x 3072, 8 columns: 95.8 -> 85.2 us), else 1.
// Columns a sub-group takes when launch() splits them (0: no split).  STRATA_SYCL_MMVQ_SPLIT=0 turns it off.
inline int split_cols(int n_in, int n_out, int cols) {
    static const bool on = [] { const char* e = std::getenv("STRATA_SYCL_MMVQ_SPLIT"); return !(e && e[0] == '0'); }();
    if (!on || cols < 2) return 0;
    // on an Arc B390, Q8_0 (cache-cold weights): 8192 x 260 at 3 / 4 columns 30.7 / 34.4 -> 27.4 / 29.4 us; 256 x 8192 at
    // 6 / 8 columns 56.6 / 58.6 -> 44.9 / 50.7 us.  2048 x 512 is slower split (14.7 -> 16.8 us at 4 columns).
    if (n_in >= 4096 && n_out <= 512) return cols <= 4 ? 2 : 4;
    if (n_in <= 1024 && cols > 4) return 4;
    return 0;
}
inline int dense_rows(int n_in, int n_out, int cols, const sycl::device& dev) {
    if (n_in <= 1024) return 0;
    if (n_out > 512 && n_out <= 1024 && n_out % 2 == 0) return 2;
    // 4 rows/sub-group * 8 cols overflows GRF128 on Alchemist/DG2 (2.8x slower at c6/c8 on Arc A750); keep it on Xe2.
    if (strata::poly::xe::has_2d_block_io(dev) && n_out >= 2048 && cols >= 6 && n_out % 4 == 0) return 4;
    return 1;
}

inline int dg2_mmvq_on(const sycl::device& dev) {
    const char* v = std::getenv("STRATA_SYCL_MMVQ_DG2");
    if (v && *v) return v[0] != '0';
    static const bool on = !strata::poly::xe::has_2d_block_io(dev);
    return on;
}

// 2-byte-aligned 32-bit and 64-bit loads (page-safe: every word touched contains requested bytes).
inline uint32_t dg2_load4_a2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t w0 = q[0];
    if (!(a & 2)) return w0;
    return (w0 >> 16) | (q[1] << 16);
}
inline sycl::uint2 dg2_load8_a2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t w0 = q[0], w1 = q[1];
    if (!(a & 2)) return sycl::uint2(w0, w1);
    return sycl::uint2((w0 >> 16) | (w1 << 16), (w1 >> 16) | (q[2] << 16));
}

// Branchless register lookup for 4 IQ4_NL nibbles packed in bytes 0..3 (avoids SLM copy, barrier, and bank conflicts).
inline uint32_t dg2_iq4nl_lut4(uint32_t q4) {
    constexpr uint64_t lo = 0xF6EADDCFBFAD9881ull;   // kvalues_iq4nl[0..7]
    constexpr uint64_t hi = 0x7159453526190D01ull;   // kvalues_iq4nl[8..15]
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (q4 >> (8 * i)) & 0xFu;
        const uint64_t w = (n & 8u) ? hi : lo;
        r |= uint32_t((w >> ((n & 7u) * 8u)) & 0xFFu) << (8 * i);
    }
    return r;
}

template <int SG> inline float dg2_sg_sum(float x) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int o = SG / 2; o > 0; o >>= 1) x += sycl::permute_group_by_xor(sg, x, o);
    return x;
}

inline void dg2_scale_min_k4_pair(int p, uint32_t s0, uint32_t s1, uint32_t s2,
                                   int& sc0, int& m0, int& sc1, int& m1) {
    if (p < 2) {
        const int sh = 16 * p;
        sc0 = int((s0 >> sh) & 63u); m0 = int((s1 >> sh) & 63u);
        sc1 = int((s0 >> (sh + 8)) & 63u); m1 = int((s1 >> (sh + 8)) & 63u);
    } else {
        const int sh = 16 * (p - 2);
        sc0 = int(((s2 >> sh) & 0xFu) | (((s0 >> (sh + 6)) & 3u) << 4));
        m0  = int(((s2 >> (sh + 4)) & 0xFu) | (((s1 >> (sh + 6)) & 3u) << 4));
        sc1 = int(((s2 >> (sh + 8)) & 0xFu) | (((s0 >> (sh + 14)) & 3u) << 4));
        m1  = int(((s2 >> (sh + 12)) & 0xFu) | (((s1 >> (sh + 14)) & 3u) << 4));
    }
}

// Pure 8-lane/block Q4_K kernel with compile-time A16 (zero alignment branch inside the loop/kernel CFG).
template <int SG, int COLS, bool A16>
inline void dg2_row_dot_q4k_l8(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int cols,
                               int row, size_t x_col_blocks, int lane) {
    float acc[COLS] = {};
    const int nb = n_in / 256, s = lane & 7, p = s >> 1, h2 = s & 1;
    const int x_off = 2 * p, x_q0 = 4 * h2;
    const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q4_K);
    constexpr int STEP = SG / 8;
    for (int b = lane >> 3; b < nb; b += STEP) {
        const uint8_t* bp = wr + size_t(b) * sizeof(block_q4_K);
        sycl::uint4 h, v;
        if constexpr (A16) {
            h = *reinterpret_cast<const sycl::uint4*>(bp);
            v = *reinterpret_cast<const sycl::uint4*>(bp + 16 + 32 * p + 16 * h2);
        } else {
            h = sycl::uint4(dg2_load4_a2(bp), dg2_load4_a2(bp + 4), dg2_load4_a2(bp + 8), dg2_load4_a2(bp + 12));
            const uint8_t* qp = bp + 16 + 32 * p + 16 * h2;
            v = sycl::uint4(dg2_load4_a2(qp), dg2_load4_a2(qp + 4), dg2_load4_a2(qp + 8), dg2_load4_a2(qp + 12));
        }
        int sc0, m0, sc1, m1;
        dg2_scale_min_k4_pair(p, h.y(), h.z(), h.w(), sc0, m0, sc1, m1);
        const float fd = float(sycl::bit_cast<sycl::half>(uint16_t(h.x() & 0xFFFFu)));
        const float fm = float(sycl::bit_cast<sycl::half>(uint16_t(h.x() >> 16)));
        const int v0 = int(v.x()), v1 = int(v.y()), v2 = int(v.z()), v3 = int(v.w());
#pragma unroll
        for (int j = 0; j < COLS; ++j)
            if (j < cols) {
                const block_q8_1* xj = x + size_t(j) * x_col_blocks + size_t(b) * 8 + x_off;
                const int x00 = ld32(xj[0].qs + 4 * x_q0),     x01 = ld32(xj[0].qs + 4 * x_q0 + 4);
                const int x02 = ld32(xj[0].qs + 4 * x_q0 + 8), x03 = ld32(xj[0].qs + 4 * x_q0 + 12);
                const int x10 = ld32(xj[1].qs + 4 * x_q0),     x11 = ld32(xj[1].qs + 4 * x_q0 + 4);
                const int x12 = ld32(xj[1].qs + 4 * x_q0 + 8), x13 = ld32(xj[1].qs + 4 * x_q0 + 12);
                const float d80 = float(xj[0].ds[0]), d81 = float(xj[1].ds[0]);
                const int d0 = (dp4(v0 & 0x0F0F0F0F, x00) + dp4(v1 & 0x0F0F0F0F, x01)) +
                               (dp4(v2 & 0x0F0F0F0F, x02) + dp4(v3 & 0x0F0F0F0F, x03));
                const int d1 = (dp4((v0 >> 4) & 0x0F0F0F0F, x10) + dp4((v1 >> 4) & 0x0F0F0F0F, x11)) +
                               (dp4((v2 >> 4) & 0x0F0F0F0F, x12) + dp4((v3 >> 4) & 0x0F0F0F0F, x13));
                const int s0 = (dp4(0x01010101, x00) + dp4(0x01010101, x01)) +
                               (dp4(0x01010101, x02) + dp4(0x01010101, x03));
                const int s1 = (dp4(0x01010101, x10) + dp4(0x01010101, x11)) +
                               (dp4(0x01010101, x12) + dp4(0x01010101, x13));
                acc[j] += fd * (d80 * float(d0 * sc0) + d81 * float(d1 * sc1)) -
                          fm * (d80 * float(s0 * m0) + d81 * float(s1 * m1));
            }
    }
#pragma unroll
    for (int j = 0; j < COLS; ++j)
        if (j < cols) {
            const float sum = dg2_sg_sum<SG>(acc[j]);
            if (lane == 0) y[size_t(j) * n_out + row] = sum;
        }
}

// Branchless funnel-shift 8-byte load at a 2-byte-aligned address (page-safe: touches q[2] only when sh != 0).
inline sycl::uint2 dg2_ld8_funnel(const uint32_t* q, uint32_t sh) {
    const uint32_t w0 = q[0], w1 = q[1], w2 = sh ? q[2] : 0u;
    return sh ? sycl::uint2((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16)) : sycl::uint2(w0, w1);
}

// Pure 8-lane/block Q6_K kernel (8-byte ql0/ql1/qh/scales loads; 2 blocks/step on SG16).
// When HOIST_PARITY is true (SG16: STEP=2, so b&1 is constant per lane across the whole loop),
// the 2-byte alignment parity is hoisted outside the inner loop for ~303-346 GB/s on Arc A750 lm_head.
template <int SG, int COLS, bool HOIST_PARITY>
inline void dg2_row_dot_q6k_l8(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int cols,
                               int row, size_t x_col_blocks, int lane) {
    float acc[COLS] = {};
    const int nb = n_in / 256, s = lane & 7, hf = s >> 2, l = 8 * (s & 3);
    const int xk = l >> 2, ldiv16 = l >> 4;
    const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q6_K);
    constexpr int STEP = SG / 8;
    auto do_blk = [&](const uint8_t* bp, uint32_t sh, int b) {
        const sycl::uint2 lo0 = dg2_ld8_funnel(reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(bp + 64 * hf + l) & ~uintptr_t(3)), sh);
        const sycl::uint2 lo1 = dg2_ld8_funnel(reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(bp + 64 * hf + 32 + l) & ~uintptr_t(3)), sh);
        const sycl::uint2 hi  = dg2_ld8_funnel(reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(bp + 128 + 32 * hf + l) & ~uintptr_t(3)), sh);
        const sycl::uint2 scw = dg2_ld8_funnel(reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(bp + 192 + 8 * hf) & ~uintptr_t(3)), sh);
        const float fd = float(*reinterpret_cast<const sycl::half*>(bp + 208));
        const uint32_t sw = ldiv16 ? (scw.x() >> 8) : scw.x();
        const uint32_t shw = ldiv16 ? (scw.y() >> 8) : scw.y();
        const int sc0 = int(int8_t(sw & 0xFF)), sc1 = int(int8_t((sw >> 16) & 0xFF));
        const int sc2 = int(int8_t(shw & 0xFF)), sc3 = int(int8_t((shw >> 16) & 0xFF));
        const int c0a = sub_bytes((int(lo0.x()) & 0x0F0F0F0F) | (((int(hi.x()) >> 0) & 0x03030303) << 4), 0x20202020u);
        const int c0b = sub_bytes((int(lo0.y()) & 0x0F0F0F0F) | (((int(hi.y()) >> 0) & 0x03030303) << 4), 0x20202020u);
        const int c1a = sub_bytes((int(lo1.x()) & 0x0F0F0F0F) | (((int(hi.x()) >> 2) & 0x03030303) << 4), 0x20202020u);
        const int c1b = sub_bytes((int(lo1.y()) & 0x0F0F0F0F) | (((int(hi.y()) >> 2) & 0x03030303) << 4), 0x20202020u);
        const int c2a = sub_bytes(((int(lo0.x()) >> 4) & 0x0F0F0F0F) | (((int(hi.x()) >> 4) & 0x03030303) << 4), 0x20202020u);
        const int c2b = sub_bytes(((int(lo0.y()) >> 4) & 0x0F0F0F0F) | (((int(hi.y()) >> 4) & 0x03030303) << 4), 0x20202020u);
        const int c3a = sub_bytes(((int(lo1.x()) >> 4) & 0x0F0F0F0F) | (((int(hi.x()) >> 6) & 0x03030303) << 4), 0x20202020u);
        const int c3b = sub_bytes(((int(lo1.y()) >> 4) & 0x0F0F0F0F) | (((int(hi.y()) >> 6) & 0x03030303) << 4), 0x20202020u);
#pragma unroll
        for (int j = 0; j < COLS; ++j)
            if (j < cols) {
                const block_q8_1* xj = x + size_t(j) * x_col_blocks + size_t(b) * 8 + 4 * hf;
                const float s0 = float(xj[0].ds[0]) * float((dp4(c0a, ld32(xj[0].qs + 4 * xk)) + dp4(c0b, ld32(xj[0].qs + 4 * xk + 4))) * sc0);
                const float s1 = float(xj[1].ds[0]) * float((dp4(c1a, ld32(xj[1].qs + 4 * xk)) + dp4(c1b, ld32(xj[1].qs + 4 * xk + 4))) * sc1);
                const float s2 = float(xj[2].ds[0]) * float((dp4(c2a, ld32(xj[2].qs + 4 * xk)) + dp4(c2b, ld32(xj[2].qs + 4 * xk + 4))) * sc2);
                const float s3 = float(xj[3].ds[0]) * float((dp4(c3a, ld32(xj[3].qs + 4 * xk)) + dp4(c3b, ld32(xj[3].qs + 4 * xk + 4))) * sc3);
                acc[j] += fd * (s0 + s1 + s2 + s3);
            }
    };
    if constexpr (HOIST_PARITY && (STEP % 2 == 0)) {
        // sizeof(block_q6_K) = 210 = 2 (mod 4), so with even STEP every iteration for a given lane shares parity.
        const uint32_t p0 = uint32_t(reinterpret_cast<uintptr_t>(wr + size_t(lane >> 3) * sizeof(block_q6_K)) & 2u);
        if (!p0) {
            for (int b = lane >> 3; b < nb; b += STEP) do_blk(wr + size_t(b) * sizeof(block_q6_K), 0u, b);
        } else {
            for (int b = lane >> 3; b < nb; b += STEP) do_blk(wr + size_t(b) * sizeof(block_q6_K), 16u, b);
        }
    } else {
        for (int b = lane >> 3; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_q6_K);
            const uint32_t sh = (reinterpret_cast<uintptr_t>(bp) & 2u) ? 16u : 0u;
            do_blk(bp, sh, b);
        }
    }
#pragma unroll
    for (int j = 0; j < COLS; ++j)
        if (j < cols) {
            const float sum = dg2_sg_sum<SG>(acc[j]);
            if (lane == 0) y[size_t(j) * n_out + row] = sum;
        }
}

// Flat-scalar DG2 row dot products (no KW/GW array structs that spill to private memory under IGC on Alchemist).
// Each column j is summed with the exact same block/lane/shuffle order regardless of COLS, keeping multi-column
// outputs bitwise identical to single-column calls.
template <int TYPE, int SG, int COLS>
inline void dg2_row_dot(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int cols, int row,
                        size_t x_col_blocks, int lane) {
    float acc[COLS] = {};
    if constexpr (TYPE == 11) {   // Q3_K: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, hf = s >> 3, l = 4 * (s & 7);
        const int xk = l >> 2, ldiv16 = l >> 4;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q3_K);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_q3_K);
            const int q = int(dg2_load4_a2(bp + 32 + 32 * hf + l));
            const int hm = int(dg2_load4_a2(bp + l));
            const int hs = 4 * hf;
            const int c0 = sub_bytes(((q >> 0) & 0x03030303) | (((hm >> (hs + 0)) & 0x01010101) << 2), 0x04040404u);
            const int c1 = sub_bytes(((q >> 2) & 0x03030303) | (((hm >> (hs + 1)) & 0x01010101) << 2), 0x04040404u);
            const int c2 = sub_bytes(((q >> 4) & 0x03030303) | (((hm >> (hs + 2)) & 0x01010101) << 2), 0x04040404u);
            const int c3 = sub_bytes(((q >> 6) & 0x03030303) | (((hm >> (hs + 3)) & 0x01010101) << 2), 0x04040404u);
            const uint32_t s0 = dg2_load4_a2(bp + 96);
            const uint32_t s1 = dg2_load4_a2(bp + 100);
            const uint32_t s2 = dg2_load4_a2(bp + 104);
            const uint32_t slo = hf ? ((s0 >> 4) & 0x0F0F0F0Fu) : (s0 & 0x0F0F0F0Fu);
            const uint32_t shi = hf ? ((s1 >> 4) & 0x0F0F0F0Fu) : (s1 & 0x0F0F0F0Fu);
            const int sh_l = 8 * ldiv16;
            const int sh_h0 = 4 * hf, sh_h1 = 4 * hf + 2;
            const int sc0 = (int((slo >> sh_l) & 0xFu) | (int((s2 >> (sh_l + sh_h0)) & 3u) << 4)) - 32;
            const int sc1 = (int((slo >> (16 + sh_l)) & 0xFu) | (int((s2 >> (16 + sh_l + sh_h0)) & 3u) << 4)) - 32;
            const int sc2 = (int((shi >> sh_l) & 0xFu) | (int((s2 >> (sh_l + sh_h1)) & 3u) << 4)) - 32;
            const int sc3 = (int((shi >> (16 + sh_l)) & 0xFu) | (int((s2 >> (16 + sh_l + sh_h1)) & 3u) << 4)) - 32;
            const float fd = float(*reinterpret_cast<const sycl::half*>(bp + 108));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1* xj = x + size_t(j) * x_col_blocks + size_t(b) * 8 + 4 * hf;
                    const float sum = float(xj[0].ds[0]) * float(dp4(c0, ld32(xj[0].qs + 4 * xk)) * sc0) +
                                      float(xj[1].ds[0]) * float(dp4(c1, ld32(xj[1].qs + 4 * xk)) * sc1) +
                                      float(xj[2].ds[0]) * float(dp4(c2, ld32(xj[2].qs + 4 * xk)) * sc2) +
                                      float(xj[3].ds[0]) * float(dp4(c3, ld32(xj[3].qs + 4 * xk)) * sc3);
                    acc[j] += fd * sum;
                }
        }
    } else if constexpr (TYPE == 12) {   // Q4_K fallback (dispatched via dg2_row_dot_q4k_l8 in dg2_launch/ids)
        dg2_row_dot_q4k_l8<SG, COLS, false>(w, x, y, n_in, n_out, cols, row, x_col_blocks, lane);
        return;
    } else if constexpr (TYPE == 13) {   // Q5_K: 16 lanes/block
        const int nb = n_in / 256, s = lane & 15, p = s >> 2, qt = s & 3;
        const int x_off = 2 * p, x_q0 = 2 * qt;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q5_K);
        const bool aligned8 = (reinterpret_cast<uintptr_t>(w) & 7u) == 0;
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const auto& bk = *reinterpret_cast<const block_q5_K*>(wr + size_t(b) * sizeof(block_q5_K));
            const uint8_t* qp = bk.qs + 32 * p + 8 * qt;
            const uint8_t* qhp = bk.qh + 8 * qt;
            int v0, v1, h0, h1;
            if (aligned8) {
                const auto v2 = *reinterpret_cast<const sycl::uint2*>(qp);
                const auto h2 = *reinterpret_cast<const sycl::uint2*>(qhp);
                v0 = int(v2.x()); v1 = int(v2.y());
                h0 = int(h2.x()); h1 = int(h2.y());
            } else {
                v0 = ld16x2(qp); v1 = ld16x2(qp + 4);
                h0 = ld16x2(qhp); h1 = ld16x2(qhp + 4);
            }
            const int j0 = 2 * p, j1 = 2 * p + 1;
            const int v0l = (v0 & 0x0F0F0F0F) | (((h0 >> j0) & 0x01010101) << 4);
            const int v1l = (v1 & 0x0F0F0F0F) | (((h1 >> j0) & 0x01010101) << 4);
            const int v0h = ((v0 >> 4) & 0x0F0F0F0F) | (((h0 >> j1) & 0x01010101) << 4);
            const int v1h = ((v1 >> 4) & 0x0F0F0F0F) | (((h1 >> j1) & 0x01010101) << 4);
            int sc0, m0, sc1, m1;
            scale_min_k4(j0, bk.scales, sc0, m0);
            scale_min_k4(j1, bk.scales, sc1, m1);
            const float fd = float(bk.dm[0]), fm = float(bk.dm[1]);
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1* xj = x + size_t(j) * x_col_blocks + size_t(b) * 8 + x_off;
                    const int x00 = ld32(xj[0].qs + 4 * x_q0), x01 = ld32(xj[0].qs + 4 * x_q0 + 4);
                    const int x10 = ld32(xj[1].qs + 4 * x_q0), x11 = ld32(xj[1].qs + 4 * x_q0 + 4);
                    const float d80 = float(xj[0].ds[0]), d81 = float(xj[1].ds[0]);
                    const float sd = d80 * float((dp4(v0l, x00) + dp4(v1l, x01)) * sc0) +
                                     d81 * float((dp4(v0h, x10) + dp4(v1h, x11)) * sc1);
                    const float sm = d80 * float((dp4(0x01010101, x00) + dp4(0x01010101, x01)) * m0) +
                                     d81 * float((dp4(0x01010101, x10) + dp4(0x01010101, x11)) * m1);
                    acc[j] += fd * sd - fm * sm;
                }
        }
    } else if constexpr (TYPE == 16) {   // IQ2_XXS: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const int l0 = 2 * hl, l1 = 2 * hl + 1;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq2_xxs);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_iq2_xxs);
            const uint32_t g = dg2_load4_a2(bp + 2 + 8 * ib);
            const uint32_t aux = dg2_load4_a2(bp + 2 + 8 * ib + 4);
            const uint64_t e0 = iq2xxs_grid[(g >> (8 * l0)) & 0xFFu];
            const uint64_t e1 = iq2xxs_grid[(g >> (8 * l1)) & 0xFFu];
            const int sg0 = ksigns(int((aux >> (7 * l0)) & 127));
            const int sg1 = ksigns(int((aux >> (7 * l1)) & 127));
            const int v0 = signed4(uint32_t(e0), sg0), v1 = signed4(uint32_t(e0 >> 32), sg0 >> 4);
            const int v2 = signed4(uint32_t(e1), sg1), v3 = signed4(uint32_t(e1 >> 32), sg1 >> 4);
            const float db = float(*reinterpret_cast<const sycl::half*>(bp)) * (0.5f + float(aux >> 28)) * 0.25f;
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int sum = dp4(v0, xq(yb, 4 * hl)) + dp4(v1, xq(yb, 4 * hl + 1)) +
                                    dp4(v2, xq(yb, 4 * hl + 2)) + dp4(v3, xq(yb, 4 * hl + 3));
                    acc[j] += db * (xd(yb) * float(sum));
                }
        }
    } else if constexpr (TYPE == 17) {   // IQ2_XS: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq2_xs);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_iq2_xs);
            const uint32_t q2 = dg2_load4_a2(bp + 2 + 2 * (4 * ib + 2 * hl));
            const uint32_t e0 = q2 & 0xFFFFu, e1 = q2 >> 16;
            const uint64_t g0 = iq2xs_grid[e0 & 511u], g1 = iq2xs_grid[e1 & 511u];
            const int sg0 = ksigns(int(e0 >> 9)), sg1 = ksigns(int(e1 >> 9));
            const int v0 = signed4(uint32_t(g0), sg0), v1 = signed4(uint32_t(g0 >> 32), sg0 >> 4);
            const int v2 = signed4(uint32_t(g1), sg1), v3 = signed4(uint32_t(g1 >> 32), sg1 >> 4);
            const float db = float(*reinterpret_cast<const sycl::half*>(bp)) *
                             (0.5f + float((bp[66 + ib] >> (4 * hl)) & 0xFu)) * 0.25f;
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int sum = dp4(v0, xq(yb, 4 * hl)) + dp4(v1, xq(yb, 4 * hl + 1)) +
                                    dp4(v2, xq(yb, 4 * hl + 2)) + dp4(v3, xq(yb, 4 * hl + 3));
                    acc[j] += db * (xd(yb) * float(sum));
                }
        }
    } else if constexpr (TYPE == 18) {   // IQ3_XXS: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const int l0 = 2 * hl, l1 = 2 * hl + 1;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq3_xxs);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_iq3_xxs);
            const uint32_t g4 = dg2_load4_a2(bp + 2 + 8 * ib + 4 * hl);
            const uint32_t aux = dg2_load4_a2(bp + 2 + 64 + 4 * ib);
            const int sg0 = ksigns(int((aux >> (7 * l0)) & 127));
            const int sg1 = ksigns(int((aux >> (7 * l1)) & 127));
            const int v0 = signed4(iq3xxs_grid[g4 & 0xFFu], sg0);
            const int v1 = signed4(iq3xxs_grid[(g4 >> 8) & 0xFFu], sg0 >> 4);
            const int v2 = signed4(iq3xxs_grid[(g4 >> 16) & 0xFFu], sg1);
            const int v3 = signed4(iq3xxs_grid[g4 >> 24], sg1 >> 4);
            const float db = float(*reinterpret_cast<const sycl::half*>(bp)) * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int sum = dp4(v0, xq(yb, 4 * hl)) + dp4(v1, xq(yb, 4 * hl + 1)) +
                                    dp4(v2, xq(yb, 4 * hl + 2)) + dp4(v3, xq(yb, 4 * hl + 3));
                    acc[j] += db * (xd(yb) * float(sum));
                }
        }
    } else if constexpr (TYPE == 21) {   // IQ3_S: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const int l0 = 2 * hl, l1 = 2 * hl + 1;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq3_s);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_iq3_s);
            const uint32_t g4 = dg2_load4_a2(bp + 2 + 8 * ib + 4 * hl);
            const uint32_t sg = dg2_load4_a2(bp + 74 + 4 * ib);
            const uint32_t qh = uint32_t(bp[66 + ib]);
            const int sg0 = int((sg >> (8 * l0)) & 0xFFu), sg1 = int((sg >> (8 * l1)) & 0xFFu);
            const int v0 = signed4(iq3s_grid[(g4 & 0xFFu) | ((qh << (8 - 2 * l0)) & 0x100u)], sg0);
            const int v1 = signed4(iq3s_grid[((g4 >> 8) & 0xFFu) | ((qh << (7 - 2 * l0)) & 0x100u)], sg0 >> 4);
            const int v2 = signed4(iq3s_grid[((g4 >> 16) & 0xFFu) | ((qh << (8 - 2 * l1)) & 0x100u)], sg1);
            const int v3 = signed4(iq3s_grid[(g4 >> 24) | ((qh << (7 - 2 * l1)) & 0x100u)], sg1 >> 4);
            const float db = float(*reinterpret_cast<const sycl::half*>(bp)) *
                             float(1 + 2 * ((bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int sum = dp4(v0, xq(yb, 4 * hl)) + dp4(v1, xq(yb, 4 * hl + 1)) +
                                    dp4(v2, xq(yb, 4 * hl + 2)) + dp4(v3, xq(yb, 4 * hl + 3));
                    acc[j] += db * (xd(yb) * float(sum));
                }
        }
    } else if constexpr (TYPE == 22) {   // IQ2_S: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const int l0 = 2 * hl, l1 = 2 * hl + 1;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq2_s);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_iq2_s);
            const uint32_t g4 = dg2_load4_a2(bp + 2 + 4 * ib);
            const uint32_t s4 = dg2_load4_a2(bp + 34 + 4 * ib);
            const uint32_t qh = uint32_t(bp[66 + ib]);
            const uint64_t e0 = iq2s_grid[((g4 >> (8 * l0)) & 0xFFu) | ((qh << (8 - 2 * l0)) & 0x300u)];
            const uint64_t e1 = iq2s_grid[((g4 >> (8 * l1)) & 0xFFu) | ((qh << (8 - 2 * l1)) & 0x300u)];
            const int sg0 = int((s4 >> (8 * l0)) & 0xFFu), sg1 = int((s4 >> (8 * l1)) & 0xFFu);
            const int v0 = signed4(uint32_t(e0), sg0), v1 = signed4(uint32_t(e0 >> 32), sg0 >> 4);
            const int v2 = signed4(uint32_t(e1), sg1), v3 = signed4(uint32_t(e1 >> 32), sg1 >> 4);
            const float db = float(*reinterpret_cast<const sycl::half*>(bp)) *
                             (0.5f + float((bp[74 + ib] >> (4 * hl)) & 0xFu)) * 0.25f;
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int sum = dp4(v0, xq(yb, 4 * hl)) + dp4(v1, xq(yb, 4 * hl + 1)) +
                                    dp4(v2, xq(yb, 4 * hl + 2)) + dp4(v3, xq(yb, 4 * hl + 3));
                    acc[j] += db * (xd(yb) * float(sum));
                }
        }
    } else if constexpr (TYPE == 14) {   // Q6_K: 16 lanes/block
        const int nb = n_in / 256, s = lane & 15, hf = s >> 3, l = 4 * (s & 7);
        const int xk = l >> 2, ldiv16 = l >> 4;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q6_K);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const auto& bk = *reinterpret_cast<const block_q6_K*>(wr + size_t(b) * sizeof(block_q6_K));
            const int lo0 = int(dg2_load4_a2(bk.ql + 64 * hf + l));
            const int lo1 = int(dg2_load4_a2(bk.ql + 64 * hf + 32 + l));
            const int hi  = int(dg2_load4_a2(bk.qh + 32 * hf + l));
            const int c0 = sub_bytes((lo0 & 0x0F0F0F0F) | (((hi >> 0) & 0x03030303) << 4), 0x20202020u);
            const int c1 = sub_bytes((lo1 & 0x0F0F0F0F) | (((hi >> 2) & 0x03030303) << 4), 0x20202020u);
            const int c2 = sub_bytes(((lo0 >> 4) & 0x0F0F0F0F) | (((hi >> 4) & 0x03030303) << 4), 0x20202020u);
            const int c3 = sub_bytes(((lo1 >> 4) & 0x0F0F0F0F) | (((hi >> 6) & 0x03030303) << 4), 0x20202020u);
            const sycl::uint2 scw = dg2_load8_a2(reinterpret_cast<const uint8_t*>(bk.scales + 8 * hf));
            const uint32_t sw = ldiv16 ? (scw.x() >> 8) : scw.x();
            const uint32_t sh = ldiv16 ? (scw.y() >> 8) : scw.y();
            const int sc0 = int(int8_t(sw & 0xFF)), sc1 = int(int8_t((sw >> 16) & 0xFF));
            const int sc2 = int(int8_t(sh & 0xFF)), sc3 = int(int8_t((sh >> 16) & 0xFF));
            const float fd = float(bk.d);
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1* xj = x + size_t(j) * x_col_blocks + size_t(b) * 8 + 4 * hf;
                    const float sum = float(xj[0].ds[0]) * float(dp4(c0, ld32(xj[0].qs + 4 * xk)) * sc0) +
                                      float(xj[1].ds[0]) * float(dp4(c1, ld32(xj[1].qs + 4 * xk)) * sc1) +
                                      float(xj[2].ds[0]) * float(dp4(c2, ld32(xj[2].qs + 4 * xk)) * sc2) +
                                      float(xj[3].ds[0]) * float(dp4(c3, ld32(xj[3].qs + 4 * xk)) * sc3);
                    acc[j] += fd * sum;
                }
        }
    } else if constexpr (TYPE == 23) {   // IQ4_XS: 16 lanes/block, zero SLM/barrier
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq4_xs);
        const bool aligned8 = (reinterpret_cast<uintptr_t>(w) & 7u) == 0;
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const auto& bk = *reinterpret_cast<const block_iq4_xs*>(wr + size_t(b) * sizeof(block_iq4_xs));
            const int ls = ((bk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((bk.scales_h >> (2 * ib)) & 3) << 4);
            const uint8_t* qp = bk.qs + 16 * ib + 8 * hl;
            uint32_t q0, q1;
            if (aligned8) {
                const auto q2 = *reinterpret_cast<const sycl::uint2*>(qp);
                q0 = q2.x(); q1 = q2.y();
            } else {
                q0 = uint32_t(ld16x2(qp)); q1 = uint32_t(ld16x2(qp + 4));
            }
            const int l0 = int(dg2_iq4nl_lut4(q0 & 0x0F0F0F0Fu));
            const int h0 = int(dg2_iq4nl_lut4((q0 >> 4) & 0x0F0F0F0Fu));
            const int l1 = int(dg2_iq4nl_lut4(q1 & 0x0F0F0F0Fu));
            const int h1 = int(dg2_iq4nl_lut4((q1 >> 4) & 0x0F0F0F0Fu));
            const float dl = float(bk.d) * float(ls - 32);
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int sum = dp4(l0, ld32(yb.qs + 8 * hl)) + dp4(l1, ld32(yb.qs + 8 * hl + 4)) +
                                    dp4(h0, ld32(yb.qs + 16 + 8 * hl)) + dp4(h1, ld32(yb.qs + 20 + 8 * hl));
                    acc[j] += dl * (float(yb.ds[0]) * float(sum));
                }
        }
    } else if constexpr (TYPE == 2) {   // Q4_0: 4 lanes/block
        const int nb = n_in / 32, s = lane & 3;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q4_0);
        constexpr int STEP = SG / 4;
        for (int b = lane >> 2; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_q4_0);
            const uint32_t q = dg2_load4_a2(bp + 2 + 4 * s);
            const int lo = sub_bytes(int(q & 0x0F0F0F0Fu), 0x08080808u);
            const int hi = sub_bytes(int((q >> 4) & 0x0F0F0F0Fu), 0x08080808u);
            const float fd = float(*reinterpret_cast<const sycl::half*>(bp));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b)];
                    const int sum = dp4(lo, ld32(yb.qs + 4 * s)) + dp4(hi, ld32(yb.qs + 16 + 4 * s));
                    acc[j] += fd * (float(yb.ds[0]) * float(sum));
                }
        }
    } else if constexpr (TYPE == 6) {   // Q5_0: 4 lanes/block
        const int nb = n_in / 32, s = lane & 3;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q5_0);
        constexpr int STEP = SG / 4;
        for (int b = lane >> 2; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_q5_0);
            const uint32_t qh = dg2_load4_a2(bp + 2);
            const uint32_t q = dg2_load4_a2(bp + 6 + 4 * s);
            const int lo = sub_bytes(int((q & 0x0F0F0F0Fu) | dg2_spread4_b4(qh >> (4 * s))), 0x10101010u);
            const int hi = sub_bytes(int(((q >> 4) & 0x0F0F0F0Fu) | dg2_spread4_b4(qh >> (16 + 4 * s))), 0x10101010u);
            const float fd = float(*reinterpret_cast<const sycl::half*>(bp));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b)];
                    const int sum = dp4(lo, ld32(yb.qs + 4 * s)) + dp4(hi, ld32(yb.qs + 16 + 4 * s));
                    acc[j] += fd * (float(yb.ds[0]) * float(sum));
                }
        }
    } else if constexpr (TYPE == 10) {   // Q2_K: 16 lanes/block
        const int nb = n_in / 256, s = lane & 15, ib = s >> 1, hl = s & 1;
        const int n = ib >> 2, g = ib & 3, sh = 2 * g;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q2_K);
        constexpr int STEP = SG / 16;
        for (int b = lane >> 4; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_q2_K);
            const uint8_t* qp = bp + 16 + 32 * n + 16 * hl;
            const int v0 = int((dg2_load4_a2(qp + 0)  >> sh) & 0x03030303u);
            const int v1 = int((dg2_load4_a2(qp + 4)  >> sh) & 0x03030303u);
            const int v2 = int((dg2_load4_a2(qp + 8)  >> sh) & 0x03030303u);
            const int v3 = int((dg2_load4_a2(qp + 12) >> sh) & 0x03030303u);
            const int sc = int(bp[8 * n + 2 * g + hl]);
            const int scd = sc & 0xF, scm = sc >> 4;
            const uint32_t dm = dg2_load4_a2(bp + 80);
            const float fd = float(sycl::bit_cast<sycl::half>(uint16_t(dm & 0xFFFFu)));
            const float fm = float(sycl::bit_cast<sycl::half>(uint16_t(dm >> 16)));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b) * 8 + ib];
                    const int x0 = ld32(yb.qs + 16 * hl + 0), x1 = ld32(yb.qs + 16 * hl + 4);
                    const int x2 = ld32(yb.qs + 16 * hl + 8), x3 = ld32(yb.qs + 16 * hl + 12);
                    const int sd = dp4(v0, x0) + dp4(v1, x1) + dp4(v2, x2) + dp4(v3, x3);
                    const int sm = dp4(0x01010101, x0) + dp4(0x01010101, x1) + dp4(0x01010101, x2) + dp4(0x01010101, x3);
                    acc[j] += float(yb.ds[0]) * (fd * float(sd * scd) - fm * float(sm * scm));
                }
        }
    } else if constexpr (TYPE == 20) {   // IQ4_NL: 4 lanes/block, zero SLM/barrier
        const int nb = n_in / 32, s = lane & 3;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_iq4_nl);
        constexpr int STEP = SG / 4;
        for (int b = lane >> 2; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_iq4_nl);
            const uint32_t q = dg2_load4_a2(bp + 2 + 4 * s);
            const int lo = int(dg2_iq4nl_lut4(q & 0x0F0F0F0Fu));
            const int hi = int(dg2_iq4nl_lut4((q >> 4) & 0x0F0F0F0Fu));
            const float fd = float(*reinterpret_cast<const sycl::half*>(bp));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b)];
                    const int sum = dp4(lo, ld32(yb.qs + 4 * s)) + dp4(hi, ld32(yb.qs + 16 + 4 * s));
                    acc[j] += fd * (float(yb.ds[0]) * float(sum));
                }
        }
    } else if constexpr (TYPE == 8) {   // Q8_0: 4 lanes/block
        const int nb = n_in / 32, s = lane & 3;
        const uint8_t* wr = w + size_t(row) * size_t(nb) * sizeof(block_q8_0);
        constexpr int STEP = SG / 4;
        for (int b = lane >> 2; b < nb; b += STEP) {
            const uint8_t* bp = wr + size_t(b) * sizeof(block_q8_0);
            const int a0 = int(dg2_load4_a2(bp + 2 + 8 * s));
            const int a1 = int(dg2_load4_a2(bp + 6 + 8 * s));
            const float fd = float(*reinterpret_cast<const sycl::half*>(bp));
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const block_q8_1& yb = x[size_t(j) * x_col_blocks + size_t(b)];
                    const int sum = dp4(a0, ld32(yb.qs + 8 * s)) + dp4(a1, ld32(yb.qs + 8 * s + 4));
                    acc[j] += fd * (float(yb.ds[0]) * float(sum));
                }
        }
    }
#pragma unroll
    for (int j = 0; j < COLS; ++j)
        if (j < cols) {
            const float sum = dg2_sg_sum<SG>(acc[j]);
            if (lane == 0) y[size_t(j) * n_out + row] = sum;
        }
}

template <int TYPE> constexpr bool kDg2Type = (TYPE == 2 || TYPE == 6 || TYPE == 8 || TYPE == 10 || TYPE == 11 ||
                                               TYPE == 12 || TYPE == 13 || TYPE == 14 || TYPE == 16 || TYPE == 17 ||
                                               TYPE == 18 || TYPE == 20 || TYPE == 21 || TYPE == 22 || TYPE == 23);

template <int TYPE, int SG, int WGSG, int COLS>
void dg2_run_single(Q qq, const uint8_t* wb, const block_q8_1* xb, float* y, int n_in, int n_out, int cols, size_t xcb) {
    const int gx = (n_out + WGSG - 1) / WGSG;
    qq.parallel_for(grid(gx, 1, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int row = int(it.get_group(2)) * WGSG + int(it.get_local_id(1));
        if (row >= n_out) return;
        const int lane = int(it.get_sub_group().get_local_linear_id());
        dg2_row_dot<TYPE, SG, COLS>(wb, xb, y, n_in, n_out, cols, row, xcb, lane);
    });
}

template <int SG, int WGSG, int COLS>
void dg2_run_q6k_row_wg(Q qq, const uint8_t* wb, const block_q8_1* xb, float* y, int n_in, int n_out, int cols,
                        size_t xcb) {
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(WGSG * COLS), h);
        h.parallel_for(grid(n_out, 1, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int row = int(it.get_group(2));
            const int wid = int(it.get_local_id(1));
            const int lane = int(it.get_sub_group().get_local_linear_id());
            const int nb = n_in / 256, s = lane & 15, hf = s >> 3, l = 4 * (s & 7);
            const int xk = l >> 2, ldiv16 = l >> 4;
            const uint8_t* wr = wb + size_t(row) * size_t(nb) * sizeof(block_q6_K);
            float acc[COLS] = {};
            constexpr int BLKS_PER_SG = SG / 16;
            const int step = WGSG * BLKS_PER_SG;
            for (int b = wid * BLKS_PER_SG + (lane >> 4); b < nb; b += step) {
                const auto& bk = *reinterpret_cast<const block_q6_K*>(wr + size_t(b) * sizeof(block_q6_K));
                const int lo0 = int(dg2_load4_a2(bk.ql + 64 * hf + l));
                const int lo1 = int(dg2_load4_a2(bk.ql + 64 * hf + 32 + l));
                const int hi  = int(dg2_load4_a2(bk.qh + 32 * hf + l));
                const int c0 = sub_bytes((lo0 & 0x0F0F0F0F) | (((hi >> 0) & 0x03030303) << 4), 0x20202020u);
                const int c1 = sub_bytes((lo1 & 0x0F0F0F0F) | (((hi >> 2) & 0x03030303) << 4), 0x20202020u);
                const int c2 = sub_bytes(((lo0 >> 4) & 0x0F0F0F0F) | (((hi >> 4) & 0x03030303) << 4), 0x20202020u);
                const int c3 = sub_bytes(((lo1 >> 4) & 0x0F0F0F0F) | (((hi >> 6) & 0x03030303) << 4), 0x20202020u);
                const sycl::uint2 scw = dg2_load8_a2(reinterpret_cast<const uint8_t*>(bk.scales + 8 * hf));
                const uint32_t sw = ldiv16 ? (scw.x() >> 8) : scw.x();
                const uint32_t sh = ldiv16 ? (scw.y() >> 8) : scw.y();
                const int sc0 = int(int8_t(sw & 0xFF)), sc1 = int(int8_t((sw >> 16) & 0xFF));
                const int sc2 = int(int8_t(sh & 0xFF)), sc3 = int(int8_t((sh >> 16) & 0xFF));
                const float fd = float(bk.d);
#pragma unroll
                for (int j = 0; j < COLS; ++j)
                    if (j < cols) {
                        const block_q8_1* xj = xb + size_t(j) * xcb + size_t(b) * 8 + 4 * hf;
                        const float sum = float(xj[0].ds[0]) * float(dp4(c0, ld32(xj[0].qs + 4 * xk)) * sc0) +
                                          float(xj[1].ds[0]) * float(dp4(c1, ld32(xj[1].qs + 4 * xk)) * sc1) +
                                          float(xj[2].ds[0]) * float(dp4(c2, ld32(xj[2].qs + 4 * xk)) * sc2) +
                                          float(xj[3].ds[0]) * float(dp4(c3, ld32(xj[3].qs + 4 * xk)) * sc3);
                        acc[j] += fd * sum;
                    }
            }
#pragma unroll
            for (int j = 0; j < COLS; ++j)
                if (j < cols) {
                    const float ssum = dg2_sg_sum<SG>(acc[j]);
                    if (lane == 0) smem[j * WGSG + wid] = ssum;
                }
            sycl::group_barrier(it.get_group());
            if (wid == 0 && lane == 0) {
#pragma unroll
                for (int j = 0; j < COLS; ++j)
                    if (j < cols) {
                        float tot = 0.0f;
                        for (int k = 0; k < WGSG; ++k) tot += smem[j * WGSG + k];
                        y[size_t(j) * n_out + row] = tot;
                    }
            }
        });
    });
}

template <int SG, int WGSG, int COLS>
void dg2_run_q4k_single_a16(Q qq, const uint8_t* wb, const block_q8_1* xb, float* y, int n_in, int n_out, int cols,
                            size_t xcb) {
    const int gx = (n_out + WGSG - 1) / WGSG;
    qq.parallel_for(grid(gx, 1, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int row = int(it.get_group(2)) * WGSG + int(it.get_local_id(1));
        if (row >= n_out) return;
        const int lane = int(it.get_sub_group().get_local_linear_id());
        dg2_row_dot_q4k_l8<SG, COLS, true>(wb, xb, y, n_in, n_out, cols, row, xcb, lane);
    });
}

template <int SG, int WGSG, int COLS, bool HOIST_PARITY>
void dg2_run_q6k_l8_single(Q qq, const uint8_t* wb, const block_q8_1* xb, float* y, int n_in, int n_out, int cols,
                           size_t xcb) {
    const int gx = (n_out + WGSG - 1) / WGSG;
    qq.parallel_for(grid(gx, 1, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int row = int(it.get_group(2)) * WGSG + int(it.get_local_id(1));
        if (row >= n_out) return;
        const int lane = int(it.get_sub_group().get_local_linear_id());
        dg2_row_dot_q6k_l8<SG, COLS, HOIST_PARITY>(wb, xb, y, n_in, n_out, cols, row, xcb, lane);
    });
}

template <int TYPE>
bool dg2_launch(Q qq, const uint8_t* wb, const block_q8_1* xb, float* y, int n_in, int n_out, int cols, size_t xcb) {
    if constexpr (!kDg2Type<TYPE>) return false;
    else {
        if (!dg2_mmvq_on(qq.q.get_device())) return false;
        if constexpr (TYPE == 12) {
            if ((reinterpret_cast<uintptr_t>(wb) & 15u) == 0) {
                if (cols == 1) dg2_run_q4k_single_a16<16, 4, 1>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else if (cols <= 2) dg2_run_q4k_single_a16<16, 4, 2>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else if (cols <= 4) dg2_run_q4k_single_a16<16, 4, 4>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else dg2_run_q4k_single_a16<16, 4, 8>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                return true;
            }
        }
        if constexpr (TYPE == 14) {
            if (n_out >= 16384) {
                if (cols == 1) dg2_run_q6k_l8_single<16, 4, 1, true>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else if (cols <= 2) dg2_run_q6k_l8_single<16, 4, 2, true>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else if (cols <= 4) dg2_run_q6k_l8_single<16, 4, 4, true>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else dg2_run_q6k_l8_single<16, 4, 8, true>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                return true;
            }
            if (n_in >= 5120 && n_out <= 2048) {
                if (cols == 1) dg2_run_q6k_row_wg<16, 8, 1>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else if (cols <= 2) dg2_run_q6k_row_wg<16, 8, 2>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else if (cols <= 4) dg2_run_q6k_row_wg<16, 8, 4>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                else dg2_run_q6k_row_wg<16, 8, 8>(qq, wb, xb, y, n_in, n_out, cols, xcb);
                return true;
            }
        }
        if (cols == 1) dg2_run_single<TYPE, 16, 4, 1>(qq, wb, xb, y, n_in, n_out, cols, xcb);
        else if (cols <= 2) dg2_run_single<TYPE, 16, 4, 2>(qq, wb, xb, y, n_in, n_out, cols, xcb);
        else if (cols <= 4) dg2_run_single<TYPE, 16, 4, 4>(qq, wb, xb, y, n_in, n_out, cols, xcb);
        else dg2_run_single<TYPE, 16, 4, 8>(qq, wb, xb, y, n_in, n_out, cols, xcb);
        return true;
    }
}

template <int TYPE> void launch(const void* w, const void* x, float* y, int n_in, int n_out, int cols, void* stream) {
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* xb = static_cast<const block_q8_1*>(x);
    const size_t xcb = size_t(n_in / 32);
    Q qq = q(stream);
    // DG2 fast path runs before split_cols so cols=1 and cols=2..8 always share the same sub-group/reduction order (bitwise exact).
    if (dg2_launch<TYPE>(qq, wb, xb, y, n_in, n_out, cols, xcb)) return;
    // Few rows of many inputs (n_out <= 512: 260 x 8192 HC down-injects, 2 columns or more), or short rows of more than 4
    // columns: the columns split over sub-groups, `cpg` each, the work-groups' second index the column group.  A column's
    // sums are row_dot()'s whatever columns share its sub-group (the same blocks, lanes and order), so the same bits; the
    // matrix is read once a column group (from the cache after the first).
    if (const int cpg = split_cols(n_in, n_out, cols)) {
        const int ncg = (cols + cpg - 1) / cpg, rps = rows_per_sg(n_in), per_wg = ROWS * rps;
        run<TYPE>(qq, (n_out + per_wg - 1) / per_wg, ncg, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
            const int c0 = int(it.get_group(1)) * cpg, cc = sycl::min(cpg, cols - c0);
            const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * rps;
            for (int row = r0; row < r0 + rps && row < n_out; ++row)
                row_dot<TYPE>(wb, xb + size_t(c0) * xcb, y + size_t(c0) * n_out, n_in, n_out, cc, row, xcb, tab);
        });
        return;
    }
    if (const int dr = dense_rows(n_in, n_out, cols, qq.q.get_device())) {
        auto go = [&](auto rc) {
            constexpr int RPS = decltype(rc)::value, per_wg = ROWS * RPS;
            run<TYPE>(qq, (n_out + per_wg - 1) / per_wg, 1, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
                const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * RPS;
                if (r0 < n_out) rows_dot<TYPE, RPS>(wb, xb, y, n_in, n_out, cols, r0, xcb, tab);
            });
        };
        if (dr == 4) go(std::integral_constant<int, 4>{});
        else if (dr == 2) go(std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, 1>{});
        return;
    }
    const int rps = rows_per_sg(n_in), per_wg = ROWS * rps;
    run<TYPE>(qq, (n_out + per_wg - 1) / per_wg, 1, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
        const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * rps;
        for (int row = r0; row < r0 + rps && row < n_out; ++row) row_dot<TYPE>(wb, xb, y, n_in, n_out, cols, row, xcb, tab);
    });
}

// The matrices of a native_mmvq_ids / native_mmvq_slots call: matrix m at blockIdx.y.
struct Mats {
    const void* const* table;   // ids: table[ids[m]] + offset
    const int32_t* ids;
    size_t offset;
    const uint8_t* x;
    size_t x_stride;
    int x_every;
    float* y;
    size_t y_stride;
};
// Rows a sub-group of a token's expert takes at once (rows_dot, the bits of row_dot()): 2 for the 2-bit and 1-bit
// i-quants, whose rows are few bytes a lane.  On an Arc B390, 8 experts of 2304 x 2304 out of 6 GB: IQ2_XXS 130.1 ->
// 120.2 us, IQ2_S 140.9 -> 137.3; 4 rows or more, and other formats, were no faster.
template <int TYPE> constexpr int kIdsRows = TYPE == 16 || TYPE == 19 || TYPE == 22 ? 2 : 1;
template <int TYPE, int SG, int WGSG>
void dg2_run_ids(Q qq, const Mats& m, int count, int n_in, int n_out) {
    const int gx = (n_out + WGSG - 1) / WGSG;
    // Unpack Mats fields before capture: capturing a struct of pointers prevents IGC from optimizing pointer args/aliasing on DG2 (~1.6x slower!).
    const void* const* tbl = m.table;
    const int32_t* ids = m.ids;
    const size_t off = m.offset;
    const uint8_t* xb = m.x;
    const size_t xs = m.x_stride;
    const int xe = m.x_every;
    float* yb = m.y;
    const size_t ys = m.y_stride;
    qq.parallel_for(grid(gx, count, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int row = int(it.get_group(2)) * WGSG + int(it.get_local_id(1));
        if (row >= n_out) return;
        const int j = int(it.get_group(1));
        const int lane = int(it.get_sub_group().get_local_linear_id());
        const auto* w = static_cast<const uint8_t*>(tbl[ids[j]]) + off;
        const auto* x = reinterpret_cast<const block_q8_1*>(xb + size_t(j / xe) * xs);
        dg2_row_dot<TYPE, SG, 1>(w, x, yb + size_t(j) * ys, n_in, n_out, 1, row, 0, lane);
    });
}

template <int SG, int WGSG>
void dg2_run_q4k_ids_a16(Q qq, const Mats& m, int count, int n_in, int n_out) {
    const int gx = (n_out + WGSG - 1) / WGSG;
    const void* const* tbl = m.table;
    const int32_t* ids = m.ids;
    const size_t off = m.offset;
    const uint8_t* xb = m.x;
    const size_t xs = m.x_stride;
    const int xe = m.x_every;
    float* yb = m.y;
    const size_t ys = m.y_stride;
    qq.parallel_for(grid(gx, count, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int row = int(it.get_group(2)) * WGSG + int(it.get_local_id(1));
        if (row >= n_out) return;
        const int j = int(it.get_group(1));
        const int lane = int(it.get_sub_group().get_local_linear_id());
        const auto* w = static_cast<const uint8_t*>(tbl[ids[j]]) + off;
        const auto* x = reinterpret_cast<const block_q8_1*>(xb + size_t(j / xe) * xs);
        dg2_row_dot_q4k_l8<SG, 1, true>(w, x, yb + size_t(j) * ys, n_in, n_out, 1, row, 0, lane);
    });
}

template <int SG, int WGSG>
void dg2_run_q6k_ids_l8(Q qq, const Mats& m, int count, int n_in, int n_out) {
    const int gx = (n_out + WGSG - 1) / WGSG;
    const void* const* tbl = m.table;
    const int32_t* ids = m.ids;
    const size_t off = m.offset;
    const uint8_t* xb = m.x;
    const size_t xs = m.x_stride;
    const int xe = m.x_every;
    float* yb = m.y;
    const size_t ys = m.y_stride;
    qq.parallel_for(grid(gx, count, 1, SG, WGSG), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int row = int(it.get_group(2)) * WGSG + int(it.get_local_id(1));
        if (row >= n_out) return;
        const int j = int(it.get_group(1));
        const int lane = int(it.get_sub_group().get_local_linear_id());
        const auto* w = static_cast<const uint8_t*>(tbl[ids[j]]) + off;
        const auto* x = reinterpret_cast<const block_q8_1*>(xb + size_t(j / xe) * xs);
        dg2_row_dot_q6k_l8<SG, 1, false>(w, x, yb + size_t(j) * ys, n_in, n_out, 1, row, 0, lane);
    });
}

template <int TYPE>
bool dg2_launch_ids(Q qq, const Mats& m, int count, int n_in, int n_out) {
    if constexpr (!kDg2Type<TYPE>) return false;
    else {
        if (!dg2_mmvq_on(qq.q.get_device())) return false;
        if constexpr (TYPE == 12) {
            if ((m.offset & 15u) == 0) {
                dg2_run_q4k_ids_a16<16, 4>(qq, m, count, n_in, n_out);
                return true;
            }
        }
        if constexpr (TYPE == 14) {
            dg2_run_q6k_ids_l8<16, 4>(qq, m, count, n_in, n_out);
            return true;
        }
        dg2_run_ids<TYPE, 16, 4>(qq, m, count, n_in, n_out);
        return true;
    }
}

template <int TYPE> void launch_ids(const Mats& m, int count, int n_in, int n_out, void* stream) {
    if (dg2_launch_ids<TYPE>(q(stream), m, count, n_in, n_out)) return;
    if constexpr (kIdsRows<TYPE> > 1) {
        constexpr int RPS = kIdsRows<TYPE>, per_wg = ROWS * RPS;
        if (n_in > 1024 && n_out % RPS == 0) {
            run<TYPE>(q(stream), (n_out + per_wg - 1) / per_wg, count, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
                const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * RPS;
                const int j = (int) it.get_group(1);
                const auto* w = static_cast<const uint8_t*>(m.table[m.ids[j]]) + m.offset;
                const auto* x = reinterpret_cast<const block_q8_1*>(m.x + size_t(j / m.x_every) * m.x_stride);
                if (r0 < n_out) rows_dot<TYPE, RPS>(w, x, m.y + size_t(j) * m.y_stride, n_in, n_out, 1, r0, 0, tab);
            });
            return;
        }
    }
    const int rps = rows_per_sg(n_in), per_wg = ROWS * rps;
    run<TYPE>(q(stream), (n_out + per_wg - 1) / per_wg, count, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
        const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * rps;
        const int j = (int) it.get_group(1);
        const auto* w = static_cast<const uint8_t*>(m.table[m.ids[j]]) + m.offset;
        const auto* x = reinterpret_cast<const block_q8_1*>(m.x + size_t(j / m.x_every) * m.x_stride);
        for (int row = r0; row < r0 + rps && row < n_out; ++row)
            row_dot<TYPE>(w, x, m.y + size_t(j) * m.y_stride, n_in, n_out, 1, row, 0, tab);
    });
}
// A verify window's (row, expert) pairs grouped by expert, as CUDA's IdsGroups (MmvqIds::group_buf): group g is
// expert[g] for the n[g] <= 8 pairs slot[g][..], in the order they come in ids.
struct IdsGroups {
    int32_t count;
    int32_t expert[64];
    uint8_t n[64];
    uint8_t slot[64][8];
};
static_assert(sizeof(IdsGroups) <= kMmvqIdsGroupBytes, "IdsGroups fits kMmvqIdsGroupBytes");

bool ids_group_on() {   // STRATA_IDS_GROUP=0/1 overrides; default off on DG2 (non-Xe2) where the 8-way switch spills GRFs
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IDS_GROUP");
        if (v && *v) return v[0] != '0';
        return strata::poly::xe::has_2d_block_io(strata::gpu::sycl_queue(nullptr).get_device());
    }();
    return on;
}

// One work-group of 64: a pair leads a group when it is the first, ninth, .. pair of its expert so far.
void ids_group(const int32_t* ids, int count, IdsGroups* out, Q qq) {
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> lse(sycl::range<1>(64), h);
        sycl::local_accessor<uint8_t, 1> llead(sycl::range<1>(64), h), lgrp(sycl::range<1>(64), h);
        h.parallel_for(sycl::nd_range<1>(64, 64), [=](sycl::nd_item<1> it) {
            int32_t* se = lse.get_multi_ptr<sycl::access::decorated::no>().get();
            uint8_t* lead_of = llead.get_multi_ptr<sycl::access::decorated::no>().get();
            uint8_t* s_grp = lgrp.get_multi_ptr<sycl::access::decorated::no>().get();
            const int tid = (int) it.get_local_id(0);
            se[tid] = tid < count ? ids[tid] : -1;
            sycl::group_barrier(it.get_group());
            int prev = 0, lead = tid;
            const int32_t e = se[tid];
            if (tid < count)
                for (int k = 0; k < tid; ++k)
                    if (se[k] == e) {
                        if ((prev & 7) == 0) lead = k;
                        ++prev;
                    }
            const bool is_lead = tid < count && (prev & 7) == 0;
            if (is_lead) lead = tid;
            lead_of[tid] = is_lead ? 1 : 0;
            sycl::group_barrier(it.get_group());
            if (is_lead) {
                int g = 0;
                for (int k = 0; k < tid; ++k) g += lead_of[k];
                s_grp[tid] = (uint8_t) g;
                int n_g = 1;
                for (int k = tid + 1; k < count && n_g < 8; ++k)
                    if (se[k] == e) ++n_g;
                out->expert[g] = e;
                out->n[g] = (uint8_t) n_g;
            }
            if (tid == 63) {
                int c = 0;
                for (int k = 0; k < 64; ++k) c += lead_of[k];
                out->count = c;
            }
            sycl::group_barrier(it.get_group());
            if (tid < count) out->slot[s_grp[lead]][prev & 7] = (uint8_t) tid;
        });
    });
}

// A group's N pairs (N a constant: no masks, no unused sums) on RPS rows r0.. at once, their loads one after the
// other, so that a sub-group has more of the expert's bytes in flight.  Each row's sum is row_dot()'s (the same blocks,
// lanes and order).
constexpr int kGroupRows = 4;
template <int TYPE, int N, int RPS>
inline void group_rows(const Mats& m, const IdsGroups* grp, int g, int n_in, int r0, const uint32_t* tab) {
    using F = Fmt<TYPE>;
    constexpr int STEP = WARP / F::LPB, XB = F::QK / 32;
    const block_q8_1* xs[N];
    float* ys[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const int j = grp->slot[g][k];
        xs[k] = reinterpret_cast<const block_q8_1*>(m.x + size_t(j / m.x_every) * m.x_stride);
        ys[k] = m.y + size_t(j) * m.y_stride;
    }
    const int lane = lane_id(), nb = n_in / F::QK, s = lane % F::LPB;
    const size_t row_bytes = size_t(nb) * F::BYTES;
    const uint8_t* wr = static_cast<const uint8_t*>(m.table[grp->expert[g]]) + m.offset + size_t(r0) * row_bytes;
    float acc[RPS][N] = {};
    for (int b = lane / F::LPB; b < nb; b += STEP) {
        typename F::W wv[RPS];
#pragma unroll
        for (int r = 0; r < RPS; ++r) wv[r] = F::load(wr + size_t(r) * row_bytes + size_t(b) * F::BYTES, s, tab);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const block_q8_1* xb = xs[k] + size_t(b) * XB;
#pragma unroll
            for (int r = 0; r < RPS; ++r) acc[r][k] += F::dot(wv[r], xb);
        }
    }
#pragma unroll
    for (int r = 0; r < RPS; ++r)
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const float sum = warp_sum(acc[r][k]);
            if (lane == 0) ys[k][r0 + r] = sum;
        }
}

// launch_ids() with an expert's rows read once for the pairs of its group: each pair's sum is what row_dot() gives it
// alone (the same blocks, lanes and order), so the bits are the same.  kGroupRows rows a sub-group where they divide
// n_out (on an Arc B390, 737 -> 637 us for Inkling 2 Mini's NVFP4 gate_up of 23 groups, 476 -> 317 us for its down).
template <int TYPE> void launch_ids_grouped(const Mats& m, const IdsGroups* grp, int count, int n_in, int n_out, void* stream) {
    if (n_out % kGroupRows == 0) {
        constexpr int per_wg = ROWS * kGroupRows;
        run<TYPE>(q(stream), (n_out + per_wg - 1) / per_wg, count, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
            const int g = (int) it.get_group(1);
            if (g >= grp->count) return;
            const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * kGroupRows;
            if (r0 >= n_out) return;
            switch (grp->n[g]) {
                case 1: group_rows<TYPE, 1, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                case 2: group_rows<TYPE, 2, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                case 3: group_rows<TYPE, 3, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                case 4: group_rows<TYPE, 4, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                case 5: group_rows<TYPE, 5, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                case 6: group_rows<TYPE, 6, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                case 7: group_rows<TYPE, 7, kGroupRows>(m, grp, g, n_in, r0, tab); break;
                default: group_rows<TYPE, 8, kGroupRows>(m, grp, g, n_in, r0, tab); break;
            }
        });
        return;
    }
    const int rps = rows_per_sg(n_in), per_wg = ROWS * rps;
    run<TYPE>(q(stream), (n_out + per_wg - 1) / per_wg, count, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
        const int g = (int) it.get_group(1);
        if (g >= grp->count) return;
        using F = Fmt<TYPE>;
        constexpr int STEP = WARP / F::LPB, XB = F::QK / 32;
        const int n = grp->n[g];
        const block_q8_1* xs[8];
        float* ys[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = grp->slot[g][k < n ? k : 0];
            xs[k] = reinterpret_cast<const block_q8_1*>(m.x + size_t(j / m.x_every) * m.x_stride);
            ys[k] = m.y + size_t(j) * m.y_stride;
        }
        const auto* w = static_cast<const uint8_t*>(m.table[grp->expert[g]]) + m.offset;
        const int lane = lane_id(), nb = n_in / F::QK, s = lane % F::LPB;
        const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * rps;
        for (int row = r0; row < r0 + rps && row < n_out; ++row) {
            const uint8_t* wr = w + size_t(row) * size_t(nb) * F::BYTES;
            float acc[8] = {};
            for (int b = lane / F::LPB; b < nb; b += STEP) {
                const auto wv = F::load(wr + size_t(b) * F::BYTES, s, tab);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    if (k < n) acc[k] += F::dot(wv, xs[k] + size_t(b) * XB);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (k < n) {
                    const float sum = warp_sum(acc[k]);
                    if (lane == 0) ys[k][row] = sum;
                }
        }
    });
}
struct SlotMats {
    const void* w[kMmvqSlotsMax];
    const void* x[kMmvqSlotsMax];
    float* y[kMmvqSlotsMax];
};
template <int TYPE> void launch_slots(const SlotMats& m, int count, int n_in, int n_out, void* stream) {
    const int rps = rows_per_sg(n_in), per_wg = ROWS * rps;
    run<TYPE>(q(stream), (n_out + per_wg - 1) / per_wg, count, [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
        const int r0 = (int(it.get_group(2)) * ROWS + int(it.get_local_id(1))) * rps;
        const int j = (int) it.get_group(1);
        for (int row = r0; row < r0 + rps && row < n_out; ++row)
            row_dot<TYPE>(static_cast<const uint8_t*>(m.w[j]), static_cast<const block_q8_1*>(m.x[j]), m.y[j], n_in, n_out,
                          1, row, 0, tab);
    });
}

int block_elems(int type) {
    switch (type) {
    case 2: case 6: case 8: case 20: case 39: return 32;
    case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 18: case 19: case 21: case 22: case 23: return 256;
    case 40: case 42: return 64;
    default: return 0;
    }
}
void check(int type, int n_in, int n_out) {
    const int be = block_elems(type);
    if (!be) throw std::invalid_argument("strata-poly sycl: no MMVQ for GGML type " + std::to_string(type));
    if (n_in <= 0 || n_in % be || n_out <= 0) throw std::invalid_argument("native MMVQ shape");
}

template <class F> void by_type(int type, F&& f) {
    switch (type) {
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 8: f(std::integral_constant<int, 8>{}); break;
    case 10: f(std::integral_constant<int, 10>{}); break;
    case 11: f(std::integral_constant<int, 11>{}); break;
    case 12: f(std::integral_constant<int, 12>{}); break;
    case 13: f(std::integral_constant<int, 13>{}); break;
    case 14: f(std::integral_constant<int, 14>{}); break;
    case 17: f(std::integral_constant<int, 17>{}); break;
    case 18: f(std::integral_constant<int, 18>{}); break;
    case 23: f(std::integral_constant<int, 23>{}); break;
    case 40: f(std::integral_constant<int, 40>{}); break;
    case 16: f(std::integral_constant<int, 16>{}); break;
    case 19: f(std::integral_constant<int, 19>{}); break;
    case 20: f(std::integral_constant<int, 20>{}); break;
    case 21: f(std::integral_constant<int, 21>{}); break;
    case 22: f(std::integral_constant<int, 22>{}); break;
    case 39: f(std::integral_constant<int, 39>{}); break;
    case 42: f(std::integral_constant<int, 42>{}); break;
    default: throw std::invalid_argument("strata-poly sycl: no MMVQ for GGML type " + std::to_string(type));
    }
}

}  // namespace

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 32 || ncols < 1) throw std::invalid_argument("native Q8_1 shape");
    return size_t(ncols) * size_t(n_in / 32) * sizeof(block_q8_1);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 || ncols < 1 || ncols > kMmvqSlotsMax) throw std::invalid_argument("native_quantize_q8_1 shape");
    const int n = n_in * ncols;
    auto* y = static_cast<block_q8_1*>(x_q8_1);
    q(stream).parallel_for(grid((n + QUANT_THREADS - 1) / QUANT_THREADS, 1, 1, QUANT_THREADS), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const int i = int(it.get_global_id(2));
        if (i < n) quantize_one(x, y, i);   // n is a multiple of 32: whole sub-groups leave
    });
}

// silu(gate) * up of `ncols` rows quantized as they are made (native_mmvq.cu's native_swiglu_quantize_q8_1_kernel)
void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 || ncols < 1) throw std::invalid_argument("native_swiglu_quantize_q8_1 shape");
    const int n = n_in * ncols;
    auto* y = static_cast<block_q8_1*>(x_q8_1);
    q(stream).parallel_for(grid((n + QUANT_THREADS - 1) / QUANT_THREADS, 1, 1, QUANT_THREADS), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const int i = int(it.get_global_id(2));
        if (i < n) quantize_value(silu(gate[i]) * up[i], y, i);   // n is a multiple of 32: whole sub-groups leave
    });
}

void native_quantize_q8_1_many(const float* const* x, void* const* x_q8_1, int count, int n_in, void* stream) {
    if (count < 1 || count > 3) throw std::invalid_argument("native_quantize_q8_1_many requires 1 to 3 vectors");
    for (int j = 0; j < count; ++j) native_quantize_q8_1(x[j], x_q8_1[j], n_in, 1, stream);
}

// x (+= add) normed into y and its Q8_1 blocks, a work-group a row: native_mmvq.cu's kernel, `threads` of the block
// summing the squares
void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int threads, void* stream) {
    if (n <= 0 || n % 32) throw std::invalid_argument("native_add_rms_norm_q8_1 shape");
    if (rows < 1) return;
    if (threads != 128 && threads != 256 && threads != 512 && threads != 1024)
        throw std::invalid_argument("native_add_rms_norm_q8_1: 128, 256, 512 or 1024 threads");
    auto* yq = static_cast<block_q8_1*>(y_q8_1);
    const int block = std::max(threads, std::min(1024, n));
    const int sum_n = threads;
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(32), h);
        h.parallel_for(grid(rows, 1, 1, block), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const int r = (int) it.get_group(2), t = (int) it.get_local_id(2), bd = (int) it.get_local_range(2);
            float* xr = x + size_t(r) * n;
            const float* ar = add ? add + size_t(r) * n : nullptr;
            float* yr = y + size_t(r) * n;
            block_q8_1* qr = yq + size_t(r) * (n / 32);
            if (t < sum_n) {
                float ss = 0.0f;
                for (int i = t; i < n; i += sum_n) {
                    float v = xr[i];
                    if (ar) xr[i] = v = v + ar[i];
                    ss = sycl::fma(v, v, ss);
                }
                ss = warp_sum(ss);
                if ((t & 31) == 0) part[t >> 5] = ss;
            }
            sycl::group_barrier(it.get_group());
            float sum = 0.0f;
            for (int k = 0; k < sum_n / WARP; ++k) sum += part[k];
            const float scale = 1.0f / sycl::sqrt(sum / float(n) + eps);
            for (int i = t; i < n; i += bd) {
                const float xi = xr[i] * scale * w[i];
                yr[i] = xi;
                const float amax = warp_max(sycl::fabs(xi));
                const float bsum = warp_sum(xi);
                const float d = q8_1_finite(amax / 127.0f);
                int8_t qv = 0;
                if (amax != 0.0f) {
                    const float rr = sycl::round(xi / d);
                    qv = (int8_t) (rr > 127.0f ? 127.0f : rr < -127.0f ? -127.0f : rr);
                }
                qr[i / 32].qs[i % 32] = qv;
                if (i % 32 == 0) qr[i / 32].ds = sycl::half2(sycl::half(q8_1_finite(d)), sycl::half(q8_1_finite(bsum)));
            }
        });
    });
}

bool native_mmvq_supported(int ggml_type) noexcept { return block_elems(ggml_type) != 0; }

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    check(ggml_type, n_in, n_out);
    size_t bytes = 0;
    by_type(ggml_type, [&](auto t) { bytes = size_t(n_in / Fmt<t()>::QK) * Fmt<t()>::BYTES; });
    return bytes * size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream) {
    check(ggml_type, n_in, n_out);
    const size_t col_blocks = size_t(n_in / 32);
    for (int j = 0; j < ncols; j += MAX_COLS) {
        const int nj = std::min(MAX_COLS, ncols - j);
        by_type(ggml_type, [&](auto t) {
            launch<t()>(weights, static_cast<const block_q8_1*>(x_q8_1) + size_t(j) * col_blocks, y + size_t(j) * n_out,
                        n_in, n_out, nj, stream);
        });
    }
}

// With it the engine routes on the card (route_rows) and a decode step's experts need nothing of the host.
// STRATA_SYCL_CARD_ROUTE=0 routes on the host instead (the experts then go through native_mmvq_slots).
bool native_mmvq_ids_supported(int ggml_type) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_CARD_ROUTE");
        return !(v && v[0] == '0');
    }();
    return on && block_elems(ggml_type) != 0;
}

// The distinct experts of a verify window's rows (MmvqIds::group_buf), for native_mmvq_ids() to read an expert's
// weights once for the rows that share it
void native_mmvq_ids_group(const int32_t* ids, int count, void* group_buf, void* stream) {
    if (!group_buf || count < 2 || count > 64 || !ids_group_on()) return;
    ids_group(ids, count, static_cast<IdsGroups*>(group_buf), q(stream));
}

bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream) {
    if (!block_elems(ggml_type)) return false;
    check(ggml_type, n_in, n_out);
    if (count < 1 || count > 65535 || ids.x_every < 1) throw std::invalid_argument("native_mmvq_ids shape");
    const Mats m{ids.table, ids.ids, ids.offset, static_cast<const uint8_t*>(ids.x), ids.x_stride, ids.x_every, ids.y,
                 ids.y_stride};
    if (ids.group_buf && count >= 2 && count <= 64 && ids_group_on()) {
        auto* grp = static_cast<IdsGroups*>(ids.group_buf);
        if (!ids.group_ready) ids_group(ids.ids, count, grp, q(stream));
        by_type(ggml_type, [&](auto t) { launch_ids_grouped<t()>(m, grp, count, n_in, n_out, stream); });
        return true;
    }
    by_type(ggml_type, [&](auto t) { launch_ids<t()>(m, count, n_in, n_out, stream); });
    return true;
}

bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    if (!block_elems(ggml_type)) return false;
    check(ggml_type, n_in, n_out);
    if (count < 1 || count > kMmvqSlotsMax) throw std::invalid_argument("native_mmvq_slots shape");
    SlotMats m{};
    for (int i = 0; i < count; ++i) {
        m.w[i] = slots.w[i];
        m.x[i] = slots.x[i];
        m.y[i] = slots.y[i];
    }
    by_type(ggml_type, [&](auto t) { launch_slots<t()>(m, count, n_in, n_out, stream); });
    return true;
}

// CUDA's and HIP's int8 tensor-core GEMM of the IQ formats (i8_mma.cuh), which a model's engine switches per type at
// load (inkling2.cpp).  This port has no such kernel: its prompt products are Mmq's (below) whatever these say.
void gemm_iq_i8_turing(bool) {}
void gemm_iq_i8_allow(int, bool) {}

// SlotMats and launch_slots already accept up to kMmvqSlotsMax (32) matrices per launch: avoid 4x extra launches on
// non-Xe2 GPUs (Arc A750); leave Xe2/B390 at its existing default until measured there.
bool native_mmvq_slots_wide() {
    return !strata::poly::xe::has_2d_block_io(strata::gpu::sycl_queue(nullptr).get_device());
}

// A token's several products in one launch (Inkling 2's Q, K, V, relative positions' and gate's on the inputs its
// norms quantized): a work-group's rows are one matrix's, and each row is rows_dot<T, 1>()'s, the sums launch<T>() gives
// it alone (the same blocks, lanes and order whatever rows a sub-group takes), so the same bits.  One launch leaves the
// card one tail for the five, not five: on an Arc B390, a layer of Inkling 2 Mini's five (2304 inputs; 3072, 1024, 1024,
// 384 and 3072 rows) 217 -> 196 us in Q8_0, 181 -> 154 in Q6_K, 131 -> 107 in Q4_K.  The formats without a table in
// local memory, up to the five (the sink's and the taps' products, where they would join, go through lin() in a window).
namespace {
constexpr int kManyMost = 5;
bool many_type(int t) { return t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14; }
bool many_fit(const int* types, bool one_type, const NativeMmvqMany& m, int n_in) {
    if (m.count < 1 || m.count > kManyMost || n_in <= 1024 || n_in % 256 != 0) return false;
    for (int i = 0; i < m.count; ++i)
        if (!many_type(types[one_type ? 0 : i]) || m.n_out[i] < 1 || !m.w[i] || !m.x_q8_1[i] || !m.y[i]) return false;
    return true;
}
struct ManyArgs {
    const uint8_t* w[kManyMost];
    const block_q8_1* x[kManyMost];
    float* y[kManyMost];
    int n_out[kManyMost], type[kManyMost], wg0[kManyMost + 1], count;
};
template <int TYPE>
inline void many_row(const ManyArgs& a, int k, int n_in, int cols, int r0) {
    rows_dot<TYPE, 1>(a.w[k], a.x[k], a.y[k], n_in, a.n_out[k], cols, r0, size_t(n_in / 32), nullptr);
}
// `cols` columns of each input (a verify window's rows, back to back), each column's sums the bits launch<T>() gives
// it alone with that many columns (rows_dot: the same blocks, lanes and order whatever rows a sub-group takes)
void many_launch(const int* types, bool one_type, const NativeMmvqMany& m, int n_in, void* stream, int cols = 1) {
    ManyArgs a{};
    a.count = m.count;
    for (int i = 0; i < m.count; ++i) {
        a.w[i] = static_cast<const uint8_t*>(m.w[i]);
        a.x[i] = static_cast<const block_q8_1*>(m.x_q8_1[i]);
        a.y[i] = m.y[i];
        a.n_out[i] = m.n_out[i];
        a.type[i] = types[one_type ? 0 : i];
        check(a.type[i], n_in, a.n_out[i]);
        a.wg0[i + 1] = a.wg0[i] + (a.n_out[i] + ROWS - 1) / ROWS;
    }
    q(stream).parallel_for(grid(a.wg0[a.count], 1, 1, WARP, ROWS), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const int g = int(it.get_group(2));
        int k = 0;
        while (k + 1 < a.count && g >= a.wg0[k + 1]) ++k;
        const int r0 = (g - a.wg0[k]) * ROWS + int(it.get_local_id(1));
        if (r0 >= a.n_out[k]) return;
        switch (a.type[k]) {
            case 8: many_row<8>(a, k, n_in, cols, r0); break;
            case 10: many_row<10>(a, k, n_in, cols, r0); break;
            case 11: many_row<11>(a, k, n_in, cols, r0); break;
            case 12: many_row<12>(a, k, n_in, cols, r0); break;
            case 13: many_row<13>(a, k, n_in, cols, r0); break;
            default: many_row<14>(a, k, n_in, cols, r0); break;
        }
    });
}
}  // namespace

bool native_mmvq_many_fits(int ggml_type, const NativeMmvqMany& m, int n_in) {
    return many_fit(&ggml_type, true, m, n_in);
}
void native_mmvq_many(int ggml_type, const NativeMmvqMany& m, int n_in, void* stream) {
    if (!native_mmvq_many_fits(ggml_type, m, n_in)) throw std::invalid_argument("native_mmvq_many shape");
    many_launch(&ggml_type, true, m, n_in, stream);
}
bool native_mmvq_mixed_fits(const int* types, const NativeMmvqMany& m, int n_in) {
    return many_fit(types, false, m, n_in);
}
bool native_mmvq_mixed(const int* types, const NativeMmvqMany& m, int n_in, void* stream) {
    if (!native_mmvq_mixed_fits(types, m, n_in)) return false;
    many_launch(types, false, m, n_in, stream);
    return true;
}
// The same launch with 2 to 8 columns (a verify window's rows): each weight block is read once for all of them, and
// each output is the bits of the matrix's own launch<T>() with that many columns.
bool native_mmvq_mixed_rows_fits(const int* types, const NativeMmvqMany& m, int n_in, int ncols) {
    return ncols >= 2 && ncols <= MAX_COLS && many_fit(types, false, m, n_in);
}
bool native_mmvq_mixed_rows(const int* types, const NativeMmvqMany& m, int n_in, int ncols, void* stream) {
    if (!native_mmvq_mixed_rows_fits(types, m, n_in, ncols)) return false;
    many_launch(types, false, m, n_in, stream, ncols);
    return true;
}
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in,
                      int n_out, int ncols, void* stream, int n_out2) {
    NativeMmvqMany m{};
    m.count = 2;
    m.w[0] = w1;
    m.w[1] = w2;
    m.x_q8_1[0] = m.x_q8_1[1] = x_q8_1;
    m.y[0] = y1;
    m.y[1] = y2;
    m.n_out[0] = n_out;
    m.n_out[1] = n_out2 > 0 ? n_out2 : n_out;
    if (ncols < 2 || ncols > MAX_COLS || !many_fit(&ggml_type, true, m, n_in)) return false;
    many_launch(&ggml_type, true, m, n_in, stream, ncols);
    return true;
}

}  // namespace strata::kernels

// ---- Mmq (src/poly/mmq.hpp): the products of a prompt batch, on SYCL with the same dot products as above
//
// quantize() writes each row as native_quantize_q8_1() does (Q8_1 blocks of 32 values, the rows back to back).  mul()
// gives each work-group a run of ROWS weight rows of one matrix and up to MMQ_TOKENS of that matrix's rows of xq; a
// sub-group takes a weight row against MMQ_COLS of them at a time (row_dot's columns), reading its blocks again from the
// cache for the next ones.  The integer dot products are the decode kernels': a row's product is the bits a decode
// step gives it.  No BLAS path, no stream-k: a row's product does not depend on how the rows are split.

#include "poly/mmq.hpp"
#include "strata/poly/kernels.hpp"

#include <oneapi/mkl/blas.hpp>


namespace strata::gpu { bool sycl_capturing(void* stream); }
namespace strata::poly {
namespace {

using namespace strata::sycl_dev;
using strata::kernels::Fmt;

constexpr int MMQ_COLS = 8;      // a sub-group's rows of xq at a time
constexpr int MMQ_TOKENS = 64;   // a work-group's rows of xq

int mmq_block(int type) {
    switch (type) {
    case 2: case 6: case 8: case 20: case 39: return 32;
    case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 18: case 19: case 21: case 22: case 23: return 256;
    case 40: case 42: return 64;
    default: return 0;
    }
}

template <int TYPE>
void mmq_launch(const uint8_t* w, const int64_t* at, size_t stride, int n, const block_q8_1* xq, const int32_t* bounds,
                const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, int w_rows, int w_cols,
                void* stream) {
    using F = Fmt<TYPE>;
    const size_t xcb = size_t(w_cols / 32);
    const int chunks = int((max_rows + MMQ_TOKENS - 1) / MMQ_TOKENS);
    if (chunks == 0) return;
    Q qq = q(stream);
    strata::kernels::run<TYPE>(qq, (w_rows + strata::kernels::ROWS - 1) / strata::kernels::ROWS, n * chunks,
                               [=](const sycl::nd_item<3>& it, const uint32_t* tab) {
        const int row = int(it.get_group(2)) * strata::kernels::ROWS + int(it.get_local_id(1));
        const int e = int(it.get_group(1)) / chunks, chunk = int(it.get_group(1)) % chunks;
        if (row >= w_rows) return;
        const int64_t r_lo = bounds ? bounds[e] : 0, r_hi = bounds ? bounds[e + 1] : total_rows;
        const int64_t t0 = r_lo + int64_t(chunk) * MMQ_TOKENS, t1 = sycl::min<int64_t>(r_hi, t0 + MMQ_TOKENS);
        const uint8_t* we = at ? w + at[e] : w + size_t(e) * stride;
        const uint8_t* wr = we + size_t(row) * size_t(w_cols / F::QK) * F::BYTES;
        constexpr int STEP = WARP / F::LPB, XB = F::QK / 32;
        const int lane = lane_id(), nb = w_cols / F::QK, s = lane % F::LPB;
        for (int64_t t = t0; t < t1; t += MMQ_COLS) {
            const int cols = int(sycl::min<int64_t>(MMQ_COLS, t1 - t));
            const block_q8_1* x = xq + size_t(t) * xcb;
            float acc[MMQ_COLS] = {};
            for (int b = lane / F::LPB; b < nb; b += STEP) {
                const typename F::W wv = F::load(wr + size_t(b) * F::BYTES, s, tab);   // decoded once for the rows
#pragma unroll
                for (int j = 0; j < MMQ_COLS; ++j)
                    if (j < cols) acc[j] += F::dot(wv, x + size_t(j) * xcb + size_t(b) * XB);
            }
#pragma unroll
            for (int j = 0; j < MMQ_COLS; ++j)
                if (j < cols) {
                    const float sum = warp_sum(acc[j]);
                    const int64_t i = t + j;
                    if (lane == 0) dst[size_t(ids ? ids[i] : i) * size_t(ld_dst) + row] = sum;
                }
        }
    });
}


// ---- the dense path: a matrix dequantized to halves (the work Mmq::give() lends), its rows of xq too, and one oneMKL
// product of halves into floats on the XMX engines.  The weights' values are the formats' own (ggml's dequantize
// formulas), the inputs' are their Q8_1 values (d * q), so a row's product differs from the integer one in the last
// bits only by the halves' rounding and the order of the sums.

constexpr int64_t MMQ_DENSE_ROWS = 32;   // fewer rows than this: the integer kernel, which reads the matrix once anyway

inline void scale_min_k4d(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// value l (0..31) of 32-value chunk j of the block at bp
template <int TYPE> inline float deq(const uint8_t* bp, int j, int l);
template <> inline float deq<2>(const uint8_t* bp, int, int l) {
    const block_q4_0& b = *reinterpret_cast<const block_q4_0*>(bp);
    const int q = b.qs[l & 15];
    return (float) b.d * float((l < 16 ? (q & 0xF) : (q >> 4)) - 8);
}
template <> inline float deq<6>(const uint8_t* bp, int, int l) {
    const block_q5_0& b = *reinterpret_cast<const block_q5_0*>(bp);
    const uint32_t qh = uint32_t(strata::kernels::ld16x2(b.qh));
    const int q = b.qs[l & 15];
    const int xh = ((qh >> l) & 1u) << 4;
    return (float) b.d * float(((l < 16 ? (q & 0xF) : (q >> 4)) | xh) - 16);
}
template <> inline float deq<8>(const uint8_t* bp, int, int l) {
    const block_q8_0& b = *reinterpret_cast<const block_q8_0*>(bp);
    return (float) b.d * float(b.qs[l]);
}
template <> inline float deq<12>(const uint8_t* bp, int j, int l) {
    const block_q4_K& b = *reinterpret_cast<const block_q4_K*>(bp);
    int sc, m;
    scale_min_k4d(j, b.scales, sc, m);
    const int v = (b.qs[32 * (j / 2) + l] >> (4 * (j & 1))) & 0xF;
    return (float) b.dm[0] * float(sc) * float(v) - (float) b.dm[1] * float(m);
}
template <> inline float deq<13>(const uint8_t* bp, int j, int l) {
    const block_q5_K& b = *reinterpret_cast<const block_q5_K*>(bp);
    int sc, m;
    scale_min_k4d(j, b.scales, sc, m);
    const int v = ((b.qs[32 * (j / 2) + l] >> (4 * (j & 1))) & 0xF) | (((b.qh[l] >> j) & 1) << 4);
    return (float) b.dm[0] * float(sc) * float(v) - (float) b.dm[1] * float(m);
}
template <> inline float deq<14>(const uint8_t* bp, int j, int l) {
    const block_q6_K& b = *reinterpret_cast<const block_q6_K*>(bp);
    const int hf = j / 4, g = j % 4;
    const int lo = (b.ql[64 * hf + 32 * (g & 1) + l] >> (4 * (g >> 1))) & 0xF;
    const int hi = (b.qh[32 * hf + l] >> (2 * g)) & 3;
    return (float) b.d * float(b.scales[8 * hf + 2 * g + l / 16]) * float((lo | (hi << 4)) - 32);
}
template <> inline float deq<11>(const uint8_t* bp, int j, int l) {
    const block_q3_K& b = *reinterpret_cast<const block_q3_K*>(bp);
    const int hf = j / 4, g = j % 4;
    const int v = ((b.qs[32 * hf + l] >> (2 * g)) & 3) - ((b.hmask[l] >> (4 * hf + g)) & 1 ? 0 : 4);
    return (float) b.d * float(strata::kernels::Fmt<11>::scale(b.scales, 8 * hf + 2 * g + l / 16)) * float(v);
}
template <> inline float deq<23>(const uint8_t* bp, int j, int l) {
    const block_iq4_xs& b = *reinterpret_cast<const block_iq4_xs*>(bp);
    const int ls = ((b.scales_l[j / 2] >> (4 * (j % 2))) & 0xF) | (((b.scales_h >> (2 * j)) & 3) << 4);
    const uint8_t q = b.qs[16 * j + (l & 15)];
    return (float) b.d * float(ls - 32) * float(kvalues_iq4nl[l < 16 ? q & 0xF : q >> 4]);
}
template <> inline float deq<18>(const uint8_t* bp, int j, int l) {
    const block_iq3_xxs& b = *reinterpret_cast<const block_iq3_xxs*>(bp);
    uint32_t aux;
    std::memcpy(&aux, b.qs + 64 + 4 * j, 4);
    const int l4 = l / 8, k = l % 8;
    const int signs = strata::kernels::ksigns(int((aux >> (7 * l4)) & 127));
    const uint32_t grid = iq3xxs_grid[b.qs[8 * j + 2 * l4 + (k >= 4)]];
    const int v = int((grid >> (8 * (k & 3))) & 0xFF);
    const float db = (float) b.d * (0.5f + (float) (aux >> 28)) * 0.5f;
    return db * float((signs >> k) & 1 ? -v : v);
}

template <> inline float deq<10>(const uint8_t* bp, int j, int l) {
    const block_q2_K& b = *reinterpret_cast<const block_q2_K*>(bp);
    const int n = j / 4, g = j % 4;
    const int v = (b.qs[32 * n + l] >> (2 * g)) & 3;
    const int sc = b.scales[8 * n + 2 * g + l / 16];
    return (float) b.dm[0] * float(sc & 0xF) * float(v) - (float) b.dm[1] * float(sc >> 4);
}
template <> inline float deq<17>(const uint8_t* bp, int j, int l) {
    const block_iq2_xs& b = *reinterpret_cast<const block_iq2_xs*>(bp);
    const int e = b.qs[4 * j + l / 8], k = l % 8;
    const int v = int((iq2xs_grid[e & 511] >> (8 * k)) & 0xFF);
    const int signs = strata::kernels::ksigns(e >> 9);
    const float db = (float) b.d * (0.5f + float((b.scales[j] >> (4 * (l / 16))) & 0xF)) * 0.25f;
    return db * float((signs >> k) & 1 ? -v : v);
}
template <> inline float deq<40>(const uint8_t* bp, int j, int l) {   // ggml's dequantize_row_nvfp4
    const int v = 32 * j + l, sb = v / 16, k = v % 16;
    const uint8_t q = bp[4 + 8 * sb + (k & 7)];
    return float(strata::kernels::fp4_value(k < 8 ? q & 0xF : q >> 4)) * strata::kernels::ue4m3_half(bp[sb]);
}
template <> inline float deq<16>(const uint8_t* bp, int j, int l) {
    const block_iq2_xxs& b = *reinterpret_cast<const block_iq2_xxs*>(bp);
    const uint8_t* q = reinterpret_cast<const uint8_t*>(b.qs) + 8 * j;
    uint32_t aux;
    std::memcpy(&aux, q + 4, 4);
    const int g = l / 8, k = l % 8;
    const int v = int((iq2xxs_grid[q[g]] >> (8 * k)) & 0xFF);
    const int signs = strata::kernels::ksigns(int((aux >> (7 * g)) & 127));
    const float db = (float) b.d * (0.5f + (float) (aux >> 28)) * 0.25f;
    return db * float((signs >> k) & 1 ? -v : v);
}
template <> inline float deq<22>(const uint8_t* bp, int j, int l) {
    const block_iq2_s& b = *reinterpret_cast<const block_iq2_s*>(bp);
    const int g = l / 8, k = l % 8;
    const int v = int((iq2s_grid[b.qs[4 * j + g] | ((b.qh[j] << (8 - 2 * g)) & 0x300)] >> (8 * k)) & 0xFF);
    const int signs = b.qs[32 + 4 * j + g];
    const float db = (float) b.d * (0.5f + float((b.scales[j] >> (4 * (l / 16))) & 0xF)) * 0.25f;
    return db * float((signs >> k) & 1 ? -v : v);
}
template <> inline float deq<21>(const uint8_t* bp, int j, int l) {
    const block_iq3_s& b = *reinterpret_cast<const block_iq3_s*>(bp);
    const int g = l / 8, k = l % 8, h = k / 4;   // group g's grid entry h (2g + h of the sub-block's 8)
    const int idx = b.qs[8 * j + 2 * g + h] | ((b.qh[j] << (8 - 2 * g - h)) & 0x100);
    const int v = int((iq3s_grid[idx] >> (8 * (k % 4))) & 0xFF);
    const int signs = b.signs[4 * j + g];
    const float db = (float) b.d * float(1 + 2 * ((b.scales[j / 2] >> (4 * (j % 2))) & 0xF));
    return db * float((signs >> k) & 1 ? -v : v);
}
template <> inline float deq<19>(const uint8_t* bp, int j, int l) {
    const block_iq1_s& b = *reinterpret_cast<const block_iq1_s*>(bp);
    const int g = l / 8, k = l % 8, qh = b.qh[j];
    const uint32_t e = iq1s_grid_gpu[b.qs[4 * j + g] | (((qh >> (3 * g)) & 7) << 8)];
    const int v = int((e >> (8 * (k % 4) + 4 * (k / 4))) & 0xF) - 1;
    const float dl = (float) b.d * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    return dl * ((float) v + delta);
}
template <> inline float deq<20>(const uint8_t* bp, int, int l) {
    const block_iq4_nl& b = *reinterpret_cast<const block_iq4_nl*>(bp);
    const uint8_t q = b.qs[l & 15];
    return (float) b.d * float(kvalues_iq4nl[l < 16 ? q & 0xF : q >> 4]);
}
template <> inline float deq<39>(const uint8_t* bp, int, int l) {
    const uint8_t q = bp[1 + (l & 15)];
    return float(strata::kernels::fp4_value(l < 16 ? q & 0xF : q >> 4)) * strata::kernels::e8m0_half(bp[0]);
}
template <> inline float deq<42>(const uint8_t* bp, int j, int l) {
    const block_q2_0& b = *reinterpret_cast<const block_q2_0*>(bp);
    const int v = 32 * j + l;
    return (float) b.d * float(((b.qs[v / 4] >> (2 * (v % 4))) & 3) - 1);
}
template <int TYPE> void dequant_halves(const uint8_t* w, sycl::half* out, int w_rows, int w_cols, void* stream) {
    using F = Fmt<TYPE>;
    const size_t n = size_t(w_rows) * size_t(w_cols);
    q(stream).parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0], r = i / size_t(w_cols), c = i % size_t(w_cols);
        const uint8_t* bp = w + (r * size_t(w_cols / F::QK) + c / F::QK) * F::BYTES;
        const int within = int(c % F::QK);
        out[i] = sycl::half(deq<TYPE>(bp, within / 32, within % 32));
    });
}

struct MmqCtx {
    sycl::half* work = nullptr;   // Mmq::give()'s halves
    size_t halves = 0;
};

template <class Fn> void mmq_by_type(int type, Fn&& f) {
    switch (type) {
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 8: f(std::integral_constant<int, 8>{}); break;
    case 10: f(std::integral_constant<int, 10>{}); break;
    case 11: f(std::integral_constant<int, 11>{}); break;
    case 12: f(std::integral_constant<int, 12>{}); break;
    case 13: f(std::integral_constant<int, 13>{}); break;
    case 14: f(std::integral_constant<int, 14>{}); break;
    case 17: f(std::integral_constant<int, 17>{}); break;
    case 18: f(std::integral_constant<int, 18>{}); break;
    case 23: f(std::integral_constant<int, 23>{}); break;
    case 40: f(std::integral_constant<int, 40>{}); break;
    case 16: f(std::integral_constant<int, 16>{}); break;
    case 19: f(std::integral_constant<int, 19>{}); break;
    case 20: f(std::integral_constant<int, 20>{}); break;
    case 21: f(std::integral_constant<int, 21>{}); break;
    case 22: f(std::integral_constant<int, 22>{}); break;
    case 39: f(std::integral_constant<int, 39>{}); break;
    case 42: f(std::integral_constant<int, 42>{}); break;
    default: throw std::runtime_error("Mmq: no SYCL product for GGML type " + std::to_string(type));
    }
}

// A dense matrix's halves are made once, on its first prompt batch, and kept in device memory (2 bytes a weight: 2.81 GB
// for Qwen3.6-35B-A3B UD-Q3_K_M's 250), instead of again for every batch.  Only while 1 GiB stays free beside them of
// what was free at the first one (strata::gpu::mem_get_info(), which on an integrated GPU already leaves the system its
// headroom); a matrix past that takes the work buffer.  STRATA_SYCL_MMQ_F16=0: none kept.
sycl::half* kept_halves(const void* w, int type, int64_t rows, int64_t cols, void* stream) {
    static std::mutex m;
    static std::unordered_map<const void*, sycl::half*> kept;
    static size_t room = 0, used = 0;
    static bool asked = false;
    std::lock_guard<std::mutex> lock(m);
    auto it = kept.find(w);
    if (it != kept.end()) return it->second;
    if (!asked) {
        asked = true;
        const char* env_f16 = std::getenv("STRATA_SYCL_MMQ_F16");
        const bool forced_on = env_f16 && env_f16[0] == '1';
        size_t free_b = 0, total_b = 0;
        int uma = 0;
        (void) strata::gpu::device_integrated(&uma, 0);
        if (strata::gpu::mem_get_info(&free_b, &total_b) == strata::gpu::kSuccess) {
            if (!forced_on && !uma && total_b <= (10ull << 30)) room = 0;
            else room = free_b > (1ull << 30) ? free_b - (1ull << 30) : 0;
        }
    }
    const size_t bytes = size_t(rows) * size_t(cols) * sizeof(sycl::half);
    sycl::half* h = used + bytes <= room ? sycl::malloc_device<sycl::half>(size_t(rows) * size_t(cols), q(stream).q) : nullptr;
    if (h) {
        used += bytes;
        mmq_by_type(type, [&](auto t) { dequant_halves<t()>(static_cast<const uint8_t*>(w), h, int(rows), int(cols), stream); });
    }
    kept.emplace(w, h);   // no room is kept too: that matrix takes the work buffer from then on
    return h;
}

}  // namespace

Mmq::Mmq() : ctx_(new MmqCtx) {}
Mmq::~Mmq() { delete static_cast<MmqCtx*>(ctx_); }


// ---- the experts' products on the XMX engines.  A work-group takes 64 weight rows of one matrix and up to 64 of its
// rows of xq; each sub-group of 16 decodes its 16 weight rows, 32 values at a time, into local memory as halves (two
// lanes a row, ggml's dequantize formulas: Raw<T>) and multiplies them by the rows' halves (quantize() writes them)
// with joint_matrix, 8 x 16 x 16 tiles, the sums in floats.  Measured on the Arc B390, all slower in the model or the
// benchmark: a block (256 values) a step, the rows' chunk staged in local memory for the work-group, 8 lanes a row,
// the next chunk's bytes loaded ahead, two tiles of rows a sub-group, the scale applied in halves.

namespace mx = sycl::ext::oneapi::experimental::matrix;
// Sub-groups a work-group: 16 where the matrix's rows allow (they share the rows' tiles of xq on one Xe core), else 8
// or 4.  a product benchmark on the Arc B390, 32 rows a matrix, 4 -> 16: IQ3_XXS gate_up 6.20 -> 5.14 ms, IQ4_XS
// gate_up 5.50 -> 4.37, Q6_K down 6.99 -> 4.07; 32 sub-groups were slower again.
inline int xmx_sgs(int64_t w_rows) { return w_rows % 256 == 0 ? 16 : w_rows % 128 == 0 ? 8 : w_rows % 64 == 0 ? 4 : 0; }
constexpr int XMX_PAD = 8;    // rows of halves behind the last that a tile of 8 may read (never used)

inline size_t xq_halves_at(int64_t rows, int64_t cols) {   // the halves' byte offset in xq
    return (size_t(rows) * size_t(cols / 32) * sizeof(block_q8_1) + 255) / 256 * 256;
}
size_t mmq_halves_at(int64_t rows, int64_t cols) { return xq_halves_at(rows, cols); }

// The XMX products' decode.  A lane takes a piece of a block: 16 values, half s % 2 of 32-value chunk s / 2.
// Raw<T>::load reads its bytes; Raw<T>::put writes its values (ggml's dequantize formulas, the same floats) as halves,
// side by side, to the row's column of B.
template <int TYPE> struct Raw;
template <> struct Raw<18> {
    uint32_t g4, aux;
    float d;
    static Raw load(const uint8_t* bp, int s) {
        const block_iq3_xxs& b = *reinterpret_cast<const block_iq3_xxs*>(bp);
        const int ib = s / 2, hl = s % 2;
        return {uint32_t(strata::kernels::ld16x2(b.qs + 8 * ib + 4 * hl)), uint32_t(strata::kernels::ld16x2(b.qs + 64 + 4 * ib)),
                (float) b.d};
    }
    void put(int s, const uint32_t* tab, sycl::half* col) const {
        const int hl = s % 2;
        int v[4];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int signs = strata::kernels::ksigns(int((aux >> (7 * (2 * hl + k))) & 127));
            v[2 * k] = strata::kernels::signed4(tab[(g4 >> (16 * k)) & 0xFF], signs);
            v[2 * k + 1] = strata::kernels::signed4(tab[(g4 >> (16 * k + 8)) & 0xFF], signs >> 4);
        }
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * i + b] = sycl::half(db * float(int8_t(uint32_t(v[i]) >> (8 * b))));
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * hl) = o;
    }
};
template <> struct Raw<23> {
    uint32_t q0, q1;
    float dl;
    static Raw load(const uint8_t* bp, int s) {
        const block_iq4_xs& b = *reinterpret_cast<const block_iq4_xs*>(bp);
        const int ib = s / 2, hl = s % 2;
        const int ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((b.scales_h >> (2 * ib)) & 3) << 4);
        const uint8_t* q = b.qs + 16 * ib + 8 * hl;
        return {uint32_t(strata::kernels::ld32(q)), uint32_t(strata::kernels::ld32(q + 4)), (float) b.d * float(ls - 32)};
    }
    void put(int s, const uint32_t* tab, sycl::half* col) const {
        int l0, h0, l1, h1;
        strata::kernels::iq4_bytes(q0, tab, l0, h0);
        strata::kernels::iq4_bytes(q1, tab, l1, h1);
        sycl::vec<sycl::half, 8> lo, hi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            lo[b] = sycl::half(dl * float(int8_t(uint32_t(l0) >> (8 * b))));
            lo[4 + b] = sycl::half(dl * float(int8_t(uint32_t(l1) >> (8 * b))));
            hi[b] = sycl::half(dl * float(int8_t(uint32_t(h0) >> (8 * b))));
            hi[4 + b] = sycl::half(dl * float(int8_t(uint32_t(h1) >> (8 * b))));
        }
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(col + 8 * (s % 2)) = lo;
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(col + 16 + 8 * (s % 2)) = hi;
    }
};
// N groups of 4 dwords at a 4-byte aligned address, 16 bytes a lane a load (the hardware's d32x4) instead of 4
template <int N> inline void ld4n(const uint32_t* p, uint32_t* u) {
#pragma unroll
    for (int i = 0; i < N; ++i) *reinterpret_cast<xe::u4a*>(u + 4 * i) = *reinterpret_cast<const xe::u4a*>(p + 4 * i);
}
// A lane's block for mmq_xmx_r a part at a time, read with 16-byte loads: the bytes Raw<T>::load reads for the part's
// steps (IQ3_XXS's 98-byte blocks lie 2-byte aligned every other block), so the same values, and no more of the block
// held in registers than the part's (a whole block's spilled at 128 registers).  IQ3_XXS: two parts of 4 steps (qs
// bytes 2 + 32h .. 34 + 32h, the scales and signs 66 + 16h .. 82 + 16h); IQ4_XS: a part a step (its 16 code bytes),
// the scales once.  No byte read past the block's own (an odd IQ3_XXS block's two before it are its neighbour's).
template <int TYPE> struct Part;
template <> struct Part<18> {
    static constexpr int STEPS = 4;
    float d;
    uint32_t q[9], a[5];   // bytes 4 (8h + i) .. 4 (8h + i) + 3 and 4 (16 + 4h + i) .. of the block
    void head(const uint8_t* bp) { d = float(*reinterpret_cast<const sycl::half*>(bp)); }
    void part(const uint8_t* bp, int h) {
        if (reinterpret_cast<uintptr_t>(bp) & 2) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(bp - 2);
            uint32_t u[10], v[6];
            ld4n<2>(p + 8 * h, u);
            *reinterpret_cast<xe::u2a*>(u + 8) = *reinterpret_cast<const xe::u2a*>(p + 8 * h + 8);
            *reinterpret_cast<xe::u4a*>(v) = *reinterpret_cast<const xe::u4a*>(p + 16 + 4 * h);
            v[4] = p[20 + 4 * h];
            v[5] = h == 0 ? p[21] : 0u;
#pragma unroll
            for (int i = 0; i < 9; ++i) q[i] = (u[i] >> 16) | (u[i + 1] << 16);
#pragma unroll
            for (int i = 0; i < 5; ++i) a[i] = (v[i] >> 16) | (v[i + 1] << 16);
        } else {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
            ld4n<2>(p + 8 * h, q);
            q[8] = p[8 * h + 8];
            *reinterpret_cast<xe::u4a*>(a) = *reinterpret_cast<const xe::u4a*>(p + 16 + 4 * h);
            a[4] = h == 0 ? p[20] : uint32_t(*reinterpret_cast<const uint16_t*>(bp + 96));
        }
    }
    Raw<18> raw(int s) const {   // s in 8h .. 8h + 7
        const int ib = s / 2, hl = s % 2, qi = (2 * ib + hl) % 8, ai = ib % 4;
        return {(q[qi] >> 16) | (q[qi + 1] << 16), (a[ai] >> 16) | (a[ai + 1] << 16), d};
    }
};
template <> struct Part<23> {
    static constexpr int STEPS = 1;
    float d;
    uint32_t sc, sh, q[4];
    void head(const uint8_t* bp) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
        const uint32_t w0 = p[0];
        sc = p[1];
        d = float(sycl::bit_cast<sycl::half>(uint16_t(w0 & 0xFFFF)));
        sh = w0 >> 16;
    }
    void part(const uint8_t* bp, int j) {
        *reinterpret_cast<xe::u4a*>(q) = *reinterpret_cast<const xe::u4a*>(reinterpret_cast<const uint32_t*>(bp) + 2 + 4 * j);
    }
    Raw<23> raw(int s) const {
        const int ib = s / 2, hl = s % 2;
        const uint32_t sl = (sc >> (8 * (ib / 2))) & 0xFF;
        const int ls = int(((sl >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
        return {q[2 * hl], q[2 * hl + 1], d * float(ls - 32)};
    }
};
template <int TYPE> constexpr bool kParts = TYPE == 18 || TYPE == 23;

template <> struct Raw<14> {   // Q6_K: a piece's 16 values share a scale; their low and high bits lie side by side
    uint32_t lo[4], hi[4];
    float dsc;
    int shl, shh;
    static Raw load(const uint8_t* bp, int s) {
        const block_q6_K& b = *reinterpret_cast<const block_q6_K*>(bp);
        const int j = s / 2, hl = s % 2, hf = j / 4, g = j % 4;
        Raw r;
        const uint8_t* ql = b.ql + 64 * hf + 32 * (g & 1) + 16 * hl;
        const uint8_t* qh = b.qh + 32 * hf + 16 * hl;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            r.lo[w] = uint32_t(strata::kernels::ld16x2(ql + 4 * w));
            r.hi[w] = uint32_t(strata::kernels::ld16x2(qh + 4 * w));
        }
        r.dsc = (float) b.d * float(b.scales[8 * hf + 2 * g + hl]);
        r.shl = 4 * (g >> 1), r.shh = 2 * g;
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = int((lo[w] >> (8 * b + shl)) & 0xF) | (int((hi[w] >> (8 * b + shh)) & 3) << 4);
                o[4 * w + b] = sycl::half(dsc * float(v - 32));
            }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
#ifndef MV_RAW_GENERIC   // a diagnostic build's switch: -DMV_RAW_GENERIC takes deq<TYPE> a value for these too
// Q4_K, Q5_K and Q3_K: a piece's 16 values in four 32-bit loads (Q5_K's high bits and Q3_K's mask in four more), a
// scale (and Q4_K / Q5_K's minimum) for all of them: deq<TYPE>'s operations on the same numbers, so the same halves.
template <> struct Raw<12> {
    uint32_t q[4];
    float ds, dm;
    int sh;
    static Raw load(const uint8_t* bp, int s) {
        const block_q4_K& b = *reinterpret_cast<const block_q4_K*>(bp);
        const int j = s / 2, hl = s % 2;
        int sc, m;
        scale_min_k4d(j, b.scales, sc, m);
        Raw r;
        const uint8_t* qp = b.qs + 32 * (j / 2) + 16 * hl;
#pragma unroll
        for (int w = 0; w < 4; ++w) r.q[w] = uint32_t(strata::kernels::ld32(qp + 4 * w));
        r.ds = (float) b.dm[0] * float(sc);
        r.dm = (float) b.dm[1] * float(m);
        r.sh = 4 * (j & 1);
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * w + b] = sycl::half(ds * float(int((q[w] >> (8 * b + sh)) & 0xF)) - dm);
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<13> {
    uint32_t q[4], h[4];
    float ds, dm;
    int sh, j;
    static Raw load(const uint8_t* bp, int s) {
        const block_q5_K& b = *reinterpret_cast<const block_q5_K*>(bp);
        const int j = s / 2, hl = s % 2;
        int sc, m;
        scale_min_k4d(j, b.scales, sc, m);
        Raw r;
        const uint8_t* qp = b.qs + 32 * (j / 2) + 16 * hl;
        const uint8_t* hp = b.qh + 16 * hl;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            r.q[w] = uint32_t(strata::kernels::ld32(qp + 4 * w));
            r.h[w] = uint32_t(strata::kernels::ld32(hp + 4 * w));
        }
        r.ds = (float) b.dm[0] * float(sc);
        r.dm = (float) b.dm[1] * float(m);
        r.sh = 4 * (j & 1);
        r.j = j;
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = int((q[w] >> (8 * b + sh)) & 0xF) | int(((h[w] >> (8 * b + j)) & 1) << 4);
                o[4 * w + b] = sycl::half(ds * float(v) - dm);
            }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<11> {   // blocks of 110 bytes: 2-byte aligned, so 16-bit loads in pairs
    uint32_t q[4], h[4];
    float dsc;
    int sh, hb;
    static Raw load(const uint8_t* bp, int s) {
        const block_q3_K& b = *reinterpret_cast<const block_q3_K*>(bp);
        const int j = s / 2, hl = s % 2, hf = j / 4, g = j % 4;
        Raw r;
        const uint8_t* qp = b.qs + 32 * hf + 16 * hl;
        const uint8_t* hp = b.hmask + 16 * hl;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            r.q[w] = uint32_t(strata::kernels::ld16x2(qp + 4 * w));
            r.h[w] = uint32_t(strata::kernels::ld16x2(hp + 4 * w));
        }
        r.dsc = (float) b.d * float(strata::kernels::Fmt<11>::scale(b.scales, 8 * hf + 2 * g + hl));
        r.sh = 2 * g;
        r.hb = 4 * hf + g;
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = int((q[w] >> (8 * b + sh)) & 3) - ((h[w] >> (8 * b + hb)) & 1 ? 0 : 4);
                o[4 * w + b] = sycl::half(dsc * float(v));
            }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
// IQ2_XS and Q2_K: a piece's two grid entries (or 16 code bytes) and its scale, deq<TYPE>'s operations on them
template <> struct Raw<17> {
    uint32_t e2;
    float db;
    static Raw load(const uint8_t* bp, int s) {
        const block_iq2_xs& b = *reinterpret_cast<const block_iq2_xs*>(bp);
        const int j = s / 2, hl = s % 2;
        return {uint32_t(strata::kernels::ld16x2(reinterpret_cast<const uint8_t*>(b.qs) + 2 * (4 * j + 2 * hl))),
                (float) b.d * (0.5f + float((b.scales[j] >> (4 * hl)) & 0xF)) * 0.25f};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t e = (e2 >> (16 * k)) & 0xFFFF;
            const uint64_t g = iq2xs_grid[e & 511];
            const int signs = strata::kernels::ksigns(int(e >> 9));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int v = int((g >> (8 * i)) & 0xFF);
                o[8 * k + i] = sycl::half(db * float((signs >> i) & 1 ? -v : v));
            }
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<10> {   // Q2_K: 84-byte blocks, 4-byte aligned
    uint32_t q[4];
    float ds, dm;
    int sh;
    static Raw load(const uint8_t* bp, int s) {
        const block_q2_K& b = *reinterpret_cast<const block_q2_K*>(bp);
        const int j = s / 2, hl = s % 2, n = j / 4, g = j % 4;
        const int sc = b.scales[8 * n + 2 * g + hl];
        Raw r;
        const uint8_t* qp = b.qs + 32 * n + 16 * hl;
#pragma unroll
        for (int w = 0; w < 4; ++w) r.q[w] = uint32_t(strata::kernels::ld32(qp + 4 * w));
        r.ds = (float) b.dm[0] * float(sc & 0xF);
        r.dm = (float) b.dm[1] * float(sc >> 4);
        r.sh = 2 * g;
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * w + b] = sycl::half(ds * float(int((q[w] >> (8 * b + sh)) & 3)) - dm);
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
#endif
// A block's bytes as dwords in registers: byte i, and the K formats' scales from them (scale_min_k4d's and
// Fmt<11>::scale's operations on the same bytes, so the same values).
inline int wb(const uint32_t* w, int i) { return int((w[i / 4] >> (8 * (i % 4))) & 0xFF); }
inline void scale_min_k4w(int j, const uint32_t* s, int& d, int& m) {
    if (j < 4) {
        d = wb(s, j) & 63;
        m = wb(s, j + 4) & 63;
    } else {
        d = (wb(s, j + 4) & 0xF) | ((wb(s, j - 4) >> 6) << 4);
        m = (wb(s, j + 4) >> 4) | ((wb(s, j) >> 6) << 4);
    }
}
inline float half_lo(uint32_t w) { return float(sycl::bit_cast<sycl::half>(uint16_t(w & 0xFFFF))); }
inline float half_hi(uint32_t w) { return float(sycl::bit_cast<sycl::half>(uint16_t(w >> 16))); }
// n dwords of a 2-byte aligned block from byte o (o % 4 == 0) on: from the 4-byte aligned p = bp - 2 when bp is odd by
// 2 (n + 1 dwords, two bytes of them before the block), else straight.  N4 groups of 4 dwords and R more.
template <int N4, int R> inline void ld_odd(const uint8_t* bp, int o, uint32_t* out) {
    constexpr int N = 4 * N4 + R;
    if (reinterpret_cast<uintptr_t>(bp) & 2) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp - 2) + o / 4;
        uint32_t u[N + 1];
        ld4n<N4>(p, u);
#pragma unroll
        for (int i = 4 * N4; i <= N; ++i) u[i] = p[i];
#pragma unroll
        for (int i = 0; i < N; ++i) out[i] = (u[i] >> 16) | (u[i + 1] << 16);
    } else {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp) + o / 4;
        ld4n<N4>(p, out);
#pragma unroll
        for (int i = 4 * N4; i < N; ++i) out[i] = p[i];
    }
}
// Q6_K (210-byte blocks, 2-byte aligned): a part a step, its 32 low bytes and 32 high (16-byte loads); the scales and d
// once.  No byte read past the block's own.
template <> struct Part<14> {
    static constexpr int STEPS = 1;
    uint32_t s[4], lo[8], hi[8];
    float d;
    void head(const uint8_t* bp) {
        if (reinterpret_cast<uintptr_t>(bp) & 2) {   // bytes 192 .. 209: p's dwords 48 .. 52
            const uint32_t* p = reinterpret_cast<const uint32_t*>(bp - 2);
            uint32_t v[5];
            *reinterpret_cast<xe::u4a*>(v) = *reinterpret_cast<const xe::u4a*>(p + 48);
            v[4] = p[52];
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = (v[i] >> 16) | (v[i + 1] << 16);
            d = half_hi(v[4]);
        } else {
            *reinterpret_cast<xe::u4a*>(s) = *reinterpret_cast<const xe::u4a*>(bp + 192);
            d = float(*reinterpret_cast<const sycl::half*>(bp + 208));
        }
    }
    void part(const uint8_t* bp, int j) {
        const int hf = j / 4, g = j % 4;
        ld_odd<2, 0>(bp, 64 * hf + 32 * (g & 1), lo);
        ld_odd<2, 0>(bp, 128 + 32 * hf, hi);
    }
    Raw<14> raw(int sp) const {
        const int j = sp / 2, hl = sp % 2, hf = j / 4, g = j % 4;
        Raw<14> r;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            r.lo[w] = lo[4 * hl + w];
            r.hi[w] = hi[4 * hl + w];
        }
        r.dsc = d * float(int8_t(wb(s, 8 * hf + 2 * g + hl)));
        r.shl = 4 * (g >> 1), r.shh = 2 * g;
        return r;
    }
};
#ifndef MV_RAW_GENERIC
// Q4_K (144-byte blocks): d, dmin and the scales once (16 bytes); a part two steps, their 32 code bytes
template <> struct Part<12> {
    static constexpr int STEPS = 2;
    uint32_t h[4], q[8];
    void head(const uint8_t* bp) { *reinterpret_cast<xe::u4a*>(h) = *reinterpret_cast<const xe::u4a*>(bp); }
    void part(const uint8_t* bp, int p) { ld4n<2>(reinterpret_cast<const uint32_t*>(bp + 16) + 8 * p, q); }
    Raw<12> raw(int s) const {
        const int j = s / 2, hl = s % 2;
        int sc, m;
        scale_min_k4w(j, h + 1, sc, m);
        Raw<12> r;
#pragma unroll
        for (int w = 0; w < 4; ++w) r.q[w] = q[4 * hl + w];
        r.ds = half_lo(h[0]) * float(sc);
        r.dm = half_hi(h[0]) * float(m);
        r.sh = 4 * (j & 1);
        return r;
    }
};
// Q5_K (176-byte blocks): d, dmin, the scales and the 32 high-bit bytes once; a part two steps, their 32 code bytes
template <> struct Part<13> {
    static constexpr int STEPS = 2;
    uint32_t h[4], qh[8], q[8];
    void head(const uint8_t* bp) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
        *reinterpret_cast<xe::u4a*>(h) = *reinterpret_cast<const xe::u4a*>(p);
        ld4n<2>(p + 4, qh);
    }
    void part(const uint8_t* bp, int p) { ld4n<2>(reinterpret_cast<const uint32_t*>(bp + 48) + 8 * p, q); }
    Raw<13> raw(int s) const {
        const int j = s / 2, hl = s % 2;
        int sc, m;
        scale_min_k4w(j, h + 1, sc, m);
        Raw<13> r;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            r.q[w] = q[4 * hl + w];
            r.h[w] = qh[4 * hl + w];
        }
        r.ds = half_lo(h[0]) * float(sc);
        r.dm = half_hi(h[0]) * float(m);
        r.sh = 4 * (j & 1);
        r.j = j;
        return r;
    }
};
// Q3_K (110-byte blocks, 2-byte aligned): the 32 mask bytes, the scales and d once; a part four steps, their 32 code
// bytes.  No byte read past the block's own.
template <> struct Part<11> {
    static constexpr int STEPS = 4;
    uint32_t hm[8], s[4], q[8];   // s: bytes 96 .. 109 (the scales, then d)
    void head(const uint8_t* bp) {
        ld_odd<2, 0>(bp, 0, hm);
        if (reinterpret_cast<uintptr_t>(bp) & 2) {   // bytes 96 .. 109: p's dwords 24 .. 27
            const uint32_t* p = reinterpret_cast<const uint32_t*>(bp - 2);
            uint32_t v[4];
            *reinterpret_cast<xe::u4a*>(v) = *reinterpret_cast<const xe::u4a*>(p + 24);
#pragma unroll
            for (int i = 0; i < 3; ++i) s[i] = (v[i] >> 16) | (v[i + 1] << 16);
            s[3] = v[3] >> 16;
        } else {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
            *reinterpret_cast<xe::u2a*>(s) = *reinterpret_cast<const xe::u2a*>(p + 24);
            s[2] = p[26];
            s[3] = uint32_t(*reinterpret_cast<const uint16_t*>(bp + 108));
        }
    }
    void part(const uint8_t* bp, int hf) { ld_odd<2, 0>(bp, 32 + 32 * hf, q); }
    Raw<11> raw(int sp) const {
        const int j = sp / 2, hl = sp % 2, hf = j / 4, g = j % 4, is = 8 * hf + 2 * g + hl;
        const int lo = is < 8 ? wb(s, is) & 0xF : wb(s, is - 8) >> 4;
        const int hi = (wb(s, 8 + (is % 4)) >> (2 * (is / 4))) & 3;
        Raw<11> r;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            r.q[w] = q[4 * hl + w];
            r.h[w] = hm[4 * hl + w];
        }
        r.dsc = half_lo(s[3]) * float((lo | (hi << 4)) - 32);
        r.sh = 2 * g;
        r.hb = 4 * hf + g;
        return r;
    }
};
template <int TYPE> constexpr bool kKParts = TYPE == 11 || TYPE == 12 || TYPE == 13 || TYPE == 14;
#else
template <int TYPE> constexpr bool kKParts = TYPE == 14;
#endif
// NVFP4: piece s is sub-block s (values 16 s .. 16 s + 15), its scale byte s and code bytes 4 + 8 s .. 11 + 8 s: read
// once (2-byte loads: an expert blob's blocks may lie 2-byte aligned), then deq<40>'s float(fp4_value) * ue4m3_half a
// value, so the same halves.  The generic Raw below read the bytes and decoded the scale again for each of the 16.
template <> struct Raw<40> {
    uint32_t q0, q1;
    float d;
    static Raw load(const uint8_t* bp, int s) {
        const uint8_t* q = bp + 4 + 8 * s;
        return {uint32_t(strata::kernels::ld16x2(q)), uint32_t(strata::kernels::ld16x2(q + 4)), strata::kernels::ue4m3_half(bp[s])};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t byte = ((k < 4 ? q0 : q1) >> (8 * (k & 3))) & 0xFF;
            o[k] = sycl::half(float(strata::kernels::fp4_value(byte & 0xF)) * d);
            o[k + 8] = sycl::half(float(strata::kernels::fp4_value(byte >> 4)) * d);
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
// The formats the generic Raw below took a value at a time (Inkling 2 Mini's Q2 / Q3 / IQ3_S files' experts): a
// piece's bytes read once and its scale made once, then deq<TYPE>'s operations on the same numbers, so the same halves.
// Piece s is values 16 (s % 2) .. 16 (s % 2) + 15 of 32-value chunk s / 2, at the column's 16 (s % 2), as there.
#ifndef MV_RAW_GENERIC
template <> struct Raw<20> {   // IQ4_NL: 18-byte blocks, 2-byte aligned; piece 0 the low codes, piece 1 the high ones
    uint32_t q[4];
    float d;
    static Raw load(const uint8_t* bp, int) {
        Raw r;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = uint32_t(strata::kernels::ld16x2(bp + 2 + 4 * i));
        r.d = (float) *reinterpret_cast<const sycl::half*>(bp);
        return r;
    }
    void put(int s, const uint32_t* tab, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int lo, hi;
            strata::kernels::iq4_bytes(q[i], tab, lo, hi);
            const uint32_t v = uint32_t(s % 2 ? hi : lo);
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * i + b] = sycl::half(d * float(int8_t(v >> (8 * b))));
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<39> {   // MXFP4: 17-byte blocks, any alignment: the code bytes one at a time
    uint8_t q[16];
    float d;
    static Raw load(const uint8_t* bp, int) {
        Raw r;
#pragma unroll
        for (int i = 0; i < 16; ++i) r.q[i] = bp[1 + i];
        r.d = strata::kernels::e8m0_half(bp[0]);
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int l = 0; l < 16; ++l)
            o[l] = sycl::half(float(strata::kernels::fp4_value(s % 2 ? q[l] >> 4 : q[l] & 0xF)) * d);
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<42> {   // Q2_0: 18-byte blocks of 64; a piece's 16 codes are 4 bytes
    uint32_t c;
    float d;
    static Raw load(const uint8_t* bp, int s) {
        return {uint32_t(strata::kernels::ld16x2(bp + 2 + 4 * s)), (float) *reinterpret_cast<const sycl::half*>(bp)};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int l = 0; l < 16; ++l) o[l] = sycl::half(d * float(int((c >> (2 * l)) & 3) - 1));
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<16> {   // IQ2_XXS: chunk j's 8 bytes, the four grid indices and the signs and scale word
    uint32_t g4, aux;
    float d;
    static Raw load(const uint8_t* bp, int s) {
        const uint8_t* q = bp + 2 + 8 * (s / 2);
        return {uint32_t(strata::kernels::ld16x2(q)), uint32_t(strata::kernels::ld16x2(q + 4)),
                (float) *reinterpret_cast<const sycl::half*>(bp)};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = 2 * (s % 2) + gg;
            const uint64_t grid = iq2xxs_grid[(g4 >> (8 * g)) & 0xFF];
            const int signs = strata::kernels::ksigns(int((aux >> (7 * g)) & 127));
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v = int((grid >> (8 * k)) & 0xFF);
                o[8 * gg + k] = sycl::half(db * float((signs >> k) & 1 ? -v : v));
            }
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<22> {   // IQ2_S: chunk j's four grid bytes and four sign bytes, its qh byte and scale byte
    uint32_t g4, s4, qh, sc;
    float d;
    static Raw load(const uint8_t* bp, int s) {
        const block_iq2_s& b = *reinterpret_cast<const block_iq2_s*>(bp);
        const int j = s / 2;
        return {uint32_t(strata::kernels::ld16x2(b.qs + 4 * j)), uint32_t(strata::kernels::ld16x2(b.qs + 32 + 4 * j)),
                b.qh[j], b.scales[j], (float) b.d};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        const int hl = s % 2;
        const float db = d * (0.5f + float((sc >> (4 * hl)) & 0xF)) * 0.25f;
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = 2 * hl + gg;
            const uint64_t grid = iq2s_grid[((g4 >> (8 * g)) & 0xFF) | ((qh << (8 - 2 * g)) & 0x300)];
            const int signs = int((s4 >> (8 * g)) & 0xFF);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v = int((grid >> (8 * k)) & 0xFF);
                o[8 * gg + k] = sycl::half(db * float((signs >> k) & 1 ? -v : v));
            }
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * hl) = o;
    }
};
template <> struct Raw<21> {   // IQ3_S: the piece's four grid bytes, its two sign bytes, chunk j's qh byte and scale
    uint32_t g4, sg, qh;
    float db;
    static Raw load(const uint8_t* bp, int s) {
        const block_iq3_s& b = *reinterpret_cast<const block_iq3_s*>(bp);
        const int j = s / 2, hl = s % 2;
        const float db = (float) b.d * float(1 + 2 * ((b.scales[j / 2] >> (4 * (j % 2))) & 0xF));
        return {uint32_t(strata::kernels::ld16x2(b.qs + 8 * j + 4 * hl)),
                uint32_t(*reinterpret_cast<const uint16_t*>(b.signs + 4 * j + 2 * hl)), b.qh[j], db};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        const int hl = s % 2;
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = 2 * hl + gg, signs = int((sg >> (8 * gg)) & 0xFF);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t e = iq3s_grid[((g4 >> (8 * (2 * gg + h))) & 0xFF) | ((qh << (8 - 2 * g - h)) & 0x100)];
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k = 4 * h + kk, v = int((e >> (8 * kk)) & 0xFF);
                    o[8 * gg + k] = sycl::half(db * float((signs >> k) & 1 ? -v : v));
                }
            }
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * hl) = o;
    }
};
template <> struct Raw<19> {   // IQ1_S: the piece's two grid bytes and chunk j's qh word
    uint32_t g2, qh;
    float d;
    static Raw load(const uint8_t* bp, int s) {
        const block_iq1_s& b = *reinterpret_cast<const block_iq1_s*>(bp);
        const int j = s / 2, hl = s % 2;
        return {uint32_t(*reinterpret_cast<const uint16_t*>(b.qs + 4 * j + 2 * hl)), uint32_t(b.qh[j]), (float) b.d};
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        const int hl = s % 2;
        const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
        const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = 2 * hl + gg;
            const uint32_t e = iq1s_grid_gpu[((g2 >> (8 * gg)) & 0xFF) | (((qh >> (3 * g)) & 7) << 8)];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v = int((e >> (8 * (k % 4) + 4 * (k / 4))) & 0xF) - 1;
                o[8 * gg + k] = sycl::half(dl * ((float) v + delta));
            }
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * hl) = o;
    }
};
#endif
template <> struct Raw<2> {   // Q4_0: 18-byte blocks, 2-byte aligned
    uint32_t q[4];
    float d;
    static Raw load(const uint8_t* bp, int) {
        Raw r;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = uint32_t(strata::kernels::ld16x2(bp + 2 + 4 * i));
        r.d = (float) *reinterpret_cast<const sycl::half*>(bp);
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
        const int sh = 4 * (s % 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = (q[i] >> sh) & 0x0F0F0F0Fu;
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * i + b] = sycl::half(d * float(int((v >> (8 * b)) & 0xFu) - 8));
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <> struct Raw<6> {   // Q5_0: 22-byte blocks, 2-byte aligned
    uint32_t q[4];
    uint32_t qh;
    float d;
    static Raw load(const uint8_t* bp, int) {
        Raw r;
        r.qh = uint32_t(strata::kernels::ld16x2(bp + 2));
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = uint32_t(strata::kernels::ld16x2(bp + 6 + 4 * i));
        r.d = (float) *reinterpret_cast<const sycl::half*>(bp);
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
        const int hl = s % 2, sh = 4 * hl, qb = 16 * hl;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = ((q[i] >> sh) & 0x0F0F0F0Fu) | strata::kernels::dg2_spread4_b4(qh >> (qb + 4 * i));
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * i + b] = sycl::half(d * float(int((v >> (8 * b)) & 0xFFu) - 16));
        }
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * hl) = o;
    }
};
// Fast Raw<8> for Q8_0 (avoids generic scalar deq<8> fallback in mmq_xmx / mmq_xmx_sg8).
template <> struct Raw<8> {
    uint32_t q[4];
    float d;
    static Raw load(const uint8_t* bp, int s) {
        Raw r;
        const int hl = s % 2;
        const uint8_t* qp = bp + 2 + 16 * hl;
#pragma unroll
        for (int w = 0; w < 4; ++w) r.q[w] = uint32_t(strata::kernels::ld16x2(qp + 4 * w));
        r.d = (float) *reinterpret_cast<const sycl::half*>(bp);
        return r;
    }
    void put(int s, const uint32_t*, sycl::half* col) const {
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) o[4 * w + b] = sycl::half(d * float(int8_t(uint32_t(q[w]) >> (8 * b))));
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * (s % 2)) = o;
    }
};
template <int TYPE> struct Raw {   // the other formats: ggml's dequantize formula a value, on the block where it lies
    const uint8_t* bp;
    static Raw load(const uint8_t* bp, int) { return {bp}; }
    void put(int s, const uint32_t*, sycl::half* col) const {
        const int j = s / 2, hl = s % 2;
        sycl::vec<sycl::half, 16> o;
#pragma unroll
        for (int l = 0; l < 16; ++l) o[l] = sycl::half(deq<TYPE>(bp, j, 16 * hl + l));
        *reinterpret_cast<sycl::vec<sycl::half, 16>*>(col + 16 * hl) = o;
    }
};

template <int TYPE, int SGS, int TOK, int XMX_NT = 1>
void mmq_xmx(const uint8_t* w, const int64_t* at, size_t stride, int n, const sycl::half* xh, const int32_t* bounds,
             const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, int w_rows, int w_cols,
             void* stream) {
    using F = Fmt<TYPE>;
    const int chunks = int((max_rows + TOK - 1) / TOK);
    if (chunks == 0) return;
    Q qq = q(stream);
    const size_t groups = size_t(w_rows / (16 * XMX_NT * SGS));
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> bt(sycl::range<1>(SGS * XMX_NT * 32 * 16), h);
        sycl::local_accessor<float, 1> ct(sycl::range<1>(SGS * 8 * 16), h);
        sycl::local_accessor<uint32_t, 1> lt(sycl::range<1>(strata::kernels::kTable<TYPE> ? 256 : 1), h);
        h.parallel_for(sycl::nd_range<2>({size_t(n) * size_t(chunks), groups * SGS * 16}, {1, SGS * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int e = int(it.get_group(0)) / chunks, chunk = int(it.get_group(0)) % chunks;
            const int64_t r_lo = bounds ? bounds[e] : 0, r_hi = bounds ? bounds[e + 1] : total_rows;
            const int64_t t0 = r_lo + int64_t(chunk) * TOK;
            if (t0 >= r_hi) return;   // the whole work-group
            uint32_t* tab = lt.template get_multi_ptr<sycl::access::decorated::no>().get();
            if constexpr (strata::kernels::kTable<TYPE>) {
                for (int i = int(it.get_local_linear_id()); i < 256; i += SGS * 16)
                    tab[i] = TYPE == 18 ? iq3xxs_grid[i] : strata::kernels::iq4_entry(i);
                sycl::group_barrier(it.get_group());
            }
            const int64_t t1 = sycl::min<int64_t>(r_hi, t0 + TOK);
            const int mt = int((t1 - t0 + 7) / 8);
            const int row0 = int(it.get_group(1)) * (16 * XMX_NT * SGS) + 16 * XMX_NT * sgi;
            const uint8_t* we = at ? w + at[e] : w + size_t(e) * stride;
            const size_t row_bytes = size_t(w_cols / F::QK) * F::BYTES;
            const uint8_t* wr = we + size_t(row0 + lane) * row_bytes;
            sycl::half* B = &bt[sgi * 512 * XMX_NT];
            auto bl = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(B);
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> acc[TOK / 8][XMX_NT];
#pragma unroll
            for (int m = 0; m < TOK / 8; ++m)
#pragma unroll
                for (int nt = 0; nt < XMX_NT; ++nt) mx::joint_matrix_fill(sg, acc[m][nt], 0.0f);
            // the 16 rows' chunk j, two lanes a row: row r's 32 values at B[32 * r], a column of B
            const uint8_t* w0 = wr - size_t(lane) * row_bytes;   // the sub-group's first row
            // piece i: row 16 (i / 2) + (lane + 16 (i % 2)) / 2 of the sub-group's, half lane % 2 of the chunk.  (Loading
            // the next chunk's bytes ahead was 2% slower in the model.)
            auto prow = [&](int i) { return 16 * (i / 2) + (lane + 16 * (i % 2)) / 2; };
            for (int k0 = 0; k0 < w_cols; k0 += 32) {
                const int j = (k0 % F::QK) / 32;
#pragma unroll
                for (int i = 0; i < 2 * XMX_NT; ++i)
                    Raw<TYPE>::load(w0 + size_t(prow(i)) * row_bytes + size_t(k0 / F::QK) * F::BYTES, 2 * j + lane % 2)
                        .put(2 * j + lane % 2, tab, B + 512 * (i / 2) + 32 * (prow(i) % 16));
                sycl::group_barrier(sg);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 16, mx::layout::col_major> mb[XMX_NT];
#pragma unroll
                    for (int nt = 0; nt < XMX_NT; ++nt) mx::joint_matrix_load(sg, mb[nt], bl + 512 * nt + 16 * kk, 32);
#pragma unroll
                    for (int m = 0; m < TOK / 8; ++m)
                        if (m < mt) {
                            mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major> ma;
                            const sycl::half* xa = xh + size_t(t0 + 8 * m) * size_t(w_cols) + k0 + 16 * kk;
                            mx::joint_matrix_load(sg, ma,
                                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(xa),
                                size_t(w_cols));
#pragma unroll
                            for (int nt = 0; nt < XMX_NT; ++nt) mx::joint_matrix_mad(sg, acc[m][nt], ma, mb[nt], acc[m][nt]);
                        }
                }
                sycl::group_barrier(sg);
            }
            float* C = &ct[sgi * 128];
            auto cl = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(C);
#pragma unroll
            for (int m = 0; m < TOK / 8; ++m)
                if (m < mt)
#pragma unroll
                    for (int nt = 0; nt < XMX_NT; ++nt) {
                        mx::joint_matrix_store(sg, acc[m][nt], cl, 16, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        for (int r = 0; r < 8; ++r) {
                            const int64_t t = t0 + 8 * m + r;
                            if (t < t1) dst[size_t(ids ? ids[t] : t) * size_t(ld_dst) + row0 + 16 * nt + lane] = C[r * 16 + lane];
                        }
                        sycl::group_barrier(sg);
                    }
        });
    });
}

// Alchemist (DG2 / Xe-HPG) and Meteor Lake XMX path: SIMD8 (sub_group_size<8>) with 8x8x16 fp16 joint_matrix,
// cooperative SLM A tile shared across all sub-groups, and no SPV_INTEL_2d_block_io. Uses grf_size<256> when
// TOK == 64 to avoid GRF spilling from the 8 x XMX_NT float 8x8 accumulators (measured on Arc A750: 1.8 -> 9.6 TFLOP/s
// at r/e=64, 5.4x faster than default GRF128 without SLM-A). Total SLM at SGS=16, TOK=64, XMX_NT=2 is 25 KiB (2 WGs
// per 64 KiB DG2 Xe-core).
template <class It, class F> struct Grf256Sg8 {
    F f;
    void operator()(It it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace ex = sycl::ext::oneapi::experimental;
        return ex::properties{sycl::ext::intel::experimental::grf_size<256>, ex::sub_group_size<8>};
    }
};
template <class It, class F> struct Grf128Sg8 {
    F f;
    void operator()(It it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace ex = sycl::ext::oneapi::experimental;
        return ex::properties{ex::sub_group_size<8>};
    }
};
template <int TYPE, int SGS, int TOK, int XMX_NT = 2, bool GRF256 = true>
void mmq_xmx_sg8(const uint8_t* w, const int64_t* at, size_t stride, int n, const sycl::half* xh, const int32_t* bounds,
                 const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, int w_rows,
                 int w_cols, void* stream) {
    using F = Fmt<TYPE>;
    const int chunks = int((max_rows + TOK - 1) / TOK);
    if (chunks == 0) return;
    Q qq = q(stream);
    const size_t groups = size_t(w_rows / (8 * XMX_NT * SGS));
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> bt(sycl::range<1>(SGS * XMX_NT * 32 * 8), h);
        sycl::local_accessor<sycl::half, 1> at_s(sycl::range<1>(TOK * 32), h);
        sycl::local_accessor<float, 1> ct(sycl::range<1>(SGS * 8 * 8), h);
        sycl::local_accessor<uint32_t, 1> lt(sycl::range<1>(strata::kernels::kTable<TYPE> ? 256 : 1), h);
        auto body = [=](sycl::nd_item<2> it) {
            auto sg = it.get_sub_group();
            const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int tid = int(it.get_local_linear_id());
            const int e = int(it.get_group(0)) / chunks, chunk = int(it.get_group(0)) % chunks;
            const int64_t r_lo = bounds ? bounds[e] : 0, r_hi = bounds ? bounds[e + 1] : total_rows;
            const int64_t t0 = r_lo + int64_t(chunk) * TOK;
            if (t0 >= r_hi) return;
            uint32_t* tab = lt.template get_multi_ptr<sycl::access::decorated::no>().get();
            if constexpr (strata::kernels::kTable<TYPE>) {
                for (int i = tid; i < 256; i += SGS * 8)
                    tab[i] = TYPE == 18 ? iq3xxs_grid[i] : strata::kernels::iq4_entry(i);
                sycl::group_barrier(it.get_group());
            }
            const int64_t t1 = sycl::min<int64_t>(r_hi, t0 + TOK);
            const int mt = int((t1 - t0 + 7) / 8);
            const int row0 = int(it.get_group(1)) * (8 * XMX_NT * SGS) + 8 * XMX_NT * sgi;
            const uint8_t* we = at ? w + at[e] : w + size_t(e) * stride;
            const size_t row_bytes = size_t(w_cols / F::QK) * F::BYTES;
            const uint8_t* w0 = we + size_t(row0) * row_bytes;
            sycl::half* B = &bt[sgi * 256 * XMX_NT];
            auto bl = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(B);
            auto al = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(&at_s[0]);
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8> acc[TOK / 8][XMX_NT];
#pragma unroll
            for (int m = 0; m < TOK / 8; ++m)
#pragma unroll
                for (int nt = 0; nt < XMX_NT; ++nt) mx::joint_matrix_fill(sg, acc[m][nt], 0.0f);
            constexpr int WG_TH = SGS * 8;
            constexpr int N_VEC = (TOK * 32) / 8;
            for (int k0 = 0; k0 < w_cols; k0 += 32) {
                for (int idx = tid; idx < N_VEC; idx += WG_TH) {
                    const int r = (idx * 8) / 32, c = (idx * 8) % 32;
                    const int64_t gt = sycl::min<int64_t>(t0 + r, t1 - 1);
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&at_s[r * 32 + c]) =
                        *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(xh + size_t(gt) * size_t(w_cols) + k0 + c);
                }
                const int j = (k0 % F::QK) / 32;
#pragma unroll
                for (int i = 0; i < 2 * XMX_NT; ++i) {
                    const int r = 4 * i + (lane >> 1);
                    const int half_idx = 2 * j + (lane & 1);
                    Raw<TYPE>::load(w0 + size_t(r) * row_bytes + size_t(k0 / F::QK) * F::BYTES, half_idx)
                        .put(half_idx, tab, B + 256 * (r >> 3) + 32 * (r & 7));
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 8, mx::layout::col_major> mb[XMX_NT];
#pragma unroll
                    for (int nt = 0; nt < XMX_NT; ++nt) mx::joint_matrix_load(sg, mb[nt], bl + 256 * nt + 16 * kk, 32);
#pragma unroll
                    for (int m = 0; m < TOK / 8; ++m)
                        if (m < mt) {
                            mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major> ma;
                            mx::joint_matrix_load(sg, ma, al + 8 * m * 32 + 16 * kk, 32);
#pragma unroll
                            for (int nt = 0; nt < XMX_NT; ++nt) mx::joint_matrix_mad(sg, acc[m][nt], ma, mb[nt], acc[m][nt]);
                        }
                }
                sycl::group_barrier(it.get_group());
            }
            float* C = &ct[sgi * 64];
            auto cl = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(C);
#pragma unroll
            for (int m = 0; m < TOK / 8; ++m)
                if (m < mt)
#pragma unroll
                    for (int nt = 0; nt < XMX_NT; ++nt) {
                        mx::joint_matrix_store(sg, acc[m][nt], cl, 8, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        for (int r = 0; r < 8; ++r) {
                            const int64_t t = t0 + 8 * m + r;
                            if (t < t1) dst[size_t(ids ? ids[t] : t) * size_t(ld_dst) + row0 + 8 * nt + lane] = C[r * 8 + lane];
                        }
                        sycl::group_barrier(sg);
                    }
        };
        const sycl::nd_range<2> range({size_t(n) * size_t(chunks), groups * SGS * 8}, {1, SGS * 8});
        if constexpr (GRF256)
            h.parallel_for(range, Grf256Sg8<sycl::nd_item<2>, decltype(body)>{body});
        else
            h.parallel_for(range, Grf128Sg8<sycl::nd_item<2>, decltype(body)>{body});
    });
}

// The same products with B in registers: lane l decodes weight row row0 + l, its 32 values of a step, straight into the
// dpas's B operand (lane = column, pairs of k); A comes by 2D block loads (rows past the batch read as zeros); the sums
// go out from their registers.  No local memory but the table, no barrier.  The same halves, the same dpas in the same
// order (k 16 at a time into one sum), so the same bits as mmq_xmx.
// SWI: a gate_up matrix (ff gate rows, then ff up rows) whose products go through swiglu_clamp_i8_rows() in the kernel:
// a work-group's first SGS / 2 sub-groups take gate rows, the others the same up rows; the up sums pass through local
// memory and the gate sub-groups write swiglu's halves to yh (ff a row, row ids[t]) as that kernel would, dst unused.
struct Swi {
    sycl::half* yh = nullptr;
    int ff = 0;
    float limit = 0.0f;
    sycl::half* dh = nullptr;   // HO: the sums as halves here (Mmq::mul_half()), dst not written
};
template <int TYPE, int SGS, int TOK, bool PARTS = true, int PREV = 2, bool SWI = false, bool HO = false>
void mmq_xmx_r(const uint8_t* w, const int64_t* at, size_t stride, int n, const sycl::half* xh, const int32_t* bounds,
               const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, int w_rows, int w_cols,
               void* stream, Swi sw = Swi{}) {
    using F = Fmt<TYPE>;
    const int chunks = int((max_rows + TOK - 1) / TOK);
    if (chunks == 0) return;
    Q qq = q(stream);
    const size_t groups = size_t(w_rows / (16 * SGS));
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> lt(sycl::range<1>(strata::kernels::kTable<TYPE> ? 256 : 1), h);
        sycl::local_accessor<float, 1> lu(sycl::range<1>(SWI ? size_t(SGS / 2) * 16 * TOK : 1), h);   // SWI: up sums
        h.parallel_for(sycl::nd_range<2>({size_t(n) * size_t(chunks), groups * SGS * 16}, {1, SGS * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int e = int(it.get_group(0)) / chunks, chunk = int(it.get_group(0)) % chunks;
            const int64_t r_lo = bounds ? bounds[e] : 0, r_hi = bounds ? bounds[e + 1] : total_rows;
            const int64_t t0 = r_lo + int64_t(chunk) * TOK;
            if (t0 >= r_hi) return;   // the whole work-group
            uint32_t* tab = lt.template get_multi_ptr<sycl::access::decorated::no>().get();
            if constexpr (strata::kernels::kTable<TYPE>) {
                for (int i = int(it.get_local_linear_id()); i < 256; i += SGS * 16)
                    tab[i] = TYPE == 18 ? iq3xxs_grid[i] : strata::kernels::iq4_entry(i);
                sycl::group_barrier(it.get_group());
            }
            const int64_t t1 = sycl::min<int64_t>(r_hi, t0 + TOK);
            const int mt = int((t1 - t0 + 7) / 8);
            // SWI: gate rows jb.., the up sub-groups the same up rows ff + jb..
            const int jb = SWI ? int(it.get_group(1)) * (8 * SGS) + 16 * (sgi % (SGS / 2)) : 0;
            const bool upper = SWI && sgi >= SGS / 2;
            const int row0 = SWI ? jb + (upper ? sw.ff : 0) : int(it.get_group(1)) * (16 * SGS) + 16 * sgi;
            const uint8_t* we = at ? w + at[e] : w + size_t(e) * stride;
            const size_t row_bytes = size_t(w_cols / F::QK) * F::BYTES;
            const uint8_t* wr = we + size_t(row0 + lane) * row_bytes;
            const int pitch = w_cols * 2, height = int(total_rows);   // bytes a row; rows (past them, zeros)
            // MT tiles of 8 rows of xq, a compile-time count (mt rounded up to even; the tiles past t1 are computed, not
            // stored): no branch between a step's products, so the tiles' loads overlap the products before them.
            // Each row's sums are the same products in the same order whatever MT, so the same bits.
            auto body = [&](auto mtc) {
                constexpr int MT = decltype(mtc)::value, PRE = PREV < MT ? PREV : MT;
                xe::f8v acc[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
                auto load_a = [&](int k0, int m, xe::u16x16& a) {
                    xe::i2v co;
                    co.x = k0;
                    co.y = int(t0) + 8 * m;
                    __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, xh, pitch, height, pitch, co, &a);
                };
                // a step's first PRE tiles of xq are loaded before its weights are decoded; each next one into the
                // registers of the tile PRE before it once that tile's products are issued
                xe::u16x16 ap[PRE];
                auto pre = [&](int k0) {
#pragma unroll
                    for (int m = 0; m < PRE && m < MT; ++m) load_a(k0, m, ap[m]);
                };
                auto step = [&](int k0, const sycl::half* v) {
                    xe::i8v b0, b1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        b0[i] = int(uint32_t(sycl::bit_cast<uint16_t>(v[2 * i])) | (uint32_t(sycl::bit_cast<uint16_t>(v[2 * i + 1])) << 16));
                        b1[i] = int(uint32_t(sycl::bit_cast<uint16_t>(v[16 + 2 * i])) |
                                    (uint32_t(sycl::bit_cast<uint16_t>(v[16 + 2 * i + 1])) << 16));
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const xe::u16x16 a = ap[m % PRE];
                        acc[m] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.lo), b0, acc[m], xe::kFp16AB);
                        acc[m] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.hi), b1, acc[m], xe::kFp16AB);
                        if (m + PRE < MT) load_a(k0, m + PRE, ap[m % PRE]);
                    }
                };
                // a block a part at a time.  Replay, IQ3_XXS / IQ4_XS: 522 / 358 -> 441 / 325 ms
                if constexpr ((kParts<TYPE> || (PARTS && kKParts<TYPE>)) && F::QK == 256) {
                    for (int kb = 0; kb < w_cols; kb += 256) {
                        const uint8_t* bp = wr + size_t(kb / 256) * F::BYTES;
                        Part<TYPE> B;
                        B.head(bp);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j % Part<TYPE>::STEPS == 0) B.part(bp, j / Part<TYPE>::STEPS);
                            pre(kb + 32 * j);
                            sycl::half v[32];
                            B.raw(2 * j).put(2 * j, tab, v);
                            B.raw(2 * j + 1).put(2 * j + 1, tab, v);
                            step(kb + 32 * j, v);
                        }
                    }
                } else {
                    for (int k0 = 0; k0 < w_cols; k0 += 32) {
                        const int j = (k0 % F::QK) / 32;
                        const uint8_t* bp = wr + size_t(k0 / F::QK) * F::BYTES;
                        pre(k0);
                        sycl::half v[32];
                        Raw<TYPE>::load(bp, 2 * j).put(2 * j, tab, v);
                        Raw<TYPE>::load(bp, 2 * j + 1).put(2 * j + 1, tab, v);
                        step(k0, v);
                    }
                }
                if constexpr (SWI) {
                    float* up = lu.template get_multi_ptr<sycl::access::decorated::no>().get();
                    const int sb = sgi % (SGS / 2);
                    if (upper)
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int r = 0; r < 8; ++r) up[(size_t(sb) * TOK + 8 * m + r) * 16 + lane] = acc[m][r];
                    sycl::group_barrier(it.get_group());
                    if (!upper) {
                        const float limit = sw.limit;
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int64_t t = t0 + 8 * m + r;
                                if (t >= t1) continue;
                                // swiglu_clamp_i8_rows()'s value of these sums (its scales 1)
                                const float g = sycl::fmin(acc[m][r] * 1.0f, limit);
                                const float u = sycl::fmin(sycl::fmax(up[(size_t(sb) * TOK + 8 * m + r) * 16 + lane] * 1.0f, -limit), limit);
                                sw.yh[size_t(ids ? ids[t] : t) * size_t(sw.ff) + jb + lane] =
                                    sycl::half(sycl::clamp(g / (1.0f + sycl::exp(-g)) * u, -65504.0f, 65504.0f));
                            }
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < MT; ++m)
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int64_t t = t0 + 8 * m + r;
                            if (t >= t1) continue;
                            const size_t o = size_t(ids ? ids[t] : t) * size_t(ld_dst) + row0 + lane;
                            if constexpr (HO) sw.dh[o] = sycl::half(sycl::clamp(acc[m][r], -65504.0f, 65504.0f));
                            else dst[o] = acc[m][r];
                        }
                }
            };
            if (mt <= 2) body(std::integral_constant<int, 2>{});
            else if (TOK == 32 || mt <= 4) body(std::integral_constant<int, 4>{});
            else if (mt <= 6) body(std::integral_constant<int, (TOK == 64 ? 6 : 4)>{});
            else body(std::integral_constant<int, TOK / 8>{});
        });
    });
}

// A dense matrix's product with the batch's rows, as halves (Mmq's dense path): dst[t * ld + o] = sum_k W[o][k] X[t][k].
// The dpas built-ins, k 16 at a time in order into one sum, the bits oneMKL's fp16 gemm gives for these shapes
// (tools' probe: 0 differences at Qwen3.6's).  A sub-group takes RT x 8 rows of W by 2D loads and NT x 16 of X by 2D
// transposed loads (lane = row of X, its 16 halves of k: the dpas's B); a work-group SR x SC sub-groups.  The work-
// groups next to each other share W's rows (X stays in the cache).  Rows of X past M read as zeros, not written.
template <int RT, int NT, int SR, int SC>
sycl::event dense_dpas(sycl::queue& q, const sycl::half* W, const sycl::half* X, float* dst, int64_t ld, int N, int K, int M) {
    const size_t gr = size_t(N) / (8 * RT * SR), gc = (size_t(M) + 16 * NT * SC - 1) / (16 * NT * SC);
    return q.parallel_for(sycl::nd_range<2>({gr, gc * SR * SC * 16}, {1, size_t(SR * SC * 16)}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        const int o0 = (int(it.get_group(0)) * SR + sgi / SC) * 8 * RT;
        const int t0 = (int(it.get_group(1)) * SC + sgi % SC) * 16 * NT;
        if (t0 >= M) return;   // the whole sub-group: no barrier below
        xe::f8v acc[RT][NT];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int c = 0; c < NT; ++c) acc[r][c] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 32) {
            xe::i8v b0[NT], b1[NT];
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                xe::i2v co;
                co.x = k0 / 2;
                co.y = t0 + 16 * c;
                __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 16, 1, X, K * 2, M, K * 2, co, &b0[c]);
                co.x = k0 / 2 + 8;
                __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 16, 1, X, K * 2, M, K * 2, co, &b1[c]);
            }
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                xe::i2v co;
                co.x = k0;
                co.y = o0 + 8 * r;
                xe::u16x16 a;
                __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, W, K * 2, N, K * 2, co, &a);
#pragma unroll
                for (int c = 0; c < NT; ++c) {
                    acc[r][c] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.lo), b0[c], acc[r][c], xe::kFp16AB);
                    acc[r][c] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.hi), b1[c], acc[r][c], xe::kFp16AB);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NT; ++c) {
            const int t = t0 + 16 * c + lane;
            if (t < M)
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    float* d = dst + size_t(t) * size_t(ld) + o0 + 8 * r;
                    *reinterpret_cast<sycl::vec<float, 8>*>(d) =
                        sycl::vec<float, 8>(acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3], acc[r][c][4], acc[r][c][5],
                                            acc[r][c][6], acc[r][c][7]);
                }
        }
    });
}


inline bool xmx_reg_on() {
    static const bool on = [] {   // STRATA_SYCL_MMQ_XMX_REG=0: mmq_xmx (B through local memory) instead of mmq_xmx_r
        const char* v = std::getenv("STRATA_SYCL_MMQ_XMX_REG");
        return !(v && v[0] == '0');
    }();
    return on;
}
// STRATA_SYCL_MMQ_PARTS=0: the K formats' blocks a step at a time (Raw<T>::load) in mmq_xmx_r, as before
inline bool k_parts_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_PARTS");
        return !(v && v[0] == '0');
    }();
    return on;
}
template <int TYPE, int SGS, class... A> void mmq_xmx_tok(int tok, A... a) {
    if (xmx_reg_on()) {   // B in registers; 64 rows a work-group past 32 (a 4096-token prompt's launches replayed: 333 -> 236 ms)
        if constexpr (kKParts<TYPE>)
            if (!k_parts_on()) {
                if (tok == 32) mmq_xmx_r<TYPE, SGS, 32, false>(a...);
                else mmq_xmx_r<TYPE, SGS, 64, false>(a...);
                return;
            }
        // Tiles of xq loaded ahead in a step, a format's best in the replayed launches of a 4096-token Qwen4 prompt
        // (64 rows a work-group; the same products in the same order, so the same bits): Q4_K 6 (201 -> 191 ms),
        // Q5_K 4 (303 -> 259 ms), else 2.  STRATA_SYCL_MMQ_PRE=0: 2 for all, as before.
        static const bool pre_on = [] {
            const char* v = std::getenv("STRATA_SYCL_MMQ_PRE");
            return !(v && v[0] == '0');
        }();
        if (tok == 32) mmq_xmx_r<TYPE, SGS, 32>(a...);
        else if (pre_on && TYPE == 12) mmq_xmx_r<TYPE, SGS, 64, true, 6>(a...);
        else if (pre_on && TYPE == 13) mmq_xmx_r<TYPE, SGS, 64, true, 4>(a...);
        else mmq_xmx_r<TYPE, SGS, 64>(a...);
        return;
    }
    if (tok == 16) mmq_xmx<TYPE, SGS, 16>(a...);
    else if (tok == 32) mmq_xmx<TYPE, SGS, 32>(a...);
    else mmq_xmx<TYPE, SGS, 64>(a...);
}
// mmq_xmx_tok()'s kernel with SWI (Mmq::mul_swiglu()), the same tiles ahead
template <int TYPE, int SGS, class... A> void mmq_xmx_swi(int tok, A... a) {
    static const bool pre_on = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_PRE");
        return !(v && v[0] == '0');
    }();
    if (tok == 32) mmq_xmx_r<TYPE, SGS, 32, true, 2, true>(a...);
    else if (pre_on && TYPE == 12) mmq_xmx_r<TYPE, SGS, 64, true, 6, true>(a...);
    else if (pre_on && TYPE == 13) mmq_xmx_r<TYPE, SGS, 64, true, 4, true>(a...);
    else mmq_xmx_r<TYPE, SGS, 64, true, 2, true>(a...);
}
// mmq_xmx_tok()'s kernel with HO (Mmq::mul_half()), the same tiles ahead
template <int TYPE, int SGS, class... A> void mmq_xmx_ho(int tok, A... a) {
    static const bool pre_on = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_PRE");
        return !(v && v[0] == '0');
    }();
    if (tok == 32) mmq_xmx_r<TYPE, SGS, 32, true, 2, false, true>(a...);
    else if (pre_on && TYPE == 12) mmq_xmx_r<TYPE, SGS, 64, true, 6, false, true>(a...);
    else if (pre_on && TYPE == 13) mmq_xmx_r<TYPE, SGS, 64, true, 4, false, true>(a...);
    else mmq_xmx_r<TYPE, SGS, 64, true, 2, false, true>(a...);
}
// tok: rows of xq a work-group takes, 16, 32 or 64 (mmq_xmx_r: 32 or 64)
template <int TYPE, class... A> void mmq_xmx_any(int sgs, int tok, A... a) {
    if (sgs == 16) mmq_xmx_tok<TYPE, 16>(tok, a...);
    else if (sgs == 8) mmq_xmx_tok<TYPE, 8>(tok, a...);
    else mmq_xmx_tok<TYPE, 4>(tok, a...);
}
// 32 for a launch of at most 32 rows a matrix (the engine's first tile class): fewer registers for the sums.
// Replayed at a 512-token prompt's launches: 217 -> 213 ms of the experts' products.
inline int xmx_tok(int64_t max_rows) { return max_rows <= 32 ? 32 : 64; }



template <int TYPE, int SGS, class... A> void mmq_xmx_sg8_tok(int tok, A... a) {
    if (tok == 16) mmq_xmx_sg8<TYPE, SGS, 16>(a...);
    else if (tok == 32) mmq_xmx_sg8<TYPE, SGS, 32>(a...);
    else mmq_xmx_sg8<TYPE, SGS, 64>(a...);
}
template <int TYPE, class... A> void mmq_xmx_sg8_any(int sgs, int tok, A... a) {
    if (sgs == 16) mmq_xmx_sg8_tok<TYPE, 16>(tok, a...);
    else if (sgs == 8) mmq_xmx_sg8_tok<TYPE, 8>(tok, a...);
    else mmq_xmx_sg8_tok<TYPE, 4>(tok, a...);
}

// DG2 (Xe-HPG / Alchemist) 2D cooperative SLM dpas.8x8 GEMM (zero-pad XOR-swizzled SLM, GRF128, split-B, half2
// magic-exponent decode, and fused SwiGLU / half-output epilogues).
// Measured on Arc A750 vs baseline mmq_xmx_sg8: Q4_K 5.41/6.63 -> 9.17/15.53 TF/s (LFM2 3584x2048: 16.91 TF/s),
// Q6_K 4.00/5.31 -> 5.85/13.73 TF/s, IQ4_XS 5.57/7.29 -> 8.09/14.15 TF/s, Q8_0 4.55/6.74 -> 8.33/14.56 TF/s.
namespace dg2_2d {
inline sycl::half2 h2_from_u32(uint32_t x) { return sycl::bit_cast<sycl::half2>(x); }
inline int i32_from_h2(sycl::half2 x) { return sycl::bit_cast<int>(x); }
inline sycl::half2 h2_u8_pair(uint32_t b0, uint32_t b1) { return h2_from_u32((b0 | (b1 << 16)) | 0x64006400u); }
inline void ld_odd_4(const uint8_t* bp, int o, uint32_t* d) {
    if (reinterpret_cast<uintptr_t>(bp) & 2) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp - 2) + o / 4;
        uint32_t u[5];
        *reinterpret_cast<xe::u4a*>(u) = *reinterpret_cast<const xe::u4a*>(p);
        u[4] = p[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = (u[i] >> 16) | (u[i + 1] << 16);
    } else {
        *reinterpret_cast<xe::u4a*>(d) = *reinterpret_cast<const xe::u4a*>(bp + o);
    }
}

inline void ld16b_a2(const uint8_t* qp, uint32_t* d) {
    if (reinterpret_cast<uintptr_t>(qp) & 2) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(qp - 2);
        uint32_t u[4];
        *reinterpret_cast<xe::u4a*>(u) = *reinterpret_cast<const xe::u4a*>(p);
        const uint32_t tail = uint32_t(*reinterpret_cast<const uint16_t*>(qp + 14));
        d[0] = (u[0] >> 16) | (u[1] << 16);
        d[1] = (u[1] >> 16) | (u[2] << 16);
        d[2] = (u[2] >> 16) | (u[3] << 16);
        d[3] = (u[3] >> 16) | (tail << 16);
    } else {
        *reinterpret_cast<xe::u4a*>(d) = *reinterpret_cast<const xe::u4a*>(qp);
    }
}

template <int TYPE> struct Dec;
template <> struct Dec<2> {   // Q4_0: 18-byte blocks, 2-byte aligned
    static constexpr int QK = 32, BYTES = 18;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int, int hl, const uint32_t*, uint32_t* out8) {
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        uint32_t q[4];
        ld16b_a2(bp + 2, q);
        const int sh = 4 * hl;
        const sycl::half2 h1032{sycl::half(1032.0f), sycl::half(1032.0f)};
        const sycl::half2 dh{sycl::half(d), sycl::half(d)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = (q[w] >> sh) & 0x0F0F0F0Fu;
            out8[2 * w]     = uint32_t(i32_from_h2((h2_u8_pair(v & 0xFFu, (v >> 8) & 0xFFu) - h1032) * dh));
            out8[2 * w + 1] = uint32_t(i32_from_h2((h2_u8_pair((v >> 16) & 0xFFu, v >> 24) - h1032) * dh));
        }
    }
};
template <> struct Dec<6> {   // Q5_0: 22-byte blocks, 2-byte aligned
    static constexpr int QK = 32, BYTES = 22;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int, int hl, const uint32_t*, uint32_t* out8) {
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        const uint32_t qh = strata::kernels::dg2_load4_a2(bp + 2);
        uint32_t q[4];
        ld16b_a2(bp + 6, q);
        const int sh = 4 * hl, qb = 16 * hl;
        const sycl::half2 h1040{sycl::half(1040.0f), sycl::half(1040.0f)};
        const sycl::half2 dh{sycl::half(d), sycl::half(d)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = ((q[w] >> sh) & 0x0F0F0F0Fu) | strata::kernels::dg2_spread4_b4(qh >> (qb + 4 * w));
            out8[2 * w]     = uint32_t(i32_from_h2((h2_u8_pair(v & 0xFFu, (v >> 8) & 0xFFu) - h1040) * dh));
            out8[2 * w + 1] = uint32_t(i32_from_h2((h2_u8_pair((v >> 16) & 0xFFu, v >> 24) - h1040) * dh));
        }
    }
};
template <> struct Dec<10> {   // Q2_K: 84-byte blocks, 4-byte aligned
    static constexpr int QK = 256, BYTES = 84;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const int n = j >> 2, g = j & 3, sh = 2 * g;
        uint32_t q[4];
        *reinterpret_cast<xe::u4a*>(q) = *reinterpret_cast<const xe::u4a*>(bp + 16 + 32 * n + 16 * hl);
        const int sc = int(bp[8 * n + 2 * g + hl]);
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(bp + 80);
        const float ds = half_lo(dm) * float(sc & 0xF);
        const float dn = half_hi(dm) * float(sc >> 4);
        const sycl::half2 ds_h{sycl::half(ds), sycl::half(ds)};
        const sycl::half2 nm_h{sycl::half(-dn), sycl::half(-dn)};
        const sycl::half2 h1024{sycl::half(1024.0f), sycl::half(1024.0f)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = (q[w] >> sh) & 0x03030303u;
            out8[2 * w]     = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair(v & 0xFFu, (v >> 8) & 0xFFu) - h1024, ds_h, nm_h)));
            out8[2 * w + 1] = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair((v >> 16) & 0xFFu, v >> 24) - h1024, ds_h, nm_h)));
        }
    }
};
template <> struct Dec<20> {   // IQ4_NL: 18-byte blocks, 2-byte aligned, branchless register LUT (zero SLM/barrier)
    static constexpr int QK = 32, BYTES = 18;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int, int hl, const uint32_t*, uint32_t* out8) {
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        uint32_t q[4];
        ld16b_a2(bp + 2, q);
        const int sh = 4 * hl;
        const sycl::half2 h1152{sycl::half(1152.0f), sycl::half(1152.0f)};
        const sycl::half2 dh{sycl::half(d), sycl::half(d)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t x = strata::kernels::dg2_iq4nl_lut4((q[w] >> sh) & 0x0F0F0F0Fu) ^ 0x80808080u;
            out8[2 * w]     = uint32_t(i32_from_h2((h2_u8_pair(x & 0xFFu, (x >> 8) & 0xFFu) - h1152) * dh));
            out8[2 * w + 1] = uint32_t(i32_from_h2((h2_u8_pair((x >> 16) & 0xFFu, x >> 24) - h1152) * dh));
        }
    }
};
template <> struct Dec<11> {   // Q3_K: 110-byte blocks, 2-byte aligned
    static constexpr int QK = 256, BYTES = 110;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const int hf = j / 4, g = j % 4, is = 8 * hf + 2 * g + hl;
        uint32_t q[4], hm[4];
        ld_odd_4(bp, 32 + 32 * hf + 16 * hl, q);
        ld_odd_4(bp, 16 * hl, hm);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp + 108));
        const int lo = is < 8 ? (int(bp[96 + is]) & 0xF) : (int(bp[96 + is - 8]) >> 4);
        const int hi = (int(bp[96 + 8 + (is & 3)]) >> (2 * (is >> 2))) & 3;
        const float dsc = d * float((lo | (hi << 4)) - 32);
        const int sh = 2 * g, hb = 4 * hf + g;
        const sycl::half2 h1028{sycl::half(1028.0f), sycl::half(1028.0f)};
        const sycl::half2 s{sycl::half(dsc), sycl::half(dsc)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = ((q[w] >> sh) & 0x03030303u) | (((hm[w] >> hb) & 0x01010101u) << 2);
            out8[2 * w]     = uint32_t(i32_from_h2((h2_u8_pair(v & 0xFFu, (v >> 8) & 0xFFu) - h1028) * s));
            out8[2 * w + 1] = uint32_t(i32_from_h2((h2_u8_pair((v >> 16) & 0xFFu, v >> 24) - h1028) * s));
        }
    }
};
template <> struct Dec<12> {   // Q4_K
    static constexpr int QK = 256, BYTES = 144;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        uint32_t h[4], q[4];
        *reinterpret_cast<xe::u4a*>(h) = *reinterpret_cast<const xe::u4a*>(bp);
        *reinterpret_cast<xe::u4a*>(q) = *reinterpret_cast<const xe::u4a*>(reinterpret_cast<const uint32_t*>(bp + 16) + 8 * (j / 2) + 4 * hl);
        int sc, m;
        scale_min_k4w(j, h + 1, sc, m);
        const float ds = half_lo(h[0]) * float(sc), dm = half_hi(h[0]) * float(m);
        const int sh = 4 * (j & 1);
        const sycl::half2 ds_h{sycl::half(ds), sycl::half(ds)};
        const sycl::half2 nm_h{sycl::half(-dm), sycl::half(-dm)};
        const sycl::half2 h1024{sycl::half(1024.0f), sycl::half(1024.0f)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = (q[w] >> sh) & 0x0F0F0F0Fu;
            out8[2 * w]     = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair(qw & 0xFFu, (qw >> 8) & 0xFFu) - h1024, ds_h, nm_h)));
            out8[2 * w + 1] = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair((qw >> 16) & 0xFFu, qw >> 24) - h1024, ds_h, nm_h)));
        }
    }
    static void dec16_pair(const uint8_t* bp, int p, int hl, uint32_t* out_lo8, uint32_t* out_hi8) {
        uint32_t h[4], q[4];
        *reinterpret_cast<xe::u4a*>(h) = *reinterpret_cast<const xe::u4a*>(bp);
        *reinterpret_cast<xe::u4a*>(q) = *reinterpret_cast<const xe::u4a*>(reinterpret_cast<const uint32_t*>(bp + 16) + 8 * p + 4 * hl);
        int sc0, m0, sc1, m1;
        scale_min_k4w(2 * p, h + 1, sc0, m0);
        scale_min_k4w(2 * p + 1, h + 1, sc1, m1);
        const float d0 = half_lo(h[0]), dm0 = half_hi(h[0]);
        const sycl::half2 ds0{sycl::half(d0 * float(sc0)), sycl::half(d0 * float(sc0))};
        const sycl::half2 nm0{sycl::half(-dm0 * float(m0)), sycl::half(-dm0 * float(m0))};
        const sycl::half2 ds1{sycl::half(d0 * float(sc1)), sycl::half(d0 * float(sc1))};
        const sycl::half2 nm1{sycl::half(-dm0 * float(m1)), sycl::half(-dm0 * float(m1))};
        const sycl::half2 h1024{sycl::half(1024.0f), sycl::half(1024.0f)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t ql = q[w] & 0x0F0F0F0Fu;
            const uint32_t qh = (q[w] >> 4) & 0x0F0F0F0Fu;
            out_lo8[2 * w]     = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair(ql & 0xFFu, (ql >> 8) & 0xFFu) - h1024, ds0, nm0)));
            out_lo8[2 * w + 1] = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair((ql >> 16) & 0xFFu, ql >> 24) - h1024, ds0, nm0)));
            out_hi8[2 * w]     = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair(qh & 0xFFu, (qh >> 8) & 0xFFu) - h1024, ds1, nm1)));
            out_hi8[2 * w + 1] = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair((qh >> 16) & 0xFFu, qh >> 24) - h1024, ds1, nm1)));
        }
    }
};
template <> struct Dec<13> {   // Q5_K
    static constexpr int QK = 256, BYTES = 176;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        uint32_t h[4], q[4], qh[4];
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
        *reinterpret_cast<xe::u4a*>(h) = *reinterpret_cast<const xe::u4a*>(p);
        *reinterpret_cast<xe::u4a*>(qh) = *reinterpret_cast<const xe::u4a*>(p + 4 + 4 * hl);
        *reinterpret_cast<xe::u4a*>(q) = *reinterpret_cast<const xe::u4a*>(p + 12 + 8 * (j / 2) + 4 * hl);
        int sc, m;
        scale_min_k4w(j, h + 1, sc, m);
        const float ds = half_lo(h[0]) * float(sc), dm = half_hi(h[0]) * float(m);
        const int sh = 4 * (j & 1);
        const sycl::half2 ds_h{sycl::half(ds), sycl::half(ds)};
        const sycl::half2 nm_h{sycl::half(-dm), sycl::half(-dm)};
        const sycl::half2 h1024{sycl::half(1024.0f), sycl::half(1024.0f)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = ((q[w] >> sh) & 0x0F0F0F0Fu) | (((qh[w] >> j) & 0x01010101u) << 4);
            out8[2 * w]     = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair(qw & 0xFFu, (qw >> 8) & 0xFFu) - h1024, ds_h, nm_h)));
            out8[2 * w + 1] = uint32_t(i32_from_h2(sycl::fma(h2_u8_pair((qw >> 16) & 0xFFu, qw >> 24) - h1024, ds_h, nm_h)));
        }
    }
};
template <> struct Dec<14> {   // Q6_K
    static constexpr int QK = 256, BYTES = 210;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const int hf = j / 4, g = j % 4;
        uint32_t lo[4], hi[4];
        ld_odd_4(bp, 64 * hf + 32 * (g & 1) + 16 * hl, lo);
        ld_odd_4(bp, 128 + 32 * hf + 16 * hl, hi);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp + 208));
        const int8_t sc = *reinterpret_cast<const int8_t*>(bp + 192 + 8 * hf + 2 * g + hl);
        const float dsc = d * float(sc);
        const int shl = 4 * (g >> 1), shh = 2 * g;
        const sycl::half2 h1056{sycl::half(1056.0f), sycl::half(1056.0f)};
        const sycl::half2 s{sycl::half(dsc), sycl::half(dsc)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = ((lo[w] >> shl) & 0x0F0F0F0Fu) | (((hi[w] >> shh) & 0x03030303u) << 4);
            out8[2 * w]     = uint32_t(i32_from_h2((h2_u8_pair(v & 0xFFu, (v >> 8) & 0xFFu) - h1056) * s));
            out8[2 * w + 1] = uint32_t(i32_from_h2((h2_u8_pair((v >> 16) & 0xFFu, v >> 24) - h1056) * s));
        }
    }
};
inline void dec_grid4_h2(uint32_t g, uint32_t signs, sycl::half2 db_h, uint32_t* out2) {
    const sycl::half2 h1024{sycl::half(1024.0f), sycl::half(1024.0f)};
    const uint32_t m0 = uint32_t(i32_from_h2(h2_u8_pair(g & 0xFFu, (g >> 8) & 0xFFu) - h1024));
    const uint32_t m1 = uint32_t(i32_from_h2(h2_u8_pair((g >> 16) & 0xFFu, g >> 24) - h1024));
    const uint32_t s0 = ((signs & 1u) << 15) | (((signs >> 1) & 1u) << 31);
    const uint32_t s1 = (((signs >> 2) & 1u) << 15) | (((signs >> 3) & 1u) << 31);
    out2[0] = uint32_t(i32_from_h2(h2_from_u32(m0 ^ s0) * db_h));
    out2[1] = uint32_t(i32_from_h2(h2_from_u32(m1 ^ s1) * db_h));
}
template <> struct Dec<16> {   // IQ2_XXS: 66-byte blocks, 2-byte aligned, direct L1 grid read (keeps 32 KiB SLM)
    static constexpr int QK = 256, BYTES = 66;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const uint32_t g4 = strata::kernels::dg2_load4_a2(bp + 2 + 8 * j);
        const uint32_t aux = strata::kernels::dg2_load4_a2(bp + 2 + 8 * j + 4);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        const sycl::half2 db_h{sycl::half(db), sycl::half(db)};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hl + k;
            const uint64_t e = iq2xxs_grid[(g4 >> (8 * l)) & 0xFFu];
            const uint32_t signs = uint32_t(strata::kernels::ksigns(int((aux >> (7 * l)) & 127)));
            dec_grid4_h2(uint32_t(e), signs, db_h, out8 + 4 * k);
            dec_grid4_h2(uint32_t(e >> 32), signs >> 4, db_h, out8 + 4 * k + 2);
        }
    }
};
template <> struct Dec<17> {   // IQ2_XS: 74-byte blocks, 2-byte aligned, direct L1 grid read
    static constexpr int QK = 256, BYTES = 74;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const uint32_t e2 = strata::kernels::dg2_load4_a2(bp + 2 + 2 * (4 * j + 2 * hl));
        const uint32_t sc = uint32_t(bp[66 + j]);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        const float db = d * (0.5f + float((sc >> (4 * hl)) & 0xFu)) * 0.25f;
        const sycl::half2 db_h{sycl::half(db), sycl::half(db)};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t e = (e2 >> (16 * k)) & 0xFFFFu;
            const uint64_t g = iq2xs_grid[e & 511u];
            const uint32_t signs = uint32_t(strata::kernels::ksigns(int(e >> 9)));
            dec_grid4_h2(uint32_t(g), signs, db_h, out8 + 4 * k);
            dec_grid4_h2(uint32_t(g >> 32), signs >> 4, db_h, out8 + 4 * k + 2);
        }
    }
};
template <> struct Dec<18> {   // IQ3_XXS: 98-byte blocks, 2-byte aligned, direct L1 grid read
    static constexpr int QK = 256, BYTES = 98;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const uint32_t g4 = strata::kernels::dg2_load4_a2(bp + 2 + 8 * j + 4 * hl);
        const uint32_t aux = strata::kernels::dg2_load4_a2(bp + 2 + 64 + 4 * j);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        const sycl::half2 db_h{sycl::half(db), sycl::half(db)};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t signs = uint32_t(strata::kernels::ksigns(int((aux >> (7 * (2 * hl + k))) & 127)));
            dec_grid4_h2(iq3xxs_grid[(g4 >> (16 * k)) & 0xFFu], signs, db_h, out8 + 4 * k);
            dec_grid4_h2(iq3xxs_grid[(g4 >> (16 * k + 8)) & 0xFFu], signs >> 4, db_h, out8 + 4 * k + 2);
        }
    }
};
template <> struct Dec<21> {   // IQ3_S: 110-byte blocks, 2-byte aligned, direct L1 grid read
    static constexpr int QK = 256, BYTES = 110;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const uint32_t g4 = strata::kernels::dg2_load4_a2(bp + 2 + 8 * j + 4 * hl);
        const uint32_t sg = uint32_t(*reinterpret_cast<const uint16_t*>(bp + 74 + 4 * j + 2 * hl));
        const uint32_t qh = uint32_t(bp[66 + j]);
        const uint32_t sc = uint32_t((bp[106 + (j >> 1)] >> (4 * (j & 1))) & 0xFu);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        const float db = d * float(1 + 2 * sc);
        const sycl::half2 db_h{sycl::half(db), sycl::half(db)};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hl + k;
            const uint32_t e0 = iq3s_grid[((g4 >> (16 * k)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x100u)];
            const uint32_t e1 = iq3s_grid[((g4 >> (16 * k + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u)];
            const uint32_t signs = (sg >> (8 * k)) & 0xFFu;
            dec_grid4_h2(e0, signs, db_h, out8 + 4 * k);
            dec_grid4_h2(e1, signs >> 4, db_h, out8 + 4 * k + 2);
        }
    }
};
template <> struct Dec<22> {   // IQ2_S: 82-byte blocks, 2-byte aligned, direct L1 grid read
    static constexpr int QK = 256, BYTES = 82;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int j, int hl, const uint32_t*, uint32_t* out8) {
        const uint32_t g4 = strata::kernels::dg2_load4_a2(bp + 2 + 4 * j);
        const uint32_t s4 = strata::kernels::dg2_load4_a2(bp + 34 + 4 * j);
        const uint32_t qh = uint32_t(bp[66 + j]);
        const uint32_t sc = uint32_t(bp[74 + j]);
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        const float db = d * (0.5f + float((sc >> (4 * hl)) & 0xFu)) * 0.25f;
        const sycl::half2 db_h{sycl::half(db), sycl::half(db)};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hl + k;
            const uint64_t e = iq2s_grid[((g4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u)];
            const uint32_t signs = (s4 >> (8 * l)) & 0xFFu;
            dec_grid4_h2(uint32_t(e), signs, db_h, out8 + 4 * k);
            dec_grid4_h2(uint32_t(e >> 32), signs >> 4, db_h, out8 + 4 * k + 2);
        }
    }
};
template <> struct Dec<23> {   // IQ4_XS
    static constexpr int QK = 256, BYTES = 136;
    static constexpr bool HAS_TAB = true;
};
template <> struct Dec<8> {   // Q8_0
    static constexpr int QK = 32, BYTES = 34;
    static constexpr bool HAS_TAB = false;
    static void dec16(const uint8_t* bp, int, int hl, const uint32_t*, uint32_t* out8) {
        const float d = float(*reinterpret_cast<const sycl::half*>(bp));
        uint32_t q[4];
        const uint8_t* qp = bp + 2 + 16 * hl;
        if (reinterpret_cast<uintptr_t>(qp) & 2) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(qp - 2);
            uint32_t u[4];
            *reinterpret_cast<xe::u4a*>(u) = *reinterpret_cast<const xe::u4a*>(p);
            const uint32_t tail = uint32_t(*reinterpret_cast<const uint16_t*>(qp + 14));
            q[0] = (u[0] >> 16) | (u[1] << 16);
            q[1] = (u[1] >> 16) | (u[2] << 16);
            q[2] = (u[2] >> 16) | (u[3] << 16);
            q[3] = (u[3] >> 16) | (tail << 16);
        } else {
            *reinterpret_cast<xe::u4a*>(q) = *reinterpret_cast<const xe::u4a*>(qp);
        }
        const sycl::half2 h1152{sycl::half(1152.0f), sycl::half(1152.0f)};
        const sycl::half2 dh{sycl::half(d), sycl::half(d)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t x = q[w] ^ 0x80808080u;
            out8[2 * w]     = uint32_t(i32_from_h2((h2_u8_pair(x & 0xFFu, (x >> 8) & 0xFFu) - h1152) * dh));
            out8[2 * w + 1] = uint32_t(i32_from_h2((h2_u8_pair((x >> 16) & 0xFFu, x >> 24) - h1152) * dh));
        }
    }
};

template <int TYPE, int BM, int BN, int SR, int SC, int DB, int K_TILE, bool Q4_PAIR, bool SWI = false, bool HO = false>
void launch(const uint8_t* w, const int64_t* at, size_t stride, int n, const sycl::half* xh, const int32_t* bounds,
            const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, int w_rows,
            int w_cols, void* stream, Swi sw = Swi{}) {
    using F = Dec<TYPE>;
    constexpr int SGS = SR * SC;
    constexpr int WG_TH = SGS * 8;
    constexpr int TM = BM / (8 * SR);
    constexpr int TN = BN / (8 * SC);
    constexpr int M_TILES = BM / 8;
    constexpr int N_TILES = BN / 8;
    constexpr int KK_ALL = K_TILE / 16;
    constexpr int A_DW = M_TILES * KK_ALL * 64;
    constexpr int B_DW = N_TILES * KK_ALL * 64;
    constexpr size_t TAB_DW = F::HAS_TAB ? 256 : 0;
    constexpr size_t TOTAL_SLM_DW = size_t(DB) * (A_DW + B_DW) + TAB_DW;

    static_assert(!SWI || (SC % 2 == 0), "SWI requires even SC");
    const int chunks = int((max_rows + BM - 1) / BM);
    if (chunks == 0) return;
    const size_t groups = size_t(SWI ? (w_rows / 2) / (BN / 2) : w_rows / BN);
    Q qq = q(stream);
    qq.submit([&](sycl::handler& h) {
        // Single local accessor keeps SLM exact (e.g. Q4_K 128x128 db2 k64 = 65536 B exact, no dummy 4B tail).
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(TOTAL_SLM_DW), h);
        auto body = [=](sycl::nd_item<2> it) {
            auto sg = it.get_sub_group();
            const int sgi = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int tid = int(it.get_local_linear_id());
            const int sg_m = sgi / SC, sg_n = sgi % SC;
            const int e = int(it.get_group(0)) / chunks, chunk = int(it.get_group(0)) % chunks;
            const int64_t r_lo = bounds ? bounds[e] : 0, r_hi = bounds ? bounds[e + 1] : total_rows;
            const int64_t t0 = r_lo + int64_t(chunk) * BM;
            if (t0 >= r_hi) return;
            uint32_t* as_ptr = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* bs_ptr = as_ptr + DB * A_DW;
            uint32_t* tab = bs_ptr + DB * B_DW;
            if constexpr (F::HAS_TAB) {
                for (int i = tid; i < 256; i += WG_TH) tab[i] = strata::kernels::iq4_entry(i);
                sycl::group_barrier(it.get_group());
            }
            const int64_t t1 = sycl::min<int64_t>(r_hi, t0 + BM);
            const int mt_all = int((t1 - t0 + 7) / 8);
            const int n0 = SWI ? 0 : int(it.get_group(1)) * BN;
            const int jb = SWI ? int(it.get_group(1)) * (BN / 2) : 0;
            const uint8_t* we = at ? w + at[e] : w + size_t(e) * stride;
            const size_t row_bytes = size_t(w_cols / F::QK) * F::BYTES;
            auto wrow_ptr = [&](int r, int blk) -> const uint8_t* {
                const int wr = SWI ? (r < BN / 2 ? jb + r : sw.ff + jb + (r - BN / 2)) : (n0 + r);
                return we + size_t(wr) * row_bytes + size_t(blk) * F::BYTES;
            };

            auto load_a = [&](int k0, uint32_t* ap) {
                constexpr int N_U4 = BM * (K_TILE / 8);
                for (int idx = tid; idx < N_U4; idx += WG_TH) {
                    const int r = idx / (K_TILE / 8), seg = idx % (K_TILE / 8);
                    const int64_t gt = sycl::min<int64_t>(t0 + r, t1 - 1);
                    const xe::u4a v = *reinterpret_cast<const xe::u4a*>(
                        reinterpret_cast<const uint32_t*>(xh + size_t(gt) * size_t(w_cols) + k0) + 4 * seg);
                    const int m_tile = r >> 3, ri = r & 7;
                    const int kk = seg >> 1, kp0 = (seg & 1) * 4;
                    const int swz_h = (ri >> 2) ^ ((kp0 >> 2) & 1), rl = ri & 3;
                    uint32_t* tile = ap + (m_tile * KK_ALL + kk) * 64;
                    tile[((kp0 + 0) * 2 + swz_h) * 4 + rl] = v[0];
                    tile[((kp0 + 1) * 2 + swz_h) * 4 + rl] = v[1];
                    tile[((kp0 + 2) * 2 + swz_h) * 4 + rl] = v[2];
                    tile[((kp0 + 3) * 2 + swz_h) * 4 + rl] = v[3];
                }
            };
            auto store_b16 = [&](uint32_t* bp_slm, int kk, int r, const uint32_t* out8) {
                const int nt = r >> 3, ri = r & 7;
                const int flip = (ri >> 2) & 1;
                uint32_t* tile = bp_slm + (kk * N_TILES + nt) * 64;
                *reinterpret_cast<xe::u4a*>(tile + (ri * 2 + (0 ^ flip)) * 4) = *reinterpret_cast<const xe::u4a*>(out8 + 0);
                *reinterpret_cast<xe::u4a*>(tile + (ri * 2 + (1 ^ flip)) * 4) = *reinterpret_cast<const xe::u4a*>(out8 + 4);
            };
            auto load_b = [&](int k0, uint32_t* bp_slm) {
                if constexpr (Q4_PAIR && TYPE == 12 && K_TILE == 64) {
                    const int blk = k0 / 256, p = (k0 % 256) / 64;
                    for (int idx = tid; idx < BN * 2; idx += WG_TH) {
                        const int r = idx >> 1, hl = idx & 1;
                        uint32_t lo8[8], hi8[8];
                        Dec<12>::dec16_pair(wrow_ptr(r, blk), p, hl, lo8, hi8);
                        store_b16(bp_slm, hl,     r, lo8);
                        store_b16(bp_slm, 2 + hl, r, hi8);
                    }
                } else {
#pragma unroll
                    for (int ks = 0; ks < K_TILE; ks += 32) {
                        const int blk = (k0 + ks) / F::QK, j = ((k0 + ks) % F::QK) / 32;
                        const int kk0 = ks / 16;
                        if constexpr (TYPE == 23) {
                            // IQ4_XS split-B: 2 threads/row, each handles 8 code bytes -> 4 low + 4 high dwords
                            for (int idx = tid; idx < BN * 2; idx += WG_TH) {
                                const int r = idx >> 1, hf = idx & 1;
                                const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow_ptr(r, blk));
                                const uint32_t w0 = p[0], sc = p[1];
                                const float d = half_lo(w0);
                                const uint32_t sh = w0 >> 16;
                                const uint32_t sl = (sc >> (8 * (j / 2))) & 0xFFu;
                                const int ls = int(((sl >> (4 * (j % 2))) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4));
                                const float dl = d * float(ls - 32);
                                const sycl::half2 h1152{sycl::half(1152.0f), sycl::half(1152.0f)};
                                const sycl::half2 dl_h{sycl::half(dl), sycl::half(dl)};
                                const uint32_t q0 = p[2 + 4 * j + 2 * hf], q1 = p[2 + 4 * j + 2 * hf + 1];
                                uint32_t l4[4], h4[4];
                                auto dec_w = [&](uint32_t qw, uint32_t* ldst, uint32_t* hdst) {
                                    const uint32_t t0 = tab[qw & 0xFFu], t1 = tab[(qw >> 8) & 0xFFu];
                                    const uint32_t t2 = tab[(qw >> 16) & 0xFFu], t3 = tab[qw >> 24];
                                    ldst[0] = uint32_t(i32_from_h2((h2_u8_pair((t0 ^ 0x80u) & 0xFFu, (t1 ^ 0x80u) & 0xFFu) - h1152) * dl_h));
                                    ldst[1] = uint32_t(i32_from_h2((h2_u8_pair((t2 ^ 0x80u) & 0xFFu, (t3 ^ 0x80u) & 0xFFu) - h1152) * dl_h));
                                    hdst[0] = uint32_t(i32_from_h2((h2_u8_pair(((t0 >> 8) ^ 0x80u) & 0xFFu, ((t1 >> 8) ^ 0x80u) & 0xFFu) - h1152) * dl_h));
                                    hdst[1] = uint32_t(i32_from_h2((h2_u8_pair(((t2 >> 8) ^ 0x80u) & 0xFFu, ((t3 >> 8) ^ 0x80u) & 0xFFu) - h1152) * dl_h));
                                };
                                dec_w(q0, l4, h4);
                                dec_w(q1, l4 + 2, h4 + 2);
                                const int nt = r >> 3, ri = r & 7;
                                const int flip = (ri >> 2) & 1;
                                uint32_t* t_lo = bp_slm + (kk0 * N_TILES + nt) * 64;
                                uint32_t* t_hi = bp_slm + ((kk0 + 1) * N_TILES + nt) * 64;
                                *reinterpret_cast<xe::u4a*>(t_lo + (ri * 2 + (hf ^ flip)) * 4) = *reinterpret_cast<const xe::u4a*>(l4);
                                *reinterpret_cast<xe::u4a*>(t_hi + (ri * 2 + (hf ^ flip)) * 4) = *reinterpret_cast<const xe::u4a*>(h4);
                            }
                        } else {
                            for (int idx = tid; idx < BN * 2; idx += WG_TH) {
                                const int r = idx >> 1, hl = idx & 1;
                                uint32_t out8[8];
                                F::dec16(wrow_ptr(r, blk), j, hl, tab, out8);
                                store_b16(bp_slm, kk0 + hl, r, out8);
                            }
                        }
                    }
                }
            };

            xe::f8v acc[TM][TN];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int nt = 0; nt < TN; ++nt) acc[m][nt] = 0.0f;

            if constexpr (DB == 2) {
                load_a(0, as_ptr);
                load_b(0, bs_ptr);
                sycl::group_barrier(it.get_group());
            }

            const int flip_l = (lane >> 2) & 1;
            int buf = 0;
            for (int k0 = 0; k0 < w_cols; k0 += K_TILE) {
                if constexpr (DB == 1) {
                    load_a(k0, as_ptr);
                    load_b(k0, bs_ptr);
                    sycl::group_barrier(it.get_group());
                } else if (k0 + K_TILE < w_cols) {
                    load_a(k0 + K_TILE, as_ptr + (1 - buf) * A_DW);
                    load_b(k0 + K_TILE, bs_ptr + (1 - buf) * B_DW);
                }
                const uint32_t* cur_a = as_ptr + (DB == 2 ? buf * A_DW : 0);
                const uint32_t* cur_b = bs_ptr + (DB == 2 ? buf * B_DW : 0);

#pragma unroll
                for (int kk = 0; kk < KK_ALL; ++kk) {
                    xe::i8v bv[TN];
#pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        const uint32_t* bt = cur_b + (kk * N_TILES + sg_n * TN + nt) * 64;
                        const xe::u4a b0 = *reinterpret_cast<const xe::u4a*>(bt + (lane * 2 + (0 ^ flip_l)) * 4);
                        const xe::u4a b1 = *reinterpret_cast<const xe::u4a*>(bt + (lane * 2 + (1 ^ flip_l)) * 4);
                        bv[nt] = xe::i8v{int(b0[0]), int(b0[1]), int(b0[2]), int(b0[3]), int(b1[0]), int(b1[1]), int(b1[2]), int(b1[3])};
                    }
#pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        const int mt_id = sg_m * TM + m;
                        if (mt_id >= mt_all) break;
                        const uint32_t* at_t = cur_a + (mt_id * KK_ALL + kk) * 64;
                        const xe::u4a a0 = *reinterpret_cast<const xe::u4a*>(at_t + (lane * 2 + (0 ^ flip_l)) * 4);
                        const xe::u4a a1 = *reinterpret_cast<const xe::u4a*>(at_t + (lane * 2 + (1 ^ flip_l)) * 4);
                        const xe::i8v av{int(a0[0]), int(a0[1]), int(a0[2]), int(a0[3]), int(a1[0]), int(a1[1]), int(a1[2]), int(a1[3])};
#pragma unroll
                        for (int nt = 0; nt < TN; ++nt)
                            acc[m][nt] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, av, bv[nt], acc[m][nt], xe::kFp16AB);
                    }
                }
                sycl::group_barrier(it.get_group());
                buf ^= 1;
            }

            if constexpr (SWI) {
                // Reuse dead SLM (as_ptr) for one m-tile across SR x (BN/2) floats (at most 8 KiB <= >=16 KiB SLM).
                float* lu = reinterpret_cast<float*>(as_ptr);
                const bool upper = sg_n >= SC / 2;
                const int sb = upper ? sg_n - SC / 2 : sg_n;
                const float limit = sw.limit;
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    const int mt_id = sg_m * TM + m;
                    if (upper && mt_id < mt_all) {
#pragma unroll
                        for (int r = 0; r < 8; ++r)
#pragma unroll
                            for (int nt = 0; nt < TN; ++nt)
                                lu[(sg_m * 8 + r) * (BN / 2) + sb * TN * 8 + nt * 8 + lane] = acc[m][nt][r];
                    }
                    sycl::group_barrier(it.get_group());
                    if (!upper && mt_id < mt_all) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int64_t t = t0 + int64_t(mt_id) * 8 + r;
                            if (t >= t1) continue;
                            sycl::half* yh_p = sw.yh + size_t(ids ? ids[t] : t) * size_t(sw.ff) + jb + sb * TN * 8 + lane;
#pragma unroll
                            for (int nt = 0; nt < TN; ++nt) {
                                const float g = sycl::fmin(acc[m][nt][r], limit);
                                const float u = sycl::fmin(sycl::fmax(lu[(sg_m * 8 + r) * (BN / 2) + sb * TN * 8 + nt * 8 + lane], -limit), limit);
                                yh_p[8 * nt] = sycl::half(sycl::clamp(g / (1.0f + sycl::exp(-g)) * u, -65504.0f, 65504.0f));
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            } else {
                const int col0 = n0 + sg_n * TN * 8 + lane;
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    const int mt_id = sg_m * TM + m;
                    if (mt_id >= mt_all) break;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int64_t t = t0 + int64_t(mt_id) * 8 + r;
                        if (t >= t1) continue;
                        const size_t base_o = size_t(ids ? ids[t] : t) * size_t(ld_dst) + col0;
#pragma unroll
                        for (int nt = 0; nt < TN; ++nt) {
                            if constexpr (HO) sw.dh[base_o + 8 * nt] = sycl::half(sycl::clamp(acc[m][nt][r], -65504.0f, 65504.0f));
                            else dst[base_o + 8 * nt] = acc[m][nt][r];
                        }
                    }
                }
            }
        };
        h.parallel_for(sycl::nd_range<2>({size_t(n) * size_t(chunks), groups * SGS * 8}, {1, SGS * 8}),
                       Grf128Sg8<sycl::nd_item<2>, decltype(body)>{body});
    });
    // Arc A750 (ACM-G10, Level Zero 1.18.40734 / NEO 26.44.40734): back-to-back dg2_2d launches on an in_order queue
    // intermittently corrupt the second launch's output (-nan / +/-1e9 in float, +/-65504 in half; 24/98 unguarded,
    // 1/35 with ext_oneapi_submit_barrier(), 0/50 with q.wait()).  Drain the queue after each dg2_2d launch when not
    // recording a command graph (prefill/batch path only; ~20 us vs multi-ms MMQ).
    if (!strata::gpu::sycl_capturing(stream)) qq.q.wait();
    else qq.q.ext_oneapi_submit_barrier();
}

template <int TYPE, bool SWI = false, bool HO = false>
void dispatch(const uint8_t* w, const int64_t* at, size_t stride, int n, const sycl::half* xh, const int32_t* bounds,
              const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, int w_rows,
              int w_cols, void* stream, Swi sw = Swi{}) {
    const int64_t most = bounds ? max_rows : total_rows;
    if (most <= 32) {
        if constexpr (TYPE == 14)
            launch<TYPE, 32, 128, 4, 8, 2, 32, false, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
        else
            launch<TYPE, 32, 128, 2, 8, 2, 32, false, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
    } else if (most <= 64) {
        if constexpr (TYPE == 12)
            launch<TYPE, 64, 128, 4, 8, 1, 64, true, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
        else if constexpr (TYPE == 23)
            launch<TYPE, 64, 128, 4, 8, 2, 32, false, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
        else
            launch<TYPE, 64, 128, 4, 8, 1, 64, false, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
    } else {
        if constexpr (TYPE == 12)
            launch<TYPE, 128, 128, 4, 8, 2, 64, true, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
        else if constexpr (TYPE == 23)
            launch<TYPE, 128, 128, 4, 8, 2, 32, false, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
        else
            launch<TYPE, 128, 128, 4, 8, 1, 64, false, SWI, HO>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream, sw);
    }
}

template <int TYPE> constexpr bool kFast = TYPE == 2 || TYPE == 6 || TYPE == 8 || TYPE == 10 || TYPE == 11 ||
                                            TYPE == 12 || TYPE == 13 || TYPE == 14 || TYPE == 16 || TYPE == 17 ||
                                            TYPE == 18 || TYPE == 20 || TYPE == 21 || TYPE == 22 || TYPE == 23;
inline bool fast_type(int t) {
    return t == 2 || t == 6 || t == 8 || t == 10 || t == 11 || t == 12 || t == 13 || t == 14 ||
           t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23;
}
inline bool cols_ok(int t, int64_t w_cols) {
    const bool qk32 = (t == 2 || t == 6 || t == 8 || t == 20);
    return w_cols > 0 && (qk32 ? w_cols % 64 == 0 : w_cols % 256 == 0);
}
}  // namespace dg2_2d

template <int TYPE>
void mmq_xmx_sg8_fast_or_fb(int sgs, int tok, const uint8_t* w, const int64_t* at, size_t stride, int n,
                            const sycl::half* xh, const int32_t* bounds, const int32_t* ids, int64_t total_rows,
                            int64_t max_rows, float* dst, int64_t ld_dst, int w_rows, int w_cols, void* stream) {
    if constexpr (dg2_2d::kFast<TYPE>) {
        if (w_rows % 128 == 0 && dg2_2d::cols_ok(TYPE, w_cols)) {
            dg2_2d::dispatch<TYPE>(w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream);
            return;
        }
    }
    mmq_xmx_sg8_any<TYPE>(sgs, tok, w, at, stride, n, xh, bounds, ids, total_rows, max_rows, dst, ld_dst, w_rows, w_cols, stream);
}
inline bool xmx_sg8_on(const sycl::device& d = strata::gpu::sycl_queue(nullptr).get_device()) {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_XMX");
        return !(v && v[0] == '0');
    }();
    return env_on && !strata::poly::xe::has_xmx_fp16_n16(d) && strata::poly::xe::has_xmx_fp16_n8(d);
}
inline bool xmx_on(const sycl::device& d) {
    // #775: Alchemist (DG2) lacks SPV_INTEL_2d_block_io / SG16 DPAS; fall back to SG32 integer MMQ automatically.
    static const bool env_on = [] {   // STRATA_SYCL_MMQ_XMX=0: the integer kernel for the experts' products
        const char* v = std::getenv("STRATA_SYCL_MMQ_XMX");
        return !(v && v[0] == '0');
    }();
    return env_on && strata::poly::xe::has_2d_block_io(d);
}
inline bool xmx_on() { return xmx_on(q(nullptr).q.get_device()); }

bool Mmq::fits(int ggml_type, int64_t w_rows, int64_t w_cols) {
    const int be = mmq_block(ggml_type);
    return be && w_rows > 0 && w_cols > 0 && w_cols % be == 0;
}
// the Q8_1 blocks, then the rows as halves for the XMX products (and XMX_PAD rows more that a tile may read)
size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    const int64_t c = (cols + 31) / 32 * 32;
    return xq_halves_at(rows, c) + size_t(rows + XMX_PAD) * size_t(c) * 2;
}
bool Mmq::half_sums(int) { return false; }   // the dots read no block sums: no guard needed
bool Mmq::split_exact(int, int64_t) { return true; }
bool Mmq::reads_by_index(int, int64_t) { return false; }
// The rows swiglu_clamp_i8_rows() writes in quantize()'s place (the engine's fused swiglu) are this build's: halves.
bool Mmq::int8(int ggml_type, int64_t w_cols) { return mmq_block(ggml_type) && w_cols % 32 == 0; }
bool Mmq::nvfp4(int, int64_t) { return false; }
bool Mmq::nvfp4_fast() { return false; }
bool Mmq::swiglu_nvfp4(const float*, void*, int, int, int64_t, float, float, float, const int32_t*, const float*,
                       const float*, void*) { return false; }
bool Mmq::supports_quantize_slice(int, int64_t) { return false; }
void Mmq::quantize_slice(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    throw std::logic_error("SYCL MMQ quantize_slice is not supported");
}

// The rows as halves (the XMX and dense products' input) at xq_halves_at(); the Q8_1 blocks before them are written
// only for the integer kernel, from the halves (q8_1_from_halves), by the product that takes it.
void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (cols % 32) throw std::runtime_error("Mmq::quantize: rows of whole 32-value blocks");
    auto* yh = reinterpret_cast<sycl::half*>(static_cast<uint8_t*>(xq) + xq_halves_at(rows, cols));
    const size_t n8 = size_t(rows) * size_t(cols) / 8;   // 8 values a work-item
    q(stream).parallel_for(sycl::range<1>(n8), [=](sycl::id<1> id) {
        const size_t i = id[0] * 8, r = i / size_t(cols), c = i % size_t(cols);
        const float* xr = x + size_t(ids ? ids[r] : int32_t(r)) * size_t(ld) + c;
        sycl::vec<sycl::half, 8> v;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = sycl::half(sycl::clamp(xr[k], -65504.0f, 65504.0f));   // no inf from a large value
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(yh + i) = v;
    });
}

// swiglu_clamp_rows() with its rows written as Mmq::quantize() writes them (halves, at xq_halves_at()): the same
// floats rounded once, without the floats between the two kernels.  8 values a work-item.
void swiglu_clamp_i8_rows(const float* gate_up, void* xq, int n, int rows, float limit, void* stream, const ExpertScales* scales) {
    if (rows <= 0) return;
    if (n % 8) throw std::runtime_error("swiglu_clamp_i8_rows: rows of whole 8-value groups");
    const ExpertScales es = scales ? *scales : ExpertScales{};
    auto* yh = reinterpret_cast<sycl::half*>(static_cast<uint8_t*>(xq) + xq_halves_at(rows, n));
    const size_t n8 = size_t(rows) * size_t(n) / 8;
    q(stream).parallel_for(sycl::range<1>(n8), [=](sycl::id<1> id) {
        const size_t at = id[0] * 8, r = at / size_t(n), i0 = at % size_t(n);
        const float* row = gate_up + r * 2 * size_t(n);
        float sg = 1.0f, su = 1.0f;
        if (es.gate || es.up) {
            const int e = es.ids ? es.ids[r] : es.e[r];
            sg = es.gate ? es.gate[e] : 1.0f;
            su = es.up ? es.up[e] : 1.0f;
        }
        sycl::vec<sycl::half, 8> v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float g = sycl::fmin(row[i0 + k] * sg, limit);
            const float u = sycl::fmin(sycl::fmax(row[size_t(n) + i0 + k] * su, -limit), limit);
            v[k] = sycl::half(sycl::clamp(g / (1.0f + sycl::exp(-g)) * u, -65504.0f, 65504.0f));
        }
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(yh + at) = v;
    });
}

// the Q8_1 blocks of xq's rows from their halves, for the integer kernel
void q8_1_from_halves(void* xq, int64_t cols, int64_t rows, void* stream) {
    auto* y = static_cast<block_q8_1*>(xq);
    const auto* xh = reinterpret_cast<const sycl::half*>(static_cast<const uint8_t*>(xq) + xq_halves_at(rows, cols));
    const size_t n = size_t(rows) * size_t(cols);
    q(stream).parallel_for(grid(unsigned((n + 255) / 256), 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const size_t i = it.get_global_id(2);
        if (i >= n) return;   // n is a multiple of 32: whole sub-groups
        const float xi = (float) xh[i];
        const float amax = warp_max(sycl::fabs(xi));
        const float sum = warp_sum(xi);
        const float d = strata::kernels::q8_1_finite(amax / 127.0f);
        int8_t qv = 0;
        if (amax != 0.0f) {
            const float rr = sycl::round(xi / d);
            qv = (int8_t) (rr > 127.0f ? 127.0f : rr < -127.0f ? -127.0f : rr);
        }
        y[i / 32].qs[i % 32] = qv;
        if (i % 32 == 0)
            y[i / 32].ds = sycl::half2(sycl::half(strata::kernels::q8_1_finite(d)), sycl::half(strata::kernels::q8_1_finite(sum)));
    });
}

void Mmq::mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst,
              void* stream, const int32_t* from) {
    if (from) throw std::runtime_error("Mmq::mul: rows read by index are not taken on SYCL");
    if (n <= 0 || max_rows <= 0) return;
    const MmqCtx& c = *static_cast<const MmqCtx*>(ctx_);
    const size_t need = size_t(w_rows) * size_t(w_cols);
    static const int dense_env = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_DENSE");
        if (!v || !v[0]) return -1;
        return v[0] == '0' ? 0 : 1;
    }();
    static const bool keep_on = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_F16");
        return !(v && v[0] == '0');
    }();
    // On DG2 (!has_2d_block_io), the cooperative SLM dpas.8x8 MMQ kernel beats dequant->FP16 + oneMKL up to 512 rows
    // (+14..24% warm, +40..72% single-shot on LFM2); at 1024 rows oneMKL amortizes the dequant.
    const int64_t dense_min = (dense_env == 1 || strata::poly::xe::has_2d_block_io(q(stream).q.get_device()))
                                  ? MMQ_DENSE_ROWS : 513;
    const bool dense_on = dense_env != 0 && total_rows >= dense_min;
    sycl::half* kept = (dense_on && keep_on && n == 1 && !bounds && !ids)
                           ? kept_halves(w, ggml_type, w_rows, w_cols, stream) : nullptr;
    if (kept || (dense_on && n == 1 && !bounds && !ids && c.work && c.halves >= need)) {
        // STRATA_SYCL_MMQ_DENSE=0: the integer kernel for these too
        sycl::half* wh = kept ? kept : c.work;
        const auto* xh = reinterpret_cast<const sycl::half*>(static_cast<const uint8_t*>(xq) + xq_halves_at(total_rows, w_cols));
        if (!kept)
            mmq_by_type(ggml_type, [&](auto t) { dequant_halves<t()>(static_cast<const uint8_t*>(w), wh, int(w_rows), int(w_cols), stream); });
        // the dpas kernel where it was faster than oneMKL in the model: 4096 columns at 768 rows of the batch or more (a
        // recurrent layer's output, 2048 x 4096: 612 -> 520 us a 1024-row batch on the Arc B390; at 8192 x 2048 and
        // 4096 x 2048 the two were the same).  STRATA_SYCL_DENSE_DPAS=0: oneMKL for all.
        static const bool dpas_env_on = [] {
            const char* v = std::getenv("STRATA_SYCL_DENSE_DPAS");
            return !(v && v[0] == '0');
        }();
        const bool dpas_on = dpas_env_on && strata::poly::xe::has_2d_block_io(q(stream).q.get_device());
        const bool fits = dpas_on && w_cols % 32 == 0 && ld_dst % 8 == 0 && w_rows <= INT32_MAX && total_rows <= INT32_MAX;
        if (fits && w_cols >= 4096 && total_rows >= 768 && w_rows % 128 == 0) {
            dense_dpas<4, 4, 4, 8>(q(stream).q, wh, xh, dst, ld_dst, int(w_rows), int(w_cols), int(total_rows));
            return;
        }
        using oneapi::mkl::transpose;
        try {
            oneapi::mkl::blas::column_major::gemm(q(stream).q, transpose::trans, transpose::nontrans, w_rows,
                                                                  total_rows, w_cols, 1.0f, wh, w_cols, xh, w_cols, 0.0f, dst, ld_dst);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Mmq::mul (oneMKL): ") + e.what());
        }
        return;
    }
    const auto* xh = reinterpret_cast<const sycl::half*>(static_cast<const uint8_t*>(xq) + xq_halves_at(total_rows, w_cols));
    if (const int sgs = xmx_sgs(w_rows); xmx_on(q(stream).q.get_device()) && sgs && w_cols % 32 == 0) {
        mmq_by_type(ggml_type, [&](auto t) {
            mmq_xmx_any<t()>(sgs, xmx_tok(bounds ? max_rows : total_rows), static_cast<const uint8_t*>(w), static_cast<const int64_t*>(nullptr), stride, n, xh, bounds, ids, total_rows,
                         bounds ? max_rows : total_rows, dst, ld_dst, int(w_rows), int(w_cols), stream);
        });
        return;
    }
    if (const int sgs = xmx_sgs(w_rows); xmx_sg8_on(q(stream).q.get_device()) && sgs && w_cols % 32 == 0) {
        mmq_by_type(ggml_type, [&](auto t) {
            mmq_xmx_sg8_fast_or_fb<t()>(sgs, xmx_tok(bounds ? max_rows : total_rows), static_cast<const uint8_t*>(w), static_cast<const int64_t*>(nullptr), stride, n, xh, bounds, ids, total_rows,
                                        bounds ? max_rows : total_rows, dst, ld_dst, int(w_rows), int(w_cols), stream);
        });
        return;
    }
    q8_1_from_halves(const_cast<void*>(xq), w_cols, total_rows, stream);
    mmq_by_type(ggml_type, [&](auto t) {
        mmq_launch<t()>(static_cast<const uint8_t*>(w), nullptr, stride, n, static_cast<const block_q8_1*>(xq), bounds, ids,
                        total_rows, bounds ? max_rows : total_rows, dst, ld_dst, int(w_rows), int(w_cols), stream);
    });
}

// The K formats a gate_up product takes swiglu into (Qwen4's experts: Q4_K, Q5_K, Q6_K), on mmq_xmx_r with 8 or 16
// sub-groups a work-group: each a gate row block and its up rows.  STRATA_SYCL_MMQ_SWIGLU=0: never.
bool Mmq::swiglu_fits(int ggml_type, int64_t w_rows, int64_t w_cols) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_MMQ_SWIGLU");
        return !(v && v[0] == '0');
    }();
    if (!on) return false;
    if (xmx_sg8_on()) {
        return dg2_2d::fast_type(ggml_type) && dg2_2d::cols_ok(ggml_type, w_cols) && w_rows > 0 && w_rows % 128 == 0;
    }
    const int sgs = xmx_sgs(w_rows);
    return xmx_on() && xmx_reg_on() && k_parts_on() && w_cols % 256 == 0 && w_rows % 2 == 0 && sgs >= 8 &&
           (w_rows / 2) % (8 * sgs) == 0 && (ggml_type == 12 || ggml_type == 13 || ggml_type == 14);
}

void Mmq::mul_swiglu(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                     const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, void* xq_out,
                     int64_t out_rows, float limit, void* stream) {
    if (!swiglu_fits(ggml_type, w_rows, w_cols)) throw std::runtime_error("Mmq::mul_swiglu: not for this matrix");
    if (n <= 0 || max_rows <= 0) return;
    const auto* xh = reinterpret_cast<const sycl::half*>(static_cast<const uint8_t*>(xq) + xq_halves_at(total_rows, w_cols));
    const int64_t ff = w_rows / 2;
    Swi sw;
    sw.yh = reinterpret_cast<sycl::half*>(static_cast<uint8_t*>(xq_out) + xq_halves_at(out_rows, ff));
    sw.ff = int(ff);
    sw.limit = limit;
    const int64_t most = bounds ? max_rows : total_rows;
    if (xmx_sg8_on()) {
        const auto* wp = static_cast<const uint8_t*>(w);
        const int64_t* at = nullptr;
        float* none = nullptr;
        switch (ggml_type) {
        case 2:  dg2_2d::dispatch<2,  true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 6:  dg2_2d::dispatch<6,  true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 8:  dg2_2d::dispatch<8,  true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 10: dg2_2d::dispatch<10, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 11: dg2_2d::dispatch<11, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 12: dg2_2d::dispatch<12, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 13: dg2_2d::dispatch<13, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 14: dg2_2d::dispatch<14, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 16: dg2_2d::dispatch<16, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 17: dg2_2d::dispatch<17, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 18: dg2_2d::dispatch<18, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 20: dg2_2d::dispatch<20, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 21: dg2_2d::dispatch<21, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 22: dg2_2d::dispatch<22, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        case 23: dg2_2d::dispatch<23, true, false>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, 0, int(w_rows), int(w_cols), stream, sw); break;
        default: throw std::runtime_error("Mmq::mul_swiglu: unsupported DG2 type");
        }
        return;
    }
    const int sgs = xmx_sgs(w_rows), tok = xmx_tok(most);
    auto go = [&](auto t) {
        constexpr int T = decltype(t)::value;
        if constexpr (T == 12 || T == 13 || T == 14) {
            const auto* wp = static_cast<const uint8_t*>(w);
            const int64_t* at = nullptr;
            float* none = nullptr;
            if (sgs == 16) mmq_xmx_swi<T, 16>(tok, wp, at, stride, n, xh, bounds, ids, total_rows, most, none, int64_t(0), int(w_rows), int(w_cols), stream, sw);
            else mmq_xmx_swi<T, 8>(tok, wp, at, stride, n, xh, bounds, ids, total_rows, most, none, int64_t(0), int(w_rows), int(w_cols), stream, sw);
        }
    };
    if (ggml_type == 12) go(std::integral_constant<int, 12>{});
    else if (ggml_type == 13) go(std::integral_constant<int, 13>{});
    else go(std::integral_constant<int, 14>{});
}

// The K formats mul_half() takes (Qwen4's experts' down: Q4_K, Q5_K, Q6_K), on mmq_xmx_r.  A change of bits (each sum
// rounded to a half), so only with STRATA_SYCL_MOE_HALF=1.
bool Mmq::half_fits(int ggml_type, int64_t w_rows, int64_t w_cols) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_MOE_HALF");
        return v && v[0] == '1';
    }();
    if (!on) return false;
    if (xmx_sg8_on()) {
        return dg2_2d::fast_type(ggml_type) && dg2_2d::cols_ok(ggml_type, w_cols) && w_rows > 0 && w_rows % 128 == 0;
    }
    return xmx_on() && xmx_reg_on() && k_parts_on() && w_cols % 256 == 0 && xmx_sgs(w_rows) != 0 &&
           (ggml_type == 12 || ggml_type == 13 || ggml_type == 14);
}

void Mmq::mul_half(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                   const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, void* dst_halves,
                   int64_t ld_dst, void* stream) {
    if (!half_fits(ggml_type, w_rows, w_cols)) throw std::runtime_error("Mmq::mul_half: not for this matrix");
    if (n <= 0 || max_rows <= 0) return;
    const auto* xh = reinterpret_cast<const sycl::half*>(static_cast<const uint8_t*>(xq) + xq_halves_at(total_rows, w_cols));
    Swi sw;
    sw.dh = static_cast<sycl::half*>(dst_halves);
    const int64_t most = bounds ? max_rows : total_rows;
    if (xmx_sg8_on()) {
        const auto* wp = static_cast<const uint8_t*>(w);
        const int64_t* at = nullptr;
        float* none = nullptr;
        switch (ggml_type) {
        case 2:  dg2_2d::dispatch<2,  false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 6:  dg2_2d::dispatch<6,  false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 8:  dg2_2d::dispatch<8,  false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 10: dg2_2d::dispatch<10, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 11: dg2_2d::dispatch<11, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 12: dg2_2d::dispatch<12, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 13: dg2_2d::dispatch<13, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 14: dg2_2d::dispatch<14, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 16: dg2_2d::dispatch<16, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 17: dg2_2d::dispatch<17, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 18: dg2_2d::dispatch<18, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 20: dg2_2d::dispatch<20, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 21: dg2_2d::dispatch<21, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 22: dg2_2d::dispatch<22, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        case 23: dg2_2d::dispatch<23, false, true>(wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw); break;
        default: throw std::runtime_error("Mmq::mul_half: unsupported DG2 type");
        }
        return;
    }
    const int sgs = xmx_sgs(w_rows), tok = xmx_tok(most);
    auto go = [&](auto t) {
        constexpr int T = decltype(t)::value;
        const auto* wp = static_cast<const uint8_t*>(w);
        const int64_t* at = nullptr;
        float* none = nullptr;
        if (sgs == 16) mmq_xmx_ho<T, 16>(tok, wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw);
        else if (sgs == 8) mmq_xmx_ho<T, 8>(tok, wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw);
        else mmq_xmx_ho<T, 4>(tok, wp, at, stride, n, xh, bounds, ids, total_rows, most, none, ld_dst, int(w_rows), int(w_cols), stream, sw);
    };
    if (ggml_type == 12) go(std::integral_constant<int, 12>{});
    else if (ggml_type == 13) go(std::integral_constant<int, 13>{});
    else go(std::integral_constant<int, 14>{});
}

void Mmq::mul_at(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                 const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst,
                 void* stream, const int32_t* from) {
    if (from) throw std::runtime_error("Mmq::mul_at: rows read by index are not taken on SYCL");
    if (n <= 0 || max_rows <= 0) return;
    const auto* xh = reinterpret_cast<const sycl::half*>(static_cast<const uint8_t*>(xq) + xq_halves_at(total_rows, w_cols));
    if (const int sgs = xmx_sgs(w_rows); xmx_on(q(stream).q.get_device()) && sgs && w_cols % 32 == 0) {
        mmq_by_type(ggml_type, [&](auto t) {
            mmq_xmx_any<t()>(sgs, xmx_tok(bounds ? max_rows : total_rows), static_cast<const uint8_t*>(w), static_cast<const int64_t*>(at), 0, n, xh, bounds, ids, total_rows,
                         bounds ? max_rows : total_rows, dst, ld_dst, int(w_rows), int(w_cols), stream);
        });
        return;
    }
    if (const int sgs = xmx_sgs(w_rows); xmx_sg8_on(q(stream).q.get_device()) && sgs && w_cols % 32 == 0) {
        mmq_by_type(ggml_type, [&](auto t) {
            mmq_xmx_sg8_fast_or_fb<t()>(sgs, xmx_tok(bounds ? max_rows : total_rows), static_cast<const uint8_t*>(w), static_cast<const int64_t*>(at), 0, n, xh, bounds, ids, total_rows,
                                        bounds ? max_rows : total_rows, dst, ld_dst, int(w_rows), int(w_cols), stream);
        });
        return;
    }
    q8_1_from_halves(const_cast<void*>(xq), w_cols, total_rows, stream);
    mmq_by_type(ggml_type, [&](auto t) {
        mmq_launch<t()>(static_cast<const uint8_t*>(w), at, 0, n, static_cast<const block_q8_1*>(xq), bounds, ids, total_rows,
                        bounds ? max_rows : total_rows, dst, ld_dst, int(w_rows), int(w_cols), stream);
    });
}

bool Mmq::mul_scatter(const void*, int, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*,
                      const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t*) const {
    return false;
}

bool Mmq::mul_at_scatter(const void*, const int64_t*, int, int64_t, int64_t, int, const void*, const int32_t*,
                         const int32_t*, const float*, int64_t, int64_t, float*, int64_t, void*,
                         const int32_t*) const {
    return false;
}

// the dense path's halves: the matrix and the rows (none for the experts' products, which go by ids)
Mmq::Work Mmq::work(int ggml_type, int64_t w_rows, int64_t w_cols, int64_t rows, bool by_ids, int64_t) {
    Work wk;
    if (!by_ids && rows >= MMQ_DENSE_ROWS && mmq_block(ggml_type)) wk.halves = size_t(w_rows) * size_t(w_cols);
    return wk;
}
void Mmq::give(float*, size_t, void* dq, size_t halves, void*) {
    auto& c = *static_cast<MmqCtx*>(ctx_);
    c.work = static_cast<sycl::half*>(dq);
    c.halves = dq ? halves : 0;
}

}  // namespace strata::poly
