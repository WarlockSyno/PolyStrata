// engine/sycl/poly_tests/qsa_score_test.cpp - q4_qsa_score() of a prompt batch: the batched kernel (a sub-group a block
// and 8 tokens, warp_sums<32>()) gives the bits of a sub-group a block and token (STRATA_SYCL_Q4_IDX_BATCH=0), for
// Qwen4's indexer (4 heads of 128), at batch sizes that fill 8 tokens or not, before and after the blocks run out.
// Prints each kernel's time over 8,192 blocks (a 32K prompt's last batch) for 1,024 tokens and for a verify window's
// 8, 5 and 2 (q4_qsa_score() takes the 8-token kernel from 8 rows).
#include "poly/qwen4_kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly {
void q4_qsa_score_batch_force(int v);
void q4_qsa_score_xmx_force(int v);
}

static uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return u;
}

int main() {
    using namespace strata::poly;
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    constexpr int heads = 4, dim = 128, block = 4, max_blocks = 8192, max_rows = 1024;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq(size_t(max_rows) * heads * dim), hp(size_t(max_blocks) * dim);
    for (auto& v : hq) v = nd(rng);
    for (auto& v : hp) v = nd(rng);
    hq[5] = -0.0f;   // signed zeros, as well
    auto* dq = sycl::malloc_device<float>(hq.size(), q);
    auto* dp = sycl::malloc_device<float>(hp.size(), q);
    auto* ds = sycl::malloc_device<float>(size_t(max_rows) * max_blocks, q);
    q.memcpy(dq, hq.data(), hq.size() * 4);
    q.memcpy(dp, hp.data(), hp.size() * 4).wait();
    std::vector<float> s0(size_t(max_rows) * max_blocks), s1(s0.size());
    auto run = [&](int batch, int rows, int64_t pos, std::vector<float>& out) {
        q4_qsa_score_batch_force(batch);
        q.fill(ds, 7.0f, out.size()).wait();
        q4_qsa_score(dq, dp, ds, max_blocks, max_blocks, heads, dim, block, pos, rows, nullptr, nullptr);
        q.wait();
        q.memcpy(out.data(), ds, out.size() * 4).wait();
    };
    int bad = 0, cases = 0;
    for (int rows : {1024, 1000, 37, 2})
        for (int64_t pos : {int64_t(0), int64_t(4000), int64_t(31743)}) {
            run(0, rows, pos, s0);
            run(1, rows, pos, s1);
            ++cases;
            if (std::memcmp(s0.data(), s1.data(), s0.size() * 4) != 0) {
                ++bad;
                size_t i = 0;
                while (std::memcmp(&s0[i], &s1[i], 4) == 0) ++i;
                std::printf("DIFFER rows=%d pos=%lld at row %zu block %zu: %.9g vs %.9g\n", rows, (long long) pos,
                            i / max_blocks, i % max_blocks, s0[i], s1[i]);
            }
        }
    for (int rows : {max_rows, 8, 5, 2})
        for (int batch : {0, 1, 0, 1}) {
            q4_qsa_score_batch_force(batch);
            std::vector<double> t;
            const int calls = rows == max_rows ? 10 : 200;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < calls; ++i)
                    q4_qsa_score(dq, dp, ds, max_blocks, max_blocks, heads, dim, block, 31743, rows, nullptr, nullptr);
                q.wait();
                t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                            calls);
            }
            std::sort(t.begin() + 1, t.end());
            std::printf("%s: %.1f us a call (%d tokens, 8,192 blocks)\n", batch ? "batched" : "a block and token", t[3],
                        rows);
        }
    q4_qsa_score_batch_force(-1);
    std::printf("%d of %d cases differ\n", bad, cases);

    // XMX path parity vs exact FP32 reference across edge shapes, padding, causal masking, poisoned pool rows,
    // device `at`, large magnitude (> FP16 max 65504), and Recall@512.
    {
        struct XmxCase {
            const char* name;
            int rows;
            int mb;
            int stride;
            int64_t pos;
            int blk;
            bool use_at;
            float mag;
        };
        const XmxCase xcases[] = {
            {"r1_b31_pos0",        1,    31,    40,     0,  4, false, 1.0f},
            {"r2_b64_pos0",        2,    64,    72,     0,  4, false, 1.0f},
            {"r31_b137_pad",      31,   137,   144,   540,  4, false, 1.0f},
            {"r32_b67_allmask",   32,    67,    80,     0, 40, false, 1.0f},
            {"r33_b259_at",       33,   259,   272,   510,  4, true,  1.0f},
            {"r37_b197_pad",      37,   197,   208,   600,  4, false, 1.0f},
            {"r63_b517_at",       63,   517,   528,   600,  4, true,  1.0f},
            {"r64_b512_pos2047",  64,   512,   520,  2047,  4, false, 1.0f},
            {"r65_b1031_at",      65,  1031,  1040,  3500,  4, true,  1.0f},
            {"r129_b2051_pad",   129,  2051,  2064,  7000,  4, false, 1.0f},
            {"r1000_b2048_8k",  1000,  2048,  2056,  7191,  4, false, 1.0f},
            {"r64_b256_huge1e5",  64,   256,   264,   900,  4, false, 1.0e5f},
        };
        const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
        const uint32_t pad_bits = f32_bits(777.0f);
        auto* d_at = sycl::malloc_device<long long>(1, q);
        for (const XmxCase& tc : xcases) {
            std::vector<float> qv(size_t(tc.rows) * heads * dim), pv(size_t(tc.mb) * dim);
            for (auto& v : qv) v = nd(rng) * tc.mag;
            const int64_t nv_max = (tc.pos + tc.rows) / tc.blk;
            for (int b = 0; b < tc.mb; ++b)
                for (int d = 0; d < dim; ++d)
                    pv[size_t(b) * dim + d] = (b >= nv_max) ? std::numeric_limits<float>::quiet_NaN() : nd(rng) * tc.mag;
            const size_t sc_n = size_t(tc.rows) * tc.stride;
            auto* dqv = sycl::malloc_device<float>(qv.size(), q);
            auto* dpv = sycl::malloc_device<float>(pv.size(), q);
            auto* dsr = sycl::malloc_device<float>(sc_n, q);
            auto* dsx = sycl::malloc_device<float>(sc_n, q);
            q.memcpy(dqv, qv.data(), qv.size() * 4);
            q.memcpy(dpv, pv.data(), pv.size() * 4);
            const long long p_val = tc.pos;
            q.memcpy(d_at, &p_val, sizeof(long long));
            q.fill(dsr, 777.0f, sc_n);
            q.fill(dsx, 777.0f, sc_n).wait();
            const long long* at_p = tc.use_at ? d_at : nullptr;
            const int64_t call_pos = tc.use_at ? 0 : tc.pos;
            q4_qsa_score_batch_force(0);
            q4_qsa_score_xmx_force(0);
            q4_qsa_score(dqv, dpv, dsr, tc.stride, tc.mb, heads, dim, tc.blk, call_pos, tc.rows, nullptr, at_p);
            q4_qsa_score_batch_force(-1);
            q4_qsa_score_xmx_force(1);
            q4_qsa_score(dqv, dpv, dsx, tc.stride, tc.mb, heads, dim, tc.blk, call_pos, tc.rows, nullptr, at_p);
            q.wait();
            std::vector<float> ref(sc_n), got(sc_n);
            q.memcpy(ref.data(), dsr, sc_n * 4);
            q.memcpy(got.data(), dsx, sc_n * 4).wait();

            int pad_mm = 0, causal_mm = 0;
            float max_err = 0.0f, max_mag = 0.0f;
            double rec_sum = 0.0;
            for (int t = 0; t < tc.rows; ++t) {
                const int64_t nv = (tc.pos + t + 1) / tc.blk;
                for (int b = 0; b < tc.stride; ++b) {
                    const size_t i = size_t(t) * tc.stride + b;
                    if (b >= tc.mb) {
                        if (f32_bits(got[i]) != pad_bits) ++pad_mm;
                    } else if (b >= nv) {
                        if (f32_bits(got[i]) != neg_inf_bits) ++causal_mm;
                    } else if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
                        ++causal_mm;
                    } else {
                        max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
                        max_mag = std::max(max_mag, std::fabs(ref[i]));
                    }
                }
                const int K = 512;
                if (nv > K && tc.mb > K) {
                    const int n_ok = int(std::min<int64_t>(nv, tc.mb));
                    std::vector<int> ir(n_ok), ig(n_ok);
                    for (int b = 0; b < n_ok; ++b) { ir[b] = b; ig[b] = b; }
                    std::partial_sort(ir.begin(), ir.begin() + K, ir.end(),
                                      [&](int a, int b) { return ref[size_t(t) * tc.stride + a] > ref[size_t(t) * tc.stride + b]; });
                    std::partial_sort(ig.begin(), ig.begin() + K, ig.end(),
                                      [&](int a, int b) { return got[size_t(t) * tc.stride + a] > got[size_t(t) * tc.stride + b]; });
                    std::vector<uint8_t> mk(n_ok, 0);
                    for (int j = 0; j < K; ++j) mk[ir[j]] = 1;
                    int hit = 0;
                    for (int j = 0; j < K; ++j) hit += mk[ig[j]];
                    rec_sum += double(hit) / K;
                } else {
                    rec_sum += 1.0;
                }
            }
            const float rel_err = max_mag > 0.0f ? max_err / max_mag : max_err;
            const double rec = 100.0 * rec_sum / tc.rows;
            const bool ok = (pad_mm == 0 && causal_mm == 0 && rel_err < 1e-4f && rec >= 99.9);
            std::printf("xmx %-18s: pad=%d causal=%d err=%.2e rel=%.2e R@512=%.4f%% %s\n",
                        tc.name, pad_mm, causal_mm, max_err, rel_err, rec, ok ? "ok" : "FAIL");
            if (!ok) ++bad;
            sycl::free(dqv, q); sycl::free(dpv, q); sycl::free(dsr, q); sycl::free(dsx, q);
        }
        sycl::free(d_at, q);
        q4_qsa_score_batch_force(-1);
        q4_qsa_score_xmx_force(-1);

        // Microbenchmark across L = 2K, 8K, 32K, 64K (rows = 1024)
        constexpr int max_b_64k = 65536 / block;
        std::vector<float> hp64(size_t(max_b_64k) * dim);
        for (auto& v : hp64) v = nd(rng);
        auto* dp64 = sycl::malloc_device<float>(hp64.size(), q);
        auto* ds64 = sycl::malloc_device<float>(size_t(max_rows) * max_b_64k, q);
        q.memcpy(dp64, hp64.data(), hp64.size() * 4).wait();
        for (int L : {2048, 8192, 32768, 65536}) {
            const int mb = L / block;
            const int64_t pos = L - max_rows - 1;
            const int calls = L >= 32768 ? 10 : 20;
            double us[2]{};
            for (int mode = 0; mode < 2; ++mode) {
                q4_qsa_score_batch_force(mode == 0 ? 0 : -1);
                q4_qsa_score_xmx_force(mode);
                for (int w = 0; w < 2; ++w)
                    q4_qsa_score(dq, dp64, ds64, mb, mb, heads, dim, block, pos, max_rows, nullptr, nullptr);
                q.wait();
                std::vector<double> t;
                for (int rep = 0; rep < 5; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < calls; ++i)
                        q4_qsa_score(dq, dp64, ds64, mb, mb, heads, dim, block, pos, max_rows, nullptr, nullptr);
                    q.wait();
                    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / calls);
                }
                std::sort(t.begin(), t.end());
                us[mode] = t[2];
            }
            std::printf("L=%5d (%5d blk, 1024 tok): fp32=%.1f us  xmx=%.1f us  (%.2fx)\n",
                        L, mb, us[0], us[1], us[0] / us[1]);
        }
        q4_qsa_score_batch_force(-1);
        q4_qsa_score_xmx_force(-1);
        sycl::free(dp64, q);
        sycl::free(ds64, q);
    }

    sycl::free(dq, q); sycl::free(dp, q); sycl::free(ds, q);
    return bad ? 1 : 0;
}
