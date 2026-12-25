// engine/sycl/poly_tests/gdn_sig_test.cpp - Qwen4's gdn_step_sigmoid() at its shape (heads of 128, 32 value heads, 16
// key heads): the token-by-token update with several columns a sub-group (state_reg_cols, STRATA_SYCL_Q4_GDN_COLS=2,
// 4 or 8, and four by warp_sums<4>(), STRATA_SYCL_Q4_GDN_RS) against one column a sub-group (state_reg), bit for bit: the outputs and the state after 1, 7, 200 and 1,024
// tokens of random inputs.  GDN_SIG_BENCH=1 also times state_reg and four columns at 1,024 and 4,096 tokens.  Needs
// the GPU.
#include "strata/poly/kernels.hpp"
#include "poly/qwen4_kernels.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly { void q4_gdn_cols_force(int v); void q4_gdn_rs_force(int v); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 128, n_head = 32, k_heads = 16;
    const float eps = 1e-6f;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    int fails = 0;
    struct In { std::vector<float> qkv, alpha, beta, dt, a, st, z, on; };
    auto make = [&](int rows, unsigned seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        In in{std::vector<float>(rn * rows), std::vector<float>(size_t(rows) * n_head), std::vector<float>(size_t(rows) * n_head),
              std::vector<float>(n_head), std::vector<float>(n_head), std::vector<float>(size_t(n_head) * dim * dim),
              std::vector<float>(d_inner * rows), std::vector<float>(dim)};
        for (auto& v : in.qkv) v = nd(rng);
        for (auto& v : in.alpha) v = nd(rng);
        for (auto& v : in.beta) v = nd(rng);
        for (auto& v : in.dt) v = ud(rng) * 2 - 1;
        for (auto& v : in.a) v = -(0.2f + ud(rng));
        for (auto& v : in.st) v = nd(rng) * 0.05f;
        for (auto& v : in.z) v = nd(rng);
        for (auto& v : in.on) v = 0.5f + ud(rng);
        return in;
    };
    auto up = [&](const std::vector<float>& v) {
        float* d = sycl::malloc_device<float>(v.size(), q);
        q.memcpy(d, v.data(), v.size() * 4).wait();
        return d;
    };
    // one gdn_step_sigmoid() with `cols` (0 = state_reg) on fresh copies of `in`: the outputs, then the state
    // cols 2, 4 or 8 (0 = state_reg); cols 104: four columns with warp_sums<4>() (q4_gdn_rs_force)
    auto run = [&](const In& in, int rows, int cols) {
        strata::poly::q4_gdn_rs_force(cols == 104 ? 1 : 0);
        strata::poly::q4_gdn_cols_force(cols == 104 ? 4 : cols);
        float *dq = up(in.qkv), *da = up(in.alpha), *db = up(in.beta), *ddt = up(in.dt), *dA = up(in.a), *ds = up(in.st),
              *dz = up(in.z), *don = up(in.on);
        float* dout = sycl::malloc_device<float>(d_inner * rows, q);
        strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
        std::vector<float> r(d_inner * rows + in.st.size());
        q.memcpy(r.data(), dout, d_inner * rows * 4).wait();
        q.memcpy(r.data() + d_inner * rows, ds, in.st.size() * 4).wait();
        for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
        return r;
    };
    for (int rows : {1, 7, 200, 1024}) {
        const In in = make(rows, 5 + rows);
        const std::vector<float> ref = run(in, rows, 0);
        for (int cols : {2, 4, 8, 104}) {
            const std::vector<float> got = run(in, rows, cols);
            size_t diff = 0;
            for (size_t i = 0; i < ref.size(); ++i) diff += std::memcmp(&ref[i], &got[i], 4) != 0;
            std::printf("rows %4d, %d columns a sub-group (104: 4 by warp_sums): %zu of %zu floats differ from state_reg %s\n", rows, cols, diff,
                        ref.size(), diff ? "FAIL" : "ok");
            fails += diff != 0;
        }
    }
    if (std::getenv("GDN_SIG_BENCH")) {
        for (int rows : {1024, 4096}) {
            const In in = make(rows, 11);
            float *dq = up(in.qkv), *da = up(in.alpha), *db = up(in.beta), *ddt = up(in.dt), *dA = up(in.a),
                  *ds = up(in.st), *dz = up(in.z), *don = up(in.on);
            float* dout = sycl::malloc_device<float>(d_inner * rows, q);
            for (int cols : {0, 4, 104, 4, 104}) {
                strata::poly::q4_gdn_rs_force(cols == 104 ? 1 : 0);
                strata::poly::q4_gdn_cols_force(cols == 104 ? 4 : cols);
                for (int w = 0; w < 2; ++w)
                    strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
                q.wait();
                const int reps = 5;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i)
                    strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
                q.wait();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
                std::printf("gdn_sig bench: %d rows, %d columns a sub-group: %.3f ms a call\n", rows, cols, ms);
            }
            for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
        }
    }
    // --- Task 7: q4_gdn_decode_fused_seqs vs sequential q4_gdn_decode_fused (exact bits) ---
    for (bool use_xq : {false, true})
        for (bool use_snap : {false, true}) {
            std::mt19937 rng(909 + (use_xq ? 10 : 0) + (use_snap ? 1 : 0));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::uniform_real_distribution<float> ud(0.0f, 1.0f);
            const int s_dim = 128, v_heads = 32, k_heads = 16;
            const int conv_heads = 2 * k_heads + v_heads;
            const int conv_dim = conv_heads * s_dim, di = v_heads * s_dim;
            const size_t qg_stride = size_t(conv_dim + di), past_n = size_t(conv_dim) * 3;
            const size_t st_n = size_t(v_heads) * s_dim * s_dim, xq_row_bytes = size_t(di / 32) * 36;
            const int s_rows[] = {1, 2, 4};
            const int n_seq = 3, tot_rows = 7;

            std::vector<float> hqg(size_t(tot_rows) * qg_stride), hba(size_t(tot_rows) * 2 * v_heads),
                hcw(size_t(conv_dim) * 4), hdt(v_heads), ha(v_heads), hon(s_dim);
            for (auto& v : hqg) v = nd(rng);
            for (auto& v : hba) v = nd(rng);
            for (auto& v : hcw) v = nd(rng) * 0.5f;
            for (auto& v : hdt) v = ud(rng) * 2 - 1;
            for (auto& v : ha) v = -(0.2f + ud(rng));
            for (auto& v : hon) v = 0.5f + ud(rng);
            auto upf = [&](const std::vector<float>& v) {
                float* d = sycl::malloc_device<float>(v.size(), q);
                q.memcpy(d, v.data(), v.size() * 4).wait();
                return d;
            };
            float *dqg = upf(hqg), *dba = upf(hba), *dcw = upf(hcw), *ddt = upf(hdt), *da = upf(ha), *don = upf(hon);
            float *dqkv_tmp = sycl::malloc_device<float>(size_t(tot_rows) * conv_dim, q),
                  *dalp_tmp = sycl::malloc_device<float>(size_t(tot_rows) * v_heads, q),
                  *dbet_tmp = sycl::malloc_device<float>(size_t(tot_rows) * v_heads, q),
                  *dout_ref = sycl::malloc_device<float>(size_t(tot_rows) * di, q),
                  *dout_seq = sycl::malloc_device<float>(size_t(tot_rows) * di, q);
            uint8_t *dxq_ref = use_xq ? sycl::malloc_device<uint8_t>(size_t(tot_rows) * xq_row_bytes, q) : nullptr;
            uint8_t *dxq_seq = use_xq ? sycl::malloc_device<uint8_t>(size_t(tot_rows) * xq_row_bytes, q) : nullptr;
            strata::poly::SeqStates sc{}, sg{};
            sc.n = sg.n = n_seq;
            sc.snap_fmt = sg.snap_fmt = 0;
            std::vector<float*> dp_r(n_seq), ds_r(n_seq), dp_s(n_seq), ds_s(n_seq);
            std::vector<float*> dnp_r(n_seq, nullptr), dns_r(n_seq, nullptr), dnp_s(n_seq, nullptr), dns_s(n_seq, nullptr);
            int f0 = 0;
            for (int s = 0; s < n_seq; ++s) {
                std::vector<float> p0(past_n), st0(st_n);
                for (auto& v : p0) v = nd(rng) * 0.5f;
                for (auto& v : st0) v = nd(rng) * 0.05f;
                dp_r[s] = upf(p0); dp_s[s] = upf(p0);
                ds_r[s] = upf(st0); ds_s[s] = upf(st0);
                if (use_snap && s != 1) {
                    dnp_r[s] = sycl::malloc_device<float>(past_n, q);
                    dnp_s[s] = sycl::malloc_device<float>(past_n, q);
                    dns_r[s] = sycl::malloc_device<float>(st_n, q);
                    dns_s[s] = sycl::malloc_device<float>(st_n, q);
                }
                sc.first[s] = sg.first[s] = f0;
                sc.rows[s] = sg.rows[s] = s_rows[s];
                sc.state[s] = dp_s[s]; sc.snap[s] = dnp_s[s];
                sg.state[s] = ds_s[s]; sg.snap[s] = dns_s[s];
                strata::poly::q4_gdn_decode_fused(
                    dqg + size_t(f0) * qg_stride, dba + size_t(f0) * 2 * v_heads, dcw, dp_r[s],
                    dqkv_tmp + size_t(f0) * conv_dim, dalp_tmp + size_t(f0) * v_heads, dbet_tmp + size_t(f0) * v_heads,
                    ddt, da, ds_r[s], don, dout_ref + size_t(f0) * di,
                    use_xq ? dxq_ref + size_t(f0) * xq_row_bytes : nullptr,
                    s_dim, v_heads, k_heads, s_rows[s], eps, nullptr,
                    dnp_r[s], dns_r[s], 0, dnp_r[s] ? 1u : 0u, 0, nullptr);
                f0 += s_rows[s];
            }
            strata::poly::q4_gdn_decode_fused_seqs(
                dqg, dba, dcw, sc, dqkv_tmp, dalp_tmp, dbet_tmp, ddt, da, sg, don, dout_seq, dxq_seq,
                s_dim, v_heads, k_heads, tot_rows, eps, nullptr);
            std::vector<float> oref(size_t(tot_rows) * di), oseq(oref.size());
            q.memcpy(oref.data(), dout_ref, oref.size() * 4).wait();
            q.memcpy(oseq.data(), dout_seq, oseq.size() * 4).wait();
            size_t diff_o = 0, diff_xq = 0, diff_p = 0, diff_s = 0, diff_np = 0, diff_ns = 0;
            for (size_t i = 0; i < oref.size(); ++i) diff_o += std::memcmp(&oref[i], &oseq[i], 4) != 0;
            if (use_xq) {
                std::vector<uint8_t> xr(size_t(tot_rows) * xq_row_bytes), xs(xr.size());
                q.memcpy(xr.data(), dxq_ref, xr.size()).wait();
                q.memcpy(xs.data(), dxq_seq, xs.size()).wait();
                for (size_t i = 0; i < xr.size(); ++i) diff_xq += xr[i] != xs[i];
            }
            for (int s = 0; s < n_seq; ++s) {
                std::vector<float> pr(past_n), ps(past_n), sr(st_n), ss(st_n);
                q.memcpy(pr.data(), dp_r[s], past_n * 4).wait();
                q.memcpy(ps.data(), dp_s[s], past_n * 4).wait();
                q.memcpy(sr.data(), ds_r[s], st_n * 4).wait();
                q.memcpy(ss.data(), ds_s[s], st_n * 4).wait();
                for (size_t i = 0; i < past_n; ++i) diff_p += std::memcmp(&pr[i], &ps[i], 4) != 0;
                for (size_t i = 0; i < st_n; ++i) diff_s += std::memcmp(&sr[i], &ss[i], 4) != 0;
                if (dnp_r[s]) {
                    q.memcpy(pr.data(), dnp_r[s], past_n * 4).wait();
                    q.memcpy(ps.data(), dnp_s[s], past_n * 4).wait();
                    q.memcpy(sr.data(), dns_r[s], st_n * 4).wait();
                    q.memcpy(ss.data(), dns_s[s], st_n * 4).wait();
                    for (size_t i = 0; i < past_n; ++i) diff_np += std::memcmp(&pr[i], &ps[i], 4) != 0;
                    for (size_t i = 0; i < st_n; ++i) diff_ns += std::memcmp(&sr[i], &ss[i], 4) != 0;
                    sycl::free(dnp_r[s], q), sycl::free(dnp_s[s], q), sycl::free(dns_r[s], q), sycl::free(dns_s[s], q);
                }
                sycl::free(dp_r[s], q), sycl::free(dp_s[s], q), sycl::free(ds_r[s], q), sycl::free(ds_s[s], q);
            }
            const bool ok = (diff_o | diff_xq | diff_p | diff_s | diff_np | diff_ns) == 0;
            fails += !ok;
            std::printf("q4_gdn_decode_fused_seqs (xq=%d snap=%d): diff o=%zu xq=%zu p=%zu s=%zu np=%zu ns=%zu %s\n",
                        use_xq ? 1 : 0, use_snap ? 1 : 0, diff_o, diff_xq, diff_p, diff_s, diff_np, diff_ns,
                        ok ? "ok" : "FAIL");
            for (float* p : {dqg, dba, dcw, ddt, da, don, dqkv_tmp, dalp_tmp, dbet_tmp, dout_ref, dout_seq})
                sycl::free(p, q);
            if (dxq_ref) sycl::free(dxq_ref, q), sycl::free(dxq_seq, q);
        }
    strata::poly::q4_gdn_cols_force(-1);
    strata::poly::q4_gdn_rs_force(-1);
    return fails ? 1 : 0;
}
