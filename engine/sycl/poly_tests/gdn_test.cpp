// engine/sycl/poly_tests/gdn_test.cpp - gdn_step against a CPU recurrence in doubles, for a decode step (the token-by-token kernel) and a
// prompt batch of 200 tokens (the chunked scan and its partial last chunk).  Needs the GPU.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <random>
#include <string>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 128, n_head = 32, k_heads = 16;
    const float eps = 1e-6f;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    int fails = 0;
    for (int rows : {1, 200, 180}) {
        std::mt19937 rng(7 + rows);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> qkv(rn * rows), alpha(size_t(rows) * n_head), beta(size_t(rows) * n_head), dt(n_head), a(n_head),
            st(size_t(n_head) * dim * dim), z(d_inner * rows), on(dim);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : alpha) v = nd(rng);
        for (auto& v : beta) v = nd(rng);
        for (auto& v : dt) v = ud(rng) * 2 - 1;
        for (auto& v : a) v = -(0.2f + ud(rng));
        for (auto& v : st) v = nd(rng) * 0.05f;
        for (auto& v : z) v = nd(rng);
        for (auto& v : on) v = 0.5f + ud(rng);
        // the reference, in doubles
        std::vector<double> S(st.begin(), st.end()), ref(d_inner * rows);
        for (int r = 0; r < rows; ++r) {
            std::vector<double> x(qkv.begin() + r * rn, qkv.begin() + (r + 1) * rn);
            for (int hk = 0; hk < k_heads; ++hk) {
                double qs = 0, ks = 0;
                for (int i = 0; i < dim; ++i) qs += x[hk * dim + i] * x[hk * dim + i], ks += x[keys + hk * dim + i] * x[keys + hk * dim + i];
                for (int i = 0; i < dim; ++i) {
                    x[hk * dim + i] = x[hk * dim + i] / std::sqrt(qs + eps) / std::sqrt(double(dim));
                    x[keys + hk * dim + i] /= std::sqrt(ks + eps);
                }
            }
            for (int h = 0; h < n_head; ++h) {
                const int hk = h % k_heads;
                const double g = alpha[r * n_head + h] + dt[h];
                const double dc = std::exp((g > 20 ? g : std::log1p(std::exp(g))) * a[h]);
                const double be = 1 / (1 + std::exp(-double(beta[r * n_head + h])));
                std::vector<double> o(dim);
                for (int j = 0; j < dim; ++j) {
                    double* col = &S[(size_t(h) * dim + j) * dim];
                    double sk = 0;
                    for (int i = 0; i < dim; ++i) sk += dc * col[i] * x[keys + hk * dim + i];
                    const double d = (x[2 * keys + h * dim + j] - sk) * be;
                    double ov = 0;
                    for (int i = 0; i < dim; ++i) {
                        col[i] = dc * col[i] + x[keys + hk * dim + i] * d;
                        ov += col[i] * x[hk * dim + i];
                    }
                    o[j] = ov;
                }
                double os = 0;
                for (double v : o) os += v * v;
                for (int j = 0; j < dim; ++j) {
                    const double gt = z[r * d_inner + h * dim + j];
                    ref[r * d_inner + h * dim + j] = o[j] / std::sqrt(os / dim + eps) * on[j] * (gt / (1 + std::exp(-gt)));
                }
            }
        }
        auto up = [&](const std::vector<float>& v) {
            float* d = sycl::malloc_device<float>(v.size(), q);
            q.memcpy(d, v.data(), v.size() * 4).wait();
            return d;
        };
        float *dq = up(qkv), *da = up(alpha), *db = up(beta), *ddt = up(dt), *dA = up(a), *ds = up(st), *dz = up(z), *don = up(on);
        float* dout = sycl::malloc_device<float>(d_inner * rows, q);
        strata::poly::gdn_step(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
        std::vector<float> out(d_inner * rows), s2(st.size());
        q.memcpy(out.data(), dout, out.size() * 4).wait();
        q.memcpy(s2.data(), ds, s2.size() * 4).wait();
        if (const char* dump = std::getenv("GDN_DUMP")) {   // PREFIX: the outputs and the state, to compare two builds' bits
            FILE* f = std::fopen((std::string(dump) + "_" + std::to_string(rows) + ".bin").c_str(), "wb");
            if (f) std::fwrite(out.data(), 4, out.size(), f), std::fwrite(s2.data(), 4, s2.size(), f), std::fclose(f);
        }
        double eo = 0, es = 0, mo = 0, ms = 0;
        for (size_t i = 0; i < out.size(); ++i) eo = std::max(eo, std::fabs(out[i] - ref[i])), mo = std::max(mo, std::fabs(ref[i]));
        for (size_t i = 0; i < s2.size(); ++i) es = std::max(es, std::fabs(s2[i] - S[i])), ms = std::max(ms, std::fabs(S[i]));
        // a prompt batch's chunked scan has tf32 products (unless STRATA_SYCL_GDN_CHUNK=0): about 1e-3, not float's 1e-7
        const char* ch = std::getenv("STRATA_SYCL_GDN_CHUNK");
        const double tol = rows >= 64 && !(ch && ch[0] == '0') ? 2e-3 : 1e-4;
        const bool ok = eo / mo < tol && es / ms < tol;
        std::printf("rows %3d: output worst relative error %.2e, state %.2e %s\n", rows, eo / mo, es / ms, ok ? "ok" : "FAIL");
        fails += !ok;
        for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
    }
    if (std::getenv("GDN_BENCH")) {   // GDN_BENCH=1: a prompt batch's gdn_step timed (1,024 and 4,096 rows), random inputs
        for (int rows : {1024, 4096}) {
            std::mt19937 rng(11);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            auto dev = [&](size_t n, float scale, float add) {
                std::vector<float> v(n);
                for (auto& x : v) x = nd(rng) * scale + add;
                float* d = sycl::malloc_device<float>(n, q);
                q.memcpy(d, v.data(), n * 4).wait();
                return d;
            };
            float *dq = dev(rn * rows, 1, 0), *da = dev(size_t(rows) * n_head, 1, 0), *db = dev(size_t(rows) * n_head, 1, 0),
                  *ddt = dev(n_head, 0.5f, 0), *dA = dev(n_head, 0.1f, -0.7f), *ds = dev(size_t(n_head) * dim * dim, 0.05f, 0),
                  *dz = dev(d_inner * rows, 1, 0), *don = dev(dim, 0.1f, 1), *dout = dev(d_inner * rows, 0, 0);
            for (int w = 0; w < 2; ++w) strata::poly::gdn_step(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
            q.wait();
            const int reps = 5;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) strata::poly::gdn_step(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("gdn bench: %d rows, %.3f ms a call\n", rows, ms);
            for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
        }
    }
    // --- Task 7: conv4_silu_seqs & gdn_step_seqs vs CPU double reference ---
    {
        std::mt19937 rng(707);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        const int s_rows[] = {1, 3, 2};
        const int n_seq = 3, tot_rows = 6;
        // 1. conv4_silu_seqs
        {
            const int ch = 384;
            std::vector<float> hx(size_t(tot_rows) * ch), hw(size_t(ch) * 4), hout(size_t(tot_rows) * ch);
            for (auto& v : hx) v = nd(rng);
            for (auto& v : hw) v = nd(rng) * 0.5f;
            auto* dx = sycl::malloc_device<float>(hx.size(), q);
            auto* dw = sycl::malloc_device<float>(hw.size(), q);
            auto* dout = sycl::malloc_device<float>(hout.size(), q);
            q.memcpy(dx, hx.data(), hx.size() * 4).wait();
            q.memcpy(dw, hw.data(), hw.size() * 4).wait();
            strata::poly::SeqStates sc{};
            sc.n = n_seq;
            sc.snap_fmt = 0;
            std::vector<std::vector<float>> hst(n_seq), ref_st(n_seq), ref_sn(n_seq);
            std::vector<float*> dst(n_seq), dsn(n_seq, nullptr);
            std::vector<double> ref_out(hout.size());
            int f0 = 0;
            for (int s = 0; s < n_seq; ++s) {
                hst[s].resize(size_t(ch) * 3);
                for (auto& v : hst[s]) v = nd(rng) * 0.5f;
                dst[s] = sycl::malloc_device<float>(hst[s].size(), q);
                q.memcpy(dst[s], hst[s].data(), hst[s].size() * 4).wait();
                sc.first[s] = f0;
                sc.rows[s] = s_rows[s];
                sc.state[s] = dst[s];
                if (s != 1) {
                    dsn[s] = sycl::malloc_device<float>(hst[s].size(), q);
                    sc.snap[s] = dsn[s];
                    ref_sn[s].resize(hst[s].size());
                }
                ref_st[s] = hst[s];
                for (int c = 0; c < ch; ++c) {
                    double s0 = ref_st[s][c * 3 + 0], s1 = ref_st[s][c * 3 + 1], s2 = ref_st[s][c * 3 + 2];
                    for (int r = 0; r < s_rows[s]; ++r) {
                        const double v = hx[size_t(f0 + r) * ch + c];
                        const double y = s0 * hw[c * 4 + 0] + s1 * hw[c * 4 + 1] + s2 * hw[c * 4 + 2] + v * hw[c * 4 + 3];
                        s0 = s1; s1 = s2; s2 = v;
                        ref_out[size_t(f0 + r) * ch + c] = y / (1.0 + std::exp(-y));
                        if (r == 0 && dsn[s]) {
                            ref_sn[s][c * 3 + 0] = float(s0);
                            ref_sn[s][c * 3 + 1] = float(s1);
                            ref_sn[s][c * 3 + 2] = float(s2);
                        }
                    }
                    ref_st[s][c * 3 + 0] = float(s0);
                    ref_st[s][c * 3 + 1] = float(s1);
                    ref_st[s][c * 3 + 2] = float(s2);
                }
                f0 += s_rows[s];
            }
            strata::poly::conv4_silu_seqs(dx, sc, dw, dout, ch, nullptr);
            q.memcpy(hout.data(), dout, hout.size() * 4).wait();
            double eo = 0, es = 0, en = 0;
            for (size_t i = 0; i < hout.size(); ++i) eo = std::max(eo, std::fabs(double(hout[i]) - ref_out[i]));
            for (int s = 0; s < n_seq; ++s) {
                std::vector<float> gs(hst[s].size());
                q.memcpy(gs.data(), dst[s], gs.size() * 4).wait();
                for (size_t i = 0; i < gs.size(); ++i) es = std::max(es, std::fabs(double(gs[i]) - ref_st[s][i]));
                if (dsn[s]) {
                    std::vector<float> gn(hst[s].size());
                    q.memcpy(gn.data(), dsn[s], gn.size() * 4).wait();
                    for (size_t i = 0; i < gn.size(); ++i) en = std::max(en, std::fabs(double(gn[i]) - ref_sn[s][i]));
                    sycl::free(dsn[s], q);
                }
                sycl::free(dst[s], q);
            }
            const bool ok = eo < 1e-5 && es < 1e-6 && en < 1e-6;
            fails += !ok;
            std::printf("conv4_silu_seqs (3 seqs, snaps): out %.2e state %.2e snap %.2e %s\n", eo, es, en, ok ? "ok" : "FAIL");
            sycl::free(dx, q), sycl::free(dw, q), sycl::free(dout, q);
        }
        // 2. gdn_step_seqs (dim=128 & dim=64, with and without snaps)
        for (int gdim : {128, 64})
            for (bool use_snap : {false, true}) {
                const int gh = 8, gk = 4;
                const size_t gkeys = size_t(gdim) * gk, gdi = size_t(gdim) * gh, grn = 2 * gkeys + gdi;
                std::vector<float> gqkv(grn * tot_rows), galp(size_t(tot_rows) * gh), gbet(size_t(tot_rows) * gh),
                    gdt(gh), ga(gh), gz(gdi * tot_rows), gon(gdim), gout(gdi * tot_rows);
                for (auto& v : gqkv) v = nd(rng);
                for (auto& v : galp) v = nd(rng);
                for (auto& v : gbet) v = nd(rng);
                for (auto& v : gdt) v = ud(rng) * 2 - 1;
                for (auto& v : ga) v = -(0.2f + ud(rng));
                for (auto& v : gz) v = nd(rng);
                for (auto& v : gon) v = 0.5f + ud(rng);
                auto up = [&](const std::vector<float>& v) {
                    float* d = sycl::malloc_device<float>(v.size(), q);
                    q.memcpy(d, v.data(), v.size() * 4).wait();
                    return d;
                };
                float *dq = up(gqkv), *da = up(galp), *db = up(gbet), *ddt = up(gdt), *dA = up(ga), *dz = up(gz),
                      *don = up(gon), *dout = sycl::malloc_device<float>(gout.size(), q);
                strata::poly::SeqStates sg{};
                sg.n = n_seq;
                sg.snap_fmt = 0;
                const size_t st_n = size_t(gh) * gdim * gdim;
                std::vector<float*> dst(n_seq), dsn(n_seq, nullptr);
                std::vector<std::vector<double>> ref_S(n_seq), ref_sn(n_seq);
                std::vector<double> ref_out(gout.size());
                int f0 = 0;
                for (int s = 0; s < n_seq; ++s) {
                    std::vector<float> st0(st_n);
                    for (auto& v : st0) v = nd(rng) * 0.05f;
                    dst[s] = up(st0);
                    sg.first[s] = f0;
                    sg.rows[s] = s_rows[s];
                    sg.state[s] = dst[s];
                    if (use_snap && s != 1) {
                        dsn[s] = sycl::malloc_device<float>(st_n, q);
                        sg.snap[s] = dsn[s];
                    }
                    ref_S[s].assign(st0.begin(), st0.end());
                    for (int r = 0; r < s_rows[s]; ++r) {
                        const int gr = f0 + r;
                        std::vector<double> x(gqkv.begin() + gr * grn, gqkv.begin() + (gr + 1) * grn);
                        for (int hk = 0; hk < gk; ++hk) {
                            double qs = 0, ks = 0;
                            for (int i = 0; i < gdim; ++i)
                                qs += x[hk * gdim + i] * x[hk * gdim + i],
                                ks += x[gkeys + hk * gdim + i] * x[gkeys + hk * gdim + i];
                            for (int i = 0; i < gdim; ++i) {
                                x[hk * gdim + i] = x[hk * gdim + i] / std::sqrt(qs + eps) / std::sqrt(double(gdim));
                                x[gkeys + hk * gdim + i] /= std::sqrt(ks + eps);
                            }
                        }
                        for (int h = 0; h < gh; ++h) {
                            const int hk = h % gk;
                            const double g = galp[gr * gh + h] + gdt[h];
                            const double dc = std::exp((g > 20 ? g : std::log1p(std::exp(g))) * ga[h]);
                            const double be = 1.0 / (1.0 + std::exp(-double(gbet[gr * gh + h])));
                            std::vector<double> ov_h(gdim);
                            for (int j = 0; j < gdim; ++j) {
                                double* col = &ref_S[s][(size_t(h) * gdim + j) * gdim];
                                double sk = 0;
                                for (int i = 0; i < gdim; ++i) sk += dc * col[i] * x[gkeys + hk * gdim + i];
                                const double d = (x[2 * gkeys + h * gdim + j] - sk) * be;
                                double ov = 0;
                                for (int i = 0; i < gdim; ++i) {
                                    col[i] = dc * col[i] + x[gkeys + hk * gdim + i] * d;
                                    ov += col[i] * x[hk * gdim + i];
                                }
                                ov_h[j] = ov;
                            }
                            double os = 0;
                            for (double v : ov_h) os += v * v;
                            for (int j = 0; j < gdim; ++j) {
                                const double gt = gz[gr * gdi + h * gdim + j];
                                ref_out[gr * gdi + h * gdim + j] =
                                    ov_h[j] / std::sqrt(os / gdim + eps) * gon[j] * (gt / (1.0 + std::exp(-gt)));
                            }
                        }
                        if (r == 0 && dsn[s]) ref_sn[s] = ref_S[s];
                    }
                    f0 += s_rows[s];
                }
                strata::poly::gdn_step_seqs(dq, da, db, ddt, dA, sg, dz, don, dout, gdim, gh, gk, tot_rows, eps, nullptr);
                q.memcpy(gout.data(), dout, gout.size() * 4).wait();
                double eo = 0, mo = 0, es = 0, ms = 0, en = 0, mn = 0;
                for (size_t i = 0; i < gout.size(); ++i)
                    eo = std::max(eo, std::fabs(gout[i] - ref_out[i])), mo = std::max(mo, std::fabs(ref_out[i]));
                for (int s = 0; s < n_seq; ++s) {
                    std::vector<float> gs(st_n);
                    q.memcpy(gs.data(), dst[s], gs.size() * 4).wait();
                    for (size_t i = 0; i < st_n; ++i)
                        es = std::max(es, std::fabs(gs[i] - ref_S[s][i])), ms = std::max(ms, std::fabs(ref_S[s][i]));
                    if (dsn[s]) {
                        std::vector<float> gn(st_n);
                        q.memcpy(gn.data(), dsn[s], gn.size() * 4).wait();
                        for (size_t i = 0; i < st_n; ++i)
                            en = std::max(en, std::fabs(gn[i] - ref_sn[s][i])),
                            mn = std::max(mn, std::fabs(ref_sn[s][i]));
                        sycl::free(dsn[s], q);
                    }
                    sycl::free(dst[s], q);
                }
                const bool ok = eo / mo < 1e-4 && es / ms < 1e-4 && (!use_snap || en / mn < 1e-4);
                fails += !ok;
                std::printf("gdn_step_seqs (dim=%3d snap=%d): out %.2e state %.2e snap %.2e %s\n", gdim, use_snap ? 1 : 0,
                            eo / mo, es / ms, mn > 0 ? en / mn : 0.0, ok ? "ok" : "FAIL");
                for (float* p : {dq, da, db, ddt, dA, dz, don, dout}) sycl::free(p, q);
            }
    }
    return fails ? 1 : 0;
}
