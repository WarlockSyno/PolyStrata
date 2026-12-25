// engine/sycl/poly_tests/ops_test.cpp - CPU FP64/exact parity tests for the standalone model ops in model_ops.cpp:
// softcap, layer_norm, scale_rows, mul_softplus, permute_groups, hc_pre, hc_post, hc_head, hc_mean,
// count_picks, far_plan, far_pull (including host-mapped sycl::malloc_host mirror memory), conv4_block_silu, gdn_block.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

namespace {

using namespace strata::poly;

constexpr int kHc = 4;

template <class T>
T* dev_alloc(sycl::queue& q, size_t n) {
    return sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
}

template <class T>
T* dev_up(sycl::queue& q, const std::vector<T>& v) {
    T* p = dev_alloc<T>(q, v.size());
    if (!v.empty()) q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
    return p;
}

template <class T>
std::vector<T> dev_down(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> v(n);
    if (n) q.memcpy(v.data(), p, n * sizeof(T)).wait();
    return v;
}

double max_abs_diff(const std::vector<float>& got, const std::vector<double>& ref) {
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(double(got[i]) - ref[i]));
    return worst;
}

double max_rel_diff(const std::vector<float>& got, const std::vector<double>& ref) {
    double worst = 0.0, big = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        worst = std::max(worst, std::fabs(double(got[i]) - ref[i]));
        big = std::max(big, std::fabs(ref[i]));
    }
    return worst / std::max(big, 1e-30);
}

void hc_comb_cols(std::vector<double>& c, double eps) {
    for (int dst = 0; dst < kHc; ++dst) {
        double s = eps;
        for (int src = 0; src < kHc; ++src) s += c[dst + kHc * src];
        for (int src = 0; src < kHc; ++src) c[dst + kHc * src] /= s;
    }
}

void hc_comb_rows(std::vector<double>& c, double eps) {
    for (int src = 0; src < kHc; ++src) {
        double s = eps;
        for (int dst = 0; dst < kHc; ++dst) s += c[dst + kHc * src];
        for (int dst = 0; dst < kHc; ++dst) c[dst + kHc * src] /= s;
    }
}

double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

}  // namespace

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    int fails = 0;

    auto report = [&](const char* name, bool ok, double err, double tol) {
        std::printf("%-30s err=%.2e (tol %.2e) %s\n", name, err, tol, ok ? "ok" : "FAIL");
        if (!ok) ++fails;
    };

    // 1. softcap (extremes covering all exact_tanh branches + random values)
    {
        const float cap = 30.0f;
        std::vector<float> hx = {0.0f, 1e-5f, -1e-5f, 0.01f, -0.01f, 0.49f, -0.49f, 0.5f, -0.5f, 1.5f, -1.5f,
                                 9.9f, -9.9f, 10.0f, -10.0f, 100.0f, -100.0f, 1000.0f, -1000.0f};
        for (int i = 0; i < 4096; ++i) hx.push_back(nd(rng) * 20.0f);
        std::vector<double> ref(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) ref[i] = std::tanh(double(hx[i]) / double(cap)) * double(cap);
        float* dx = dev_up(q, hx);
        softcap(dx, hx.size(), cap, nullptr);
        const double err = max_abs_diff(dev_down(q, dx, hx.size()), ref);
        report("softcap", err < 1e-5, err, 1e-5);
        sycl::free(dx, q);
    }

    // 2. layer_norm
    {
        const int n = 384, rows = 7;
        const float eps = 1e-5f;
        std::vector<float> hx(size_t(rows) * n), hw(n), hb(n);
        for (auto& v : hx) v = nd(rng) * 3.0f + 1.5f;
        for (auto& v : hw) v = 0.5f + ud(rng);
        for (auto& v : hb) v = nd(rng) * 0.25f;
        std::vector<double> ref(hx.size());
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += hx[size_t(r) * n + i];
            const double mean = s / double(n);
            double v = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = hx[size_t(r) * n + i] - mean;
                v += d * d;
            }
            const double sc = 1.0 / std::sqrt(v / double(n) + eps);
            for (int i = 0; i < n; ++i)
                ref[size_t(r) * n + i] = (hx[size_t(r) * n + i] - mean) * sc * hw[i] + hb[i];
        }
        float *dx = dev_up(q, hx), *dw = dev_up(q, hw), *db = dev_up(q, hb), *dy = dev_alloc<float>(q, hx.size());
        layer_norm(dx, dw, db, dy, n, rows, eps, nullptr);
        const double err = max_abs_diff(dev_down(q, dy, hx.size()), ref);
        report("layer_norm", err < 1e-5, err, 1e-5);
        for (float* p : {dx, dw, db, dy}) sycl::free(p, q);
    }

    // 3. scale_rows (contiguous + placed, multiply + divide, factor==1.0, chunk > 65535)
    {
        const int width = 64, ld = 80, rows = 12;
        std::vector<float> hy(size_t(rows + 4) * ld);
        std::vector<float> hf(rows);
        std::vector<int32_t> hplace(rows);
        for (auto& v : hy) v = nd(rng);
        for (int r = 0; r < rows; ++r) {
            hf[r] = (r % 3 == 0) ? 1.0f : std::ldexp(1.0f, (r % 4) + 1);
            hplace[r] = rows + 3 - r;
        }
        // contiguous multiply
        {
            std::vector<double> ref(hy.begin(), hy.end());
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < width; ++i) ref[size_t(r) * ld + i] *= hf[r];
            float* dy = dev_up(q, hy);
            float* df = dev_up(q, hf);
            scale_rows(dy, ld, width, rows, nullptr, df, false, nullptr);
            const double err = max_abs_diff(dev_down(q, dy, hy.size()), ref);
            report("scale_rows (contig mul)", err == 0.0, err, 0.0);
            sycl::free(dy, q), sycl::free(df, q);
        }
        // placed divide
        {
            std::vector<double> ref(hy.begin(), hy.end());
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < width; ++i) ref[size_t(hplace[r]) * ld + i] /= hf[r];
            float* dy = dev_up(q, hy);
            float* df = dev_up(q, hf);
            int32_t* dp = dev_up(q, hplace);
            scale_rows(dy, ld, width, rows, dp, df, true, nullptr);
            const double err = max_abs_diff(dev_down(q, dy, hy.size()), ref);
            report("scale_rows (placed div)", err == 0.0, err, 0.0);
            sycl::free(dy, q), sycl::free(df, q), sycl::free(dp, q);
        }
        // >65535 rows chunking path
        {
            const int big_rows = 66000, w = 4;
            std::vector<float> by(size_t(big_rows) * w), bf(big_rows);
            for (auto& v : by) v = nd(rng);
            for (int r = 0; r < big_rows; ++r) bf[r] = (r & 1) ? 2.0f : 4.0f;
            std::vector<double> ref(by.begin(), by.end());
            for (int r = 0; r < big_rows; ++r)
                for (int i = 0; i < w; ++i) ref[size_t(r) * w + i] *= bf[r];
            float* dy = dev_up(q, by);
            float* df = dev_up(q, bf);
            scale_rows(dy, w, w, big_rows, nullptr, df, false, nullptr);
            const double err = max_abs_diff(dev_down(q, dy, by.size()), ref);
            report("scale_rows (66000 rows)", err == 0.0, err, 0.0);
            sycl::free(dy, q), sycl::free(df, q);
        }
    }

    // 4. mul_softplus (one_gate=false and true, x>20 branch, >65535 rows)
    {
        for (bool one_gate : {false, true}) {
            const int n = 192, rows = one_gate ? 70000 : 11, gs = one_gate ? 3 : n + 16;
            const int rn = one_gate ? 8 : n;
            std::vector<float> ha(size_t(rows) * rn), hg(size_t(rows) * gs);
            for (auto& v : ha) v = nd(rng);
            for (size_t i = 0; i < hg.size(); ++i) hg[i] = (i % 17 == 0) ? 25.0f : (i % 19 == 0) ? -25.0f : nd(rng) * 3.0f;
            std::vector<double> ref(ha.begin(), ha.end());
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < rn; ++i) {
                    const double gv = hg[size_t(r) * gs + (one_gate ? 0 : i)];
                    const double sp = gv > 20.0 ? gv : std::log1p(std::exp(gv));
                    ref[size_t(r) * rn + i] *= sp;
                }
            float* da = dev_up(q, ha);
            float* dg = dev_up(q, hg);
            mul_softplus(da, dg, rn, rows, gs, one_gate, nullptr);
            const double err = max_rel_diff(dev_down(q, da, ha.size()), ref);
            report(one_gate ? "mul_softplus (one_gate, 70k)" : "mul_softplus (per-elem)", err < 1e-6, err, 1e-6);
            sycl::free(da, q), sycl::free(dg, q);
        }
    }

    // 5. permute_groups (forward + inverse roundtrip)
    {
        const int n = 300, ng = 5, rows = 9;
        std::vector<float> hx(size_t(rows) * ng * n);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(i) * 0.125f - 3.0f;
        std::vector<double> ref_fwd(hx.size()), ref_orig(hx.begin(), hx.end());
        for (int t = 0; t < rows; ++t)
            for (int g = 0; g < ng; ++g)
                for (int i = 0; i < n; ++i)
                    ref_fwd[(size_t(g) * rows + t) * n + i] = hx[(size_t(t) * ng + g) * n + i];
        float *dx = dev_up(q, hx), *dy = dev_alloc<float>(q, hx.size()), *dz = dev_alloc<float>(q, hx.size());
        permute_groups(dx, dy, n, ng, rows, false, nullptr);
        permute_groups(dy, dz, n, ng, rows, true, nullptr);
        const double ef = max_abs_diff(dev_down(q, dy, hx.size()), ref_fwd);
        const double eb = max_abs_diff(dev_down(q, dz, hx.size()), ref_orig);
        report("permute_groups (fwd+back)", std::max(ef, eb) == 0.0, std::max(ef, eb), 0.0);
        for (float* p : {dx, dy, dz}) sycl::free(p, q);
    }

    // 6. Hyper-Connections: hc_pre, hc_post, hc_mean, hc_head
    //    Matches hc_test.cu's n_embd=4096, rows=40 (tests hc_mix_rows vs hc_mix single-row path!) + FP64 reference.
    {
        constexpr int n_embd = 4096, rows = 40, n_mix = kHc * (2 + kHc);
        const float norm_eps = 1e-6f, hc_eps = 1e-6f;
        const int iters = 20;
        const size_t width = size_t(kHc) * n_embd;
        std::vector<float> hr(rows * width), hfn(n_mix * width), hscale(3), hbase(n_mix), hx(size_t(rows) * n_embd);
        for (auto& v : hr) v = nd(rng);
        for (auto& v : hfn) v = 0.02f * nd(rng);
        for (auto& v : hscale) v = 0.5f + 0.1f * nd(rng);
        for (auto& v : hbase) v = 0.1f * nd(rng);
        for (auto& v : hx) v = nd(rng);

        float *dr = dev_up(q, hr), *dfn = dev_up(q, hfn), *dscale = dev_up(q, hscale), *dbase = dev_up(q, hbase);
        float *dmix = dev_alloc<float>(q, size_t(rows) * (n_mix + 1));
        float *dhcw = dev_alloc<float>(q, size_t(rows) * (kHc + kHc * kHc));
        float *dcur = dev_alloc<float>(q, size_t(rows) * n_embd);
        float *dx = dev_up(q, hx), *dy = dev_alloc<float>(q, size_t(rows) * n_embd);

        // hc_pre batched vs row-by-row (bitwise match, matching hc_test.cu)
        hc_pre(dr, dfn, dscale, dbase, dmix, dhcw, dcur, n_embd, rows, norm_eps, hc_eps, iters, nullptr);
        const auto mix_b = dev_down(q, dmix, size_t(rows) * (n_mix + 1));
        const auto hcw_b = dev_down(q, dhcw, size_t(rows) * (kHc + kHc * kHc));
        const auto cur_b = dev_down(q, dcur, size_t(rows) * n_embd);
        for (int t = 0; t < rows; ++t)
            hc_pre(dr + t * width, dfn, dscale, dbase, dmix + t * (n_mix + 1), dhcw + t * (kHc + kHc * kHc),
                   dcur + size_t(t) * n_embd, n_embd, 1, norm_eps, hc_eps, iters, nullptr);
        const auto mix_1 = dev_down(q, dmix, mix_b.size());
        const auto hcw_1 = dev_down(q, dhcw, hcw_b.size());
        const auto cur_1 = dev_down(q, dcur, cur_b.size());
        const bool pre_bit = std::memcmp(mix_b.data(), mix_1.data(), mix_b.size() * 4) == 0 &&
                             std::memcmp(hcw_b.data(), hcw_1.data(), hcw_b.size() * 4) == 0 &&
                             std::memcmp(cur_b.data(), cur_1.data(), cur_b.size() * 4) == 0;
        report("hc_pre (batch==1row bitwise)", pre_bit, pre_bit ? 0.0 : 1.0, 0.0);

        // hc_pre FP64 ref check (first 2 and last row)
        std::vector<double> ref_hcw(hcw_b.size()), ref_cur(cur_b.size());
        for (int t = 0; t < rows; ++t) {
            const float* rr = hr.data() + size_t(t) * width;
            double m[n_mix + 1] = {};
            for (size_t i = 0; i < width; ++i) {
                for (int o = 0; o < n_mix; ++o) m[o] += double(hfn[size_t(o) * width + i]) * double(rr[i]);
                m[n_mix] += double(rr[i]) * double(rr[i]);
            }
            const double rs = 1.0 / std::sqrt(m[n_mix] / double(width) + norm_eps);
            double pre[kHc];
            for (int h = 0; h < kHc; ++h) {
                pre[h] = sig_d(m[h] * rs * hscale[0] + hbase[h]) + hc_eps;
                ref_hcw[size_t(t) * (kHc + kHc * kHc) + h] =
                    2.0 * sig_d(m[kHc + h] * rs * hscale[1] + hbase[kHc + h]);
            }
            std::vector<double> comb(kHc * kHc);
            for (int src = 0; src < kHc; ++src) {
                double mx = -INFINITY;
                for (int dst = 0; dst < kHc; ++dst) {
                    const int k = dst + kHc * src;
                    comb[k] = m[2 * kHc + k] * rs * hscale[2] + hbase[2 * kHc + k];
                    mx = std::max(mx, comb[k]);
                }
                double s = 0.0;
                for (int dst = 0; dst < kHc; ++dst) {
                    const int k = dst + kHc * src;
                    comb[k] = std::exp(comb[k] - mx);
                    s += comb[k];
                }
                for (int dst = 0; dst < kHc; ++dst) comb[dst + kHc * src] = comb[dst + kHc * src] / s + hc_eps;
            }
            hc_comb_cols(comb, hc_eps);
            for (int si = 1; si < iters; ++si) {
                hc_comb_rows(comb, hc_eps);
                hc_comb_cols(comb, hc_eps);
            }
            for (int k = 0; k < kHc * kHc; ++k) ref_hcw[size_t(t) * (kHc + kHc * kHc) + kHc + k] = comb[k];
            for (int i = 0; i < n_embd; ++i) {
                double s = 0.0;
                for (int h = 0; h < kHc; ++h) s += double(rr[size_t(h) * n_embd + i]) * pre[h];
                ref_cur[size_t(t) * n_embd + i] = s;
            }
        }
        const double pre_e = std::max(max_rel_diff(hcw_b, ref_hcw), max_rel_diff(cur_b, ref_cur));
        report("hc_pre (vs FP64 ref)", pre_e < 1e-5, pre_e, 1e-5);

        // hc_post
        std::vector<double> ref_r(hr.begin(), hr.end());
        for (int t = 0; t < rows; ++t) {
            const float* hw = hcw_b.data() + size_t(t) * (kHc + kHc * kHc);
            for (int i = 0; i < n_embd; ++i) {
                double in[kHc];
                for (int s = 0; s < kHc; ++s) in[s] = ref_r[size_t(t) * width + size_t(s) * n_embd + i];
                const double xi = hx[size_t(t) * n_embd + i];
                for (int dst = 0; dst < kHc; ++dst) {
                    double v = xi * hw[dst];
                    for (int src = 0; src < kHc; ++src) v += in[src] * hw[kHc + dst + kHc * src];
                    ref_r[size_t(t) * width + size_t(dst) * n_embd + i] = v;
                }
            }
        }
        hc_post(dx, dhcw, dr, n_embd, rows, nullptr);
        const double post_e = max_rel_diff(dev_down(q, dr, hr.size()), ref_r);
        report("hc_post (vs FP64 ref)", post_e < 1e-6, post_e, 1e-6);

        // hc_mean (on updated dr)
        std::vector<double> ref_mean(size_t(rows) * n_embd);
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < n_embd; ++i) {
                double s = 0.0;
                for (int h = 0; h < kHc; ++h) s += ref_r[size_t(t) * width + size_t(h) * n_embd + i];
                ref_mean[size_t(t) * n_embd + i] = s * 0.25;
            }
        hc_mean(dr, dy, n_embd, rows, nullptr);
        const double mean_e = max_rel_diff(dev_down(q, dy, ref_mean.size()), ref_mean);
        report("hc_mean (vs FP64 ref)", mean_e < 1e-6, mean_e, 1e-6);

        // hc_head (reset dr to hr first)
        q.memcpy(dr, hr.data(), hr.size() * 4).wait();
        hc_head(dr, dfn, dscale, dbase, dmix, dy, n_embd, rows, norm_eps, hc_eps, nullptr);
        const auto hmix_b = dev_down(q, dmix, size_t(rows) * (kHc + 1));
        const auto hy_b = dev_down(q, dy, size_t(rows) * n_embd);
        for (int t = 0; t < rows; ++t)
            hc_head(dr + t * width, dfn, dscale, dbase, dmix + t * (kHc + 1), dy + size_t(t) * n_embd, n_embd, 1,
                    norm_eps, hc_eps, nullptr);
        const auto hmix_1 = dev_down(q, dmix, hmix_b.size());
        const auto hy_1 = dev_down(q, dy, hy_b.size());
        const bool head_bit = std::memcmp(hmix_b.data(), hmix_1.data(), hmix_b.size() * 4) == 0 &&
                              std::memcmp(hy_b.data(), hy_1.data(), hy_b.size() * 4) == 0;
        report("hc_head (batch==1row bitwise)", head_bit, head_bit ? 0.0 : 1.0, 0.0);

        std::vector<double> ref_head(hy_b.size());
        for (int t = 0; t < rows; ++t) {
            const float* rr = hr.data() + size_t(t) * width;
            double m[kHc + 1] = {};
            for (size_t i = 0; i < width; ++i) {
                for (int o = 0; o < kHc; ++o) m[o] += double(hfn[size_t(o) * width + i]) * double(rr[i]);
                m[kHc] += double(rr[i]) * double(rr[i]);
            }
            const double rs = 1.0 / std::sqrt(m[kHc] / double(width) + norm_eps);
            double pre[kHc];
            for (int h = 0; h < kHc; ++h) pre[h] = sig_d(m[h] * rs * hscale[0] + hbase[h]) + hc_eps;
            for (int i = 0; i < n_embd; ++i) {
                double s = 0.0;
                for (int h = 0; h < kHc; ++h) s += double(rr[size_t(h) * n_embd + i]) * pre[h];
                ref_head[size_t(t) * n_embd + i] = s;
            }
        }
        const double head_e = max_rel_diff(hy_b, ref_head);
        report("hc_head (vs FP64 ref)", head_e < 1e-5, head_e, 1e-5);

        for (float* p : {dr, dfn, dscale, dbase, dmix, dhcw, dcur, dx, dy}) sycl::free(p, q);
    }

    // 7. count_picks + far_plan + far_pull (testing real host-mapped sycl::malloc_host mirror memory!)
    {
        constexpr int n_exp = 32, rr = 14;
        const std::vector<int32_t> hids = {0, 3, -1, 3, 5, 32, 7, 1, 5, 11, 7, 29, 99, 0};
        std::vector<int32_t> huses(n_exp, 0), ref_uses(n_exp, 0);
        for (int e : hids)
            if (e >= 0 && e < n_exp) ++ref_uses[e];
        int32_t* dids = dev_up(q, hids);
        int32_t* duses = dev_up(q, huses);
        count_picks(dids, rr, n_exp, duses, nullptr);
        const auto got_uses = dev_down(q, duses, n_exp);
        report("count_picks", got_uses == ref_uses, got_uses == ref_uses ? 0.0 : 1.0, 0.0);

        for (size_t copy_bytes : {size_t(128 * 1024), size_t(128 * 1024 + 13)}) {
            const size_t stride = (copy_bytes + 4095) / 4096 * 4096;
            uint8_t* h_mirror = sycl::malloc_host<uint8_t>(size_t(n_exp) * stride, q);
            uint8_t* d_stage = sycl::malloc_device<uint8_t>(size_t(rr) * stride, q);
            if (!h_mirror || !d_stage) {
                report("far_pull (alloc)", false, 1.0, 0.0);
                break;
            }
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* p = h_mirror + size_t(e) * stride;
                for (size_t b = 0; b < copy_bytes; ++b) p[b] = uint8_t((e * 37 + b * 13 + 7) & 0xFF);
            }
            std::vector<const void*> hslots(n_exp, nullptr), hfar(n_exp, nullptr);
            std::vector<void*> expected_tab(n_exp, nullptr);
            for (int e = 0; e < n_exp; ++e) {
                hfar[e] = h_mirror + size_t(e) * stride;
                if (e % 3 == 0) hslots[e] = reinterpret_cast<const void*>(uintptr_t(0x100000 + e * 0x1000));
                expected_tab[e] = const_cast<void*>(hslots[e]);
            }
            std::vector<int> exp_order;
            for (int e : hids) {
                if (e < 0 || e >= n_exp || expected_tab[e] != nullptr) continue;
                expected_tab[e] = d_stage + size_t(exp_order.size()) * stride;
                exp_order.push_back(e);
            }
            const void** dslots = dev_up(q, hslots);
            const void** dfar = dev_up(q, hfar);
            void** dtab = dev_alloc<void*>(q, n_exp);
            FarFetch* dfetch = dev_alloc<FarFetch>(q, rr);
            int* dcount = dev_alloc<int>(q, 1);
            far_plan(dslots, dfar, dids, rr, n_exp, d_stage, stride, dtab, dfetch, dcount, nullptr);
            const int got_count = dev_down(q, dcount, 1)[0];
            const auto got_tab = dev_down(q, dtab, n_exp);
            const bool plan_ok = (got_count == int(exp_order.size())) && (got_tab == expected_tab);
            report(copy_bytes % 16 == 0 ? "far_plan (aligned)" : "far_plan (tail bytes)", plan_ok, plan_ok ? 0.0 : 1.0,
                   0.0);

            far_pull(dfetch, dcount, rr, copy_bytes, nullptr);
            q.wait();
            std::vector<uint8_t> got_stage(size_t(got_count) * stride);
            q.memcpy(got_stage.data(), d_stage, got_stage.size()).wait();
            bool pull_ok = true;
            for (int k = 0; k < got_count && pull_ok; ++k) {
                const int e = exp_order[k];
                if (std::memcmp(got_stage.data() + size_t(k) * stride, h_mirror + size_t(e) * stride, copy_bytes) != 0)
                    pull_ok = false;
            }
            report(copy_bytes % 16 == 0 ? "far_pull (malloc_host 128KiB)" : "far_pull (malloc_host tail)", pull_ok,
                   pull_ok ? 0.0 : 1.0, 0.0);

            sycl::free(dslots, q), sycl::free(dfar, q), sycl::free(dtab, q), sycl::free(dfetch, q), sycl::free(dcount, q);
            sycl::free(d_stage, q), sycl::free(h_mirror, q);
        }
        sycl::free(dids, q), sycl::free(duses, q);
    }

    // 8. conv4_block_silu (state left unchanged!)
    {
        const int ch = 300, rows = 9;
        std::vector<float> hx(size_t(rows) * ch), hst(size_t(ch) * 3), hw(size_t(ch) * 4), hr(size_t(ch) * 3);
        for (auto& v : hx) v = nd(rng);
        for (auto& v : hst) v = nd(rng) * 0.5f;
        for (auto& v : hw) v = nd(rng) * 0.4f;
        for (auto& v : hr) v = nd(rng) * 0.4f;
        std::vector<double> ref(size_t(rows) * ch);
        for (int c = 0; c < ch; ++c) {
            auto in = [&](int r) { return r < 0 ? double(hst[size_t(c) * 3 + 3 + r]) : double(hx[size_t(r) * ch + c]); };
            for (int r = 0; r < rows; ++r) {
                double y = in(r - 3) * hw[c * 4 + 0] + in(r - 2) * hw[c * 4 + 1] + in(r - 1) * hw[c * 4 + 2] +
                           in(r) * hw[c * 4 + 3];
                for (int d = 1; d <= 3 && r + d < rows; ++d) y += double(hx[size_t(r + d) * ch + c]) * hr[c * 3 + d - 1];
                ref[size_t(r) * ch + c] = y * sig_d(y);
            }
        }
        float *dx = dev_up(q, hx), *dst = dev_up(q, hst), *dw = dev_up(q, hw), *dr = dev_up(q, hr),
              *dout = dev_alloc<float>(q, ref.size());
        conv4_block_silu(dx, dst, dw, dr, dout, ch, rows, nullptr);
        const double eo = max_abs_diff(dev_down(q, dout, ref.size()), ref);
        const bool st_same = dev_down(q, dst, hst.size()) == hst;
        report("conv4_block_silu", eo < 1e-5 && st_same, st_same ? eo : 1.0, 1e-5);
        for (float* p : {dx, dst, dw, dr, dout}) sycl::free(p, q);
    }

    // 9. gdn_block (dim=64 and 128, rows=1, 16, and 32, state read-only!)
    for (int dim : {64, 128})
        for (int rows : {1, 16, 32}) {
            const int n_head = 8, k_heads = 4;
            const float eps = 1e-6f;
            const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
            std::vector<float> qkv(rn * rows), alpha(size_t(rows) * n_head), beta(size_t(rows) * n_head), dt(n_head),
                a(n_head), st(size_t(n_head) * dim * dim), z(d_inner * rows), on(dim), ls(n_head), hb(n_head),
                hc(n_head);
            for (auto& v : qkv) v = nd(rng);
            for (auto& v : alpha) v = nd(rng);
            for (auto& v : beta) v = nd(rng);
            for (auto& v : dt) v = ud(rng) * 2.0f - 1.0f;
            for (auto& v : a) v = -(0.2f + ud(rng));
            for (auto& v : st) v = nd(rng) * 0.05f;
            for (auto& v : z) v = nd(rng);
            for (auto& v : on) v = 0.5f + ud(rng);
            for (auto& v : ls) v = 0.5f + ud(rng);
            for (auto& v : hb) v = nd(rng) * 0.3f;
            for (auto& v : hc) v = nd(rng) * 0.3f;

            // FP64 reference
            std::vector<double> x(qkv.begin(), qkv.end()), dc(size_t(rows) * n_head);
            for (int r = 0; r < rows; ++r) {
                for (int hk = 0; hk < k_heads; ++hk) {
                    double qs = 0.0, ks = 0.0;
                    for (int i = 0; i < dim; ++i) {
                        const double qv = x[r * rn + hk * dim + i];
                        const double kv = x[r * rn + keys + hk * dim + i];
                        qs += qv * qv;
                        ks += kv * kv;
                    }
                    for (int i = 0; i < dim; ++i) {
                        x[r * rn + hk * dim + i] = x[r * rn + hk * dim + i] / std::sqrt(qs + eps) / std::sqrt(double(dim));
                        x[r * rn + keys + hk * dim + i] /= std::sqrt(ks + eps);
                    }
                }
                for (int h = 0; h < n_head; ++h) {
                    const double g = double(alpha[r * n_head + h]) + double(dt[h]);
                    const double sp = g > 20.0 ? g : std::log1p(std::exp(g));
                    dc[r * n_head + h] = std::exp(sp * double(a[h]));
                }
            }
            const int wide = rows + 1;
            std::vector<double> ref_w(size_t(n_head) * rows * wide), ref_out(d_inner * rows);
            for (int h = 0; h < n_head; ++h) {
                const int hk = h % k_heads;
                const double sc_f = double(ls[h]) * std::sqrt(double(dim));
                const double past = double(hb[h]) + double(hc[h]) * std::log(double(rows) / 32.0);
                for (int i = 0; i < rows; ++i) {
                    std::vector<double> sr(wide);
                    sr[rows] = past;
                    for (int j = 0; j < rows; ++j) {
                        double dot = 0.0;
                        for (int d = 0; d < dim; ++d)
                            dot += x[i * rn + hk * dim + d] * x[j * rn + keys + hk * dim + d];
                        sr[j] = dot * sc_f;
                    }
                    double mx = sr[0];
                    for (int j = 1; j < wide; ++j) mx = std::max(mx, sr[j]);
                    double sum = 0.0;
                    for (int j = 0; j < wide; ++j) sum += (sr[j] = std::exp(sr[j] - mx));
                    for (int j = 0; j < wide; ++j) ref_w[(size_t(h) * rows + i) * wide + j] = sr[j] / sum;
                }
                for (int i = 0; i < rows; ++i) {
                    std::vector<double> ov(dim);
                    double os = 0.0;
                    for (int j = 0; j < dim; ++j) {
                        double o = 0.0;
                        for (int d = 0; d < dim; ++d) o += double(st[(size_t(h) * dim + j) * dim + d]) * x[i * rn + hk * dim + d];
                        const double* wt = &ref_w[(size_t(h) * rows + i) * wide];
                        double loc = 0.0;
                        for (int r = 0; r < rows; ++r) loc += wt[r] * x[r * rn + 2 * keys + h * dim + j];
                        ov[j] = o * dc[i * n_head + h] * wt[rows] + loc;
                        os += ov[j] * ov[j];
                    }
                    const double rs = 1.0 / std::sqrt(os / double(dim) + eps);
                    for (int j = 0; j < dim; ++j) {
                        const double gt = z[i * d_inner + h * dim + j];
                        ref_out[i * d_inner + h * dim + j] = ov[j] * rs * on[j] * (gt * sig_d(gt));
                    }
                }
            }

            float *dq = dev_up(q, qkv), *da = dev_up(q, alpha), *db = dev_up(q, beta), *ddt = dev_up(q, dt),
                  *dA = dev_up(q, a), *ds = dev_up(q, st), *dz = dev_up(q, z), *don = dev_up(q, on),
                  *dls = dev_up(q, ls), *dhb = dev_up(q, hb), *dhc = dev_up(q, hc),
                  *dout = dev_alloc<float>(q, ref_out.size()), *dw = dev_alloc<float>(q, ref_w.size());
            gdn_block(dq, da, db, ddt, dA, ds, dz, don, dls, dhb, dhc, dout, dw, dim, n_head, k_heads, rows, eps, nullptr);
            const double ew = max_abs_diff(dev_down(q, dw, ref_w.size()), ref_w);
            const double eo = max_rel_diff(dev_down(q, dout, ref_out.size()), ref_out);
            const bool st_same = dev_down(q, ds, st.size()) == st;
            char name[64];
            std::snprintf(name, sizeof(name), "gdn_block (dim=%3d rows=%2d)", dim, rows);
            report(name, ew < 1e-6 && eo < 1e-5 && st_same, st_same ? std::max(ew, eo) : 1.0, 1e-5);
            for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dls, dhb, dhc, dout, dw}) sycl::free(p, q);
        }

    // 10. merge_attn_piece (empty piece, empty acc, normal merge)
    {
        const int rows = 3, nh = 2, dim = 300;
        const size_t nrows = size_t(rows) * nh;
        std::vector<float> ha(nrows * dim), hp(nrows * dim), haml(nrows * 2), hpml(nrows * 2);
        for (auto& v : ha) v = nd(rng);
        for (auto& v : hp) v = nd(rng);
        // row 0: empty piece; row 1: empty acc; rows 2..5: general merge
        haml = {1.0f, 2.0f, -INFINITY, 0.0f, 2.5f, 3.0f, -1.0f, 1.5f, 10.0f, 4.0f, 0.0f, 0.5f};
        hpml = {-INFINITY, 0.0f, 1.2f, 2.5f, 2.0f, 4.0f, 3.0f, 2.0f, 9.0f, 1.0f, 0.0f, 0.0f};
        std::vector<double> ref_o(ha.begin(), ha.end()), ref_ml(haml.begin(), haml.end());
        for (size_t r = 0; r < nrows; ++r) {
            const double m0 = haml[2 * r], s0 = haml[2 * r + 1];
            const double m1 = hpml[2 * r], s1 = hpml[2 * r + 1];
            if (s1 <= 0.0 || m1 == -INFINITY) continue;
            if (s0 <= 0.0 || m0 == -INFINITY) {
                for (int i = 0; i < dim; ++i) ref_o[r * dim + i] = hp[r * dim + i];
                ref_ml[2 * r] = m1;
                ref_ml[2 * r + 1] = s1;
            } else {
                const double mx = std::max(m0, m1);
                const double w0 = s0 * std::exp(m0 - mx);
                const double w1 = s1 * std::exp(m1 - mx);
                const double s = w0 + w1;
                for (int i = 0; i < dim; ++i)
                    ref_o[r * dim + i] = (w0 * ha[r * dim + i] + w1 * hp[r * dim + i]) / s;
                ref_ml[2 * r] = mx;
                ref_ml[2 * r + 1] = s;
            }
        }
        float *da = dev_up(q, ha), *dp = dev_up(q, hp), *daml = dev_up(q, haml), *dpml = dev_up(q, hpml);
        merge_attn_piece(da, daml, dp, dpml, rows, nh, dim, nullptr);
        const double eo = max_abs_diff(dev_down(q, da, ha.size()), ref_o);
        const double eml = max_abs_diff(dev_down(q, daml, haml.size()), ref_ml);
        report("merge_attn_piece", std::max(eo, eml) < 1e-6, std::max(eo, eml), 1e-6);
        for (float* p : {da, dp, daml, dpml}) sycl::free(p, q);
    }

    std::printf(fails ? "%d FAILED\n" : "all ops passed\n", fails);
    return fails ? 1 : 0;
}
