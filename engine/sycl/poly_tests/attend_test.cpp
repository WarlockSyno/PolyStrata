// engine/sycl/poly_tests/attend_test.cpp - attend() on SYCL against the host: random queries and an fp16 cache, Qwen3.6's heads (16 of
// 256 values, groups of 8), one run of keys (score null) and several (a score buffer), 1 and 3 tokens, with and
// without a window.  Fails past an error of 1e-4 of the values' magnitude.  Then a decode step at 16K and 32K keys
// through both decode kernels against the host over 4 random draws (see there).  Then each row of a call against
// itself alone, bit for bit (windows of guesses and a recording's room).
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 256, n_head = 16, kv = 2, per = n_head / kv, rows_max = 3;
    const long long pos = 3000;
    const int keys = int(pos) + rows_max;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kc(size_t(keys) * kv * dim), vc(kc.size());
    std::vector<float> kf(kc.size()), vf(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {
        sycl::half a(nd(rng)), b(nd(rng));
        kc[i] = sycl::bit_cast<uint16_t>(a), vc[i] = sycl::bit_cast<uint16_t>(b);
        kf[i] = float(a), vf[i] = float(b);
    }
    std::vector<float> qh(size_t(rows_max) * n_head * dim);
    for (auto& v : qh) v = nd(rng);
    auto* dk = sycl::malloc_device<uint16_t>(kc.size(), q);
    auto* dv = sycl::malloc_device<uint16_t>(vc.size(), q);
    auto* dq = sycl::malloc_device<float>(qh.size(), q);
    auto* dout = sycl::malloc_device<float>(qh.size(), q);
    const size_t score_n = size_t(rows_max) * n_head * keys;
    auto* dscore = sycl::malloc_device<float>(score_n, q);
    q.memcpy(dk, kc.data(), kc.size() * 2).wait();
    q.memcpy(dv, vc.data(), vc.size() * 2).wait();
    q.memcpy(dq, qh.data(), qh.size() * 4).wait();
    const float scale = 1.0f / 16.0f;
    int bad = 0;
    for (int rows : {1, 3})
        for (int window : {0, 700})
            for (bool split : {false, true}) {
                strata::poly::attend(dq, dk, dv, pos, rows, split ? dscore : nullptr, rows, dout, dim, n_head, kv, scale,
                                     nullptr, window);
                std::vector<float> out(size_t(rows) * n_head * dim);
                q.memcpy(out.data(), dout, out.size() * 4).wait();
                double worst = 0;
                for (int t = 0; t < rows; ++t)
                    for (int h = 0; h < n_head; ++h) {
                        const long long p = pos + t, lo = window > 0 && p >= window ? p - window + 1 : 0;
                        std::vector<double> s;
                        double mx = -1e300;
                        for (long long k = lo; k <= p; ++k) {
                            double d = 0;
                            for (int i = 0; i < dim; ++i)
                                d += double(qh[(size_t(t) * n_head + h) * dim + i]) * kf[(size_t(k) * kv + h / per) * dim + i];
                            s.push_back(d * scale);
                            mx = std::max(mx, d * scale);
                        }
                        double sum = 0;
                        for (double& v : s) sum += v = std::exp(v - mx);
                        for (int i = 0; i < dim; ++i) {
                            double o = 0;
                            for (size_t j = 0; j < s.size(); ++j) o += s[j] * vf[(size_t(lo + j) * kv + h / per) * dim + i];
                            worst = std::max(worst, std::fabs(o / sum - out[(size_t(t) * n_head + h) * dim + i]));
                        }
                    }
                const bool ok = worst < 1e-4;
                bad += !ok;
                std::printf("rows %d window %4d %-6s: worst error %.2e %s\n", rows, window, split ? "split" : "one", worst, ok ? "ok" : "FAIL");
            }
    // a decode step at a long context, attend_kernel() (STRATA_SYCL_ATTN_DEC=0) and attend_dec_kernel() (the default)
    // each against the host, over 4 random draws: 1, 2 and 4 tokens, each seeing up to itself or all of the call's
    // (whole), runs in `score`.  Both pass at a worst error (of all draws) under 1e-4, as above; attend_dec_kernel()
    // also at a mean RMS error of at most twice attend_kernel()'s (1.3 to 1.5 times on an Arc B390). The worst error
    // of a few draws is too noisy to hold one kernel against the other.
    for (long long lp : {16384LL, 32767LL}) {
        const int lkeys = int(lp) + 4, draws = 4;
        double rms[3][2][2] = {}, worst[3][2][2] = {};   // [rows 1/2/4][whole][kernel]
        for (int d = 0; d < draws; ++d) {
            std::mt19937 lr(100 + d);
            std::vector<uint16_t> lk(size_t(lkeys) * kv * dim), lv(lk.size());
            std::vector<float> lkf(lk.size()), lvf(lk.size());
            for (size_t i = 0; i < lk.size(); ++i) {
                sycl::half a(nd(lr)), b(nd(lr));
                lk[i] = sycl::bit_cast<uint16_t>(a), lv[i] = sycl::bit_cast<uint16_t>(b);
                lkf[i] = float(a), lvf[i] = float(b);
            }
            std::vector<float> lq(size_t(4) * n_head * dim);
            for (auto& v : lq) v = 2.0f * nd(lr);
            auto* ek = sycl::malloc_device<uint16_t>(lk.size(), q);
            auto* ev = sycl::malloc_device<uint16_t>(lv.size(), q);
            auto* eq = sycl::malloc_device<float>(lq.size(), q);
            auto* eo = sycl::malloc_device<float>(lq.size(), q);
            const size_t ls_n = size_t(4) * n_head * lkeys;
            auto* es = sycl::malloc_device<float>(ls_n, q);
            q.memcpy(ek, lk.data(), lk.size() * 2).wait();
            q.memcpy(ev, lv.data(), lv.size() * 2).wait();
            q.memcpy(eq, lq.data(), lq.size() * 4).wait();
            const int row_n[3] = {1, 2, 4};
            for (int ri = 0; ri < 3; ++ri)
                for (int whole = 0; whole < 2; ++whole) {
                    const int rows = row_n[ri];
                    std::vector<double> ref(size_t(rows) * n_head * dim);
                    for (int t = 0; t < rows; ++t)
                        for (int h = 0; h < n_head; ++h) {
                            const long long p = whole ? lp + rows - 1 : lp + t;
                            std::vector<double> s(size_t(p) + 1);
                            double mx = -1e300;
                            for (long long k = 0; k <= p; ++k) {
                                double dd = 0;
                                for (int i = 0; i < dim; ++i)
                                    dd += double(lq[(size_t(t) * n_head + h) * dim + i]) * lkf[(size_t(k) * kv + h / per) * dim + i];
                                s[k] = dd * scale;
                                mx = std::max(mx, s[k]);
                            }
                            double sum = 0;
                            for (double& v : s) sum += v = std::exp(v - mx);
                            for (int i = 0; i < dim; ++i) {
                                double o2 = 0;
                                for (long long k = 0; k <= p; ++k) o2 += s[k] * lvf[(size_t(k) * kv + h / per) * dim + i];
                                ref[(size_t(t) * n_head + h) * dim + i] = o2 / sum;
                            }
                        }
                    for (int dec = 0; dec < 2; ++dec) {
                        setenv("STRATA_SYCL_ATTN_DEC", dec ? "1" : "0", 1);
                        strata::poly::attend(eq, ek, ev, lp, rows, es, rows, eo, dim, n_head, kv, scale, nullptr, 0, 0, whole, nullptr, 0, ls_n);
                        std::vector<float> o(ref.size());
                        q.memcpy(o.data(), eo, o.size() * 4).wait();
                        double e2 = 0, w = 0;
                        for (size_t i = 0; i < o.size(); ++i) {
                            const double e = std::fabs(o[i] - ref[i]);
                            e2 += e * e, w = std::max(w, e);
                        }
                        rms[ri][whole][dec] += std::sqrt(e2 / o.size()) / draws;
                        worst[ri][whole][dec] = std::max(worst[ri][whole][dec], w);
                    }
                }
            sycl::free(ek, q), sycl::free(ev, q), sycl::free(eq, q), sycl::free(eo, q), sycl::free(es, q);
        }
        for (int ri = 0; ri < 3; ++ri)
            for (int whole = 0; whole < 2; ++whole) {
                const double* r = rms[ri][whole];
                const double* w = worst[ri][whole];
                const bool ok = w[0] < 1e-4 && w[1] < 1e-4 && r[1] <= 2 * r[0];
                bad += !ok;
                std::printf("%lld keys, rows %d whole %d, %d draws: RMS attend_kernel %.2e, attend_dec_kernel %.2e; worst %.2e, %.2e %s\n",
                            lp + 1, ri == 2 ? 4 : ri + 1, whole, draws, r[0], r[1], w[0], w[1], ok ? "ok" : "FAIL");
            }
    }
    // A row comes out with the same bits alone and among a call's other rows: windows of guesses of 2 to 8 rows, and a
    // recording's room (`at`, keys past the rows), against each row's call alone, bit for bit, at places where the
    // runs of keys of a call and of its rows alone used to part (ATT_DEC_FROM, run boundaries), through both decode
    // kernels and with a sliding window.  (A recording below ATT_DEC_FROM keys takes the kernel its room chooses.)
    {
        const int wkeys = 4500, wrows_max = 8, chunk = 8;
        std::mt19937 wr(7);
        std::vector<uint16_t> wk(size_t(wkeys) * kv * dim), wv(wk.size());
        for (size_t i = 0; i < wk.size(); ++i) {
            wk[i] = sycl::bit_cast<uint16_t>(sycl::half(nd(wr)));
            wv[i] = sycl::bit_cast<uint16_t>(sycl::half(nd(wr)));
        }
        std::vector<float> wq(size_t(wrows_max) * n_head * dim);
        for (auto& v : wq) v = 2.0f * nd(wr);
        auto* fk = sycl::malloc_device<uint16_t>(wk.size(), q);
        auto* fv = sycl::malloc_device<uint16_t>(wv.size(), q);
        auto* fq = sycl::malloc_device<float>(wq.size(), q);
        auto* fo = sycl::malloc_device<float>(wq.size(), q);
        auto* fs = sycl::malloc_device<float>(size_t(chunk) * n_head * wkeys, q);
        auto* fat = sycl::malloc_device<long long>(1, q);
        q.memcpy(fk, wk.data(), wk.size() * 2).wait();
        q.memcpy(fv, wv.data(), wv.size() * 2).wait();
        q.memcpy(fq, wq.data(), wq.size() * 4).wait();
        const size_t hrow = size_t(n_head) * dim;
        int checked = 0, parted = 0;
        for (int dec = 0; dec < 2; ++dec) {
            setenv("STRATA_SYCL_ATTN_DEC", dec ? "1" : "0", 1);
            for (int window : {0, 700})
                for (long long wp : {250LL, 2040LL, 2300LL, 4090LL, 4350LL})
                    for (int rows : {2, 3, 5, 8})
                        for (int rec = 0; rec < 2; ++rec) {
                            if (rec && wp + 1 < 2048) continue;
                            const int room = rec ? int(wp) + rows + 120 : 0;
                            if (rec) q.memcpy(fat, &wp, sizeof(wp)).wait();
                            strata::poly::attend(fq, fk, fv, wp, rows, fs, chunk, fo, dim, n_head, kv, scale, nullptr,
                                                 window, 0, false, rec ? fat : nullptr, room);
                            std::vector<float> all(size_t(rows) * hrow), one(hrow);
                            q.memcpy(all.data(), fo, all.size() * 4).wait();
                            for (int t = 0; t < rows; ++t) {
                                strata::poly::attend(fq + size_t(t) * hrow, fk, fv, wp + t, 1, fs, chunk, fo, dim, n_head,
                                                     kv, scale, nullptr, window);
                                q.memcpy(one.data(), fo, one.size() * 4).wait();
                                ++checked;
                                if (std::memcmp(one.data(), all.data() + size_t(t) * hrow, hrow * 4)) {
                                    ++parted;
                                    if (parted <= 8)
                                        std::printf("row %d of %d at %lld (window %d, dec %d, room %d) parts from it alone\n",
                                                    t, rows, wp, window, dec, room);
                                }
                            }
                        }
        }
        std::printf("rows in company against alone: %d of %d the same bits %s\n", checked - parted, checked,
                    parted ? "FAIL" : "ok");
        bad += parted > 0;
        sycl::free(fk, q), sycl::free(fv, q), sycl::free(fq, q), sycl::free(fo, q), sycl::free(fs, q), sycl::free(fat, q);
    }
    unsetenv("STRATA_SYCL_ATTN_DEC");
    // Q8_0 cache store kernels (store_q8, store_q8_at, store_q8_rows) and attend(Kvq8) parity
    {
        auto h_q8_block = [](const float* xr, int8_t* cr, uint16_t* sc) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j)
                if (!std::isnan(xr[j])) amax = std::fmax(amax, std::fabs(xr[j]));
            const float d = amax > 0.0f ? std::fmin(amax / 127.0f, 515.5f) : 0.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            *sc = sycl::bit_cast<uint16_t>(sycl::half(d));
            for (int j = 0; j < 32; ++j) {
                if (std::isnan(xr[j])) { cr[j] = 0; continue; }
                float v = std::rint(xr[j] * id);
                v = std::fmin(std::fmax(v, -127.0f), 127.0f);
                cr[j] = static_cast<int8_t>(v);
            }
        };
        const int n = kv * dim, nb = n / 32, rs = n + 64, rsb = rs / 32, cap_rows = 24, n_rows = 8;
        std::mt19937 qr(42);
        std::vector<float> hx(size_t(n_rows) * n);
        for (auto& v : hx) v = nd(qr) * 2.5f;
        // Edge blocks in row 0: all-zero, NaN, and extreme outlier (> 127 * 515.5)
        for (int j = 0; j < 32; ++j) hx[j] = 0.0f;
        hx[32 + 0] = std::numeric_limits<float>::quiet_NaN();
        hx[32 + 1] = 1.0f;
        hx[64 + 0] = 1.0e6f;
        hx[64 + 1] = -std::numeric_limits<float>::infinity();
        hx[64 + 2] = 515.5f * 10.0f;
        std::vector<int8_t> ref_c(size_t(cap_rows) * rs, 77), got_c(ref_c.size(), 0);
        std::vector<uint16_t> ref_s(size_t(cap_rows) * rsb, 0x1234), got_s(ref_s.size(), 0);
        for (int r = 0; r < n_rows; ++r)
            for (int b = 0; b < nb; ++b)
                h_q8_block(hx.data() + size_t(r) * n + b * 32,
                           ref_c.data() + size_t(r + 3) * rs + b * 32,
                           ref_s.data() + size_t(r + 3) * rsb + b);
        auto* dx = sycl::malloc_device<float>(hx.size(), q);
        auto* dc = sycl::malloc_device<int8_t>(ref_c.size(), q);
        auto* ds = sycl::malloc_device<uint16_t>(ref_s.size(), q);
        auto* dat = sycl::malloc_device<long long>(16, q);
        q.memcpy(dx, hx.data(), hx.size() * 4).wait();
        q.fill<int8_t>(dc, 77, ref_c.size()).wait();
        q.fill<uint16_t>(ds, 0x1234, ref_s.size()).wait();
        strata::poly::store_q8(dx, dc, ds, n, 3, n_rows, nullptr, rs);
        q.memcpy(got_c.data(), dc, got_c.size()).wait();
        q.memcpy(got_s.data(), ds, got_s.size() * 2).wait();
        const bool ok_s = (got_c == ref_c && got_s == ref_s);
        std::printf("store_q8 (rs=%d, NaN/inf/zero/clamp): %s\n", rs, ok_s ? "ok" : "FAIL");
        bad += !ok_s;

        // store_q8_at with ring wrap
        const int ring = 6;
        const long long at_pos = 4;
        std::vector<int8_t> ref_ac(size_t(ring) * rs, 55), got_ac(ref_ac.size(), 0);
        std::vector<uint16_t> ref_as(size_t(ring) * rsb, 0x2345), got_as(ref_as.size(), 0);
        for (int r = 0; r < 5; ++r) {
            const int dst_r = int((at_pos + r) % ring);
            for (int b = 0; b < nb; ++b)
                h_q8_block(hx.data() + size_t(r) * n + b * 32,
                           ref_ac.data() + size_t(dst_r) * rs + b * 32,
                           ref_as.data() + size_t(dst_r) * rsb + b);
        }
        q.memcpy(dat, &at_pos, sizeof(at_pos)).wait();
        q.fill<int8_t>(dc, 55, ref_ac.size()).wait();
        q.fill<uint16_t>(ds, 0x2345, ref_as.size()).wait();
        strata::poly::store_q8_at(dx, dc, ds, n, dat, 5, ring, nullptr, rs);
        q.memcpy(got_ac.data(), dc, got_ac.size()).wait();
        q.memcpy(got_as.data(), ds, got_as.size() * 2).wait();
        const bool ok_at = (got_ac == ref_ac && got_as == ref_as);
        std::printf("store_q8_at (ring=%d, rs=%d): %s\n", ring, rs, ok_at ? "ok" : "FAIL");
        bad += !ok_at;

        // store_q8_rows (3 sequences)
        const int m_rows = 3;
        long long h_at[6] = {2, 0, 5, 0, 1, 0};
        q.memcpy(dat, h_at, sizeof(h_at)).wait();
        int8_t* rc_d[m_rows];
        uint16_t* rs_d[m_rows];
        strata::poly::RowCaches rc{};
        rc.rs = rs;
        for (int i = 0; i < m_rows; ++i) {
            rc_d[i] = sycl::malloc_device<int8_t>(size_t(8) * rs, q);
            rs_d[i] = sycl::malloc_device<uint16_t>(size_t(8) * rsb, q);
            q.memset(rc_d[i], 0, size_t(8) * rs).wait();
            q.memset(rs_d[i], 0, size_t(8) * rsb * 2).wait();
            rc.codes[i] = rc_d[i];
            rc.scales[i] = rs_d[i];
        }
        strata::poly::store_q8_rows(dx, rc, n, dat, m_rows, nullptr);
        q.wait();
        bool ok_rows = true;
        for (int i = 0; i < m_rows; ++i) {
            std::vector<int8_t> rc_ref(size_t(8) * rs, 0), rc_got(size_t(8) * rs, 0);
            std::vector<uint16_t> rs_ref(size_t(8) * rsb, 0), rs_got(size_t(8) * rsb, 0);
            for (int b = 0; b < nb; ++b)
                h_q8_block(hx.data() + size_t(i) * n + b * 32,
                           rc_ref.data() + size_t(h_at[2 * i]) * rs + b * 32,
                           rs_ref.data() + size_t(h_at[2 * i]) * rsb + b);
            q.memcpy(rc_got.data(), rc_d[i], rc_got.size()).wait();
            q.memcpy(rs_got.data(), rs_d[i], rs_got.size() * 2).wait();
            ok_rows = ok_rows && (rc_got == rc_ref && rs_got == rs_ref);
            sycl::free(rc_d[i], q), sycl::free(rs_d[i], q);
        }
        std::printf("store_q8_rows (3 seqs, rs=%d): %s\n", rs, ok_rows ? "ok" : "FAIL");
        bad += !ok_rows;

        // attend() reading Kvq8 populated by store_q8 vs double host reference
        const int akeys = 640;
        std::vector<float> hkf(size_t(akeys) * n), hvf(size_t(akeys) * n), hq8(size_t(n_head) * dim);
        for (auto& v : hkf) v = nd(qr);
        for (auto& v : hvf) v = nd(qr);
        for (auto& v : hq8) v = nd(qr);
        auto* dkf = sycl::malloc_device<float>(hkf.size(), q);
        auto* dvf = sycl::malloc_device<float>(hvf.size(), q);
        auto* dkc = sycl::malloc_device<int8_t>(size_t(akeys) * n, q);
        auto* dks = sycl::malloc_device<uint16_t>(size_t(akeys) * nb, q);
        auto* dvc = sycl::malloc_device<int8_t>(size_t(akeys) * n, q);
        auto* dvs = sycl::malloc_device<uint16_t>(size_t(akeys) * nb, q);
        auto* dq8 = sycl::malloc_device<float>(hq8.size(), q);
        auto* do8 = sycl::malloc_device<float>(hq8.size(), q);
        auto* dsc8 = sycl::malloc_device<float>(size_t(n_head) * akeys, q);
        q.memcpy(dkf, hkf.data(), hkf.size() * 4).wait();
        q.memcpy(dvf, hvf.data(), hvf.size() * 4).wait();
        q.memcpy(dq8, hq8.data(), hq8.size() * 4).wait();
        strata::poly::store_q8(dkf, dkc, dks, n, 0, akeys, nullptr);
        strata::poly::store_q8(dvf, dvc, dvs, n, 0, akeys, nullptr);
        const strata::poly::Kvq8 kq8{dkc, dks, (size_t) n}, vq8{dvc, dvs, (size_t) n};
        strata::poly::attend(dq8, nullptr, nullptr, akeys - 1, 1, dsc8, 1, do8, dim, n_head, kv, scale,
                             nullptr, 0, 0, false, nullptr, 0, size_t(n_head) * akeys, kq8, vq8);
        std::vector<int8_t> hkc(size_t(akeys) * n), hvc(size_t(akeys) * n);
        std::vector<uint16_t> hks(size_t(akeys) * nb), hvs(size_t(akeys) * nb);
        std::vector<float> ho8(hq8.size());
        q.memcpy(hkc.data(), dkc, hkc.size()).wait();
        q.memcpy(hks.data(), dks, hks.size() * 2).wait();
        q.memcpy(hvc.data(), dvc, hvc.size()).wait();
        q.memcpy(hvs.data(), dvs, hvs.size() * 2).wait();
        q.memcpy(ho8.data(), do8, ho8.size() * 4).wait();
        auto dq_at = [&](const std::vector<int8_t>& c, const std::vector<uint16_t>& s, int k, int kvh, int d) {
            const int idx = kvh * dim + d;
            return double(c[size_t(k) * n + idx]) * double(float(sycl::bit_cast<sycl::half>(s[size_t(k) * nb + idx / 32])));
        };
        double worst = 0.0;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / per;
            std::vector<double> sc(akeys);
            double mx = -1e300;
            for (int k = 0; k < akeys; ++k) {
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += double(hq8[size_t(h) * dim + d]) * dq_at(hkc, hks, k, kvh, d);
                sc[k] = dot * scale;
                mx = std::max(mx, sc[k]);
            }
            double sum = 0.0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (int k = 0; k < akeys; ++k) acc += sc[k] * dq_at(hvc, hvs, k, kvh, d);
                worst = std::max(worst, std::fabs(acc / sum - ho8[size_t(h) * dim + d]));
            }
        }
        const bool ok_a = worst < 1e-4;
        std::printf("attend(Kvq8) %d keys: worst error %.2e %s\n", akeys, worst, ok_a ? "ok" : "FAIL");
        bad += !ok_a;

        // attend_batch() reading Kvq8 via kwork/vwork FP16 dequant + attend_batch_mkl
        const int brows = 64;
        std::vector<float> hqb(size_t(brows) * n_head * dim), hob(size_t(brows) * n_head * dim);
        for (auto& v : hqb) v = nd(qr);
        const size_t work_h = size_t(brows) * n;
        const size_t sc_n = size_t(n_head) * brows * brows * 2 + 128;
        const size_t wk_n = size_t(brows) * n_head * (dim + dim / 2 + 4) + 64;
        auto* dqb = sycl::malloc_device<float>(hqb.size(), q);
        auto* dob = sycl::malloc_device<float>(hob.size(), q);
        auto* dkw = sycl::malloc_device<uint16_t>(work_h, q);
        auto* dvw = sycl::malloc_device<uint16_t>(work_h, q);
        auto* dscb = sycl::malloc_device<float>(sc_n, q);
        auto* dwkb = sycl::malloc_device<float>(wk_n, q);
        q.memcpy(dqb, hqb.data(), hqb.size() * 4).wait();
        strata::poly::attend_batch(nullptr, dqb, nullptr, nullptr, 0, brows, dscb, sc_n, dwkb, dob, dim, n_head, kv,
                                   scale, nullptr, 0, 0, false, kq8, vq8, dkw, dvw, work_h);
        q.memcpy(hob.data(), dob, hob.size() * 4).wait();
        double worst_b = 0.0, mag_b = 0.0;
        for (int t = 0; t < brows; ++t)
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / per;
                std::vector<double> sc(t + 1);
                double mx = -1e300;
                for (int k = 0; k <= t; ++k) {
                    double dot = 0.0;
                    for (int d = 0; d < dim; ++d)
                        dot += double(hqb[(size_t(t) * n_head + h) * dim + d]) * dq_at(hkc, hks, k, kvh, d);
                    sc[k] = dot * scale;
                    mx = std::max(mx, sc[k]);
                }
                double sum = 0.0;
                for (double& v : sc) sum += (v = std::exp(v - mx));
                for (int d = 0; d < dim; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k <= t; ++k) acc += sc[k] * dq_at(hvc, hvs, k, kvh, d);
                    const double ref = acc / sum;
                    mag_b = std::max(mag_b, std::fabs(ref));
                    worst_b = std::max(worst_b, std::fabs(ref - hob[(size_t(t) * n_head + h) * dim + d]));
                }
            }
        const bool ok_b = worst_b <= 1e-3 * mag_b;
        std::printf("attend_batch(Kvq8, kwork/vwork) %d rows: max |out| %.4f, worst err %.2e (%.2e of max) %s\n",
                    brows, mag_b, worst_b, worst_b / mag_b, ok_b ? "ok" : "FAIL");
        bad += !ok_b;
        sycl::free(dqb, q), sycl::free(dob, q), sycl::free(dkw, q), sycl::free(dvw, q);
        sycl::free(dscb, q), sycl::free(dwkb, q);
        sycl::free(dx, q), sycl::free(dc, q), sycl::free(ds, q), sycl::free(dat, q);
        sycl::free(dkf, q), sycl::free(dvf, q), sycl::free(dkc, q), sycl::free(dks, q);
        sycl::free(dvc, q), sycl::free(dvs, q), sycl::free(dq8, q), sycl::free(do8, q), sycl::free(dsc8, q);
    }
    // LFM2 shape (dim=64, n_head=32, kv=8, per=4):
    // (a) attend_dec64_kernel (FP16 & Q8_0) parity across short, 4K, 8K + bit-exactness rows=4 vs rows=1
    // (b) chunked attend_batch(Kvq8) above work_halves (2048 rows) at 4096 and 8192 keys + padded rs
    {
        const int ld = 64, lnh = 32, lkv = 8, lper = lnh / lkv, lrow = lkv * ld, lnb = lrow / 32;
        const float lscale = 1.0f / std::sqrt(float(ld));
        const int lmax_keys = 8192;
        std::mt19937 lr(2026);
        std::normal_distribution<float> lnd(0.f, 1.f);
        std::vector<float> hkf(size_t(lmax_keys) * lrow), hvf(size_t(lmax_keys) * lrow);
        std::vector<uint16_t> hkh(hkf.size()), hvh(hvf.size());
        for (size_t i = 0; i < hkf.size(); ++i) {
            sycl::half a(lnd(lr)), b(lnd(lr));
            hkh[i] = sycl::bit_cast<uint16_t>(a);
            hvh[i] = sycl::bit_cast<uint16_t>(b);
            hkf[i] = float(a);
            hvf[i] = float(b);
        }
        const int brows = 512;
        std::vector<float> hq(size_t(brows) * lnh * ld);
        for (auto& v : hq) v = lnd(lr);

        auto* dkf = sycl::malloc_device<float>(hkf.size(), q);
        auto* dvf = sycl::malloc_device<float>(hvf.size(), q);
        auto* dkh = sycl::malloc_device<uint16_t>(hkh.size(), q);
        auto* dvh = sycl::malloc_device<uint16_t>(hvh.size(), q);
        auto* dq = sycl::malloc_device<float>(hq.size(), q);
        auto* dout = sycl::malloc_device<float>(hq.size(), q);
        auto* dref = sycl::malloc_device<float>(hq.size(), q);
        const size_t lrs = lrow + 64, lrsb = lrs / 32;
        auto* dkc = sycl::malloc_device<int8_t>(size_t(lmax_keys) * lrs, q);
        auto* dks = sycl::malloc_device<uint16_t>(size_t(lmax_keys) * lrsb, q);
        auto* dvc = sycl::malloc_device<int8_t>(size_t(lmax_keys) * lrs, q);
        auto* dvs = sycl::malloc_device<uint16_t>(size_t(lmax_keys) * lrsb, q);
        const size_t lsc_n = size_t(16) << 20;
        auto* dsc = sycl::malloc_device<float>(lsc_n, q);
        const size_t lwk_n = size_t(brows) * lnh * (ld + ld / 2 + 1) + 3 * size_t(brows) * lnh;
        auto* dwk = sycl::malloc_device<float>(lwk_n, q);
        const size_t work_h = size_t(2048) * lrow;   // matches Lfm2Moe::kQ8WorkRows = 2048
        auto* dkw = sycl::malloc_device<uint16_t>(work_h, q);
        auto* dvw = sycl::malloc_device<uint16_t>(work_h, q);
        q.memcpy(dkf, hkf.data(), hkf.size() * 4).wait();
        q.memcpy(dvf, hvf.data(), hvf.size() * 4).wait();
        q.memcpy(dkh, hkh.data(), hkh.size() * 2).wait();
        q.memcpy(dvh, hvh.data(), hvh.size() * 2).wait();
        q.memcpy(dq, hq.data(), hq.size() * 4).wait();
        strata::poly::store_q8(dkf, dkc, dks, lrow, 0, lmax_keys, nullptr, lrs);
        strata::poly::store_q8(dvf, dvc, dvs, lrow, 0, lmax_keys, nullptr, lrs);
        q.wait();
        std::vector<int8_t> hkc(size_t(lmax_keys) * lrs), hvc(size_t(lmax_keys) * lrs);
        std::vector<uint16_t> hks(size_t(lmax_keys) * lrsb), hvs(size_t(lmax_keys) * lrsb);
        q.memcpy(hkc.data(), dkc, hkc.size()).wait();
        q.memcpy(hks.data(), dks, hks.size() * 2).wait();
        q.memcpy(hvc.data(), dvc, hvc.size()).wait();
        q.memcpy(hvs.data(), dvs, hvs.size() * 2).wait();
        const strata::poly::Kvq8 kq8{dkc, dks, lrs}, vq8{dvc, dvs, lrs};
        auto dq_at = [&](const std::vector<int8_t>& c, const std::vector<uint16_t>& s, int k, int kvh, int d) {
            const int idx = kvh * ld + d;
            return double(c[size_t(k) * lrs + idx]) * double(float(sycl::bit_cast<sycl::half>(s[size_t(k) * lrsb + idx / 32])));
        };

        // (a) dim=64 decode FP16 & Q8_0 across short, 4K, 8K
        for (int is_q8 = 0; is_q8 < 2; ++is_q8) {
            for (long long lp : {17LL, 127LL, 300LL, 4095LL, 8188LL}) {
                const int nrows = 4;
                setenv("STRATA_SYCL_ATTN_DEC", "1", 1);
                strata::poly::attend(dq, is_q8 ? nullptr : dkh, is_q8 ? nullptr : dvh, lp, nrows, dsc, nrows, dout,
                                     ld, lnh, lkv, lscale, nullptr, 0, 0, false, nullptr, 0, lsc_n,
                                     is_q8 ? kq8 : strata::poly::Kvq8{}, is_q8 ? vq8 : strata::poly::Kvq8{});
                std::vector<float> got(size_t(nrows) * lnh * ld), one(size_t(lnh) * ld);
                q.memcpy(got.data(), dout, got.size() * 4).wait();
                double worst = 0.0;
                int parted = 0;
                for (int t = 0; t < nrows; ++t) {
                    const long long p = lp + t;
                    // bit-exactness against rows=1 (for positions well inside one kernel path)
                    if (lp >= 256 || lp + nrows < 256) {
                        strata::poly::attend(dq + size_t(t) * lnh * ld, is_q8 ? nullptr : dkh, is_q8 ? nullptr : dvh,
                                             p, 1, dsc, 1, dref, ld, lnh, lkv, lscale, nullptr, 0, 0, false, nullptr, 0,
                                             lsc_n, is_q8 ? kq8 : strata::poly::Kvq8{}, is_q8 ? vq8 : strata::poly::Kvq8{});
                        q.memcpy(one.data(), dref, one.size() * 4).wait();
                        if (std::memcmp(one.data(), got.data() + size_t(t) * lnh * ld, one.size() * 4)) ++parted;
                    }
                    // double host reference
                    for (int h = 0; h < lnh; ++h) {
                        const int kvh = h / lper;
                        std::vector<double> sc(size_t(p) + 1);
                        double mx = -1e300;
                        for (long long k = 0; k <= p; ++k) {
                            double dot = 0.0;
                            for (int d = 0; d < ld; ++d) {
                                const double kv_v = is_q8 ? dq_at(hkc, hks, int(k), kvh, d)
                                                          : double(hkf[size_t(k) * lrow + size_t(kvh) * ld + d]);
                                dot += double(hq[(size_t(t) * lnh + h) * ld + d]) * kv_v;
                            }
                            sc[size_t(k)] = dot * lscale;
                            mx = std::max(mx, sc[size_t(k)]);
                        }
                        double sum = 0.0;
                        for (double& v : sc) sum += (v = std::exp(v - mx));
                        for (int d = 0; d < ld; ++d) {
                            double acc = 0.0;
                            for (long long k = 0; k <= p; ++k) {
                                const double vv = is_q8 ? dq_at(hvc, hvs, int(k), kvh, d)
                                                        : double(hvf[size_t(k) * lrow + size_t(kvh) * ld + d]);
                                acc += sc[size_t(k)] * vv;
                            }
                            worst = std::max(worst, std::fabs(acc / sum - got[(size_t(t) * lnh + h) * ld + d]));
                        }
                    }
                }
                const bool ok = worst < 1e-4 && parted == 0;
                bad += !ok;
                std::printf("attend dim=64 %-4s pos=%4lld rows=%d: worst err %.2e, parted %d %s\n",
                            is_q8 ? "q8_0" : "fp16", lp, nrows, worst, parted, ok ? "ok" : "FAIL");
            }
        }
        // (b) attend_batch(Kvq8) with work_halves = 2048 rows (single chunk + multi-chunk 4096 & 8192 keys, padded rs)
        for (int64_t bpos : {0LL, 2000LL, 3584LL, 7680LL}) {
            strata::poly::attend_batch(nullptr, dq, nullptr, nullptr, bpos, brows, dsc, lsc_n, dwk, dout, ld, lnh,
                                       lkv, lscale, nullptr, 0, 0, false, kq8, vq8, dkw, dvw, work_h);
            setenv("STRATA_SYCL_ATTN_DEC", "0", 1);
            strata::poly::attend(dq, nullptr, nullptr, bpos, brows, dsc, brows, dref, ld, lnh, lkv, lscale, nullptr,
                                 0, 0, false, nullptr, 0, lsc_n, kq8, vq8);
            std::vector<float> got(size_t(brows) * lnh * ld), ref(got.size());
            q.memcpy(got.data(), dout, got.size() * 4).wait();
            q.memcpy(ref.data(), dref, ref.size() * 4).wait();
            double worst = 0.0, mag = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                mag = std::max(mag, std::fabs(double(ref[i])));
                worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
            }
            // Spot-check double-precision host reference on boundary tokens/heads
            double worst_h = 0.0;
            for (int t : {0, 47, 48, 255, 511}) {
                const long long p = bpos + t;
                for (int h : {0, 15, 31}) {
                    const int kvh = h / lper;
                    std::vector<double> sc(size_t(p) + 1);
                    double mx = -1e300;
                    for (long long k = 0; k <= p; ++k) {
                        double dot = 0.0;
                        for (int d = 0; d < ld; ++d)
                            dot += double(hq[(size_t(t) * lnh + h) * ld + d]) * dq_at(hkc, hks, int(k), kvh, d);
                        sc[size_t(k)] = dot * lscale;
                        mx = std::max(mx, sc[size_t(k)]);
                    }
                    double sum = 0.0;
                    for (double& v : sc) sum += (v = std::exp(v - mx));
                    for (int d = 0; d < ld; ++d) {
                        double acc = 0.0;
                        for (long long k = 0; k <= p; ++k) acc += sc[size_t(k)] * dq_at(hvc, hvs, int(k), kvh, d);
                        worst_h = std::max(worst_h, std::fabs(acc / sum - got[(size_t(t) * lnh + h) * ld + d]));
                    }
                }
            }
            const bool ok = worst <= 2e-3 * mag && worst_h <= 2e-3 * mag;
            bad += !ok;
            std::printf("attend_batch(Kvq8) dim=64 keys=%4lld (rs=%zu): max %.4f, vs attend %.2e (%.2e), vs fp64 %.2e %s\n",
                        (long long) (bpos + brows), lrs, mag, worst, worst / mag, worst_h, ok ? "ok" : "FAIL");
        }
        unsetenv("STRATA_SYCL_ATTN_DEC");
        sycl::free(dkf, q), sycl::free(dvf, q), sycl::free(dkh, q), sycl::free(dvh, q);
        sycl::free(dq, q), sycl::free(dout, q), sycl::free(dref, q);
        sycl::free(dkc, q), sycl::free(dks, q), sycl::free(dvc, q), sycl::free(dvs, q);
        sycl::free(dsc, q), sycl::free(dwk, q), sycl::free(dkw, q), sycl::free(dvw, q);
    }
    // Flint shape (dim=128, n_head=32, kv=4, per=8, sinks!=null):
    // attend_batch (FP16 & Q8_0) for full attention (multi-chunk 4K) and sliding-window ring attention (wraparound).
    {
        const int fd = 128, fnh = 32, fkv = 4, frow = fkv * fd;
        const float fscale = 1.0f / std::sqrt(float(fd));
        const int fwin = 513, frows = 512, fring = fwin + frows;   // 1025, matches Flint::alloc_caches()
        const int fmax_keys = 4096;
        std::mt19937 fr(1337);
        std::normal_distribution<float> fnd(0.f, 1.f);
        std::vector<float> fkf(size_t(fmax_keys) * frow), fvf(fkf.size());
        std::vector<uint16_t> fkh(fkf.size()), fvh(fvf.size());
        for (size_t i = 0; i < fkf.size(); ++i) {
            sycl::half a(fnd(fr)), b(fnd(fr));
            fkh[i] = sycl::bit_cast<uint16_t>(a);
            fvh[i] = sycl::bit_cast<uint16_t>(b);
            fkf[i] = float(a);
            fvf[i] = float(b);
        }
        std::vector<float> fq(size_t(frows) * fnh * fd), fsinks(fnh);
        for (auto& v : fq) v = fnd(fr);
        for (int h = 0; h < fnh; ++h) fsinks[h] = fnd(fr) * 2.0f + (h == 0 ? 5.0f : 0.0f);

        auto* dkf = sycl::malloc_device<float>(fkf.size(), q);
        auto* dvf = sycl::malloc_device<float>(fvf.size(), q);
        auto* dkh = sycl::malloc_device<uint16_t>(fkh.size(), q);
        auto* dvh = sycl::malloc_device<uint16_t>(fvh.size(), q);
        auto* dkrh = sycl::malloc_device<uint16_t>(size_t(fring) * frow, q);
        auto* dvrh = sycl::malloc_device<uint16_t>(size_t(fring) * frow, q);
        auto* dkc = sycl::malloc_device<int8_t>(size_t(fmax_keys) * frow, q);
        auto* dks = sycl::malloc_device<uint16_t>(size_t(fmax_keys) * (frow / 32), q);
        auto* dvc = sycl::malloc_device<int8_t>(size_t(fmax_keys) * frow, q);
        auto* dvs = sycl::malloc_device<uint16_t>(size_t(fmax_keys) * (frow / 32), q);
        auto* dkrc = sycl::malloc_device<int8_t>(size_t(fring) * frow, q);
        auto* dkrs = sycl::malloc_device<uint16_t>(size_t(fring) * (frow / 32), q);
        auto* dvrc = sycl::malloc_device<int8_t>(size_t(fring) * frow, q);
        auto* dvrs = sycl::malloc_device<uint16_t>(size_t(fring) * (frow / 32), q);
        auto* dq = sycl::malloc_device<float>(fq.size(), q);
        auto* dsinks = sycl::malloc_device<float>(fnh, q);
        auto* dout = sycl::malloc_device<float>(fq.size(), q);
        auto* dref = sycl::malloc_device<float>(fq.size(), q);
        const size_t fsc_n = size_t(16) << 20;
        auto* dsc = sycl::malloc_device<float>(fsc_n, q);
        const size_t fwk_n = size_t(frows) * fnh * (fd + fd / 2 + 1) + 3 * size_t(frows) * fnh;
        auto* dwk = sycl::malloc_device<float>(fwk_n, q);
        const size_t fwork_h = size_t(2048) * frow;
        auto* dkw = sycl::malloc_device<uint16_t>(fwork_h, q);
        auto* dvw = sycl::malloc_device<uint16_t>(fwork_h, q);

        q.memcpy(dkf, fkf.data(), fkf.size() * 4).wait();
        q.memcpy(dvf, fvf.data(), fvf.size() * 4).wait();
        q.memcpy(dkh, fkh.data(), fkh.size() * 2).wait();
        q.memcpy(dvh, fvh.data(), fvh.size() * 2).wait();
        q.memcpy(dq, fq.data(), fq.size() * 4).wait();
        q.memcpy(dsinks, fsinks.data(), fnh * 4).wait();
        strata::poly::store_q8(dkf, dkc, dks, frow, 0, fmax_keys, nullptr);
        strata::poly::store_q8(dvf, dvc, dvs, frow, 0, fmax_keys, nullptr);
        q.wait();

        const strata::poly::Kvq8 kq_full{dkc, dks}, vq_full{dvc, dvs};
        const strata::poly::Kvq8 kq_ring{dkrc, dkrs}, vq_ring{dvrc, dvrs};
        struct FCase { const char* name; int64_t pos; int win; int ring; };
        const FCase fcases[] = {
            {"full-512", 0, 0, 0},
            {"full-4096", 3584, 0, 0},
            {"swa-start", 0, fwin, fring},
            {"swa-wrap", 3584, fwin, fring},
        };
        for (const FCase& fc : fcases) {
            if (fc.ring > 0) {
                const int64_t end = fc.pos + frows;
                const int64_t lo = std::max<int64_t>(0, end - fc.ring);
                for (int64_t p = lo; p < end; ++p) {
                    const int64_t rr = p % fc.ring;
                    q.memcpy(dkrh + size_t(rr) * frow, dkh + size_t(p) * frow, size_t(frow) * 2);
                    q.memcpy(dvrh + size_t(rr) * frow, dvh + size_t(p) * frow, size_t(frow) * 2);
                    q.memcpy(dkrc + size_t(rr) * frow, dkc + size_t(p) * frow, size_t(frow));
                    q.memcpy(dkrs + size_t(rr) * (frow / 32), dks + size_t(p) * (frow / 32), size_t(frow / 32) * 2);
                    q.memcpy(dvrc + size_t(rr) * frow, dvc + size_t(p) * frow, size_t(frow));
                    q.memcpy(dvrs + size_t(rr) * (frow / 32), dvs + size_t(p) * (frow / 32), size_t(frow / 32) * 2);
                }
                q.wait();
            }
            for (int is_q8 = 0; is_q8 < 2; ++is_q8) {
                const uint16_t* kc = is_q8 ? nullptr : (fc.ring ? dkrh : dkh);
                const uint16_t* vc = is_q8 ? nullptr : (fc.ring ? dvrh : dvh);
                const strata::poly::Kvq8 kq = is_q8 ? (fc.ring ? kq_ring : kq_full) : strata::poly::Kvq8{};
                const strata::poly::Kvq8 vq = is_q8 ? (fc.ring ? vq_ring : vq_full) : strata::poly::Kvq8{};
                strata::poly::attend_batch(nullptr, dq, kc, vc, fc.pos, frows, dsc, fsc_n, dwk, dout, fd, fnh, fkv,
                                           fscale, nullptr, fc.win, fc.ring, false, kq, vq, is_q8 ? dkw : nullptr,
                                           is_q8 ? dvw : nullptr, is_q8 ? fwork_h : 0, dsinks);
                setenv("STRATA_SYCL_ATTN_DEC", "0", 1);
                strata::poly::attend(dq, kc, vc, fc.pos, frows, dsc, frows, dref, fd, fnh, fkv, fscale, nullptr,
                                     fc.win, fc.ring, false, nullptr, 0, fsc_n, kq, vq, dsinks);
                std::vector<float> got(fq.size()), ref(fq.size());
                q.memcpy(got.data(), dout, got.size() * 4).wait();
                q.memcpy(ref.data(), dref, ref.size() * 4).wait();
                double worst = 0.0, mag = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    mag = std::max(mag, std::fabs(double(ref[i])));
                    worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
                }
                const bool ok = worst <= 2e-3 * mag;
                bad += !ok;
                std::printf("attend_batch dim=128 %-4s %-9s (win=%d ring=%d sinks): max %.4f, err %.2e (%.2e) %s\n",
                            is_q8 ? "q8_0" : "fp16", fc.name, fc.win, fc.ring, mag, worst, worst / mag, ok ? "ok" : "FAIL");
            }
        }
        unsetenv("STRATA_SYCL_ATTN_DEC");
        // attend_dec128_kernel (FP16 & Q8_0, full & SWA+ring, sinks) vs attend_kernel<4> and rows=1 parity
        {
            const int drows = 4;
            struct DCase { const char* name; int64_t pos; int win; int ring; };
            const DCase dcases[] = {
                {"full-300", 300, 0, 0},
                {"full-4092", 4092, 0, 0},
                {"swa-300", 300, fwin, fring},
                {"swa-4092", 4092, fwin, fring},
            };
            for (const DCase& dc : dcases) {
                if (dc.ring > 0) {
                    const int64_t end = dc.pos + drows;
                    const int64_t lo = std::max<int64_t>(0, end - dc.ring);
                    for (int64_t p = lo; p < end; ++p) {
                        const int64_t rr = p % dc.ring;
                        q.memcpy(dkrh + size_t(rr) * frow, dkh + size_t(p) * frow, size_t(frow) * 2);
                        q.memcpy(dvrh + size_t(rr) * frow, dvh + size_t(p) * frow, size_t(frow) * 2);
                        q.memcpy(dkrc + size_t(rr) * frow, dkc + size_t(p) * frow, size_t(frow));
                        q.memcpy(dkrs + size_t(rr) * (frow / 32), dks + size_t(p) * (frow / 32), size_t(frow / 32) * 2);
                        q.memcpy(dvrc + size_t(rr) * frow, dvc + size_t(p) * frow, size_t(frow));
                        q.memcpy(dvrs + size_t(rr) * (frow / 32), dvs + size_t(p) * (frow / 32), size_t(frow / 32) * 2);
                    }
                    q.wait();
                }
                for (int is_q8 = 0; is_q8 < 2; ++is_q8) {
                    const uint16_t* kc = is_q8 ? nullptr : (dc.ring ? dkrh : dkh);
                    const uint16_t* vc = is_q8 ? nullptr : (dc.ring ? dvrh : dvh);
                    const strata::poly::Kvq8 kq = is_q8 ? (dc.ring ? kq_ring : kq_full) : strata::poly::Kvq8{};
                    const strata::poly::Kvq8 vq = is_q8 ? (dc.ring ? vq_ring : vq_full) : strata::poly::Kvq8{};
                    setenv("STRATA_SYCL_ATTN_DEC", "1", 1);
                    strata::poly::attend(dq, kc, vc, dc.pos, drows, dsc, drows, dout, fd, fnh, fkv, fscale, nullptr,
                                         dc.win, dc.ring, false, nullptr, 0, fsc_n, kq, vq, dsinks);
                    setenv("STRATA_SYCL_ATTN_DEC", "0", 1);
                    strata::poly::attend(dq, kc, vc, dc.pos, drows, dsc, drows, dref, fd, fnh, fkv, fscale, nullptr,
                                         dc.win, dc.ring, false, nullptr, 0, fsc_n, kq, vq, dsinks);
                    std::vector<float> got(size_t(drows) * fnh * fd), ref(got.size()), one(size_t(fnh) * fd);
                    q.memcpy(got.data(), dout, got.size() * 4).wait();
                    q.memcpy(ref.data(), dref, ref.size() * 4).wait();
                    double worst = 0.0;
                    for (size_t i = 0; i < got.size(); ++i)
                        worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
                    setenv("STRATA_SYCL_ATTN_DEC", "1", 1);
                    strata::poly::attend(dq, kc, vc, dc.pos, 1, dsc, 1, dref, fd, fnh, fkv, fscale, nullptr,
                                         dc.win, dc.ring, false, nullptr, 0, fsc_n, kq, vq, dsinks);
                    q.memcpy(one.data(), dref, one.size() * 4).wait();
                    const int row0_diff = std::memcmp(one.data(), got.data(), one.size() * 4) != 0 ? 1 : 0;
                    const bool ok = worst < 1e-4 && row0_diff == 0;
                    bad += !ok;
                    std::printf("attend dec128 %-4s %-9s (win=%d ring=%d sinks): worst err %.2e, row0_diff %d %s\n",
                                is_q8 ? "q8_0" : "fp16", dc.name, dc.win, dc.ring, worst, row0_diff, ok ? "ok" : "FAIL");
                }
            }
            unsetenv("STRATA_SYCL_ATTN_DEC");
        }
        sycl::free(dkf, q), sycl::free(dvf, q), sycl::free(dkh, q), sycl::free(dvh, q);
        sycl::free(dkrh, q), sycl::free(dvrh, q);
        sycl::free(dkc, q), sycl::free(dks, q), sycl::free(dvc, q), sycl::free(dvs, q);
        sycl::free(dkrc, q), sycl::free(dkrs, q), sycl::free(dvrc, q), sycl::free(dvrs, q);
        sycl::free(dq, q), sycl::free(dsinks, q), sycl::free(dout, q), sycl::free(dref, q);
        sycl::free(dsc, q), sycl::free(dwk, q), sycl::free(dkw, q), sycl::free(dvw, q);
    }
    // Q4_0 cache store/dequant kernels (store_q4, store_q4_at, dequant_q4_to_q8) and attend(Kvq8) parity
    {
        auto h_q4_block = [](const float* xr, strata::poly::block_q4_0& out) {
            float amax = 0.0f, mval = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = xr[j];
                if (std::isnan(v)) continue;
                const float a = std::fabs(v);
                if (a > amax || (a == amax && v > mval)) {
                    amax = a;
                    mval = v;
                }
            }
            const float d = mval / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const uint16_t d_bits = sycl::bit_cast<uint16_t>(sycl::half(d));
            out.d = d_bits;
            auto qrz = [](float x) -> uint8_t {
                if (std::isnan(x)) return 0u;
                return static_cast<uint8_t>(std::fmin(std::fmax(x, 0.0f), 15.0f));
            };
            for (int j = 0; j < 16; ++j) {
                const uint8_t c0 = qrz(xr[j] * id + 8.5f);
                const uint8_t c1 = qrz(xr[j + 16] * id + 8.5f);
                out.qs[j] = static_cast<uint8_t>(c0 | (c1 << 4));
            }
        };
        auto h_deq_block = [](const strata::poly::block_q4_0& b, int8_t* cr, uint16_t* sc) {
            *sc = b.d;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = b.qs[j];
                cr[j] = static_cast<int8_t>(static_cast<int>(byte & 0x0Fu) - 8);
                cr[j + 16] = static_cast<int8_t>(static_cast<int>(byte >> 4) - 8);
            }
        };
        for (int qdim : {64, 128, 256}) {
            const int qkv = 2, n = qkv * qdim, nb = n / 32, cap_rows = 24, n_rows = 7;
            std::mt19937 q4r(700 + qdim);
            std::vector<float> hx(size_t(n_rows) * n);
            for (auto& v : hx) v = nd(q4r) * 2.5f;
            // Edge blocks in row 0: all-zero, NaN, tie-break (+v vs -v), inf/huge
            for (int j = 0; j < 32; ++j) hx[j] = 0.0f;
            hx[32 + 0] = std::numeric_limits<float>::quiet_NaN();
            hx[32 + 1] = -2.0f;
            hx[32 + 2] = 2.0f;   // tie: positive +2.0f wins over -2.0f
            if (nb >= 3) {
                hx[64 + 0] = -4.0f;
                hx[64 + 1] = 4.0f;
                hx[64 + 2] = 1.0f;
            }
            if (nb >= 4) {
                hx[96 + 0] = std::numeric_limits<float>::infinity();
                hx[96 + 1] = -1.0f;
                hx[96 + 2] = 0.0f;
            }
            std::vector<uint8_t> ref_b(size_t(cap_rows) * nb * sizeof(strata::poly::block_q4_0), 0xA5);
            std::vector<uint8_t> got_b(ref_b.size(), 0);
            auto* ref_blk = reinterpret_cast<strata::poly::block_q4_0*>(ref_b.data());
            const int pos_off = 5;
            for (int r = 0; r < n_rows; ++r)
                for (int b = 0; b < nb; ++b)
                    h_q4_block(hx.data() + size_t(r) * n + b * 32, ref_blk[size_t(r + pos_off) * nb + b]);

            auto* dx = sycl::malloc_device<float>(hx.size(), q);
            auto* db = sycl::malloc_device<strata::poly::block_q4_0>(size_t(cap_rows) * nb, q);
            auto* dc = sycl::malloc_device<int8_t>(size_t(cap_rows) * n, q);
            auto* ds = sycl::malloc_device<uint16_t>(size_t(cap_rows) * nb, q);
            auto* dat = sycl::malloc_device<long long>(1, q);
            q.memcpy(dx, hx.data(), hx.size() * 4).wait();

            // 1. store_q4 at non-zero pos
            q.memset(db, 0xA5, ref_b.size()).wait();
            strata::poly::store_q4(dx, db, n, pos_off, n_rows, nullptr);
            q.memcpy(got_b.data(), db, got_b.size()).wait();
            const bool ok_s4 = (got_b == ref_b);
            bad += !ok_s4;
            std::printf("store_q4 (dim=%d pos=%d NaN/inf/zero/tie): %s\n", qdim, pos_off, ok_s4 ? "ok" : "FAIL");

            // 2. dequant_q4_to_q8 without `at` (full slice from row pos_off)
            std::vector<int8_t> ref_c(size_t(cap_rows) * n, 0x5A), got_c(ref_c.size(), 0);
            std::vector<uint16_t> ref_s(size_t(cap_rows) * nb, 0x3C3C), got_s(ref_s.size(), 0);
            for (int r = 0; r < n_rows; ++r)
                for (int b = 0; b < nb; ++b)
                    h_deq_block(ref_blk[size_t(r + pos_off) * nb + b],
                                ref_c.data() + size_t(r) * n + b * 32,
                                ref_s.data() + size_t(r) * nb + b);
            q.memset(dc, 0x5A, ref_c.size()).wait();
            q.fill<uint16_t>(ds, 0x3C3C, ref_s.size()).wait();
            strata::poly::dequant_q4_to_q8(db + size_t(pos_off) * nb, dc, ds, n, n_rows, nullptr);
            q.memcpy(got_c.data(), dc, got_c.size()).wait();
            q.memcpy(got_s.data(), ds, got_s.size() * 2).wait();
            const bool ok_dq = (got_c == ref_c && got_s == ref_s);
            bad += !ok_dq;
            std::printf("dequant_q4_to_q8 (dim=%d at=null): %s\n", qdim, ok_dq ? "ok" : "FAIL");

            // 3. store_q4_at (ring=0) + dequant_q4_to_q8 (non-null `at`)
            const long long at_pos = 9;
            std::fill(ref_b.begin(), ref_b.end(), 0x6B);
            std::fill(ref_c.begin(), ref_c.end(), 0x2D);
            std::fill(ref_s.begin(), ref_s.end(), 0x4E4E);
            for (int r = 0; r < n_rows; ++r)
                for (int b = 0; b < nb; ++b) {
                    const size_t idx = size_t(at_pos + r) * nb + b;
                    h_q4_block(hx.data() + size_t(r) * n + b * 32, ref_blk[idx]);
                    h_deq_block(ref_blk[idx], ref_c.data() + size_t(at_pos + r) * n + b * 32, ref_s.data() + idx);
                }
            q.memcpy(dat, &at_pos, sizeof(at_pos)).wait();
            q.memset(db, 0x6B, ref_b.size()).wait();
            q.memset(dc, 0x2D, ref_c.size()).wait();
            q.fill<uint16_t>(ds, 0x4E4E, ref_s.size()).wait();
            strata::poly::store_q4_at(dx, db, n, dat, n_rows, 0, nullptr);
            strata::poly::dequant_q4_to_q8(db, dc, ds, n, n_rows, nullptr, dat);
            q.memcpy(got_b.data(), db, got_b.size()).wait();
            q.memcpy(got_c.data(), dc, got_c.size()).wait();
            q.memcpy(got_s.data(), ds, got_s.size() * 2).wait();
            const bool ok_at4 = (got_b == ref_b && got_c == ref_c && got_s == ref_s);
            bad += !ok_at4;
            std::printf("store_q4_at + dequant_q4_to_q8 (dim=%d ring=0 at=%lld): %s\n", qdim, at_pos, ok_at4 ? "ok" : "FAIL");

            // 4. store_q4_at with ring wraparound
            const int ring = 6;
            const long long wrap_at = 10;   // slots: 4,5,0,1,2,3,... (first write at 10%6=4, wraps past 6)
            std::vector<uint8_t> ref_rb(size_t(ring) * nb * sizeof(strata::poly::block_q4_0), 0x33);
            std::vector<uint8_t> got_rb(ref_rb.size(), 0);
            auto* ref_rblk = reinterpret_cast<strata::poly::block_q4_0*>(ref_rb.data());
            for (int r = 0; r < 5; ++r) {
                const int dst_r = int((wrap_at + r) % ring);
                for (int b = 0; b < nb; ++b)
                    h_q4_block(hx.data() + size_t(r) * n + b * 32, ref_rblk[size_t(dst_r) * nb + b]);
            }
            q.memcpy(dat, &wrap_at, sizeof(wrap_at)).wait();
            q.memset(db, 0x33, ref_rb.size()).wait();
            strata::poly::store_q4_at(dx, db, n, dat, 5, ring, nullptr);
            q.memcpy(got_rb.data(), db, got_rb.size()).wait();
            const bool ok_ring4 = (got_rb == ref_rb);
            bad += !ok_ring4;
            std::printf("store_q4_at (dim=%d ring=%d at=%lld wrap): %s\n", qdim, ring, wrap_at, ok_ring4 ? "ok" : "FAIL");

            // 5. End-to-end attend() over Q4_0 -> dequant_q4_to_q8 vs double host reference
            if (qdim == 128) {
                const int akeys = 320, anh = 8, aper = anh / qkv;
                const float ascale = 1.0f / std::sqrt(float(qdim));
                std::vector<float> hkf(size_t(akeys) * n), hvf(size_t(akeys) * n), hq4(size_t(anh) * qdim);
                for (auto& v : hkf) v = nd(q4r);
                for (auto& v : hvf) v = nd(q4r);
                for (auto& v : hq4) v = nd(q4r);
                auto* dkf = sycl::malloc_device<float>(hkf.size(), q);
                auto* dvf = sycl::malloc_device<float>(hvf.size(), q);
                auto* dkb = sycl::malloc_device<strata::poly::block_q4_0>(size_t(akeys) * nb, q);
                auto* dvb = sycl::malloc_device<strata::poly::block_q4_0>(size_t(akeys) * nb, q);
                auto* dkc = sycl::malloc_device<int8_t>(size_t(akeys) * n, q);
                auto* dks = sycl::malloc_device<uint16_t>(size_t(akeys) * nb, q);
                auto* dvc = sycl::malloc_device<int8_t>(size_t(akeys) * n, q);
                auto* dvs = sycl::malloc_device<uint16_t>(size_t(akeys) * nb, q);
                auto* dq4 = sycl::malloc_device<float>(hq4.size(), q);
                auto* do4 = sycl::malloc_device<float>(hq4.size(), q);
                auto* dsc4 = sycl::malloc_device<float>(size_t(anh) * akeys, q);
                q.memcpy(dkf, hkf.data(), hkf.size() * 4).wait();
                q.memcpy(dvf, hvf.data(), hvf.size() * 4).wait();
                q.memcpy(dq4, hq4.data(), hq4.size() * 4).wait();
                strata::poly::store_q4(dkf, dkb, n, 0, akeys, nullptr);
                strata::poly::store_q4(dvf, dvb, n, 0, akeys, nullptr);
                strata::poly::dequant_q4_to_q8(dkb, dkc, dks, n, akeys, nullptr);
                strata::poly::dequant_q4_to_q8(dvb, dvc, dvs, n, akeys, nullptr);
                const strata::poly::Kvq8 kq4{dkc, dks, size_t(n)}, vq4{dvc, dvs, size_t(n)};
                strata::poly::attend(dq4, nullptr, nullptr, akeys - 1, 1, dsc4, 1, do4, qdim, anh, qkv, ascale,
                                     nullptr, 0, 0, false, nullptr, 0, size_t(anh) * akeys, kq4, vq4);
                std::vector<int8_t> hkc(size_t(akeys) * n), hvc(size_t(akeys) * n);
                std::vector<uint16_t> hks(size_t(akeys) * nb), hvs(size_t(akeys) * nb);
                std::vector<float> ho4(hq4.size());
                q.memcpy(hkc.data(), dkc, hkc.size()).wait();
                q.memcpy(hks.data(), dks, hks.size() * 2).wait();
                q.memcpy(hvc.data(), dvc, hvc.size()).wait();
                q.memcpy(hvs.data(), dvs, hvs.size() * 2).wait();
                q.memcpy(ho4.data(), do4, ho4.size() * 4).wait();
                auto dq_at = [&](const std::vector<int8_t>& c, const std::vector<uint16_t>& s, int k, int kvh, int d) {
                    const int idx = kvh * qdim + d;
                    return double(c[size_t(k) * n + idx]) *
                           double(float(sycl::bit_cast<sycl::half>(s[size_t(k) * nb + idx / 32])));
                };
                double worst = 0.0;
                for (int h = 0; h < anh; ++h) {
                    const int kvh = h / aper;
                    std::vector<double> sc(akeys);
                    double mx = -1e300;
                    for (int k = 0; k < akeys; ++k) {
                        double dot = 0.0;
                        for (int d = 0; d < qdim; ++d) dot += double(hq4[size_t(h) * qdim + d]) * dq_at(hkc, hks, k, kvh, d);
                        sc[k] = dot * ascale;
                        mx = std::max(mx, sc[k]);
                    }
                    double sum = 0.0;
                    for (double& v : sc) sum += v = std::exp(v - mx);
                    for (int d = 0; d < qdim; ++d) {
                        double o = 0.0;
                        for (int k = 0; k < akeys; ++k) o += sc[k] * dq_at(hvc, hvs, k, kvh, d);
                        worst = std::max(worst, std::fabs(o / sum - double(ho4[size_t(h) * qdim + d])));
                    }
                }
                const bool ok_att4 = worst < 1e-4;
                bad += !ok_att4;
                std::printf("attend(store_q4 -> dequant_q4_to_q8, dim=128): worst err %.2e %s\n", worst, ok_att4 ? "ok" : "FAIL");
                sycl::free(dkf, q), sycl::free(dvf, q), sycl::free(dkb, q), sycl::free(dvb, q);
                sycl::free(dkc, q), sycl::free(dks, q), sycl::free(dvc, q), sycl::free(dvs, q);
                sycl::free(dq4, q), sycl::free(do4, q), sycl::free(dsc4, q);
            }
            sycl::free(dx, q), sycl::free(db, q), sycl::free(dc, q), sycl::free(ds, q), sycl::free(dat, q);
        }
    }
    // --- Task 7: head_norm_rope_rows, attend_seqs_plan, and attend_seqs ---
    {
        // 1. head_norm_rope_rows vs CPU double reference
        std::mt19937 rr(404);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int rdim : {64, 128, 256}) {
            const int heads = 8, rows = 5, x_stride = rdim + (rdim == 128 ? 16 : 0), n_rot = rdim == 256 ? 128 : rdim;
            const float eps = 1e-6f, theta_scale = std::pow(10000.0f, -2.0f / float(n_rot));
            std::vector<float> hx(size_t(rows) * heads * x_stride), hw(rdim), hy(size_t(rows) * heads * rdim);
            std::vector<long long> turns(size_t(rows) * 2);
            for (auto& v : hx) v = nd(rr);
            for (auto& v : hw) v = 0.5f + std::fabs(nd(rr)) * 0.25f;
            for (int t = 0; t < rows; ++t) {
                turns[2 * t] = 7 + t * 31;
                turns[2 * t + 1] = 100 + t;
            }
            auto* dx = sycl::malloc_device<float>(hx.size(), q);
            auto* dw = sycl::malloc_device<float>(hw.size(), q);
            auto* dy = sycl::malloc_device<float>(hy.size(), q);
            auto* dt = sycl::malloc_device<long long>(turns.size(), q);
            q.memcpy(dx, hx.data(), hx.size() * 4).wait();
            q.memcpy(dw, hw.data(), hw.size() * 4).wait();
            q.memcpy(dt, turns.data(), turns.size() * 8).wait();
            strata::poly::head_norm_rope_rows(dx, x_stride, dw, dy, rdim, heads, n_rot, theta_scale, rows, eps,
                                              nullptr, 1, dt);
            q.memcpy(hy.data(), dy, hy.size() * 4).wait();
            double worst = 0.0;
            const int half = n_rot / 2;
            for (int t = 0; t < rows; ++t) {
                const double own = double(turns[2 * t]);
                for (int h = 0; h < heads; ++h) {
                    const float* xr = hx.data() + size_t(t * heads + h) * x_stride;
                    double ss = 0.0;
                    for (int i = 0; i < rdim; ++i) ss += double(xr[i]) * double(xr[i]);
                    const double sc = 1.0 / std::sqrt(ss / double(rdim) + eps);
                    for (int i = 0; i < rdim; ++i) {
                        double ref = 0.0;
                        if (i >= n_rot) {
                            ref = double(xr[i]) * sc * double(hw[i]);
                        } else {
                            const int j = i < half ? i : i - half;
                            const double th = own * std::pow(double(theta_scale), double(j));
                            const double x0 = double(xr[j]) * sc * double(hw[j]);
                            const double x1 = double(xr[j + half]) * sc * double(hw[j + half]);
                            ref = i < half ? x0 * std::cos(th) - x1 * std::sin(th)
                                           : x0 * std::sin(th) + x1 * std::cos(th);
                        }
                        worst = std::max(worst, std::fabs(ref - double(hy[size_t(t * heads + h) * rdim + i])));
                    }
                }
            }
            const bool ok = worst < 1e-4;
            bad += !ok;
            std::printf("head_norm_rope_rows (dim=%d n_rot=%d stride=%d): worst err %.2e %s\n", rdim, n_rot, x_stride,
                        worst, ok ? "ok" : "FAIL");
            sycl::free(dx, q), sycl::free(dw, q), sycl::free(dy, q), sycl::free(dt, q);
        }

        // 2. attend_seqs_plan negative checks
        {
            strata::poly::AttnSeqs bad_s{};
            auto* dsc = sycl::malloc_device<float>(1024, q);
            bool neg_ok = true;
            bad_s.n = 0;
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, dsc, 1024, 4, 64, 32, 8);
            bad_s.n = 33;
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, dsc, 1024, 4, 64, 32, 8);
            bad_s.n = 1;
            bad_s.f16 = true;
            bad_s.tokens[0] = 1;
            bad_s.keys[0] = 64;
            bad_s.q[0] = dsc;
            bad_s.out[0] = dsc;
            bad_s.kc[0] = reinterpret_cast<const int8_t*>(dsc);
            bad_s.vc[0] = reinterpret_cast<const int8_t*>(dsc);
            bad_s.at[0] = reinterpret_cast<const long long*>(dsc);
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, nullptr, 1024, 4, 64, 32, 8);
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, dsc, 16, 4, 64, 32, 8);
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, dsc, 1024, 4, 96, 32, 8);
            bad_s.tokens[0] = 5;
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, dsc, 1024, 4, 64, 32, 8);
            bad_s.tokens[0] = 1;
            bad_s.f16 = false;
            neg_ok &= !strata::poly::attend_seqs_plan(bad_s, dsc, 1024, 4, 64, 32, 8);  // missing ks/vs
            bad += !neg_ok;
            std::printf("attend_seqs_plan negative checks: %s\n", neg_ok ? "ok" : "FAIL");
            sycl::free(dsc, q);
        }

        // 3. attend_seqs (FP16 + Q8_0, fast dec64, fast dec128, generic dim=256 / per=2, n=4 & n=10 chunking)
        struct SeqCfg {
            const char* name;
            int dim, n_head, kv, n_seq;
            bool f16;
            bool unaligned;
        };
        const SeqCfg cfgs[] = {
            {"f16_dec64_n4", 64, 32, 8, 4, true, false},
            {"q8_dec64_n4", 64, 32, 8, 4, false, false},
            {"f16_dec64_n10", 64, 16, 4, 10, true, false},
            {"f16_dec128_n4", 128, 32, 8, 4, true, false},
            {"q8_dec128_n4", 128, 16, 2, 4, false, false},
            {"f16_gen256_n4", 256, 16, 2, 4, true, false},
            {"q8_gen256_n4", 256, 16, 2, 4, false, false},
            {"f16_gen64_per2", 64, 8, 4, 3, true, false},
            {"f16_unalign64", 64, 16, 4, 2, true, true},
        };
        for (const auto& cfg : cfgs) {
            const int per = cfg.n_head / cfg.kv, row_w = cfg.kv * cfg.dim, nb = row_w / 32;
            const float scale = 1.0f / std::sqrt(float(cfg.dim));
            strata::poly::AttnSeqs seqs{};
            seqs.n = cfg.n_seq;
            seqs.f16 = cfg.f16;
            std::vector<int> s_tok(cfg.n_seq), s_pos(cfg.n_seq), s_room(cfg.n_seq);
            std::vector<std::vector<float>> hq(cfg.n_seq), hkf(cfg.n_seq), hvf(cfg.n_seq), ho(cfg.n_seq);
            std::vector<float*> dq_p(cfg.n_seq), do_p(cfg.n_seq);
            std::vector<uint16_t*> dkh_p(cfg.n_seq), dvh_p(cfg.n_seq), dks_p(cfg.n_seq), dvs_p(cfg.n_seq);
            std::vector<int8_t*> dkc_p(cfg.n_seq), dvc_p(cfg.n_seq);
            std::vector<long long*> dat_p(cfg.n_seq);
            std::vector<void*> to_free;
            const int pad_h = cfg.unaligned ? 2 : 0;  // 4-byte offset (breaks 8-byte uint2 alignment)
            size_t total_score = 0;
            int max_tok = 0;
            for (int s = 0; s < cfg.n_seq; ++s) {
                static const int kToks[] = {1, 2, 1, 3, 1, 2, 1, 1, 2, 1};
                static const int kRooms[] = {12, 160, 420, 720, 64, 300, 130, 520, 96, 280};
                static const int kPoss[] = {5, 140, 390, 700, 40, 275, 127, 500, 80, 260};
                s_tok[s] = kToks[s % 10];
                s_room[s] = kRooms[s % 10];
                s_pos[s] = kPoss[s % 10];
                max_tok = std::max(max_tok, s_tok[s]);
                const size_t sp = 128;
                total_score += size_t(s_tok[s]) * cfg.n_head * ((size_t(s_room[s]) + sp - 1) / sp) * (cfg.dim + 2) + 8;

                hq[s].resize(size_t(s_tok[s]) * cfg.n_head * cfg.dim);
                ho[s].resize(hq[s].size());
                hkf[s].resize(size_t(s_room[s]) * row_w);
                hvf[s].resize(size_t(s_room[s]) * row_w);
                for (auto& v : hq[s]) v = nd(rr);
                dq_p[s] = sycl::malloc_device<float>(hq[s].size(), q);
                do_p[s] = sycl::malloc_device<float>(ho[s].size(), q);
                dat_p[s] = sycl::malloc_device<long long>(2, q);
                to_free.push_back(dq_p[s]);
                to_free.push_back(do_p[s]);
                to_free.push_back(dat_p[s]);
                long long at2[2] = {s_pos[s], s_pos[s]};
                q.memcpy(dq_p[s], hq[s].data(), hq[s].size() * 4).wait();
                q.memcpy(dat_p[s], at2, 16).wait();
                seqs.q[s] = dq_p[s];
                seqs.out[s] = do_p[s];
                seqs.at[s] = dat_p[s];
                seqs.keys[s] = s_room[s];
                seqs.tokens[s] = s_tok[s];

                if (cfg.f16) {
                    std::vector<uint16_t> kc(hkf[s].size()), vc(hvf[s].size());
                    for (size_t i = 0; i < kc.size(); ++i) {
                        sycl::half a(nd(rr)), b(nd(rr));
                        kc[i] = sycl::bit_cast<uint16_t>(a);
                        vc[i] = sycl::bit_cast<uint16_t>(b);
                        hkf[s][i] = float(a);
                        hvf[s][i] = float(b);
                    }
                    dkh_p[s] = sycl::malloc_device<uint16_t>(kc.size() + pad_h, q);
                    dvh_p[s] = sycl::malloc_device<uint16_t>(vc.size() + pad_h, q);
                    to_free.push_back(dkh_p[s]);
                    to_free.push_back(dvh_p[s]);
                    q.memcpy(dkh_p[s] + pad_h, kc.data(), kc.size() * 2).wait();
                    q.memcpy(dvh_p[s] + pad_h, vc.data(), vc.size() * 2).wait();
                    seqs.kc[s] = reinterpret_cast<const int8_t*>(dkh_p[s] + pad_h);
                    seqs.vc[s] = reinterpret_cast<const int8_t*>(dvh_p[s] + pad_h);
                } else {
                    std::vector<int8_t> kc(hkf[s].size()), vc(hvf[s].size());
                    std::vector<uint16_t> ks(size_t(s_room[s]) * nb), vs(ks.size());
                    std::uniform_int_distribution<int> id(-100, 100);
                    for (size_t b = 0; b < ks.size(); ++b) {
                        sycl::half sk(0.01f + std::fabs(nd(rr)) * 0.02f), sv(0.01f + std::fabs(nd(rr)) * 0.02f);
                        ks[b] = sycl::bit_cast<uint16_t>(sk);
                        vs[b] = sycl::bit_cast<uint16_t>(sv);
                        for (int j = 0; j < 32; ++j) {
                            kc[b * 32 + j] = int8_t(id(rr));
                            vc[b * 32 + j] = int8_t(id(rr));
                            hkf[s][b * 32 + j] = float(kc[b * 32 + j]) * float(sk);
                            hvf[s][b * 32 + j] = float(vc[b * 32 + j]) * float(sv);
                        }
                    }
                    dkc_p[s] = sycl::malloc_device<int8_t>(kc.size(), q);
                    dvc_p[s] = sycl::malloc_device<int8_t>(vc.size(), q);
                    dks_p[s] = sycl::malloc_device<uint16_t>(ks.size(), q);
                    dvs_p[s] = sycl::malloc_device<uint16_t>(vs.size(), q);
                    to_free.push_back(dkc_p[s]);
                    to_free.push_back(dvc_p[s]);
                    to_free.push_back(dks_p[s]);
                    to_free.push_back(dvs_p[s]);
                    q.memcpy(dkc_p[s], kc.data(), kc.size()).wait();
                    q.memcpy(dvc_p[s], vc.data(), vc.size()).wait();
                    q.memcpy(dks_p[s], ks.data(), ks.size() * 2).wait();
                    q.memcpy(dvs_p[s], vs.data(), vs.size() * 2).wait();
                    seqs.kc[s] = dkc_p[s];
                    seqs.vc[s] = dvc_p[s];
                    seqs.ks[s] = dks_p[s];
                    seqs.vs[s] = dvs_p[s];
                }
            }
            auto* dscore = sycl::malloc_device<float>(total_score, q);
            const bool planned = strata::poly::attend_seqs_plan(seqs, dscore, total_score, max_tok, cfg.dim,
                                                                cfg.n_head, cfg.kv);
            double worst = 0.0;
            bool ok = planned;
            if (planned) {
                strata::poly::attend_seqs(seqs, cfg.dim, cfg.n_head, cfg.kv, scale, nullptr);
                for (int s = 0; s < cfg.n_seq; ++s) {
                    q.memcpy(ho[s].data(), do_p[s], ho[s].size() * 4).wait();
                    for (int t = 0; t < s_tok[s]; ++t) {
                        const int p = s_pos[s] + t;
                        for (int h = 0; h < cfg.n_head; ++h) {
                            const int g = h / per;
                            std::vector<double> sc(p + 1);
                            double mx = -1e300;
                            for (int key = 0; key <= p; ++key) {
                                double dot = 0.0;
                                for (int d = 0; d < cfg.dim; ++d)
                                    dot += double(hq[s][(size_t(t) * cfg.n_head + h) * cfg.dim + d]) *
                                           double(hkf[s][(size_t(key) * cfg.kv + g) * cfg.dim + d]);
                                sc[key] = dot * scale;
                                mx = std::max(mx, sc[key]);
                            }
                            double sum = 0.0;
                            for (double& v : sc) sum += v = std::exp(v - mx);
                            for (int d = 0; d < cfg.dim; ++d) {
                                double o = 0.0;
                                for (int key = 0; key <= p; ++key)
                                    o += sc[key] * double(hvf[s][(size_t(key) * cfg.kv + g) * cfg.dim + d]);
                                worst = std::max(worst, std::fabs(o / sum -
                                                                  double(ho[s][(size_t(t) * cfg.n_head + h) * cfg.dim + d])));
                            }
                        }
                    }
                }
                ok = worst < 1e-4;
            }
            bad += !ok;
            std::printf("attend_seqs %-14s: plan=%d worst err %.2e %s\n", cfg.name, planned ? 1 : 0, worst,
                        ok ? "ok" : "FAIL");
            sycl::free(dscore, q);
            for (void* p : to_free) sycl::free(p, q);
        }
    }
    return bad ? 1 : 0;
}
