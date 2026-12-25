// engine/sycl/poly_tests/qsa_dec_test.cpp - the decode rows' sparse attention (rows <= 16) on the opt-in FP16 XMX tile
// (STRATA_SYCL_Q4_DEC_TILE=1) against the default float kernel (attend_split + attend_merge), at Qwen4's heads (16 of
// 256, 2 KV heads), an fp16 cache of 4,224 rows and 1, 2, 4, 8 and 16 rows a call, each with its own sorted selection
// of up to 2,051 cells (512 whole blocks of 4 and its last cells, as q4_qsa_topk gives them; the rows of a window share
// most blocks, as the model's do), plus a few short rows.  Checks: the tile within 2e-4 of the output's magnitude, and
// each row of a call bit for bit the row alone in a call of one (so guesses keep the text of no guesses).  Then times
// both (STRATA_QSA_DEC_REPS launches, default 200).
#include "poly/qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly { void q4_dec_tile_force(int v); }

using strata::poly::Kvq8;

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 256, n_head = 16, n_kv = 2, cells = 4224, sel_cap = 2051, blk = 4, top_blocks = 512;
    const int reps = std::getenv("STRATA_QSA_DEC_REPS") ? std::atoi(std::getenv("STRATA_QSA_DEC_REPS")) : 200;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kc(size_t(cells) * n_kv * dim), vc(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {   // rows of different magnitudes (not uniform rows)
        const float rk = 0.5f + float((i / dim) % 7) * 0.25f;
        kc[i] = sycl::bit_cast<uint16_t>(sycl::half(nd(rng) * rk));
        vc[i] = sycl::bit_cast<uint16_t>(sycl::half(nd(rng)));
    }
    auto* dk = sycl::malloc_device<uint16_t>(kc.size(), q);
    auto* dv = sycl::malloc_device<uint16_t>(vc.size(), q);
    q.memcpy(dk, kc.data(), kc.size() * 2).wait();
    q.memcpy(dv, vc.data(), vc.size() * 2).wait();
    const float scale = 1.0f / 16.0f;
    const size_t part_floats = size_t(16) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
    auto* dpart = sycl::malloc_device<float>(part_floats, q);

    // a window's rows at p0..p0+rows-1: one base set of top_blocks blocks, each row trading `swap` of them for others
    auto make_sel = [&](int rows, int p0, int swap, bool shorts, std::vector<int32_t>& sel, std::vector<int32_t>& cnt) {
        sel.assign(size_t(rows) * sel_cap, -1), cnt.assign(rows, 0);
        const int nv_all = (p0 + 1) / blk;
        std::vector<int> all(nv_all);
        for (int i = 0; i < nv_all; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::vector<int> base(all.begin(), all.begin() + top_blocks);
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> ids;
            const int p = (shorts && r == 0) ? 150 : p0 + r;
            const int nv = (p + 1) / blk, tail = (p + 1) % blk;
            if (nv <= top_blocks) {
                for (int c = 0; c <= p; ++c) ids.push_back(c);
            } else {
                std::vector<int> b = base;
                for (int s = 0; s < swap; ++s) b[rng() % top_blocks] = top_blocks + int(rng() % (nv - top_blocks));
                std::sort(b.begin(), b.end());
                b.erase(std::unique(b.begin(), b.end()), b.end());
                for (int x : b)
                    if (x < nv)
                        for (int c = 0; c < blk; ++c) ids.push_back(x * blk + c);
                for (int c = 0; c < tail; ++c) ids.push_back(nv * blk + c);
            }
            cnt[r] = int(ids.size());
            std::copy(ids.begin(), ids.end(), sel.begin() + size_t(r) * sel_cap);
        }
    };

    int bad = 0;
    for (int rows : {1, 2, 4, 8, 16}) {
        std::vector<float> qh(size_t(rows) * n_head * dim);
        for (auto& v : qh) v = nd(rng) * (rows % 2 ? 1.0f : 4.0f);
        std::vector<int32_t> sel, cnt;
        const int swap = std::getenv("STRATA_QSA_DEC_SWAP") ? std::atoi(std::getenv("STRATA_QSA_DEC_SWAP")) : 26;
        make_sel(rows, 4100, swap, swap == 26 && rows >= 4, sel, cnt);
        auto* dq = sycl::malloc_device<float>(qh.size(), q);
        auto* dout = sycl::malloc_device<float>(qh.size(), q);
        auto* dsel = sycl::malloc_device<int32_t>(sel.size(), q);
        auto* dcnt = sycl::malloc_device<int32_t>(rows, q);
        q.memcpy(dq, qh.data(), qh.size() * 4).wait();
        q.memcpy(dsel, sel.data(), sel.size() * 4).wait();
        q.memcpy(dcnt, cnt.data(), rows * 4).wait();
        std::vector<float> o0(qh.size());
        double ms0 = 0;
        {
            strata::poly::q4_dec_tile_force(0);
            q.memset(dout, 0xff, qh.size() * 4).wait();
            auto run = [&] {
                strata::poly::q4_qsa_attend(dq, dk, dv, Kvq8{}, Kvq8{}, dsel, sel_cap, dcnt, dout, dpart, part_floats,
                                            dim, n_head, n_kv, rows, scale, 0, nullptr);
            };
            run();
            q.wait();
            q.memcpy(o0.data(), dout, qh.size() * 4).wait();
            for (int i = 0; i < 10; ++i) run();
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run();
            q.wait();
            ms0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        }
        // the decode tile (STRATA_SYCL_Q4_DEC_TILE=1): fp16 dpas, cells split across work-groups; against the float
        // split kernel (whose own error is ~1e-6 of the magnitude): within 2e-4 of the output's magnitude
        double ms_t = 0, err_t = 0, mag_t = 0;
        std::vector<float> ot(qh.size());
        size_t row_diff = 0;
        {
            strata::poly::q4_dec_tile_force(1);
            auto runt = [&] {
                strata::poly::q4_qsa_attend(dq, dk, dv, Kvq8{}, Kvq8{}, dsel, sel_cap, dcnt, dout, dpart, part_floats,
                                            dim, n_head, n_kv, rows, scale, 0, nullptr);
            };
            q.memset(dout, 0xff, qh.size() * 4).wait();
            runt();
            q.wait();
            q.memcpy(ot.data(), dout, qh.size() * 4).wait();
            // each row alone (a call of one row, its own selection) against its place in the call
            const size_t per = size_t(n_head) * dim;
            for (int r = 0; r < rows; ++r) {
                q.memset(dout, 0xff, per * 4).wait();
                strata::poly::q4_qsa_attend(dq + r * per, dk, dv, Kvq8{}, Kvq8{}, dsel + size_t(r) * sel_cap, sel_cap,
                                            dcnt + r, dout, dpart, part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
                q.wait();
                std::vector<float> one(per);
                q.memcpy(one.data(), dout, per * 4).wait();
                for (size_t i = 0; i < per; ++i) row_diff += std::memcmp(&one[i], &ot[r * per + i], 4) != 0;
            }
            for (size_t i = 0; i < ot.size(); ++i) {
                mag_t = std::max(mag_t, (double) std::fabs(o0[i]));
                const double e = std::fabs((double) ot[i] - o0[i]);
                err_t = std::isfinite(ot[i]) ? std::max(err_t, e) : 1e30;
            }
            for (int i = 0; i < 10; ++i) runt();
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) runt();
            q.wait();
            ms_t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            strata::poly::q4_dec_tile_force(-1);
        }
        const bool ok_t = err_t <= 2e-4 * mag_t && row_diff == 0;
        double keys = 0;
        for (int c : cnt) keys += c;
        std::printf("qsa_dec rows %2d (%.0f cells a row): tile max diff %.2e (%.2e of max), %zu outputs differ from the "
                    "rows alone %s; float %.1f us -> tile %.1f us a call (attend+merge)\n",
                    rows, keys / rows, err_t, err_t / mag_t, row_diff, ok_t ? "ok" : "FAIL", ms0 * 1e3, ms_t * 1e3);
        bad += !ok_t;
        sycl::free(dq, q), sycl::free(dout, q), sycl::free(dsel, q), sycl::free(dcnt, q);
    }
    sycl::free(dk, q), sycl::free(dv, q), sycl::free(dpart, q);
    // --- Task 7: q4_kv_append_f16_steps & q4_kv_append_f16_seqs vs CPU half reference & store_f16* ---
    {
        std::mt19937 kr(1234);
        std::normal_distribution<float> nd(0.0f, 3.5f);
        const int kv_stride = 2 * 256;
        // 1. Contiguous + device-at
        {
            const int cap = 64, pos = 13, rows = 9;
            std::vector<float> hk(size_t(rows) * kv_stride), hv(size_t(rows) * kv_stride);
            for (auto& v : hk) v = nd(kr);
            for (auto& v : hv) v = nd(kr);
            const size_t pb = size_t(cap) * kv_stride;
            auto* d_k = sycl::malloc_device<float>(hk.size(), q);
            auto* d_v = sycl::malloc_device<float>(hv.size(), q);
            auto* k_ref = sycl::malloc_device<uint16_t>(pb, q);
            auto* v_ref = sycl::malloc_device<uint16_t>(pb, q);
            auto* k_bat = sycl::malloc_device<uint16_t>(pb, q);
            auto* v_bat = sycl::malloc_device<uint16_t>(pb, q);
            auto* d_at = sycl::malloc_device<long long>(1, q);
            q.memcpy(d_k, hk.data(), hk.size() * 4).wait();
            q.memcpy(d_v, hv.data(), hv.size() * 4).wait();
            q.memset(k_ref, 0x5A, pb * 2).wait();
            q.memset(v_ref, 0x5A, pb * 2).wait();
            q.memset(k_bat, 0x5A, pb * 2).wait();
            q.memset(v_bat, 0x5A, pb * 2).wait();
            strata::poly::store_f16(d_k, k_ref, kv_stride, pos, rows, nullptr);
            strata::poly::store_f16(d_v, v_ref, kv_stride, pos, rows, nullptr);
            strata::poly::q4_kv_append_f16_steps(k_bat, v_bat, d_k, d_v, kv_stride, pos, rows, 0, nullptr);
            std::vector<uint16_t> rk(pb), rv(pb), bk(pb), bv(pb), ck(pb, 0x5A5A), cv(pb, 0x5A5A);
            for (int t = 0; t < rows; ++t)
                for (int d = 0; d < kv_stride; ++d) {
                    ck[size_t(pos + t) * kv_stride + d] = sycl::bit_cast<uint16_t>(sycl::half(hk[size_t(t) * kv_stride + d]));
                    cv[size_t(pos + t) * kv_stride + d] = sycl::bit_cast<uint16_t>(sycl::half(hv[size_t(t) * kv_stride + d]));
                }
            q.memcpy(rk.data(), k_ref, pb * 2).wait();
            q.memcpy(rv.data(), v_ref, pb * 2).wait();
            q.memcpy(bk.data(), k_bat, pb * 2).wait();
            q.memcpy(bv.data(), v_bat, pb * 2).wait();
            const bool ok1 = (rk == bk && rv == bv && ck == bk && cv == bv);
            bad += !ok1;
            std::printf("q4_kv_append_f16_steps contiguous: %s\n", ok1 ? "ok" : "FAIL");

            const long long at_val = 29;
            q.memcpy(d_at, &at_val, 8).wait();
            q.memset(k_ref, 0x5A, pb * 2).wait();
            q.memset(v_ref, 0x5A, pb * 2).wait();
            q.memset(k_bat, 0x5A, pb * 2).wait();
            q.memset(v_bat, 0x5A, pb * 2).wait();
            strata::poly::store_f16_at(d_k, k_ref, kv_stride, d_at, rows, 0, nullptr);
            strata::poly::store_f16_at(d_v, v_ref, kv_stride, d_at, rows, 0, nullptr);
            strata::poly::q4_kv_append_f16_steps(k_bat, v_bat, d_k, d_v, kv_stride, 0, rows, 0, nullptr, d_at);
            q.memcpy(rk.data(), k_ref, pb * 2).wait();
            q.memcpy(rv.data(), v_ref, pb * 2).wait();
            q.memcpy(bk.data(), k_bat, pb * 2).wait();
            q.memcpy(bv.data(), v_bat, pb * 2).wait();
            const bool ok2 = (rk == bk && rv == bv);
            bad += !ok2;
            std::printf("q4_kv_append_f16_steps device-at: %s\n", ok2 ? "ok" : "FAIL");

            // 2. Ring wrap + host mirror
            const int ring = 8, r_pos = 13, r_rows = 6;
            std::vector<uint16_t> hmk(pb, 0x3333), hmv(pb, 0x3333), r_exp(size_t(ring) * kv_stride, 0x3333),
                rv_exp(size_t(ring) * kv_stride, 0x3333);
            auto* dm_k = sycl::malloc_host<uint16_t>(pb, q);
            auto* dm_v = sycl::malloc_host<uint16_t>(pb, q);
            std::fill(dm_k, dm_k + pb, uint16_t(0x3333));
            std::fill(dm_v, dm_v + pb, uint16_t(0x3333));
            q.memset(k_bat, 0x33, size_t(ring) * kv_stride * 2).wait();
            q.memset(v_bat, 0x33, size_t(ring) * kv_stride * 2).wait();
            strata::poly::q4_kv_append_f16_steps(k_bat, v_bat, d_k, d_v, kv_stride, r_pos, r_rows, ring, nullptr,
                                                 nullptr, dm_k, dm_v);
            q.wait();
            for (int t = 0; t < r_rows; ++t) {
                const int p = r_pos + t, dst_r = p % ring;
                for (int d = 0; d < kv_stride; ++d) {
                    const uint16_t hk16 = sycl::bit_cast<uint16_t>(sycl::half(hk[size_t(t) * kv_stride + d]));
                    const uint16_t hv16 = sycl::bit_cast<uint16_t>(sycl::half(hv[size_t(t) * kv_stride + d]));
                    r_exp[size_t(dst_r) * kv_stride + d] = hk16;
                    rv_exp[size_t(dst_r) * kv_stride + d] = hv16;
                    hmk[size_t(p) * kv_stride + d] = hk16;
                    hmv[size_t(p) * kv_stride + d] = hv16;
                }
            }
            std::vector<uint16_t> rgk(size_t(ring) * kv_stride), rgv(rgk.size());
            q.memcpy(rgk.data(), k_bat, rgk.size() * 2).wait();
            q.memcpy(rgv.data(), v_bat, rgv.size() * 2).wait();
            bool ok3 = (rgk == r_exp && rgv == rv_exp);
            for (size_t i = 0; i < pb; ++i) ok3 &= (dm_k[i] == hmk[i] && dm_v[i] == hmv[i]);
            bad += !ok3;
            std::printf("q4_kv_append_f16_steps ring+host: %s\n", ok3 ? "ok" : "FAIL");
            sycl::free(dm_k, q), sycl::free(dm_v, q);
            sycl::free(d_k, q), sycl::free(d_v, q), sycl::free(k_ref, q), sycl::free(v_ref, q),
                sycl::free(k_bat, q), sycl::free(v_bat, q), sycl::free(d_at, q);
        }
        // 3. Multi-sequence q4_kv_append_f16_seqs
        {
            const int n_seqs = 5, n_rows = 8, seq_cap = 32;
            const int row_seq[n_rows] = {0, 2, 2, 4, 1, 3, 4, 0};
            const long long row_pos[n_rows] = {3, 7, 8, 19, 0, 11, 20, 4};
            std::vector<float> hk(size_t(n_rows) * kv_stride), hv(size_t(n_rows) * kv_stride);
            for (auto& v : hk) v = nd(kr);
            for (auto& v : hv) v = nd(kr);
            std::vector<long long> hat(size_t(n_rows) * 2);
            for (int t = 0; t < n_rows; ++t) {
                hat[2 * t] = row_pos[t];
                hat[2 * t + 1] = 100 + t;
            }
            const size_t sb = size_t(seq_cap) * kv_stride;
            auto* d_k = sycl::malloc_device<float>(hk.size(), q);
            auto* d_v = sycl::malloc_device<float>(hv.size(), q);
            auto* d_at = sycl::malloc_device<long long>(hat.size(), q);
            q.memcpy(d_k, hk.data(), hk.size() * 4).wait();
            q.memcpy(d_v, hv.data(), hv.size() * 4).wait();
            q.memcpy(d_at, hat.data(), hat.size() * 8).wait();
            std::vector<uint16_t*> dk_b(n_seqs), dv_b(n_seqs);
            std::vector<std::vector<uint16_t>> exp_k(n_seqs, std::vector<uint16_t>(sb, 0x7777)),
                exp_v(n_seqs, std::vector<uint16_t>(sb, 0x7777));
            for (int s = 0; s < n_seqs; ++s) {
                dk_b[s] = sycl::malloc_device<uint16_t>(sb, q);
                dv_b[s] = sycl::malloc_device<uint16_t>(sb, q);
                q.memset(dk_b[s], 0x77, sb * 2).wait();
                q.memset(dv_b[s], 0x77, sb * 2).wait();
            }
            strata::poly::Q4KvF16Seqs seqs{};
            for (int t = 0; t < n_rows; ++t) {
                seqs.keys[t] = dk_b[row_seq[t]];
                seqs.vals[t] = dv_b[row_seq[t]];
                for (int d = 0; d < kv_stride; ++d) {
                    exp_k[row_seq[t]][size_t(row_pos[t]) * kv_stride + d] =
                        sycl::bit_cast<uint16_t>(sycl::half(hk[size_t(t) * kv_stride + d]));
                    exp_v[row_seq[t]][size_t(row_pos[t]) * kv_stride + d] =
                        sycl::bit_cast<uint16_t>(sycl::half(hv[size_t(t) * kv_stride + d]));
                }
            }
            strata::poly::q4_kv_append_f16_seqs(d_k, d_v, seqs, d_at, kv_stride, n_rows, nullptr);
            bool ok4 = true;
            for (int s = 0; s < n_seqs; ++s) {
                std::vector<uint16_t> gk(sb), gv(sb);
                q.memcpy(gk.data(), dk_b[s], sb * 2).wait();
                q.memcpy(gv.data(), dv_b[s], sb * 2).wait();
                ok4 &= (gk == exp_k[s] && gv == exp_v[s]);
                sycl::free(dk_b[s], q), sycl::free(dv_b[s], q);
            }
            bad += !ok4;
            std::printf("q4_kv_append_f16_seqs (5 seqs, 8 rows): %s\n", ok4 ? "ok" : "FAIL");
            sycl::free(d_k, q), sycl::free(d_v, q), sycl::free(d_at, q);
        }
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
