// engine/sycl/poly_tests/attend_kolibri_test.cpp - attend() on SYCL against the host at Kolibri 1's geometry: 48
// query heads over 4 key heads of 128 values each (per = 12), the sliding-window layers' 513-token window, and the
// full layers' RNoPE shape (n_rot = 0: nothing rotates the cached keys and values, so attend() sees window = 0 and
// ring = 0; Kolibri1::attn() passes window = swa ? window_ : 0 and ring = swa ? ring_ : 0, with no sinks).
// No weights: random queries and an fp16 cache in the call shapes Kolibri1::attn() and attn_rows() make - single-row
// decode, small prompt batches, positions inside and past the window, non-wrapping and wrapping rings, and the
// device-position (`at != nullptr`) recorded path.  Each case checks device output against a double-precision host
// reference (< 1e-4) and checks batch rows against single-row calls bit for bit.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

namespace {

// Kolibri 1's attention geometry (engine/src/poly/kolibri1.hpp): 48 query heads over 4 key heads of 128 values each.
constexpr int dim = 128, n_head = 48, kv = 4;
constexpr int per = n_head / kv;   // 12
constexpr int row_n = kv * dim;    // 512 values per cache row
constexpr int win = 513;           // attention.sliding_window
const float scale = 1.0f / std::sqrt((float) dim);

// Double-precision host reference: row t at position pos + t attends keys max(0, p - window + 1) .. p (whole = false).
std::vector<float> host_ref(const std::vector<float>& qh, const std::vector<float>& kf, const std::vector<float>& vf,
                            int64_t pos, int rows, int window) {
    std::vector<float> out(size_t(rows) * n_head * dim);
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < n_head; ++h) {
            const long long p = pos + t;
            const long long lo = window > 0 && p >= window ? p - window + 1 : 0;
            std::vector<double> s;
            double mx = -1e300;
            for (long long k = lo; k <= p; ++k) {
                double d = 0;
                for (int i = 0; i < dim; ++i)
                    d += double(qh[(size_t(t) * n_head + h) * dim + i]) * kf[(size_t(k) * row_n + (h / per) * dim + i)];
                s.push_back(d * scale);
                mx = std::max(mx, d * scale);
            }
            double sum = 0;
            for (double& v : s) sum += v = std::exp(v - mx);
            for (int i = 0; i < dim; ++i) {
                double o = 0;
                for (long long j = lo; j <= p; ++j)
                    o += s[size_t(j - lo)] * vf[(size_t(j) * row_n + (h / per) * dim + i)];
                out[(size_t(t) * n_head + h) * dim + i] = float(o / sum);
            }
        }
    return out;
}

struct KCase {
    const char* name;
    int64_t pos;
    int rows;
    int win;
    int ring;
    bool dev_pos;
};

}   // namespace

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    std::mt19937 rng(506);
    std::normal_distribution<float> nd(0.f, 1.f);

    const int64_t max_end = 4093;
    std::vector<uint16_t> kh(size_t(max_end) * row_n), vh(kh.size());
    std::vector<float> kf(kh.size()), vf(kh.size());
    for (size_t i = 0; i < kh.size(); ++i) {
        sycl::half a(nd(rng)), b(nd(rng));
        kh[i] = sycl::bit_cast<uint16_t>(a);
        vh[i] = sycl::bit_cast<uint16_t>(b);
        kf[i] = float(a);
        vf[i] = float(b);
    }
    const int qrows = 4;
    std::vector<float> qh(size_t(qrows) * n_head * dim);
    for (auto& v : qh) v = nd(rng);

    auto* dk = sycl::malloc_device<uint16_t>(kh.size(), q);
    auto* dv = sycl::malloc_device<uint16_t>(vh.size(), q);
    auto* dkr = sycl::malloc_device<uint16_t>(size_t(1025) * row_n, q);
    auto* dvr = sycl::malloc_device<uint16_t>(size_t(1025) * row_n, q);
    auto* dq = sycl::malloc_device<float>(qh.size(), q);
    auto* dout = sycl::malloc_device<float>(qh.size(), q);
    auto* done = sycl::malloc_device<float>(size_t(n_head) * dim, q);
    auto* dpos = sycl::malloc_device<long long>(1, q);
    const size_t sc_n = size_t(1) << 20;
    auto* dsc = sycl::malloc_device<float>(sc_n, q);
    q.memcpy(dk, kh.data(), kh.size() * 2).wait();
    q.memcpy(dv, vh.data(), vh.size() * 2).wait();
    q.memcpy(dq, qh.data(), qh.size() * 4).wait();

    const KCase cases[] = {
        // name           pos   rows win  ring  dev_pos
        {"rnope-100",     100,  1,   0,   0,    false},   // short RNoPE full attention
        {"rnope-300",     300,  1,   0,   0,    false},   // medium RNoPE full attention
        {"rnope-4092",    4092, 1,   0,   0,    false},   // long RNoPE full attention
        {"swa-300",       300,  1,   win, 0,    false},   // SWA before window clips
        {"swa-1000",      1000, 1,   win, 0,    false},   // SWA clipping to 513 keys
        {"swa-ring",      1000, 4,   win, 1025, false},   // SWA ring without wrap
        {"swa-wrap",      518,  4,   win, 517,  false},   // SWA ring crossing slot 0
        {"batch-rnope",   300,  4,   0,   0,    false},   // 4-row full-attention batch
        {"batch-swa",     1000, 4,   win, 0,    false},   // 4-row SWA batch
        {"devpos-rnope",  300,  1,   0,   0,    true},    // recorded device-position path (full)
        {"devpos-swa",    1000, 1,   win, 1025, true},    // recorded device-position path (SWA ring)
    };
    int bad = 0;
    for (const KCase& c : cases) {
        const int64_t end = c.pos + c.rows;
        if (c.ring > 0) {
            const int64_t lo = std::max<int64_t>(0, end - c.ring);
            for (int64_t p = lo; p < end; ++p) {
                const int64_t rr = p % c.ring;
                q.memcpy(dkr + size_t(rr) * row_n, kh.data() + size_t(p) * row_n, size_t(row_n) * 2).wait();
                q.memcpy(dvr + size_t(rr) * row_n, vh.data() + size_t(p) * row_n, size_t(row_n) * 2).wait();
            }
        }
        const uint16_t* kc = c.ring > 0 ? dkr : dk;
        const uint16_t* vc = c.ring > 0 ? dvr : dv;
        const long long* at_ptr = nullptr;
        int room = 0;
        if (c.dev_pos) {
            const long long host_pos = c.pos;
            q.memcpy(dpos, &host_pos, sizeof(long long)).wait();
            at_ptr = dpos;
            room = int(c.ring > 0 ? c.ring : max_end);
        }
        strata::poly::attend(dq, kc, vc, c.pos, c.rows, dsc, c.rows, dout, dim, n_head, kv, scale, nullptr,
                             c.win, c.ring, false, at_ptr, room, sc_n);
        const std::vector<float> ref = host_ref(qh, kf, vf, c.pos, c.rows, c.win);
        std::vector<float> got(size_t(c.rows) * n_head * dim);
        q.memcpy(got.data(), dout, got.size() * 4).wait();

        double worst_ref = 0, mag = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            worst_ref = std::max(worst_ref, std::fabs(double(got[i]) - double(ref[i])));
            mag = std::max(mag, std::fabs(double(ref[i])));
        }

        // For multi-row batches, verify every row matches a single-row call bit for bit.
        int row_diff = 0;
        if (c.rows > 1) {
            std::vector<float> one(size_t(n_head) * dim);
            for (int r = 0; r < c.rows; ++r) {
                strata::poly::attend(dq + size_t(r) * n_head * dim, kc, vc, c.pos + r, 1, dsc, 1, done, dim, n_head,
                                     kv, scale, nullptr, c.win, c.ring, false, nullptr, 0, sc_n);
                q.memcpy(one.data(), done, one.size() * 4).wait();
                if (std::memcmp(one.data(), got.data() + size_t(r) * n_head * dim, one.size() * 4) != 0) ++row_diff;
            }
        }

        const bool ok = worst_ref < 1e-4 && row_diff == 0;
        bad += !ok;
        std::printf("attend kolibri %-12s (pos %4lld rows %d win %3d ring %4d devpos %d): worst ref %.2e "
                    "(max %.4f), row_diff %d %s\n",
                    c.name, (long long) c.pos, c.rows, c.win, c.ring, c.dev_pos ? 1 : 0, worst_ref, mag, row_diff,
                    ok ? "ok" : "FAIL");
    }
    sycl::free(dk, q), sycl::free(dv, q), sycl::free(dkr, q), sycl::free(dvr, q);
    sycl::free(dq, q), sycl::free(dout, q), sycl::free(done, q);
    sycl::free(dpos, q), sycl::free(dsc, q);
    return bad ? 1 : 0;
}
