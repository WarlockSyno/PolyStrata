// src/poly/engine_mirror_stage.cpp - Engine expert staging, ring staging, cold LUT build/attach,
// cold buffer pinning, and pinned host mirror construction.
#include "engine_internal.hpp"
#include "engine_async_rank.hpp"
#include "bulk_pin_mirror.hpp"
#include "mtp_host_io_policy.hpp"
#include "strata/poly/cpu_topology.hpp"
#include "cold_lut_cache.hpp"
#include "cuda_hw_topo.hpp"
#include "mirror_dma_coalesce.hpp"
#include "mirror_swap_policy.hpp"
#include "mmq.hpp"
#include "poly_env.hpp"
#include "runtime.hpp"
#include "stage_lend_decode.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/platform/memory.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/tmac.hpp"
#include "win_direct_io.hpp"
#include "win_read_ahead.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <map>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::poly {
using namespace engine_detail;

namespace {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
// The mirror's lock line: the NVIDIA driver pins past RLIMIT_MEMLOCK (under `ulimit -l 8192` it pinned 3.3 GiB of
// Qwen3.6's experts, driver 580 on Linux).
std::string memlock_note() {
    const std::string kib = memlock_kib();
    return kib.empty() ? std::string() : "; `ulimit -l` (" + kib + " here) does not limit it";
}

// Conservative estimate of host RAM already pinned before Engine::build_mirror() runs (locked host ranges
// plus eager/chunked pinned host-KV) so Windows WDDM mirror sizing stays below the pinned-RAM cliff.
template <typename MetaLookup>
size_t estimate_pre_pinned_host_bytes(const std::vector<std::pair<void*, uint64_t>>& pinned_host_ranges,
                                      const Shards* gg, MetaLookup&& meta_lookup, int lo, int hi, int n_layer,
                                      int n_embd, bool draft, bool kv_staged, const Options& opt) {
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    const auto sat_add_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > kMaxU64 - b) ? kMaxU64 : (a + b);
    };
    const auto sat_mul_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        if (a == 0 || b == 0) return 0;
        return (a > kMaxU64 / b) ? kMaxU64 : (a * b);
    };

    uint64_t total_pinned = 0;
    for (const auto& rg : pinned_host_ranges) {
        total_pinned = sat_add_u64(total_pinned, rg.second);
    }

    const bool host_kv_basinkv = opt.basinkv;
    const bool host_kv_solo =
        !host_kv_basinkv && opt.batch == 0 &&
        (kv_staged || (opt.kv_resident > 0 && opt.kv_resident < opt.max_context));
    const bool host_kv_batch =
        !host_kv_basinkv && opt.batch > 0 && (opt.kv_block_cache > 0 || kv_staged);

    if ((host_kv_basinkv || host_kv_solo || host_kv_batch) && gg && n_layer > 0 && opt.max_context > 0) {
        const MetaValue* kv_mv = meta_lookup("attention.head_count_kv");
        if (kv_mv) {
            const int lo_clamped = std::max(0, lo);
            const int hi_clamped = std::min(hi > lo_clamped ? hi : n_layer, n_layer);
            const MetaValue* rec_mv = meta_lookup("attention.recurrent_layers");
            const bool has_rec_arr = rec_mv && rec_mv->type == MetaType::ARRAY;
            const MetaValue* iv_mv = meta_lookup("full_attention_interval");
            int full_iv = (iv_mv && iv_mv->is_num() && iv_mv->num() >= 1.0)
                              ? static_cast<int>(std::min<double>(iv_mv->num(), static_cast<double>(INT_MAX)))
                              : 0;
            if (full_iv == 0 && !has_rec_arr) {
                if (const MetaValue* ga = gg->get("general.architecture")) {
                    if (ga->s == "qwen4exp" || ga->s == "qwen35moe" || ga->s == "clover_moe" ||
                        ga->s == "qwen3next") {
                        full_iv = 4;
                    }
                }
            }
            const auto is_rec_layer = [&](int il) noexcept -> bool {
                if (has_rec_arr) {
                    return (size_t) il < rec_mv->items.size() && rec_mv->items[(size_t) il].is_num() &&
                           rec_mv->items[(size_t) il].num() != 0.0;
                }
                if (full_iv >= 2) {
                    return ((il + 1) % full_iv) != 0;
                }
                return false;
            };

            uint64_t trunk_kv_heads = 0;
            uint64_t last_attn_kv_heads = 0;
            if (kv_mv->is_num()) {
                const double v = kv_mv->num();
                if (v > 0.0) {
                    const uint64_t per_layer_h = static_cast<uint64_t>(v);
                    for (int il = lo_clamped; il < hi_clamped; ++il) {
                        if (is_rec_layer(il)) continue;
                        if (!has_rec_arr && full_iv == 0 &&
                            (gg->find(blk(il, "ssm_conv1d.weight")) != nullptr ||
                             gg->find(blk(il, "ssm_conv1d_q.weight")) != nullptr)) {
                            continue;
                        }
                        trunk_kv_heads = sat_add_u64(trunk_kv_heads, per_layer_h);
                        last_attn_kv_heads = per_layer_h;
                    }
                }
            } else if (kv_mv->type == MetaType::ARRAY) {
                bool any_zero = false;
                for (int il = lo_clamped; il < hi_clamped && (size_t) il < kv_mv->items.size(); ++il) {
                    if (!kv_mv->items[(size_t) il].is_num() || kv_mv->items[(size_t) il].num() <= 0.0) {
                        any_zero = true;
                    }
                }
                for (int il = lo_clamped; il < hi_clamped && (size_t) il < kv_mv->items.size(); ++il) {
                    if (has_rec_arr && is_rec_layer(il)) continue;
                    if (!any_zero && !has_rec_arr && full_iv >= 2 && ((il + 1) % full_iv) != 0) continue;
                    if (kv_mv->items[(size_t) il].is_num() && kv_mv->items[(size_t) il].num() > 0.0) {
                        const uint64_t h = static_cast<uint64_t>(kv_mv->items[(size_t) il].num());
                        trunk_kv_heads = sat_add_u64(trunk_kv_heads, h);
                        last_attn_kv_heads = h;
                    }
                }
            }

            uint64_t total_kv_heads_incl_draft = trunk_kv_heads;
            if (draft && last_attn_kv_heads > 0) {
                const bool draft_is_rec = has_rec_arr && (size_t) n_layer < rec_mv->items.size() &&
                                          rec_mv->items[(size_t) n_layer].is_num() &&
                                          rec_mv->items[(size_t) n_layer].num() != 0.0;
                if (!draft_is_rec) {
                    total_kv_heads_incl_draft = sat_add_u64(total_kv_heads_incl_draft, last_attn_kv_heads);
                }
            }

            uint64_t key_dim = 0, val_dim = 0;
            if (const MetaValue* kl = meta_lookup("attention.key_length"); kl && kl->is_num() && kl->num() > 0.0) {
                key_dim = static_cast<uint64_t>(kl->num());
            } else if (const MetaValue* hc = meta_lookup("attention.head_count");
                       hc && hc->is_num() && hc->num() > 0.0 && n_embd > 0) {
                key_dim = static_cast<uint64_t>(n_embd) / static_cast<uint64_t>(hc->num());
            }
            if (key_dim > 0 && trunk_kv_heads > 0) {
                if (const MetaValue* vl = meta_lookup("attention.value_length");
                    vl && vl->is_num() && vl->num() > 0.0) {
                    val_dim = static_cast<uint64_t>(vl->num());
                } else {
                    val_dim = key_dim;
                }
                const uint64_t dim_sum = sat_add_u64(key_dim, val_dim);
                const uint64_t max_ctx = static_cast<uint64_t>(opt.max_context);
                uint64_t kv_pinned = 0;
                if (host_kv_basinkv) {
                    const bool basin_wht4 = (opt.basinkv_kv_quant == "wht_int4" || opt.basinkv_kv_quant == "wht4");
                    const uint64_t data_per_head = basin_wht4 ? (dim_sum / 2u) : dim_sum;
                    const uint64_t basin_per_head = sat_add_u64(data_per_head, 8u);   // +4*2 B/head-row for FP32 K+V scales
                    const uint64_t n_seqs = static_cast<uint64_t>(std::max(1, opt.batch + 1));
                    const uint64_t static_total = sat_mul_u64(
                        sat_mul_u64(n_seqs, max_ctx), sat_mul_u64(total_kv_heads_incl_draft, basin_per_head));
                    uint64_t pool_cap = static_total;
                    if (opt.basinkv_pool_mib > 0) {
                        const uint64_t mib = static_cast<uint64_t>(opt.basinkv_pool_mib);
                        pool_cap = (mib > (kMaxU64 >> 20)) ? kMaxU64 : (mib << 20);
                    } else if (opt.basinkv_pool_mib == -1) {
                        pool_cap = uint64_t(512) << 20;   // basinkv_resolve_pool_blocks() [256, 512] MiB ceiling
                    }
                    kv_pinned = std::min(static_total, pool_cap);
                } else {
                    uint64_t per_head_pair = sat_mul_u64(dim_sum, 2u);   // FP16 default
                    if (opt.kv_format == KvFmt::kNvfp4) {
                        per_head_pair = sat_mul_u64((dim_sum + 63u) / 64u, 36u);
                    } else if (opt.kv_format == KvFmt::kQ4_0) {
                        // Pinned host stores Q4_0 only (no Q8 shadow).
                        per_head_pair = sat_mul_u64((dim_sum + 31u) / 32u, 18u);
                    } else if (opt.kv_format == KvFmt::kK8V4) {
                        per_head_pair = sat_add_u64(
                            sat_add_u64(key_dim, sat_mul_u64((key_dim + 31u) / 32u, 2u)),
                            sat_mul_u64((val_dim + 31u) / 32u, 18u));
                    } else if (opt.kv_format == KvFmt::kQ8_0 || opt.kv_format == KvFmt::kInt8 ||
                               opt.kv_format == KvFmt::kInt8K) {
                        per_head_pair = sat_add_u64(dim_sum, sat_mul_u64((dim_sum + 31u) / 32u, 2u));
                    }
                    const uint64_t full_solo_kv_bytes =
                        sat_mul_u64(sat_mul_u64(max_ctx, total_kv_heads_incl_draft), per_head_pair);
                    if (host_kv_solo) {
                        kv_pinned = full_solo_kv_bytes;
                    } else if (host_kv_batch) {
                        kv_pinned = std::min<uint64_t>(full_solo_kv_bytes, uint64_t(1) << 30);
                    }
                }
                total_pinned = sat_add_u64(total_pinned, kv_pinned);
            }
        }
    }
    return (total_pinned > static_cast<uint64_t>(kMaxSz)) ? kMaxSz : static_cast<size_t>(total_pinned);
}
#endif

[[maybe_unused]] bool win_tiered_cold_cache_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::cuda_autotune_enabled() &&
           cuda_detail::active_cuda_tier_defaults().win_tiered_cold_cache;
#else
    return false;
#endif
}

}  // namespace

void Engine::clear_bulk_pin_mirror() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    free_bulk_pin_slabs(bulk_pin_.slabs);
    bulk_pin_.clear_metadata();
    hybrid_cold_ready_ = false;
    hybrid_cold_pre_rung_ = false;
    hybrid_cold_pre_rung_stage_ = 0;
    hybrid_cold_captured_bytes_ = 0;
    h_hybrid_gu_.clear();
    h_hybrid_d_.clear();
#endif
    bulk_pin_direct_active_ = false;
}

#if defined(STRATA_GPU_METAL)
void Engine::metal_stage_copy(const Layer& L, int il, const int32_t* experts, int m, uint8_t* dst, Workers& pool,
                              std::vector<StageCopyItem>& scratch_order) const {
    const size_t step = L.gu_step, down_at = pad((size_t) m * step);
    const size_t gu2 = L.gu2();
    const bool fused_gu = (L.exp_gate != nullptr && L.gu_bytes > 0 && L.u_bytes > 0 &&
                           L.exp_up == L.exp_gate + L.gu_bytes && L.u_stride == L.gu_stride &&
                           step >= gu2 && L.gu_stride >= gu2);
    const auto put = [&](void* to, const void* src, size_t bytes) {
        std::memcpy(to, src, bytes);
    };
    enum CopyPhase { kCopyGate = 0, kCopyUp = 1, kCopyDown = 2, kCopyGateUp = 3 };
    const auto copy_piece = [&](size_t j, size_t e, int phase) {
        const uint8_t* in = pool_has(il, (int) e);
        const bool use_uncached = stage_expert_uncached(il, e);
        const bool mapped = mapped_expert(il, e);
        const auto get = [&](uint8_t* to, const uint8_t* src, size_t n, size_t off) {
            if (in) put(to, in + off, n);
            else if (use_uncached) {
                if (!read_file(to, src, n, /*copy=*/false, /*uncached=*/true)) put(to, src, n);
            } else if (mapped || !read_file(to, src, n)) {
                put(to, src, n);
            }
        };
        if (phase == kCopyGate) get(dst + j * step, L.exp_gate + e * L.gu_stride, L.gu_bytes, 0);
        else if (phase == kCopyUp) get(dst + j * step + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes, L.gu_bytes);
        else if (phase == kCopyGateUp) get(dst + j * step, L.exp_gate + e * L.gu_stride, gu2, 0);
        else get(dst + down_at + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, gu2);
    };
    if (m > 0) {
        if (metal_stage_sort_) {
            scratch_order.clear();
            scratch_order.reserve((size_t) m);
            for (int j = 0; j < m; ++j) scratch_order.push_back({experts[j], j});
            std::sort(scratch_order.begin(), scratch_order.end(), [](const StageCopyItem& a, const StageCopyItem& b) {
                return a.expert != b.expert ? a.expert < b.expert : a.j < b.j;
            });
            struct StageRun {
                int start_idx;
                int count;
            };
            constexpr size_t kMaxCoalesceBytes = 8ULL << 20;
            const auto build_runs = [&](std::vector<StageRun>& runs, size_t item_bytes, bool can_coalesce) {
                runs.clear();
                runs.reserve((size_t) m);
                const auto can_item = [&](const StageCopyItem& it) -> bool {
                    return can_coalesce && it.expert >= 0 &&
                           !pool_has(il, it.expert) && stage_expert_uncached(il, (size_t) it.expert);
                };
                for (int k = 0; k < m;) {
                    int count = 1;
                    if (can_item(scratch_order[(size_t) k])) {
                        while (k + count < m) {
                            const StageCopyItem& prev = scratch_order[(size_t) (k + count - 1)];
                            const StageCopyItem& cur = scratch_order[(size_t) (k + count)];
                            if (cur.expert != prev.expert + 1 || cur.j != prev.j + 1) break;
                            if (!can_item(cur)) break;
                            if ((size_t) (count + 1) * item_bytes > kMaxCoalesceBytes) break;
                            ++count;
                        }
                    }
                    runs.push_back({k, count});
                    k += count;
                }
            };
            std::vector<StageRun> gu_runs;
            if (fused_gu) {
                const bool can_coalesce_gu = (L.gu_stride == gu2 && step == gu2 && gu2 <= kMaxCoalesceBytes);
                build_runs(gu_runs, gu2, can_coalesce_gu);
            }
            std::vector<StageRun> down_runs;
            const bool can_coalesce_down = (L.exp_down != nullptr && L.d_bytes > 0 && L.d_bytes <= kMaxCoalesceBytes);
            build_runs(down_runs, L.d_bytes, can_coalesce_down);

            const int n_gu = fused_gu ? (int) gu_runs.size() : 2 * m;
            const int n_tasks = n_gu + (int) down_runs.size();
            pool.run(n_tasks, [&](int i) {
                if (i < n_gu) {
                    if (fused_gu) {
                        const StageRun run = gu_runs[(size_t) i];
                        if (run.count > 1) {
                            const StageCopyItem first = scratch_order[(size_t) run.start_idx];
                            const size_t j0 = (size_t) first.j;
                            const size_t e0 = (size_t) first.expert;
                            if (!read_file(dst + j0 * step, L.exp_gate + e0 * L.gu_stride,
                                           (size_t) run.count * gu2, /*copy=*/false, /*uncached=*/true)) {
                                for (int t = 0; t < run.count; ++t) {
                                    const StageCopyItem item = scratch_order[(size_t) (run.start_idx + t)];
                                    copy_piece((size_t) item.j, (size_t) item.expert, kCopyGateUp);
                                }
                            }
                        } else {
                            const StageCopyItem item = scratch_order[(size_t) run.start_idx];
                            copy_piece((size_t) item.j, (size_t) item.expert, kCopyGateUp);
                        }
                    } else if (i < m) {
                        const StageCopyItem item = scratch_order[(size_t) i];
                        copy_piece((size_t) item.j, (size_t) item.expert, kCopyGate);
                    } else {
                        const StageCopyItem item = scratch_order[(size_t) (i - m)];
                        copy_piece((size_t) item.j, (size_t) item.expert, kCopyUp);
                    }
                } else {
                    const StageRun run = down_runs[(size_t) (i - n_gu)];
                    if (run.count > 1) {
                        const StageCopyItem first = scratch_order[(size_t) run.start_idx];
                        const size_t j0 = (size_t) first.j;
                        const size_t e0 = (size_t) first.expert;
                        if (!read_file(dst + down_at + j0 * L.d_bytes, L.exp_down + e0 * L.d_bytes,
                                       (size_t) run.count * L.d_bytes, /*copy=*/false, /*uncached=*/true)) {
                            for (int t = 0; t < run.count; ++t) {
                                const StageCopyItem item = scratch_order[(size_t) (run.start_idx + t)];
                                copy_piece((size_t) item.j, (size_t) item.expert, kCopyDown);
                            }
                        }
                    } else {
                        const StageCopyItem item = scratch_order[(size_t) run.start_idx];
                        copy_piece((size_t) item.j, (size_t) item.expert, kCopyDown);
                    }
                }
            });
        } else if (fused_gu) {
            pool.run(2 * m, [&](int i) {
                const size_t j = (size_t) i / 2;
                copy_piece(j, (size_t) experts[j], (i & 1) == 0 ? kCopyGateUp : kCopyDown);
            });
        } else {
            pool.run(3 * m, [&](int i) {
                const size_t j = (size_t) i / 3;
                copy_piece(j, (size_t) experts[j], i % 3);
            });
        }
    }
    std::memset(dst + down_at + (size_t) m * L.d_bytes, 0, kTail);
    std::atomic_thread_fence(std::memory_order_release);
}
#endif

// m experts from the mapped file into the staging buffer: gate and up of each back to back from the start, the
// downs after them.  The two pinned buffers take turns, so the workers fill one while the other uploads.  `alone`:
// stagers_ fill them, while the workers compute experts.
void Engine::stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone, size_t at,
                   StageStatsDelta* stats_delta) {
    const auto add_htod = [&](int64_t bytes, int64_t cnt) {
        if (stats_delta) {
            stats_delta->htod_bytes += bytes;
            stats_delta->htod_count += cnt;
        } else {
            stats_.htod_bytes += bytes;
            stats_.htod_count += cnt;
        }
    };
    const auto add_stage_wait = [&](double ms) {
        if (stats_delta) stats_delta->stage_wait_ms += ms;
        else stats_.stage_wait_ms += ms;
    };
#if defined(STRATA_GPU_METAL)
    if (!stage_) ensure_stage();
#endif
    const size_t step = L.gu_step, down_at = pad((size_t) m * step);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_VMM_RELEASE_WITH_ADDRESSES)
    if (stage_decode_lent_) {
        const size_t need = at + down_at + (size_t) m * L.d_bytes + kTail;
        if (stage_needs_restore_for_bytes(stage_decode_lent_, stage_bytes_, need, 256 + kTail)) {
            restore_stage_from_decode();
            if (stage_needs_restore_for_bytes(stage_decode_lent_, stage_bytes_, need, 256 + kTail)) {
                throw std::runtime_error("expert staging buffer could not restore from decode lend");
            }
        }
    }
#endif
    uint8_t* const sb = stage_ + at;   // stage_ring: the half of the buffer the round goes to
    staged_il_ = -1;   // whatever the buffer held
    if (!ring_staging_) {   // (the ring's own copies keep what the halves hold)
        ring_il_ = -1;
        if (ring_next_il_ >= 0) {   // STRATA_POLY_STAGE_NEXT: the next layer's copies are in before this one overwrites them
            for (int k = 0; k < ring_next_rounds_; ++k)
                ck(cudaStreamWaitEvent(cs(stream),
                                       (cudaEvent_t) ev_slot_ready_[(ring_next_base_ + (unsigned) k) & 1u], 0),
                   "expert staging");
            ring_next_il_ = -1;
        }
        if (next_up_il_ >= 0) {
            if (stream != up_ && ev_ahead_)
                ck(cudaStreamWaitEvent(cs(stream), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            next_up_il_ = -1;
        }
    }
    for (Ahead& g : ahead_) {   // vram_ahead()'s groups go, once their uploads and calls that read them are done
        if (g.il < 0) continue;
#if defined(STRATA_GPU_METAL)
        if (ring_staging_) {
            if (g.up) ck(cudaEventSynchronize((cudaEvent_t) g.up), "expert staging");
            if (g.read) ck(cudaEventSynchronize((cudaEvent_t) g.read), "expert staging");
            g.il = -1;
            continue;
        }
#endif
        if (stream != up_ && g.up) ck(cudaStreamWaitEvent(cs(stream), (cudaEvent_t) g.up, 0), "expert staging");
        if (g.read) ck(cudaStreamWaitEvent(cs(stream), (cudaEvent_t) g.read, 0), "expert staging");
        g.il = -1;
    }
#if defined(STRATA_GPU_METAL)
    if (!ring_staging_) {
        metal_stage_drain();
        metal_stage_clear_halves();
    }
    if (ring_staging_ && (ring_stride_ == 0 || (at != 0 && at != ring_stride_)))
        throw std::logic_error("Metal ring staging offset mismatch");
    if (uint8_t* const dst = static_cast<uint8_t*>(gpu::host_view(sb))) {
        const Clock::time_point tw = Clock::now();
        if (ring_staging_) {
            const unsigned slot = at > 0 ? 1u : 0u;
            ck(cudaEventSynchronize((cudaEvent_t) ev_slot_free_[slot]), "expert staging");
        } else {
            ck(cudaStreamSynchronize(cs(stream)), "expert staging");
        }
        add_stage_wait(ms_since(tw));
        const int il = (int) (&L - layers_.data());
        if (!host_dropped_.empty())
            for (int j = 0; j < m; ++j) clear_host_dropped(il, (size_t) experts[j]);
        if (alone && !stagers_) stagers_ = std::make_unique<Workers>(metal_stagers_);
        metal_stage_copy(L, il, experts, m, dst, alone ? *stagers_ : *workers_, stage_order_);
        if (!ring_staging_) mstage_need_ev_free_ = (ev_free_ != nullptr);
        return;
    }
#else
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (!bulk_pin_.empty()) {
        const int il = (int) (&L - layers_.data());
        coalesce_bulk_pin_runs(experts, m, step, bulk_pin_.gu_layer(il), n_expert_, bulk_pin_gu_runs_, &stage_rest_);
        if (!bulk_pin_gu_runs_.empty()) {
            coalesce_bulk_pin_runs(experts, m, L.d_bytes, bulk_pin_.d_layer(il), n_expert_, bulk_pin_d_runs_, nullptr);
            for (const BulkPinDmaRun& r : bulk_pin_gu_runs_) {
                const size_t bytes = (size_t) r.count * step;
                ck(cudaMemcpyAsync(sb + (size_t) r.j0 * step, r.src, bytes, cudaMemcpyHostToDevice, cs(stream)),
                   "expert staging");
                add_htod((int64_t) bytes, 1);
            }
            for (const BulkPinDmaRun& r : bulk_pin_d_runs_) {
                const size_t bytes = (size_t) r.count * L.d_bytes;
                ck(cudaMemcpyAsync(sb + down_at + (size_t) r.j0 * L.d_bytes, r.src, bytes, cudaMemcpyHostToDevice,
                                   cs(stream)),
                   "expert staging");
                add_htod((int64_t) bytes, 1);
            }
            if (!stage_rest_.empty()) stage_rest(L, experts, stage_rest_, m, stream, alone, at, stats_delta);
            ck(cudaMemsetAsync(sb + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
            return;
        }
        stage_rest_.clear();
        bulk_pin_d_runs_.clear();
    }
#endif
    if (!mirror_of_.empty()) {
        const int il = (int) (&L - layers_.data());
        // The copy ahead of the routing runs beside the layer's work, where the gather's blocks, waiting on the bus,
        // held SMs that work needed (DeepSeek V4 Flash's moe_sum took 9 times as long beside it): the copy engines
        // take that one.
        const bool dma = (stream == up_) || !mirror_mapped_;
        if (dma) {
            const size_t gu2 = L.gu2();
            const size_t m_stride =
                (L.trade >= 0 && (size_t) L.trade < mirror_stride_.size()) ? mirror_stride_[(size_t) L.trade] : 0;
            const bool can_coalesce = m_stride >= gu2 && (m_stride - gu2) >= L.d_bytes && step >= gu2;
            const uint8_t* const* layer_ptrs =
                (il >= 0 && n_expert_ > 0 && ((size_t) il + 1u) * (size_t) n_expert_ <= mirror_of_.size())
                    ? (mirror_of_.data() + (size_t) il * (size_t) n_expert_)
                    : nullptr;
            mirror_dma_slabs_.clear();
            if (can_coalesce && !mirror_blocks_.empty()) {
                mirror_dma_slabs_.reserve(mirror_blocks_.size());
                for (const MirrorPiece& mb : mirror_blocks_) mirror_dma_slabs_.push_back({mb.base, mb.bytes});
            }
            coalesce_mirror_dma_runs(experts, m, can_coalesce ? m_stride : 0, layer_ptrs, n_expert_, mirror_dma_runs_,
                                     &stage_rest_, mirror_dma_slabs_.empty() ? nullptr : mirror_dma_slabs_.data(),
                                     mirror_dma_slabs_.size());
            for (const MirrorDmaRun& r : mirror_dma_runs_) {
                if (r.count == 1) {
                    ck(cudaMemcpyAsync(sb + (size_t) r.j0 * step, r.src, gu2, cudaMemcpyHostToDevice, cs(stream)),
                       "expert staging");
                    add_htod((int64_t) gu2, 1);
                    ck(cudaMemcpyAsync(sb + down_at + (size_t) r.j0 * L.d_bytes, r.src + gu2, L.d_bytes,
                                       cudaMemcpyHostToDevice, cs(stream)),
                       "expert staging");
                    add_htod((int64_t) L.d_bytes, 1);
                } else {
                    if (gu2 > 0) {
                        ck(cudaMemcpy2DAsync(sb + (size_t) r.j0 * step, step, r.src, m_stride, gu2, (size_t) r.count,
                                             cudaMemcpyHostToDevice, cs(stream)),
                           "expert staging");
                        add_htod((int64_t) ((size_t) r.count * gu2), 1);
                    }
                    if (L.d_bytes > 0) {
                        ck(cudaMemcpy2DAsync(sb + down_at + (size_t) r.j0 * L.d_bytes, L.d_bytes, r.src + gu2,
                                             m_stride, L.d_bytes, (size_t) r.count, cudaMemcpyHostToDevice, cs(stream)),
                           "expert staging");
                        add_htod((int64_t) ((size_t) r.count * L.d_bytes), 1);
                    }
                }
            }
        } else {
            GatherPiece* q = gather_slot();
            int k = 0;
            const auto piece = [&](const void* src, void* dst, size_t n) {
                if ((((uintptr_t) src | (uintptr_t) dst) % 16) == 0 && n % 16 == 0) q[k++] = {src, dst, n, 0};
                else ck(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, cs(stream)), "expert staging");
                add_htod((int64_t) n, 1);
            };
            stage_rest_.clear();
            for (int j = 0; j < m; ++j) {
                const uint8_t* src = mirror(il, experts[j]);
                if (!src) {
                    stage_rest_.push_back(j);
                    continue;
                }
                piece(src, sb + (size_t) j * step, L.gu2());
                piece(src + L.gu2(), sb + down_at + (size_t) j * L.d_bytes, L.d_bytes);
            }
            gather_pieces(q, k, stream);
            ck(cudaGetLastError(), "expert staging");
            ck(cudaEventRecord((cudaEvent_t) gather_ev_[gather_at_], cs(stream)), "expert staging");
        }
        if (!stage_rest_.empty()) stage_rest(L, experts, stage_rest_, m, stream, alone, at, stats_delta);
        ck(cudaMemsetAsync(sb + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
        return;
    }
#endif
    if (!host_dropped_.empty()) {
        const int il = (int) (&L - layers_.data());
        for (int j = 0; j < m; ++j) clear_host_dropped(il, (size_t) experts[j]);
    }
    stage_pins();
    const int per = (int) (chunk_bytes_ / (step + L.d_bytes));
    const int il = (int) (&L - layers_.data());
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool win_pvm_stage = (win_pvm_stage_mode() & 1) != 0 && !pool_ && !stage_uncached_ && !L.exp_owned_mem;
#endif
    for (int j0 = 0; j0 < m; j0 += per) {
        const size_t c = (size_t) std::min(per, m - j0);
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        if (win_pvm_stage && c > 0) {
            try {
                std::vector<std::pair<const uint8_t*, size_t>> pvm_ranges;
                pvm_ranges.reserve(c * 3);
                for (size_t j = 0; j < c; ++j) {
                    const size_t e = (size_t) experts[(size_t) j0 + j];
                    if (pool_has(il, (int) e) || stage_expert_uncached(il, e)) continue;
                    if (L.exp_gate && L.gu_bytes > 0)
                        pvm_ranges.emplace_back(L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    if (L.exp_up && L.u_bytes > 0)
                        pvm_ranges.emplace_back(L.exp_up + e * L.u_stride, L.u_bytes);
                    if (L.exp_down && L.d_bytes > 0)
                        pvm_ranges.emplace_back(L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                coalesce_virtual_ranges(pvm_ranges);
                win_prefetch_virtual_ranges(pvm_ranges);
            } catch (...) {
                // Best-effort hint only: never fail staging if hint vector allocation throws.
            }
        }
#endif
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const cudaEvent_t left = (cudaEvent_t) ev_stage_[stage_turn_];
        const Clock::time_point tw = Clock::now();
        ck(cudaEventSynchronize(left), "expert staging");
        add_stage_wait(ms_since(tw));
        // A pool slot stays stable throughout a prompt batch. Soft budgets copy from the mapping.
        const auto put = [&](void* dst, const void* src, size_t bytes) {
            std::memcpy(dst, src, bytes);
        };
        const auto copy = [&](int i) {
            const size_t j = (size_t) i / 3, e = (size_t) experts[(size_t) j0 + j];
            const uint8_t* in = pool_has(il, (int) e);
            const bool use_uncached = stage_expert_uncached(il, e);
            const bool mapped = mapped_expert(il, e);
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n, size_t at) {
                if (in) put(dst, in + at, n);
                else if (use_uncached) {
                    if (!read_file(dst, src, n, /*copy=*/false, /*uncached=*/true)) put(dst, src, n);
                } else if (mapped || !read_file(dst, src, n)) {
                    put(dst, src, n);
                }
            };
            if (i % 3 == 0) get(h + j * step, L.exp_gate + e * L.gu_stride, L.gu_bytes, 0);
            else if (i % 3 == 1) get(h + j * step + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes, L.gu_bytes);
            else get(h + c * step + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, L.gu2());
        };
        (alone ? *stagers_ : *workers_).run((int) (3 * c), copy);
        ck(cudaMemcpyAsync(sb + (size_t) j0 * step, h, c * step, cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaMemcpyAsync(sb + down_at + (size_t) j0 * L.d_bytes, h + c * step, c * L.d_bytes,
                           cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        add_htod((int64_t) (c * (step + L.d_bytes)), 2);
        ck(cudaEventRecord(left, cs(stream)), "expert staging");
    }
    ck(cudaMemsetAsync(sb + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
}

void Engine::ring_stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone, unsigned slot) {
    struct RingStageGuard {
        bool& flag;
        explicit RingStageGuard(bool& f) : flag(f) { flag = true; }
        ~RingStageGuard() { flag = false; }
    };
    ring_il_ = -1;
    RingStageGuard guard(ring_staging_);
    stage(L, experts, m, stream, alone, (size_t) slot * ring_stride_);
}

// stage()'s experts `which` (their places in experts[0..m)) that the mirror lacks: through the pinned buffers one by
// one, each to its place.
void Engine::stage_rest(const Layer& L, const int32_t* experts, const std::vector<int>& which, int m, void* stream,
                        bool alone, size_t at, StageStatsDelta* stats_delta) {
    const auto add_htod = [&](int64_t bytes, int64_t cnt) {
        if (stats_delta) {
            stats_delta->htod_bytes += bytes;
            stats_delta->htod_count += cnt;
        } else {
            stats_.htod_bytes += bytes;
            stats_.htod_count += cnt;
        }
    };
    const auto add_stage_wait = [&](double ms) {
        if (stats_delta) stats_delta->stage_wait_ms += ms;
        else stats_.stage_wait_ms += ms;
    };
    uint8_t* const sb = stage_ + at;
    const size_t step = L.gu_step, down_at = pad((size_t) m * step), one = L.gu2() + L.d_bytes;
    if (!host_dropped_.empty()) {
        const int il = (int) (&L - layers_.data());
        for (int idx : which) clear_host_dropped(il, (size_t) experts[idx]);
    }
    stage_pins();
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool win_pvm_stage = (win_pvm_stage_mode() & 1) != 0 && !L.exp_owned_mem;
    const auto pvm_prefetch_chunk = [&](size_t i0, size_t c) noexcept {
        if (!win_pvm_stage || c == 0) return;
        try {
            std::vector<std::pair<const uint8_t*, size_t>> pvm_ranges;
            pvm_ranges.reserve(c * 3);
            for (size_t ui = 0; ui < c; ++ui) {
                const size_t e = (size_t) experts[which[i0 + ui]];
                if (L.exp_gate && L.gu_bytes > 0)
                    pvm_ranges.emplace_back(L.exp_gate + e * L.gu_stride, L.gu_bytes);
                if (L.exp_up && L.u_bytes > 0)
                    pvm_ranges.emplace_back(L.exp_up + e * L.u_stride, L.u_bytes);
                if (L.exp_down && L.d_bytes > 0)
                    pvm_ranges.emplace_back(L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            coalesce_virtual_ranges(pvm_ranges);
            win_prefetch_virtual_ranges(pvm_ranges);
        } catch (...) {
            // Best-effort hint only: never fail staging if hint vector allocation throws.
        }
    };
#endif
    if (stage_rest_coalesce_enabled()) {
        const size_t gu2 = L.gu2();
        const size_t per_planar = stage_rest_planar_chunk_cap(chunk_bytes_, step, L.d_bytes);
        if (per_planar > 0 && step >= gu2) {
            const size_t gu_pad = step - gu2;
            for (size_t i0 = 0; i0 < which.size(); i0 += per_planar) {
                const size_t c = std::min(per_planar, which.size() - i0);
                build_stage_rest_runs(which.data() + i0, c, stage_rest_runs_);
                for (const StageRestRun& r : stage_rest_runs_) {
                    if (m < 0 || r.j0 < 0 || (size_t) r.j0 > (size_t) m || r.count > (size_t) m - (size_t) r.j0) {
                        throw std::logic_error("stage_rest: coalesced run slot index out of range");
                    }
                }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
                // Hint before waiting on ev_stage_ so OS read-ahead overlaps the previous chunk's H2D DMA.
                pvm_prefetch_chunk(i0, c);
#endif
                stage_turn_ ^= 1;
                uint8_t* h = h_stage_[stage_turn_];
                const Clock::time_point tw = Clock::now();
                ck(cudaEventSynchronize((cudaEvent_t) ev_stage_[stage_turn_]), "expert staging");
                add_stage_wait(ms_since(tw));
                (alone ? *stagers_ : *workers_).run((int) c, [&](int i) {
                    const size_t ui = (size_t) i;
                    const size_t e = (size_t) experts[which[i0 + ui]];
                    uint8_t* gu_dst = h + ui * step;
                    std::memcpy(gu_dst, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(gu_dst + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                    if (gu_pad > 0) std::memset(gu_dst + gu2, 0, gu_pad);
                    std::memcpy(h + c * step + ui * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes);
                });
                for (const StageRestRun& r : stage_rest_runs_) {
                    const size_t gu_bytes = stage_rest_gu_run_bytes(r.count, step, gu2);
                    const size_t d_bytes = r.count * L.d_bytes;
                    ck(cudaMemcpyAsync(sb + (size_t) r.j0 * step, h + r.k0 * step, gu_bytes,
                                       cudaMemcpyHostToDevice, cs(stream)),
                       "expert staging");
                    ck(cudaMemcpyAsync(sb + down_at + (size_t) r.j0 * L.d_bytes,
                                       h + c * step + r.k0 * L.d_bytes, d_bytes, cudaMemcpyHostToDevice, cs(stream)),
                       "expert staging");
                    add_htod((int64_t) (gu_bytes + d_bytes), 2);
                }
                ck(cudaEventRecord((cudaEvent_t) ev_stage_[stage_turn_], cs(stream)), "expert staging");
            }
            return;
        }
    }
    const int per = (int) std::max<size_t>(chunk_bytes_ / one, 1);
    for (size_t i0 = 0; i0 < which.size(); i0 += (size_t) per) {
        const size_t c = std::min((size_t) per, which.size() - i0);
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        pvm_prefetch_chunk(i0, c);
#endif
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const Clock::time_point tw = Clock::now();
        ck(cudaEventSynchronize((cudaEvent_t) ev_stage_[stage_turn_]), "expert staging");
        add_stage_wait(ms_since(tw));
        (alone ? *stagers_ : *workers_).run((int) c, [&](int i) {
            const size_t e = (size_t) experts[which[i0 + (size_t) i]];
            uint8_t* d = h + (size_t) i * one;
            std::memcpy(d, L.exp_gate + e * L.gu_stride, L.gu_bytes);
            std::memcpy(d + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
            std::memcpy(d + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        });
        for (size_t i = 0; i < c; ++i) {
            const size_t j = (size_t) which[i0 + i];
            ck(cudaMemcpyAsync(sb + j * step, h + i * one, L.gu2(), cudaMemcpyHostToDevice, cs(stream)), "expert staging");
            ck(cudaMemcpyAsync(sb + down_at + j * L.d_bytes, h + i * one + L.gu2(), L.d_bytes, cudaMemcpyHostToDevice,
                               cs(stream)),
               "expert staging");
        }
        add_htod((int64_t) (c * one), (int64_t) (2 * c));
        ck(cudaEventRecord((cudaEvent_t) ev_stage_[stage_turn_], cs(stream)), "expert staging");
    }
}

// The next of the gathers' piece lists, once the card has read it for the gather before (they take turns).
GatherPiece* Engine::gather_slot() {
    constexpr int kRing = (int) (sizeof(gather_ev_) / sizeof(gather_ev_[0]));
    const size_t per = 2 * (size_t) n_expert_;
    if (!gather_ring_) {
        gather_ring_ = (GatherPiece*) hmalloc(kRing * per * sizeof(GatherPiece), "pinned memory");
        for (void*& e : gather_ev_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            e = ev;
        }
    }
    gather_at_ = (gather_at_ + 1) % kRing;
    ck(cudaEventSynchronize((cudaEvent_t) gather_ev_[gather_at_]), "expert staging");
    return gather_ring_ + (size_t) gather_at_ * per;
}

void Engine::pin_cold_buffers() {
    std::vector<std::pair<void*, uint64_t>> lock_regions;
    if (cold_lut_buf_ && cold_lut_bytes_ > 0) {
        lock_regions.emplace_back(cold_lut_buf_.get(), cold_lut_reserved_);
    }
    if (cold_lut_mapped_) {
        for (size_t x = 0; x < cold_lut_preferred_.size(); ++x) {
            if (!cold_lut_preferred_[x]) continue;
            const size_t il = x / size_t(n_expert_);
            const auto* p = cold_lut_mapped_->expert(il, x % size_t(n_expert_));
            lock_regions.emplace_back(const_cast<uint8_t*>(p), up_to(cold_lut_layers_[il].packed(), page_bytes()));
        }
    }
    if (pool_ && pool_bytes_ > 0) {
        lock_regions.emplace_back(pool_.get(), (uint64_t) pool_bytes_);
    }
    if (!lock_regions.empty()) {
        uint64_t req_bytes = 0;
        for (const auto& rg : lock_regions) req_bytes += rg.second;
        const auto lr = strata::platform::lock_resident_ranges(lock_regions);
        pinned_host_ranges_ = lr.locked_ranges;
        if (cold_lut_mapped_) {
            // A platform may return partially locked ranges. Protect every expert they overlap.
            for (const auto& range : pinned_host_ranges_) {
                const uintptr_t base = (uintptr_t)cold_lut_mapped_->data, p = (uintptr_t)range.first;
                if (p < base || p - base >= cold_lut_mapped_->size) continue;
                size_t off = p - base;
                const auto& offsets = cold_lut_mapped_->offsets;
                while (off < p - base + range.second) {
                    const size_t il = size_t(std::upper_bound(offsets.begin(), offsets.end(), off) - offsets.begin() - 1);
                    const size_t stride = cold_lut_mapped_->strides[il];
                    const size_t e = (off - offsets[il]) / stride;
                    cold_lut_locked_[il * size_t(n_expert_) + e] = 1;
                    off = offsets[il] + (e + 1) * stride;
                }
            }
        }
        std::fprintf(stderr, "strata-poly: pinned host cold buffers: %llu / %llu MiB (%s)\n",
                     (unsigned long long) (lr.locked_bytes >> 20), (unsigned long long) (req_bytes >> 20),
                     lr.note.c_str());
    }
}

void Engine::build_cold_lut(size_t budget_bytes, const std::vector<std::pair<int, int>>* only_experts) {
    if (!opt_.cold_lut && !opt_.cold_q2_lut) return;
    const Clock::time_point start = Clock::now();
    const char* env = strata::poly::env::env_nonempty_str("STRATA_COLD_LUT_CACHE");
    const std::string option = opt_.cold_lut_cache.empty() ? (env ? env : "auto") : opt_.cold_lut_cache;
    const size_t ne = size_t(n_expert_), count = layers_.size() * ne;
    ColdLutLayout layout{n_expert_, n_embd_, n_ff_exp_, opt_.cold_q2_lut, {}};
    std::unique_ptr<Shards> split_draft;
    if (option != "off" && opt_.window != 1 && !cold_lut_split_draft_.empty() && !is_external_draft(cold_lut_split_draft_))
        split_draft = std::make_unique<Shards>(cold_lut_split_draft_);
    const Shards* draft_file = dg_ ? dg_.get() : split_draft.get();
    const Shards* extra = nullptr;
    // Include routed MTP weights even on a card (or a load) that does not run that block.
    if (option != "off" && layers_.size() == size_t(n_layer_)) {
        const Shards* source = draft_file && draft_file->find(blk(n_layer_, "nextn.eh_proj.weight")) ? draft_file : gg_.get();
        if (source->find(blk(n_layer_, "nextn.eh_proj.weight")) && tensor_in(*source, n_layer_, "ffn_down_exps.weight"))
            extra = source;
    }
    const size_t num_layers = layers_.size() + (extra ? 1 : 0);
    std::vector<Layer> other_layers;
    if ((split_ && option != "off") || extra) other_layers.resize(num_layers);
    std::vector<const Layer*> sources;
    std::vector<ColdExpertCand> cands;
    size_t all_experts = 0;
    for (size_t il = 0; il < num_layers; ++il) {
        const bool cache_only = il >= layers_.size();
        const Layer* source = cache_only ? &other_layers[il] : &layers_[il];
        if (cache_only || (!other_layers.empty() && !runs((int) il) && tensor((int) il, "ffn_down_exps.weight"))) {
            // The file covers the entire model even when this GPU owns just part of it.
            source = &other_layers[il];
            read_expert_weights(cache_only ? *extra : *gg_, (int) il, other_layers[il]);
        }
        sources.push_back(source);
        ColdLutLayer desc{};
        if (source->exp_gate)
            desc = cold_lut_layer({source->gu_type, source->u_type, source->d_type}, n_embd_, n_ff_exp_, layout.q2);
        layout.layers.push_back(desc);
        if (!desc.packed()) continue;
        all_experts += ne;
        if (cache_only || !layers_[il].moe_cache) continue;
        for (size_t e = 0; e < ne; ++e) {
            if (source->slot[e]) continue;
            const size_t x = il * ne + e;
            cands.push_back({(int)il, (int)e, source->gu2() + source->d_bytes, desc.packed(),
                             recent_.empty() ? 0.f : recent_[x], (prior_.empty() ? 0 : prior_[x]) + use_[x]});
        }
    }
    if (!all_experts) return;
    sort_cold_experts_by_hotness(cands);
    auto pack = [&](size_t il, size_t e, uint8_t* dst) {
        const Layer& L = *sources[il];
        return layout.layers[il].pack(
            {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes},
            {L.gu_bytes / size_t(n_ff_exp_), L.u_bytes / size_t(n_ff_exp_), L.d_bytes / size_t(n_embd_)},
            n_embd_, n_ff_exp_, dst);
    };

    std::filesystem::path path;
    bool built = false;
    if (option != "off") {
        try {
            std::vector<core::SessionModelFile> shards;
            for (const Shards* sh : std::array<const Shards*, 2>{gg_.get(), draft_file}) {
                if (!sh) continue;
                for (const auto& p : sh->paths()) shards.push_back({sh == gg_.get() ? "model" : "draft", p});
            }
            std::string err;
            uint64_t fingerprint;
            if (!core::session_model_fingerprint(shards, fingerprint, err)) throw std::runtime_error(err);
            cold_lut_mapped_ = open_cold_lut_cache(layout, fingerprint, option, opt_.model,
                [&](size_t il, int first, int n, uint8_t* dst, size_t stride) {
                    std::atomic<bool> ok{true};
                    workers_->run(n, [&](int i) {
                        if (!pack(il, size_t(first + i), dst + size_t(i) * stride)) ok.store(false);
                    });
                    return ok.load();
                },
                [&](size_t il) {
                    if (!sources[il]->exp_owned_mem) expert_bytes(*sources[il], 0, n_expert_, drop_pages);
                }, path, built);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "strata-poly: cold LUT cache '%s': %s; using heap with the expert RAM budget\n",
                         path.empty() ? option.c_str() : (const char*)path.u8string().c_str(), ex.what());
        }
    }

    std::vector<ColdExpertCand> eligible;
    if (only_experts) {
        // Keep the pinned plan's choices and its pool allocation. A mapped lock costs whole pages.
        std::vector<uint8_t> allowed(count);
        for (auto [il, e] : *only_experts) allowed[size_t(il) * ne + size_t(e)] = 1;
        for (const auto& c : cands)
            if (allowed[size_t(c.layer) * ne + size_t(c.expert)]) eligible.push_back(c);
    } else {
        eligible = cands;
    }
    if (cold_lut_mapped_)
        for (auto& c : eligible) c.lut_bytes = up_to(c.lut_bytes, page_bytes());
    auto selected = cold_lut_selection(eligible, count, n_expert_, budget_bytes, !cold_lut_mapped_);
    for (const auto& c : cands) {
        const size_t x = size_t(c.layer) * ne + size_t(c.expert);
        if (selected[x]) cold_lut_reserved_ += cold_lut_mapped_ ? up_to(c.lut_bytes, page_bytes()) : c.lut_bytes;
        if (cold_lut_mapped_ || selected[x]) {
            cold_lut_bytes_ += c.lut_bytes;
            cold_lut_orig_bytes_ += c.raw_bytes;
            ++cold_lut_count_;
        }
    }
    const char* mode = layout.q2 ? "q2" : "native";
    const char* isa = quant::tmac_isa_name(quant::tmac_best_isa());
    if (cold_lut_mapped_) {
        cold_lut_preferred_ = std::move(selected);
        cold_lut_touched_.assign(count, 0);
        cold_lut_locked_.assign(count, 0);
        cold_lut_layers_ = std::move(layout.layers);
        // A hit never reads the weights. Release any raw GGUF pages the load left resident.
        if (!built) {
            for (size_t il = 0; il < layers_.size(); ++il)
                if (layers_[il].moe_cache && !layers_[il].exp_owned_mem && cold_lut_layers_[il].packed())
                    expert_runs(layers_[il], n_expert_, [&](int e) { return !layers_[il].slot[size_t(e)]; }, drop_pages);
        }
        const double ms = ms_since(start);
        if (built) cold_lut_repack_s_ = ms / 1000.;
        std::fprintf(stderr, "strata-poly: cold T-MAC LUT (%s, %s): %s %s (%zu experts, %d cold active) in %.2f %s "
                     "(%.2f GiB file-backed, 0 MiB private LUT heap)\n", mode, isa,
                     built ? "built and mapped cache" : "mapped cached LUT from", (const char*)path.u8string().c_str(),
                     all_experts, cold_lut_count_, built ? ms / 1000. : ms, built ? "s" : "ms",
                     double(cold_lut_mapped_->size) / double(1ull << 30));
        return;
    }
    if (!cold_lut_count_) return;
    cold_lut_reserved_ += kColdLutAlignBytes;
    cold_lut_buf_.reset(new uint8_t[cold_lut_reserved_]);
    uint8_t* next = (uint8_t*)(((uintptr_t)cold_lut_buf_.get() + 63u) & ~uintptr_t(63));
    cold_lut_entries_.resize(count);
    const int requested = cold_lut_count_;
    cold_lut_count_ = 0;
    cold_lut_bytes_ = cold_lut_orig_bytes_ = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe_cache) continue;
        const ColdLutLayer& d = layout.layers[il];
        std::vector<int> experts;
        for (int e = 0; e < n_expert_; ++e)
            if (selected[il * ne + size_t(e)]) experts.push_back(e);
        if (experts.empty()) continue;
        workers_->run((int)experts.size(), [&](int i) {
            const size_t e = size_t(experts[size_t(i)]);
            uint8_t* dst = next + size_t(i) * d.packed();
            if (pack(il, e, dst))
                cold_lut_entries_[il * ne + e] = {dst, dst + d.bytes[0], dst + d.bytes[0] + d.bytes[1],
                                                  d.formats[0], d.formats[1], d.formats[2]};
        });
        next += experts.size() * d.packed();
        const size_t packed = std::count_if(experts.begin(), experts.end(), [&](int e) { return has_cold_lut((int) il, e); });
        cold_lut_count_ += (int) packed;
        cold_lut_bytes_ += packed * d.packed();
        cold_lut_orig_bytes_ += packed * (L.gu2() + L.d_bytes);
        if (!L.exp_owned_mem) expert_runs(L, n_expert_, [&](int e) { return has_cold_lut((int)il, e); }, drop_pages);
    }
    if (cold_lut_count_ < requested)
        std::fprintf(stderr, "strata-poly: cold LUT packing failed for %d experts, using GGUF weights for them\n",
                     requested - cold_lut_count_);
    if (cold_lut_count_ == 0) {
        cold_lut_entries_.clear();
        cold_lut_buf_.reset();
        cold_lut_reserved_ = 0;
    }
    cold_lut_repack_s_ = ms_since(start) / 1000.;
    std::fprintf(stderr, "strata-poly: cold T-MAC LUT (%s, %s): repacked %d cold experts in %.2f s "
                 "(%.2f GiB -> %.2f GiB private LUT heap)\n", mode, isa, cold_lut_count_, cold_lut_repack_s_,
                 cold_lut_orig_gib(), double(cold_lut_reserved_) / double(1ull << 30));
}

bool Engine::has_cold_lut(int il, int e) const {
    if (cold_lut_mapped_)
        return layers_[size_t(il)].moe_cache && cold_lut_mapped_->strides[size_t(il)] && !layers_[size_t(il)].slot[size_t(e)];
    return !cold_lut_entries_.empty() &&
           cold_lut_entries_[(size_t) il * (size_t) n_expert_ + (size_t) e].gate != nullptr;
}

bool Engine::attach_cold_lut(int il, int e, CpuExpert& ce) {
    if (!has_cold_lut(il, e)) return false;
    const size_t x = size_t(il) * size_t(n_expert_) + size_t(e);
    ColdLutEntry c;
    if (cold_lut_mapped_) {
        // Derive the pointer only for a CPU miss. This follows swaps and loans without
        // populating any mapped pages for experts currently in VRAM.
        const ColdLutLayer& d = cold_lut_layers_[size_t(il)];
        const uint8_t* gate = cold_lut_mapped_->expert(size_t(il), size_t(e));
        c = {gate, gate + d.bytes[0], gate + d.bytes[0] + d.bytes[1], d.formats[0], d.formats[1], d.formats[2]};
        cold_lut_touched_[x] = 1;
    } else {
        c = cold_lut_entries_[x];
    }
    ce.tmac_gate = c.gate;
    ce.tmac_up = c.up;
    ce.tmac_down = c.down;
    ce.tmac_gu_fmt = c.gu_fmt;
    ce.tmac_u_fmt = c.u_fmt;
    ce.tmac_d_fmt = c.d_fmt;
    return true;
}

// ---- the pinned mirror
// With every routed expert outside VRAM in RAM (no RAM budget) on an NVIDIA card, those experts get a copy in pinned
// host memory, in a card slot's layout (gate | up | down; a slot's bytes rounded up to 64), made at the end of the
// load.  A read then stages them by one gather on the card a call, which reads them over the bus itself, where the
// copy was the CPU's into a pinned buffer and an upload from there; a swap uploads one with no copy of the CPU's; the
// CPU experts read them there.  The mapping's pages of the routed experts then leave the working set: the RAM the
// process holds for its experts is the mirror, the ones the card does not have.
//
// Qwen3.6 UD-Q3_K_M on lab-pro6000 (GPU2, shared), the card held to its budget by --vram-pool, a prompt of 4,833
// tokens read first and second after the load, two runs each, tokens/s, and the process's RAM after them:
//   card held to   6 GB: 3,629-3,664 / 3,768-3,809 -> 4,324-4,434 / 4,381-4,659, 13.8 -> 13.3 GB
//                8.9 GB: 3,403-3,446 / 3,478-3,486 -> 4,810-5,082 / 4,507-4,678, 12.2 -> 10.3 GB
//                 12 GB: 4,059-4,535 / 4,114-4,293 -> 5,820-5,852 / 5,217-5,499, 10.6 ->  7.1 GB
//                 16 GB: 5,765 / 6,285-6,295 -> 5,785-6,199 / 6,608-7,212, 8.0 -> 2.9 GB
// The answers write as fast as before, and the load takes 1.4-2 s more.  Made on a thread of its own after the
// load, the mirror held the first answer to 91-123 tokens/s where 145-245.
//
// An expert that leaves the card (shrink_cache(), a swap's outgoing one) is copied back into a spare slot, so that it
// needs no read of the file; one that comes onto it gives its slot back.  64 spares, for the swaps; one a wider
// staging buffer takes from the cache goes back to the mapping.  STRATA_POLY_MIRROR=0 makes none; on Windows there is
// none unless STRATA_POLY_MIRROR=1 or --lock-experts.
//
// Options::lock_experts takes the mirror as its copy of the experts outside VRAM: pinned pages are never paged out
// or dropped, and the NVIDIA driver pins them past RLIMIT_MEMLOCK, which is 8 MiB on many Linux desktops and kept
// mlock() of the mapping (lock_outside()) from holding anything there (issue #79).  An expert that leaves the card
// with no spare left is copied into the mirror too, by lock_loop()'s thread, so it comes to stay in RAM as well.
// Where there is no mirror, the mapping's pages are locked as before.
void Engine::build_mirror() {
    mirror_persistent_keep_ = false;
    mirror_mapped_ = false;
    bulk_pin_direct_active_ = false;
    mirror_base_spares_.clear();
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
    return;
#else
#if !defined(STRATA_GPU_SYCL)
    // NemoChonk's CPU and prompt expert paths read the mapped GGUF directly (its opt-in host cache locks those pages
    // with mlock) and never consult mirror_of_.  On CUDA a pinned mirror is a second full copy of the cold experts:
    // 41 GiB of unevictable RAM on a 62 GiB host, which pushed the OS into swap and cut decode to about 1 tok/s.
    // Skip it unless explicitly asked for with STRATA_POLY_MIRROR=1 (HIP and Metal already skip it).
    {
        const MetaValue* ga = gg_->get("general.architecture");
        if (ga && ga->s == "nemochonk" &&
            !strata::poly::env::env_flag_default("STRATA_POLY_MIRROR", false, strata::poly::env::BoolParse::OneFirst))
            return;
    }
#endif
    bool auto_win_persist = false;
#if defined(_WIN32) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__)
    {
        const MirrorEnvMode mirror_mode_pre = parse_mirror_env(strata::poly::env::env_nonempty_str("STRATA_POLY_MIRROR"));
        const bool bulk_pin_env_explicit =
            (strata::poly::env::env_nonempty_str("STRATA_POLY_BULK_PIN_MIRROR") != nullptr) ||
            (bulk_pin_mirror_cap_mib_env() > 0);
        const bool ram_cap_or_pool = (opt_.ram_experts_mib != -1) || pool_ || bounded_pinned_;
        int unified_pre = 0;
        if (cudaDeviceGetAttribute(&unified_pre, cudaDevAttrUnifiedAddressing, device_) != cudaSuccess) {
            (void) cudaGetLastError();
            unified_pre = 0;
        }
        if (unified_pre != 0 && !all_cached() && !split_ && moe_tiles_ && stage_ && n_trade_ >= 1 &&
            !cold_lut_active() && win_direct_enabled()) {
            auto_win_persist = should_auto_win_persistent_mirror(
                cuda_detail::active_cuda_tier_defaults().win_persistent_mirror, mirror_mode_pre,
                bulk_pin_env_explicit, ram_cap_or_pool, outside_bytes_, ram_available(),
                (size_t) host_min_free_bytes_);
        }
    }
#endif
#if !defined(STRATA_GPU_SYCL)
    const auto build_bulk_pin_mirror = [&]() {
        bulk_pin_direct_active_ = false;
        int unified = 0;
        cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device_);
        const bool bounded_pool_ram =
            (opt_.ram_experts_mib >= 0 && (!soft_mmap_ || (ram_experts_cap_asked_ && !bulk_pin_mirror_explicit_env_on())));
        if (!unified || bounded_pool_ram || pool_ || bounded_pinned_ || !moe_tiles_ || !stage_ || all_cached() || split_ ||
            n_trade_ < 1 || cold_lut_active()) {
            const char* why = !unified           ? "no unified addressing"
                              : bounded_pool_ram ? "bounded --ram-experts-mib pool"
                              : pool_            ? "RAM pool active"
                              : bounded_pinned_  ? "bounded pinned RAM active"
                              : !moe_tiles_      ? "no MMQ"
                              : !stage_          ? "no staging buffer"
                              : all_cached()     ? "all experts cached in VRAM"
                              : split_           ? "layer-split active"
                              : n_trade_ < 1     ? "no trade classes"
                                                 : "cold LUT active";
            std::fprintf(stderr, "strata-poly: bulk pinned mirror skipped (%s)\n", why);
            if (opt_.lock_experts && !all_cached() && !bounded_pinned_ && !cold_lut_active())
                std::fprintf(stderr, "strata-poly: --lock-experts: no pinned copy of the experts outside VRAM in this "
                                     "setup, so their pages in the model file are locked\n");
            return;
        }
        const size_t ne = (size_t) n_expert_;
        std::vector<BulkPinLayerInput> inputs;
        std::vector<int> layer_to_input(layers_.size(), -1);
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (L.trade < 0 || L.mxfp8_slots || !L.exp_gate || !L.exp_up || !L.exp_down ||
                L.gu_step < L.gu2() || L.d_bytes == 0)
                continue;
            BulkPinLayerInput in{};
            in.il = il;
            in.gu_step = L.gu_step;
            in.d_bytes = L.d_bytes;
            for (int e = 0; e < n_expert_; ++e)
                if (!L.slot[(size_t) e]) in.cold_experts.push_back(e);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
            if (cuda_detail::active_cuda_tier_defaults().bulk_pin_hot_rank) {
                sort_bulk_pin_cold_experts_by_hotness(in.cold_experts, il, n_expert_, recent_, prior_, use_);
            }
#endif
            layer_to_input[(size_t) il] = (int) inputs.size();
            inputs.push_back(std::move(in));
        }
        {
            const bool lent_on = strata::poly::env::env_flag_default("STRATA_POLY_MIRROR_LENT", true, strata::poly::env::BoolParse::NonZeroFirst);
            size_t lent =
                lent_on
                    ? (prompt_lends_ ? prompt_bytes_ + work_bytes_ : 0) +
                          (stage_wide_ > stage_narrow_ ? stage_wide_ - stage_narrow_ : 0)
                    : 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
            if (lent_on && cuda_detail::active_cuda_tier_defaults().bulk_pin_cuda_agg_loan &&
                cuda_moe_agg_enabled_ && vmm_ && supports_moe_agg() && !all_cached() && !split_ &&
                rows_ > 0 && buf_rows_ > 0 && n_embd_ > 0 && n_used_ > 0 && n_expert_ > 0) {
                const bool agg_wo = (cuda_agg_win_outer_cap_ > 0);
                const int agg_win_rows = agg_wo ? std::max(cuda_agg_win_outer_cap_, rows_) : std::max(kCudaAggMaxWindow, rows_);
                const bool direct_quant = (cuda_agg_ring_stage_ > 0) && cuda_agg_direct_quant_ok();
                const int agg_rr_cap = cuda_agg_tab_rr_cap(rows_ * n_used_, agg_wo, direct_quant);
                const size_t agg_xq_bytes = Mmq::q8_bytes(agg_win_rows, n_embd_);
                const size_t agg_part_floats = (size_t) std::max(streams(), draft_ ? 3 : 1) * (size_t) buf_rows_ * (size_t) n_embd_;
                const int64_t dx_cap = (int64_t) (prompt_lends_ ? prompt_cap_rows_ : rows_) * (int64_t) n_used_;
                const bool need_xn = !direct_quant && agg_wo && ((int64_t) agg_win_rows > dx_cap);
                const size_t agg_loan = bulk_pin_cuda_agg_loan_bytes(
                    cuda_moe_agg_enabled_, all_cached(), split_, cuda_agg_win_outer_cap_, rows_, n_embd_,
                    agg_tail_state_floats(), n_used_, n_expert_, agg_rr_cap, agg_xq_bytes, agg_part_floats,
                    cuda_agg_defer_save_enabled(), (size_t) Mmq::kIdsTail, need_xn, cuda_agg_wup_cache_need_bytes());
                const size_t kv_margin = bulk_pin_kv_growth_margin_bytes(
                    true, cuda_moe_agg_enabled_, all_cached(), split_, (int) opt_.max_context, kv_step_bytes(),
                    cuda_detail::cuda_host_total_ram_bytes(), kv_grow());
                lent = detail::bulk_pin_sat_add(lent, detail::bulk_pin_sat_add(agg_loan, kv_margin));
            }
#endif
            if (lent > 0) {
                struct Low {
                    float recent;
                    int64_t prior;
                    int il, e;
                };
                std::vector<Low> low;
                for (int il = 0; il < (int) layers_.size(); ++il) {
                    if (layer_to_input[(size_t) il] < 0) continue;
                    const Layer& L = layers_[(size_t) il];
                    for (int e = 0; e < n_expert_; ++e) {
                        if (!L.slot[(size_t) e]) continue;
                        const size_t i = (size_t) il * ne + (size_t) e;
                        low.push_back({recent_.empty() ? 0.f : recent_[i],
                                       (prior_.empty() ? 0 : prior_[i]) + use_[i], il, e});
                    }
                }
                std::sort(low.begin(), low.end(), [](const Low& a, const Low& b) {
                    return a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior;
                });
                const size_t need = detail::bulk_pin_sat_add(lent, lent / 4);
                size_t bytes = 0;
                for (const Low& x : low) {
                    if (bytes >= need) break;
                    const Layer& L = layers_[(size_t) x.il];
                    inputs[(size_t) layer_to_input[(size_t) x.il]].lent_experts.push_back(x.e);
                    bytes += L.slot_bytes;
                }
            }
        }
        uint64_t total_ram = 0;
        const uint64_t avail_ram = (uint64_t) ram_available();
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) total_ram = (uint64_t) ms.ullTotalPhys;
#else
        total_ram = strata::platform::total_physical_memory();
#endif
        const bool ple_direct = ple_direct_active();
        const size_t cap_bytes = bulk_pin_mirror_cap_bytes(
            total_ram, avail_ram, ple_direct, host_min_free_bytes_, outside_bytes_, win_direct_enabled());
        const size_t slab_align = std::max<size_t>(4096, page_bytes());
        const BulkPinPlan plan = plan_bulk_pin_mirror(inputs, cap_bytes, 8, slab_align);
        if (plan.total_bytes == 0 || plan.slabs.empty()) {
            std::fprintf(stderr, "strata-poly: bulk pinned mirror skipped (cap %.2f GiB, 0 experts fit)\n",
                         (double) cap_bytes / (double) (size_t(1) << 30));
            return;
        }
        const Clock::time_point t0 = Clock::now();
        std::vector<BulkPinSlab> slabs(plan.slabs.size());
        struct SlabGuard {
            std::vector<BulkPinSlab>& s;
            ~SlabGuard() { free_bulk_pin_slabs(s); }
        } slab_guard{slabs};
        bool alloc_ok = true;
        for (size_t s = 0; s < plan.slabs.size(); ++s) {
            const size_t sz = plan.slabs[s].bytes;
#ifdef _WIN32
            void* p = VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!p) {
                alloc_ok = false;
                break;
            }
            slabs[s] = {static_cast<uint8_t*>(p), sz, false, true};
#else
            void* p = nullptr;
            const size_t aligned_sz = detail::bulk_pin_align_up(sz, slab_align);
            if (posix_memalign(&p, slab_align, aligned_sz) != 0 || !p) {
                alloc_ok = false;
                break;
            }
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
            (void) madvise(p, aligned_sz, MADV_NOHUGEPAGE);
#endif
            slabs[s] = {static_cast<uint8_t*>(p), aligned_sz, false, false};
#endif
        }
        if (!alloc_ok) {
            free_bulk_pin_slabs(slabs);
            std::fprintf(stderr,
                         "strata-poly: bulk pinned mirror: host allocation failed for %.2f GiB across %zu slab(s); "
                         "falling back to staged copy\n",
                         (double) plan.total_bytes / (double) (size_t(1) << 30), plan.slabs.size());
            return;
        }
        bool filled_by_direct_branch = false;
        bool used_direct_bulk = false;
        bool direct_bulk_clean = false;
        DirectReadStats bulk_dir_stats{};
#ifdef _WIN32
        if (is_win_tiered_oversize_bulk_pin(win_tiered_cold_cache_enabled(), ple_direct,
                                            (uint64_t) outside_bytes_, total_ram) &&
            win_direct_enabled()) {
            if (views_.empty()) {
                for (const Shards* sh : {gg_.get(), dg_.get()}) {
                    if (!sh) continue;
                    const auto v = sh->views();
                    for (size_t i = 0; i < v.size(); ++i)
                        if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
                }
            }
            if (!views_.empty()) {
                filled_by_direct_branch = true;
                // 1) Pre-fault all VirtualAlloc slab pages across workers_ before DirectIO scatter.
                const int n_w = workers_ ? std::max(1, workers_->threads()) : 1;
                for (size_t s = 0; s < slabs.size(); ++s) {
                    uint8_t* const base = slabs[s].base;
                    const size_t bytes = slabs[s].bytes;
                    const size_t n_pages = (bytes + 4095) / 4096;
                    if (!base || n_pages == 0) continue;
                    const int n_chunks = (int) std::min<size_t>((size_t) n_w, n_pages);
                    const auto fault_slice = [&](int tid) {
                        volatile uint8_t* const vb = base;
                        const size_t p0 = (n_pages * (size_t) tid) / (size_t) n_chunks;
                        const size_t p1 = (n_pages * (size_t) (tid + 1)) / (size_t) n_chunks;
                        for (size_t pg = p0; pg < p1; ++pg) vb[pg * 4096] = 0;
                    };
                    if (workers_ && n_chunks > 1) workers_->run(n_chunks, fault_slice);
                    else fault_slice(0);
                }
                // 2) Gather per-shard gate/up (fused when contiguous) and down spans; zero-fill gu_pad.
                struct SpanItem {
                    DirectReadSpan span;
                    const uint8_t* src;
                };
                std::vector<std::vector<SpanItem>> per_file(views_.size());
                std::vector<std::pair<uint8_t*, std::pair<const uint8_t*, size_t>>> fallback_copies;
                const auto add_span = [&](uint8_t* dst, const uint8_t* src, size_t len) {
                    if (len == 0) return;
                    for (size_t fi = 0; fi < views_.size(); ++fi) {
                        const uint8_t* const vbase = views_[fi].base;
                        const uint8_t* const vend = vbase + views_[fi].bytes;
                        if (src >= vbase && src <= vend && len <= (size_t) (vend - src)) {
                            per_file[fi].push_back({{(uint64_t) (src - vbase), (uint64_t) len, dst}, src});
                            return;
                        }
                    }
                    fallback_copies.push_back({dst, {src, len}});
                };
                for (const BulkPinLayerPlan& lp : plan.layers) {
                    const Layer& L = layers_[(size_t) lp.il];
                    const bool fused_gu = L.fused_gate_up();
                    for (size_t pos = 0; pos < lp.experts.size(); ++pos) {
                        const size_t e = (size_t) lp.experts[pos];
                        uint8_t* gu_dst = slabs[(size_t) lp.gu_slab].base + lp.gu_off + pos * lp.gu_step;
                        uint8_t* d_dst = slabs[(size_t) lp.d_slab].base + lp.d_off + pos * lp.d_bytes;
                        if (fused_gu) {
                            add_span(gu_dst, L.exp_gate + e * L.gu_stride, L.gu2());
                        } else {
                            add_span(gu_dst, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                            add_span(gu_dst + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                        }
                        if (lp.gu_step > L.gu2()) std::memset(gu_dst + L.gu2(), 0, lp.gu_step - L.gu2());
                        add_span(d_dst, L.exp_down + e * L.d_bytes, L.d_bytes);
                    }
                }
                // 3) Read each shard sequentially via cache-less coalesced DirectIO; fallback cleanly on error.
                bool any_file_failed = false;
                bool all_unbuffered = true;
                for (size_t fi = 0; fi < views_.size(); ++fi) {
                    const auto& items = per_file[fi];
                    if (items.empty()) continue;
                    std::vector<DirectReadSpan> spans;
                    spans.reserve(items.size());
                    for (const SpanItem& it : items) spans.push_back(it.span);
                    DirectIoReader reader;
                    std::string err;
                    DirectReadStats st{};
                    if (reader.open(views_[fi].path, err, /*workers=*/0, /*mapped_elsewhere=*/false,
                                    DirectAccessHint::kSequential) &&
                        reader.read_batch_coalesced(spans.data(), spans.size(), err, &st)) {
                        bulk_dir_stats.total_bytes += st.total_bytes;
                        bulk_dir_stats.direct_bytes += st.direct_bytes;
                        bulk_dir_stats.bounce_bytes += st.bounce_bytes;
                        bulk_dir_stats.fallback_bytes += st.fallback_bytes;
                        bulk_dir_stats.direct_pieces += st.direct_pieces;
                        bulk_dir_stats.bounce_pieces += st.bounce_pieces;
                        all_unbuffered = all_unbuffered && st.unbuffered;
                        used_direct_bulk = true;
                    } else {
                        any_file_failed = true;
                        all_unbuffered = false;
                        for (const SpanItem& it : items)
                            fallback_copies.push_back({it.span.dst, {it.src, (size_t) it.span.length}});
                    }
                }
                bulk_dir_stats.unbuffered = used_direct_bulk && all_unbuffered;
                if (!fallback_copies.empty()) {
                    const auto copy_fb = [&](int idx) {
                        const auto& c = fallback_copies[(size_t) idx];
                        std::memcpy(c.first, c.second.first, c.second.second);
                    };
                    if (workers_) workers_->run((int) fallback_copies.size(), copy_fb);
                    else
                        for (int i = 0; i < (int) fallback_copies.size(); ++i) copy_fb(i);
                }
                direct_bulk_clean = used_direct_bulk && !any_file_failed && fallback_copies.empty() &&
                                    bulk_dir_stats.unbuffered && bulk_dir_stats.fallback_bytes == 0;
            }
        }
#endif
        if (!filled_by_direct_branch) {
            struct FillTask {
                size_t lp_idx;
                size_t pos;
            };
            std::vector<FillTask> tasks;
            tasks.reserve(plan.n_cold_included + plan.n_lent_included);
            for (size_t lp_idx = 0; lp_idx < plan.layers.size(); ++lp_idx) {
                const size_t cnt = plan.layers[lp_idx].experts.size();
                for (size_t pos = 0; pos < cnt; ++pos) tasks.push_back({lp_idx, pos});
            }
            const auto copy_one = [&](int idx) {
                const FillTask& t = tasks[(size_t) idx];
                const BulkPinLayerPlan& lp = plan.layers[t.lp_idx];
                const Layer& L = layers_[(size_t) lp.il];
                const size_t e = (size_t) lp.experts[t.pos];
                uint8_t* gu_dst = slabs[(size_t) lp.gu_slab].base + lp.gu_off + t.pos * lp.gu_step;
                uint8_t* d_dst = slabs[(size_t) lp.d_slab].base + lp.d_off + t.pos * lp.d_bytes;
                std::memcpy(gu_dst, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                std::memcpy(gu_dst + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                if (lp.gu_step > L.gu2()) std::memset(gu_dst + L.gu2(), 0, lp.gu_step - L.gu2());
                std::memcpy(d_dst, L.exp_down + e * L.d_bytes, L.d_bytes);
            };
            if (workers_) workers_->run((int) tasks.size(), copy_one);
            else
                for (int i = 0; i < (int) tasks.size(); ++i) copy_one(i);
        }
        const double fill_ms = ms_since(t0);
        const Clock::time_point t_pin = Clock::now();
        const size_t planned_slabs = slabs.size();
        size_t n_registered = 0;
        const char* fail_msg = nullptr;
        size_t fail_slab = 0;
        size_t fail_bytes = 0;
        bool try_map_slabs = false;
#if !defined(_WIN32) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        {
            int unified_dev = 0;
            if (!cuda_detail::cuda_hw_topo(device_).is_wddm &&
                cudaDeviceGetAttribute(&unified_dev, cudaDevAttrUnifiedAddressing, device_) == cudaSuccess &&
                unified_dev != 0) {
                try_map_slabs = true;
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
        for (size_t s = 0; s < slabs.size(); ++s) {
            cudaError_t err = cudaErrorUnknown;
            bool slab_mapped = false;
            if (try_map_slabs) {
                err = cudaHostRegister(slabs[s].base, slabs[s].bytes,
                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (err == cudaSuccess) {
                    void* dev_p = nullptr;
                    if (cudaHostGetDevicePointer(&dev_p, slabs[s].base, 0) == cudaSuccess && dev_p != nullptr) {
                        slabs[s].dev_base = dev_p;
                        slab_mapped = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                    err = cudaHostRegister(slabs[s].base, slabs[s].bytes, cudaHostRegisterPortable);
                }
            } else {
                err = cudaHostRegister(slabs[s].base, slabs[s].bytes, cudaHostRegisterPortable);
            }
            if (err != cudaSuccess) {
                fail_msg = cudaGetErrorString(err);
                (void) cudaGetLastError();
                fail_slab = s;
                fail_bytes = slabs[s].bytes;
                if (s == 0) {
                    free_bulk_pin_slabs(slabs);
                    std::fprintf(stderr,
                                 "strata-poly: bulk pinned mirror: cudaHostRegister failed on slab %zu (%.2f GiB): %s; "
                                 "falling back to staged copy\n",
                                 s, (double) fail_bytes / (double) (size_t(1) << 30),
                                 fail_msg ? fail_msg : "unknown error");
                    return;
                }
                for (size_t j = s; j < slabs.size(); ++j) free_bulk_pin_slab(slabs[j]);
                slabs.resize(s);
                break;
            }
            slabs[s].registered = true;
            slabs[s].mapped = slab_mapped;
            ++n_registered;
        }
        const double pin_ms = ms_since(t_pin);

        size_t kept_cold = 0, kept_lent = 0, used_slabs = 0, kept_lent_bytes = 0;
        const size_t plan_kept_bytes =
            plan_bulk_pin_keep_prefix(plan, n_registered, kept_cold, kept_lent, &used_slabs, &kept_lent_bytes);
        if (plan_kept_bytes == 0 || (kept_cold + kept_lent) == 0 || used_slabs == 0) {
            free_bulk_pin_slabs(slabs);
            bulk_pin_.clear_metadata();
            bulk_pin_direct_active_ = false;
            std::fprintf(stderr,
                         "strata-poly: bulk pinned mirror: slab %zu (%.2f GiB) cudaHostRegister failed (%s); "
                         "0 layers complete in %zu/%zu slabs; falling back to staged copy\n",
                         fail_slab, (double) fail_bytes / (double) (size_t(1) << 30),
                         fail_msg ? fail_msg : "unknown error", n_registered, planned_slabs);
            return;
        }
        if (used_slabs < slabs.size()) {
            for (size_t j = used_slabs; j < slabs.size(); ++j) free_bulk_pin_slab(slabs[j]);
            slabs.resize(used_slabs);
        }

        size_t kept_bytes = 0;
        for (const BulkPinSlab& sb : slabs) kept_bytes += sb.bytes;

        if (n_registered < planned_slabs) {
            std::fprintf(stderr,
                         "strata-poly: bulk pinned mirror: slab %zu (%.2f GiB) cudaHostRegister failed (%s); "
                         "keeping %zu/%zu slabs (%.2f GiB, %zu experts)\n",
                         fail_slab, (double) fail_bytes / (double) (size_t(1) << 30),
                         fail_msg ? fail_msg : "unknown error", slabs.size(), planned_slabs,
                         (double) kept_bytes / (double) (size_t(1) << 30), kept_cold + kept_lent);
        }

        bulk_pin_.n_layer = (int) layers_.size();
        bulk_pin_.n_expert = n_expert_;
        bulk_pin_.gu_of.assign(layers_.size() * ne, nullptr);
        bulk_pin_.d_of.assign(layers_.size() * ne, nullptr);
        bulk_pin_.dev_gu_of.assign(layers_.size() * ne, nullptr);
        bulk_pin_.dev_d_of.assign(layers_.size() * ne, nullptr);
        bulk_pin_.any_mapped = false;
        for (const BulkPinLayerPlan& lp : plan.layers) {
            if (!bulk_pin_layer_registered(lp, used_slabs)) continue;
            const BulkPinSlab& gu_sb = slabs[(size_t) lp.gu_slab];
            const BulkPinSlab& d_sb = slabs[(size_t) lp.d_slab];
            const bool layer_mapped = gu_sb.mapped && d_sb.mapped &&
                                      gu_sb.dev_base != nullptr && d_sb.dev_base != nullptr;
            for (size_t pos = 0; pos < lp.experts.size(); ++pos) {
                const size_t idx = (size_t) lp.il * ne + (size_t) lp.experts[pos];
                bulk_pin_.gu_of[idx] = gu_sb.base + lp.gu_off + pos * lp.gu_step;
                bulk_pin_.d_of[idx] = d_sb.base + lp.d_off + pos * lp.d_bytes;
                if (layer_mapped) {
                    bulk_pin_.dev_gu_of[idx] =
                        static_cast<const uint8_t*>(gu_sb.dev_base) + lp.gu_off + pos * lp.gu_step;
                    bulk_pin_.dev_d_of[idx] =
                        static_cast<const uint8_t*>(d_sb.dev_base) + lp.d_off + pos * lp.d_bytes;
                    bulk_pin_.any_mapped = true;
                }
            }
        }
        bulk_pin_.slabs = std::move(slabs);
        bulk_pin_.total_bytes = kept_bytes;
        bulk_pin_.lent_bytes = kept_lent_bytes;
        bulk_pin_direct_active_ = direct_bulk_clean && bulk_pin_.total_bytes > 0;
        for (const BulkPinLayerPlan& lp : plan.layers) {
            if (!bulk_pin_layer_registered(lp, used_slabs)) continue;
            const Layer& L = layers_[(size_t) lp.il];
            if (!L.exp_owned_mem) expert_runs(L, n_expert_, [&](int e) { return bulk_pin_.has(lp.il, e); }, drop_pages);
        }
        const size_t n_total = kept_cold + kept_lent;
        if (used_direct_bulk) {
            std::fprintf(stderr,
                         "strata-poly: bulk pinned mirror: %zu experts (%zu cold + %zu lent) in %.2f GiB across %zu "
                         "slab(s) in %.0f ms (direct I/O %s, fill %.0f ms, pin %.0f ms, coalesced_chunks=%llu)\n",
                         n_total, kept_cold, kept_lent,
                         (double) bulk_pin_.total_bytes / (double) (size_t(1) << 30), bulk_pin_.slabs.size(),
                         ms_since(t0), bulk_dir_stats.unbuffered ? "cache-less" : "buffered", fill_ms, pin_ms,
                         (unsigned long long) bulk_dir_stats.direct_pieces);
        } else {
            std::fprintf(stderr,
                         "strata-poly: bulk pinned mirror: %zu experts (%zu cold + %zu lent) in %.2f GiB across %zu "
                         "slab(s) in %.0f ms (fill %.0f ms, pin %.0f ms)\n",
                         n_total, kept_cold, kept_lent,
                         (double) bulk_pin_.total_bytes / (double) (size_t(1) << 30), bulk_pin_.slabs.size(),
                         ms_since(t0), fill_ms, pin_ms);
        }
        init_hybrid_cold_split();
    };
    if (!auto_win_persist && bulk_pin_mirror_enabled()) {
        build_bulk_pin_mirror();
        return;
    }
#endif
    const MirrorEnvMode mirror_mode = parse_mirror_env(strata::poly::env::env_nonempty_str("STRATA_POLY_MIRROR"));
    const bool mirror_explicit_on = mirror_env_explicit_on(mirror_mode);
    const bool mirror_off =
        (mirror_mode == MirrorEnvMode::kOff)
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        || (mirror_mode == MirrorEnvMode::kAuto && !auto_win_persist &&
            cuda_detail::active_cuda_tier_defaults().win_mirror_default == 0)
#endif
        ;
    int unified = 0;   // the card reads host memory at the host's addresses (the gather)
    cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device_);
    if (mirror_off || !unified || opt_.ram_experts_mib != -1 || pool_ || !moe_tiles_ || !stage_ ||
        all_cached() || split_ || n_trade_ < 1 ||
        (cold_lut_active() && !mirror_explicit_on && (cold_lut_mapped_ || !opt_.lock_experts))) {
        if (opt_.lock_experts && !all_cached() && !bounded_pinned_ && !cold_lut_active())
            std::fprintf(stderr, "strata-poly: --lock-experts: no pinned copy of the experts outside VRAM in this setup, "
                                 "so their pages in the model file are locked\n");
        return;
    }
#ifdef _WIN32
    const bool win_direct = should_win_direct_mirror() || (auto_win_persist && win_direct_enabled());
    // On Windows, auto-enable cache-less IOCP pinned mirror when host RAM headroom allows (>= expert_bytes + 2 GiB),
    // with STRATA_POLY_WIN_DIRECT=0 rolling back 100% to mapped files.
    if (!mirror_explicit_on && !auto_win_persist && !opt_.lock_experts && !win_direct) {
        std::fprintf(stderr, "strata-poly: the experts outside VRAM stay in the mapped files: no pinned copy of them on "
                             "Windows (STRATA_POLY_MIRROR=1 or STRATA_POLY_WIN_DIRECT=1 makes one)\n");
        return;
    }
#else
    const bool win_direct = false;
#endif
    const size_t ne = (size_t) n_expert_;
    struct Want {
        int il, e;
    };
    std::vector<std::vector<Want>> want((size_t) n_trade_);
    std::vector<size_t> stride((size_t) n_trade_, 0), cached((size_t) n_trade_, 0), spares((size_t) n_trade_, 0);
    size_t cached_all = 0;
    std::vector<size_t> added((size_t) n_trade_, 0);   // the cached experts given a pinned copy for the prompt (below)
    const size_t slot_align = (win_direct_enabled() && !auto_win_persist) ? size_t(4096) : size_t(64);
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        stride[(size_t) L.trade] = (L.slot_bytes + slot_align - 1) / slot_align * slot_align;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) {
                ++cached[(size_t) L.trade];
                ++cached_all;
            } else {
                want[(size_t) L.trade].push_back({il, e});
            }
        }
    }
    // A prompt takes VRAM from the cache's end for its buffers (lend_prompt()) and for a wider staging buffer
    // (widen_stage()): shrink_cache() sends the cached experts of the least value out, and an expert that leaves with
    // no spare slot to be copied into has no pinned copy.  Every batch of the prompt then stages it from the mapped
    // file, through a host copy, where a mirrored one goes by the card's own copy.  Inkling 2 Mini UD-Q4_K_XL on an
    // 8 GB card: 30 to 41 of the 64 experts of a staging round in each of its last three layers, and three calls of
    // 160 to 300 ms with the card idle (513 MB in the longest).  So those experts get a pinned copy now, as the ones
    // outside VRAM do, ranked as shrink_cache() ranks them; they keep it when they leave, with no copy from the card.
    // The RAM it takes is about the VRAM the prompt takes.  STRATA_POLY_MIRROR_LENT=0 leaves it out.
    struct Low {
        float recent;
        int64_t prior;
        int il, e;
    };
    std::vector<Low> low;
    bool low_built = false;
    const auto ensure_low = [&] {
        if (low_built) return;
        low_built = true;
        low.reserve(cached_all);
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (L.trade < 0) continue;
            for (int e = 0; e < n_expert_; ++e) {
                if (!L.slot[(size_t) e]) continue;
                const size_t i = (size_t) il * (size_t) n_expert_ + (size_t) e;
                low.push_back({recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i], il, e});
            }
        }
        std::sort(low.begin(), low.end(), [](const Low& a, const Low& b) {
            return a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior;
        });
    };
    size_t low_used = 0;
    {
        const bool lent_on = strata::poly::env::env_flag_default("STRATA_POLY_MIRROR_LENT", true, strata::poly::env::BoolParse::NonZeroFirst);
        const size_t lent = lent_on
                                ? (prompt_lends_ ? prompt_bytes_ + work_bytes_ : 0) + (stage_wide_ > stage_narrow_ ? stage_wide_ - stage_narrow_ : 0)
                                : 0;
        if (lent > 0) {
            ensure_low();
            // the cut takes whole pieces of the arena, a little more than the bytes asked
            const size_t need = lent + lent / 4;
            size_t bytes = 0;
            for (const Low& x : low) {
                if (bytes >= need) break;
                const Layer& L = layers_[(size_t) x.il];
                want[(size_t) L.trade].push_back({x.il, x.e});
                ++added[(size_t) L.trade];
                ++low_used;
                bytes += L.slot_bytes;
            }
        }
    }
    size_t total = 0;
    const auto count_total = [&] {
        total = 0;
        for (size_t c = 0; c < (size_t) n_trade_; ++c) {
            if (!stride[c]) continue;
            spares[c] = 1 + (size_t) ((double) kSwapTrades * (cached_all ? (double) cached[c] / (double) cached_all : 1.0));
            total += (want[c].size() + spares[c]) * stride[c];
        }
    };
    count_total();
    const size_t kHeadroom = std::max(size_t(4) << 30, (size_t) host_min_free_bytes_);   // as the RAM budget's (load())
    size_t avail = ram_available();
#ifdef _WIN32
    if (avail && !win_direct) avail -= std::min(avail, cached_file_bytes());   // as the budget counts them (load())
#endif
#ifdef _WIN32
    constexpr bool kPersistIsWindows = true;
#else
    constexpr bool kPersistIsWindows = false;
#endif
#ifdef STRATA_GPU_SYCL
    constexpr bool kPersistIsSycl = true;
#else
    constexpr bool kPersistIsSycl = false;
#endif
    const bool persist_opt_in = mirror_env_wants_persistent(mirror_mode) || auto_win_persist;
    int integrated = 0;
    if ((kPersistIsWindows || persist_opt_in) &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_) != cudaSuccess) {
        (void) cudaGetLastError();
        integrated = 0;
    }
    const bool persist_is_uma = (integrated != 0);
    int tcc = 0;
#if defined(_WIN32) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!persist_is_uma && cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device_) != cudaSuccess) {
        (void) cudaGetLastError();
        tcc = 0;
    }
#endif
    const bool is_win_wddm = kPersistIsWindows && !persist_is_uma && (tcc == 0);
    const size_t pre_pinned_bytes =
        is_win_wddm
            ? estimate_pre_pinned_host_bytes(
                  pinned_host_ranges_, gg_.get(), [&](const char* k) { return meta_in(*gg_, k); },
                  lo_, hi_, n_layer_, n_embd_, draft_, kv_staged_, opt_)
            : 0u;
    const uint64_t wddm_total_ram_bytes =
        is_win_wddm ? strata::platform::total_physical_memory() : 0u;
    const size_t win_mirror_cap = win_wddm_mirror_pinned_cap_bytes(
        wddm_total_ram_bytes, pre_pinned_bytes, is_win_wddm, persist_is_uma, auto_win_persist);
    if ((avail && total + kHeadroom > avail) ||
        win_wddm_mirror_should_drop_lent(total, auto_win_persist, win_mirror_cap)) {   // the copies of the experts that leave for the prompt do not fit: without them, as before
        for (size_t c = 0; c < (size_t) n_trade_; ++c) want[c].resize(want[c].size() - added[c]);
        low_used = 0;
        count_total();
    }
    if (!avail || total + kHeadroom > avail ||
        win_wddm_mirror_exceeds_cap(total, auto_win_persist, win_mirror_cap)) {
#if !defined(STRATA_GPU_SYCL)
        if (auto_win_persist && bulk_pin_mirror_enabled()) {
            const size_t eff_cap = (win_mirror_cap != std::numeric_limits<size_t>::max())
                                       ? win_mirror_cap
                                       : kWinAutoPersistentMaxTotalBytes;
            std::fprintf(stderr,
                         "strata-poly: auto persistent mirror (%.1f GiB vs %.1f GiB avail, %.1f GiB cap) "
                         "cannot fit; falling back to bulk pinned mirror\n",
                         (double) total / (1 << 30), (double) avail / (1 << 30),
                         (double) eff_cap / (1 << 30));
            build_bulk_pin_mirror();
            return;
        }
#endif
        if (win_mirror_cap != std::numeric_limits<size_t>::max() && total > win_mirror_cap) {
            std::fprintf(stderr,
                         "strata-poly: %.1f GiB of RAM available (WDDM pinned mirror cap %.1f GiB, pre-pinned %.2f GiB) "
                         "for a %.1f GiB pinned copy of the experts outside VRAM: "
                         "prompts are staged from the mapped files%s\n",
                         (double) avail / (1 << 30), (double) win_mirror_cap / (1 << 30),
                         (double) pre_pinned_bytes / (1 << 30), (double) total / (1 << 30),
                         opt_.lock_experts ? ", and --lock-experts locks their pages in the model file" : "");
        } else {
            std::fprintf(stderr, "strata-poly: %.1f GiB of RAM available for a %.1f GiB pinned copy of the experts outside VRAM: "
                                 "prompts are staged from the mapped files%s\n",
                         (double) avail / (1 << 30), (double) total / (1 << 30),
                         opt_.lock_experts ? ", and --lock-experts locks their pages in the model file" : "");
        }
        return;
    }
    // Opt-in persistent read-only host mirror + low-prior resident pre-mirror (STRATA_POLY_MIRROR=persistent):
    // Default OFF (0 extra host RAM, 0 extra load time; non-blocking retiring reclaim handles swap retirement).
    // When explicitly requested via STRATA_POLY_MIRROR=persistent and spare host RAM fits above a conservative
    // 6 GiB headroom floor, keep promoted experts' read-only mirrors attached (above the baseline spare watermark)
    // and pre-mirror the lowest-prior resident experts once from the model files so evictions skip swap_st_ D2H.
    const std::vector<size_t> base_spares = spares;
    const size_t base_total = total;
    std::vector<size_t> base_want_sizes((size_t) n_trade_, 0);
    for (size_t c = 0; c < (size_t) n_trade_; ++c) base_want_sizes[c] = want[c].size();
    const size_t kPersistHeadroom = std::max(kPersistentMirrorMinHeadroomBytes, (size_t) host_min_free_bytes_);
    size_t avg_slot_bytes = 0;
    {
        size_t cached_slot_bytes_sum = 0;
        for (size_t c = 0; c < (size_t) n_trade_; ++c) {
            if (stride[c] > 0 && cached[c] > 0) cached_slot_bytes_sum += cached[c] * stride[c];
        }
        if (cached_all > 0 && cached_slot_bytes_sum > 0) {
            avg_slot_bytes = cached_slot_bytes_sum / cached_all;
        } else {
            for (size_t c = 0; c < (size_t) n_trade_; ++c) avg_slot_bytes = std::max(avg_slot_bytes, stride[c]);
        }
    }
    const size_t remaining_cached = cached_all > low_used ? (cached_all - low_used) : 0;
    const size_t raw_persist_budget =
        (avail > total && avail - total > kPersistHeadroom) ? (avail - total - kPersistHeadroom) : 0;
    const size_t persist_budget =
        clamp_win_mirror_persistent_budget(raw_persist_budget, total, auto_win_persist, win_mirror_cap);
    const bool cap_persist_avail = auto_win_persist || (win_mirror_cap != std::numeric_limits<size_t>::max());
    const size_t eff_avail_for_persist =
        cap_persist_avail
            ? (persist_budget > 0
                   ? detail::mirror_policy_sat_add(detail::mirror_policy_sat_add(total, kPersistHeadroom), persist_budget)
                   : 0)
            : avail;
    PersistentMirrorPlan persist_plan = compute_persistent_mirror_plan(
        persist_opt_in, kPersistIsWindows, opt_.lock_experts, eff_avail_for_persist, total, kPersistHeadroom,
        avg_slot_bytes, remaining_cached, kPersistIsSycl, persist_is_uma,
        win_auto_persistent_max_pre_mirror(auto_win_persist));
    size_t persist_pre_added = 0;
    size_t persist_extra_spares = 0;
    if (persist_plan.persistent_keep) {
        size_t persist_bytes = 0;
        if (persist_plan.pre_mirror_resident_count > 0) {
            ensure_low();
            for (size_t idx = low_used;
                 idx < low.size() && persist_pre_added < persist_plan.pre_mirror_resident_count; ++idx) {
                const Low& x = low[idx];
                const Layer& L = layers_[(size_t) x.il];
                const size_t c = (size_t) L.trade;
                if (!stride[c] || persist_bytes + stride[c] > persist_budget) break;
                want[c].push_back({x.il, x.e});
                persist_bytes += stride[c];
                ++persist_pre_added;
            }
        }
        if (persist_plan.extra_spare_count > 0 && cached_all > 0) {
            size_t assigned = 0;
            std::vector<size_t> class_extra((size_t) n_trade_, 0);
            for (size_t c = 0; c < (size_t) n_trade_; ++c) {
                if (!stride[c] || cached[c] == 0) continue;
                const size_t share = (size_t) ((double) persist_plan.extra_spare_count *
                                               ((double) cached[c] / (double) cached_all));
                class_extra[c] = share;
                assigned += share;
            }
            while (assigned < persist_plan.extra_spare_count) {
                size_t best_c = (size_t) n_trade_;
                for (size_t c = 0; c < (size_t) n_trade_; ++c) {
                    if (!stride[c] || cached[c] == 0) continue;
                    if (best_c == (size_t) n_trade_ || cached[c] > cached[best_c]) best_c = c;
                }
                if (best_c == (size_t) n_trade_) break;
                ++class_extra[best_c];
                ++assigned;
            }
            for (size_t c = 0; c < (size_t) n_trade_; ++c) {
                size_t give = class_extra[c];
                while (give > 0 && persist_bytes + stride[c] <= persist_budget) {
                    ++spares[c];
                    persist_bytes += stride[c];
                    ++persist_extra_spares;
                    --give;
                }
            }
        }
        total += persist_bytes;
    }
    // the copies are read from the files (read_file()), through the file cache, or past it under a cgroup's limit:
    // through the mapping every page of them would be faulted in, and on Windows a fault reads a few pages at a
    // time (map_pages())
    if (views_.empty())
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
#ifdef __linux__
    // Under a cgroup's limit the file cache is the container's: the pages the load read from the files stay charged
    // to it beside the copy.  On an RTX 5090 pod held to 90 GiB, GLM 5.3 Flash's load left 54 GiB of them, its
    // 80.9 GiB copy took the container to its limit, and the pod ended the engine with SIGKILL while the copy was
    // made or while the next long prompt was read.  A page still mapped stays in the cache, so the mapping lets
    // them go first; what is read from it later is read again.
    if (pool_uncached_ && !opt_.lock_experts)
        for (const FileView& f : views_) {
            drop_pages(f.base, f.bytes);
            if (const int fd = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
#endif
    const Clock::time_point t0 = Clock::now();
    // The memory is the process's own, its pages placed by the threads that fill it and then pinned
    // (cudaHostRegister()): cudaMallocHost()'s came from the card's NUMA node, and the CPU experts, read there by
    // threads on both of lab-pro6000's nodes, wrote 80-102 tokens/s where 127-149 through the mapping.  Where the
    // card cannot read registered memory at the host's addresses, cudaMallocHost() it is.
    int same = 0;
    cudaDeviceGetAttribute(&same, cudaDevAttrCanUseHostPointerForRegisteredMem, device_);
    // Cache-less depth-32 direct I/O batch load:
    //   - Windows: active whenever STRATA_POLY_WIN_DIRECT != 0 (avoids standby cache double-charge + depth-32 NVMe).
    //   - Linux: active under cgroup memory limit (pool_uncached_) or explicit STRATA_POLY_WIN_DIRECT=1.
#ifdef _WIN32
    const bool use_direct_batch = win_direct_enabled() && !views_.empty();
#else
    const bool use_direct_batch = win_direct_enabled() && (pool_uncached_ || win_direct_env_mode() == 1) && !views_.empty();
#endif
#if defined(_WIN32) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__)
    const bool use_fast_win_slab = auto_win_persist && use_direct_batch;
#else
    const bool use_fast_win_slab = false;
#endif
    // Pieces of at most 256 MiB (or 1.5 GiB big VirtualAlloc slabs on auto_win_persist Windows CUDA).
    const size_t kPiece = use_fast_win_slab ? (size_t(1536) << 20) : (size_t(256) << 20);
    struct Piece {
        size_t c, first, n;   // class c's slots [first, first + n): its experts, then its spares
    };
    std::vector<Piece> pieces;
    std::vector<MirrorPiece> got;
    struct PiecesGuard {
        std::vector<MirrorPiece>& p;
        ~PiecesGuard() { free_pieces(p); }
    } got_guard{got};
    DirectReadStats dir_stats{};
    bool used_direct_io = false;
    double alloc_pin_ms = 0.0;
    double io_ms = 0.0;
    uint64_t d2h_bytes = 0;
    bool had_unmapped_copies = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        pieces.clear();
        for (size_t c = 0; c < want.size(); ++c) {
            if (!stride[c]) continue;
            const size_t all = want[c].size() + spares[c], per = std::max<size_t>(1, kPiece / stride[c]);
            for (size_t i = 0; i < all; i += per) pieces.push_back({c, i, std::min(per, all - i)});
        }
        got.assign(pieces.size(), MirrorPiece{});
        std::atomic<bool> failed{false};
        dir_stats = DirectReadStats{};
        used_direct_io = false;
        alloc_pin_ms = 0.0;
        io_ms = 0.0;
        d2h_bytes = 0;
        had_unmapped_copies = false;
        if (use_direct_batch) {
            // Drop mapped cold-expert pages first so unbuffered reads never double-charge working set / standby cache.
            for (const Layer& L : layers_)
                if (L.moe_cache && !L.exp_owned_mem)
                    expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; }, drop_pages);
#if defined(_WIN32) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__)
            if (use_fast_win_slab) {
                const Clock::time_point t_alloc_pin = Clock::now();
                // 1a) Allocate big VirtualAlloc slabs (6-8 slabs instead of ~46) to avoid CRT heap fragmentation.
                for (size_t k = 0; k < pieces.size(); ++k) {
                    const Piece& p = pieces[k];
                    MirrorPiece m{};
                    m.bytes = p.n * stride[p.c];
                    m.registered = false;
                    m.win_valloc = true;
                    m.base = static_cast<uint8_t*>(
                        VirtualAlloc(nullptr, m.bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
                    if (!m.base) {
                        failed = true;
                        break;
                    }
                    got[k] = m;
                }
                // 1b) Parallel pre-fault every 4 KiB page across workers_ before pinning & coalesced scatter.
                if (!failed.load()) {
                    const int n_w = std::max(1, workers_ ? workers_->threads() : 1);
                    for (size_t k = 0; k < pieces.size(); ++k) {
                        uint8_t* const base = got[k].base;
                        const size_t bytes = got[k].bytes;
                        const size_t n_pages = (bytes + 4095) / 4096;
                        if (n_pages == 0) continue;
                        const int n_chunks = (int) std::min<size_t>((size_t) n_w, n_pages);
                        const auto fault_slice = [&](int tid) {
                            volatile uint8_t* const vb = base;
                            const size_t p0 = (n_pages * (size_t) tid) / (size_t) n_chunks;
                            const size_t p1 = (n_pages * (size_t) (tid + 1)) / (size_t) n_chunks;
                            for (size_t pg = p0; pg < p1; ++pg) vb[pg * 4096] = 0;
                        };
                        if (workers_ && n_chunks > 1) workers_->run(n_chunks, fault_slice);
                        else fault_slice(0);
                    }
                }
                // 1c) Register slabs serially with cudaHostRegisterPortable ONLY (no cudaHostRegisterMapped: fixes W8G-D76).
                if (!failed.load()) {
                    for (size_t k = 0; k < pieces.size(); ++k) {
                        MirrorPiece& m = got[k];
                        if (!m.base) continue;
                        if (cudaHostRegister(m.base, m.bytes, cudaHostRegisterPortable) != cudaSuccess) {
                            (void) cudaGetLastError();
                            failed = true;
                            break;
                        }
                        m.registered = true;
                    }
                }
                alloc_pin_ms = ms_since(t_alloc_pin);
                if (!failed.load()) {
                    // 2) Split want[] into disjoint VRAM D2H items (resident pre-mirror/lent) + NVMe DirectIO spans.
                    struct VramD2hItem {
                        uint8_t* dst;
                        const uint8_t* vram_src;
                        size_t bytes;
                        int il;
                        int e;
                    };
                    struct SpanItem {
                        DirectReadSpan span;
                        const uint8_t* src;
                    };
                    std::vector<VramD2hItem> vram_d2h_items;
                    std::vector<std::vector<SpanItem>> per_file(views_.size());
                    std::vector<std::pair<uint8_t*, std::pair<const uint8_t*, size_t>>> unmapped_copies;
                    const auto add_gguf_parts = [&](uint8_t* to, const Layer& L, size_t e, bool force_unmapped) {
                        const std::pair<uint8_t*, const uint8_t*> parts[3] = {
                            {to, L.exp_gate + e * L.gu_stride},
                            {to + L.gu_bytes, L.exp_up + e * L.u_stride},
                            {to + L.gu2(), L.exp_down + e * L.d_bytes},
                        };
                        const size_t lens[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
                        for (int q = 0; q < 3; ++q) {
                            if (lens[q] == 0) continue;
                            if (!force_unmapped) {
                                size_t fv = views_.size();
                                for (size_t fi = 0; fi < views_.size(); ++fi) {
                                    if (parts[q].second >= views_[fi].base &&
                                        parts[q].second + lens[q] <= views_[fi].base + views_[fi].bytes) {
                                        fv = fi;
                                        break;
                                    }
                                }
                                if (fv < views_.size()) {
                                    per_file[fv].push_back(
                                        {{(uint64_t) (parts[q].second - views_[fv].base), (uint64_t) lens[q],
                                          parts[q].first},
                                         parts[q].second});
                                    continue;
                                }
                            }
                            unmapped_copies.push_back({parts[q].first, {parts[q].second, lens[q]}});
                        }
                    };
                    for (size_t k = 0; k < pieces.size(); ++k) {
                        const Piece& p = pieces[k];
                        for (size_t i = p.first; i < p.first + p.n && i < want[p.c].size(); ++i) {
                            const int il = want[p.c][i].il;
                            const int ei = want[p.c][i].e;
                            const Layer& L = layers_[(size_t) il];
                            const size_t e = (size_t) ei;
                            uint8_t* to = got[k].base + (i - p.first) * stride[p.c];
                            if (swap_st_ && L.slot[e] != nullptr && !L.mxfp8_slots && !L.planar_q6_n8 &&
                                !L.planar_moe_n16 && (L.gu_bytes + L.u_bytes == L.gu2()) &&
                                (L.gu2() + L.d_bytes <= L.slot_bytes)) {
                                vram_d2h_items.push_back({to, L.slot[e], L.gu2() + L.d_bytes, il, ei});
                            } else {
                                add_gguf_parts(to, L, e, false);
                            }
                        }
                    }
                    const Clock::time_point t_io = Clock::now();
                    struct D2hSyncGuard {
                        void* st = nullptr;
                        bool active = false;
                        ~D2hSyncGuard() {
                            if (active && st) {
                                (void) cudaStreamSynchronize(cs(st));
                                (void) cudaGetLastError();
                            }
                        }
                    } d2h_guard{swap_st_, false};
                    // 3) Launch all VRAM D2H copies asynchronously on swap_st_ before starting NVMe DirectIO.
                    if (!vram_d2h_items.empty()) {
                        sync_st("build mirror");
                        for (const VramD2hItem& it : vram_d2h_items) {
                            if (cudaMemcpyAsync(it.dst, it.vram_src, it.bytes, cudaMemcpyDeviceToHost,
                                                cs(swap_st_)) == cudaSuccess) {
                                d2h_guard.active = true;
                                d2h_bytes += it.bytes;
                            } else {
                                (void) cudaGetLastError();
                                add_gguf_parts(it.dst, layers_[(size_t) it.il], (size_t) it.e, true);
                            }
                        }
                    }
                    // 4) Run coalesced 4 MiB cache-less DirectIO + parallel 8T scatter concurrently with VRAM D2H!
                    for (size_t fi = 0; fi < views_.size(); ++fi) {
                        auto& items = per_file[fi];
                        if (items.empty()) continue;
                        std::vector<DirectReadSpan> spans;
                        spans.reserve(items.size());
                        for (const SpanItem& it : items) spans.push_back(it.span);
                        DirectIoReader reader;
                        std::string err;
                        DirectReadStats st{};
                        if (reader.open(views_[fi].path, err, /*workers=*/0, /*mapped_elsewhere=*/false,
                                        DirectAccessHint::kSequential) &&
                            reader.read_batch_coalesced(spans.data(), spans.size(), err, &st)) {
                            dir_stats.total_bytes += st.total_bytes;
                            dir_stats.direct_bytes += st.direct_bytes;
                            dir_stats.bounce_bytes += st.bounce_bytes;
                            dir_stats.fallback_bytes += st.fallback_bytes;
                            dir_stats.direct_pieces += st.direct_pieces;
                            dir_stats.bounce_pieces += st.bounce_pieces;
                            dir_stats.unbuffered = dir_stats.unbuffered || st.unbuffered;
                            used_direct_io = true;
                        } else {
                            for (const SpanItem& it : items)
                                unmapped_copies.push_back({it.span.dst, {it.src, (size_t) it.span.length}});
                        }
                    }
                    if (!unmapped_copies.empty()) {
                        had_unmapped_copies = true;
                        workers_->run((int) unmapped_copies.size(), [&](int idx) {
                            const auto& c = unmapped_copies[(size_t) idx];
                            if (!read_file(c.first, c.second.first, c.second.second, true))
                                std::memcpy(c.first, c.second.first, c.second.second);
                        });
                    }
                    if (d2h_guard.active) {
                        d2h_guard.active = false;
                        if (cudaStreamSynchronize(cs(swap_st_)) != cudaSuccess) {
                            (void) cudaGetLastError();
                            failed = true;
                        }
                    }
                    io_ms = ms_since(t_io);
                }
            } else
#endif
            {
            // 1) Allocate mirror blocks in parallel across workers.
            workers_->run((int) pieces.size(), [&](int k) {
                const Piece& p = pieces[(size_t) k];
                MirrorPiece m{nullptr, p.n * stride[p.c], same != 0, false};
                if (m.registered) m.base = host_alloc(m.bytes);
                else if (cudaMallocHost((void**) &m.base, m.bytes) != cudaSuccess) m.base = nullptr;
                if (!m.base) {
                    failed = true;
                    return;
                }
                got[(size_t) k] = m;
            });
            if (!failed.load()) {
                // 2) Group all cold-expert spans by shard file and sort by offset for sequential depth-32 NVMe I/O.
                struct SpanItem {
                    DirectReadSpan span;
                    const uint8_t* src;
                };
                std::vector<std::vector<SpanItem>> per_file(views_.size());
                std::vector<std::pair<uint8_t*, std::pair<const uint8_t*, size_t>>> unmapped_copies;
                for (size_t k = 0; k < pieces.size(); ++k) {
                    const Piece& p = pieces[k];
                    for (size_t i = p.first; i < p.first + p.n && i < want[p.c].size(); ++i) {
                        const Layer& L = layers_[(size_t) want[p.c][i].il];
                        const size_t e = (size_t) want[p.c][i].e;
                        uint8_t* to = got[k].base + (i - p.first) * stride[p.c];
                        const std::pair<uint8_t*, const uint8_t*> parts[3] = {
                            {to, L.exp_gate + e * L.gu_stride},
                            {to + L.gu_bytes, L.exp_up + e * L.u_stride},
                            {to + L.gu2(), L.exp_down + e * L.d_bytes},
                        };
                        const size_t lens[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
                        for (int q = 0; q < 3; ++q) {
                            if (lens[q] == 0) continue;
                            size_t fv = views_.size();
                            for (size_t fi = 0; fi < views_.size(); ++fi) {
                                if (parts[q].second >= views_[fi].base &&
                                    parts[q].second + lens[q] <= views_[fi].base + views_[fi].bytes) {
                                    fv = fi;
                                    break;
                                }
                            }
                            if (fv < views_.size()) {
                                per_file[fv].push_back({{(uint64_t) (parts[q].second - views_[fv].base), (uint64_t) lens[q],
                                                         parts[q].first},
                                                        parts[q].second});
                            } else {
                                unmapped_copies.push_back({parts[q].first, {parts[q].second, lens[q]}});
                            }
                        }
                    }
                }
                for (size_t fi = 0; fi < views_.size(); ++fi) {
                    auto& items = per_file[fi];
                    if (items.empty()) continue;
                    std::sort(items.begin(), items.end(),
                              [](const SpanItem& a, const SpanItem& b) { return a.span.offset < b.span.offset; });
                    std::vector<DirectReadSpan> spans;
                    spans.reserve(items.size());
                    for (const SpanItem& it : items) spans.push_back(it.span);
                    DirectIoReader reader;
                    std::string err;
                    DirectReadStats st{};
                    if (reader.open(views_[fi].path, err, /*workers=*/0, /*mapped_elsewhere=*/false,
                                    DirectAccessHint::kSequential) &&
                        reader.read_batch(spans.data(), spans.size(), err, &st)) {
                        dir_stats.total_bytes += st.total_bytes;
                        dir_stats.direct_bytes += st.direct_bytes;
                        dir_stats.bounce_bytes += st.bounce_bytes;
                        dir_stats.fallback_bytes += st.fallback_bytes;
                        dir_stats.direct_pieces += st.direct_pieces;
                        dir_stats.bounce_pieces += st.bounce_pieces;
                        dir_stats.unbuffered = dir_stats.unbuffered || st.unbuffered;
                        used_direct_io = true;
                    } else {
                        for (const SpanItem& it : items) unmapped_copies.push_back({it.span.dst, {it.src, (size_t) it.span.length}});
                    }
                }
                if (!unmapped_copies.empty()) {
                    had_unmapped_copies = true;
                    workers_->run((int) unmapped_copies.size(), [&](int idx) {
                        const auto& c = unmapped_copies[(size_t) idx];
                        if (!read_file(c.first, c.second.first, c.second.second, true))
                            std::memcpy(c.first, c.second.first, c.second.second);
                    });
                }
                // 3) Pin all mirror pieces in parallel.
                if (same != 0) {
                    workers_->run((int) pieces.size(), [&](int k) {
                        MirrorPiece& m = got[(size_t) k];
                        if (!m.base) return;
                        if (cudaHostRegister(m.base, m.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) !=
                            cudaSuccess) {
                            cudaGetLastError();
                            host_free(m.base);
                            m.base = nullptr;
                            failed = true;
                        }
                    });
                }
            }
            }
        } else {
            workers_->run((int) pieces.size(), [&](int k) {
                const Piece& p = pieces[(size_t) k];
                MirrorPiece m{nullptr, p.n * stride[p.c], same != 0, false};
                if (m.registered) m.base = host_alloc(m.bytes);
                else if (cudaMallocHost((void**) &m.base, m.bytes) != cudaSuccess) m.base = nullptr;
                if (!m.base) {
                    failed = true;
                    return;
                }
                for (size_t i = p.first; i < p.first + p.n && i < want[p.c].size(); ++i) {
                    const Layer& L = layers_[(size_t) want[p.c][i].il];
                    const size_t e = (size_t) want[p.c][i].e;
                    uint8_t* to = m.base + (i - p.first) * stride[p.c];
                    const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                        if (!read_file(dst, src, n, true)) std::memcpy(dst, src, n);
                    };
                    get(to, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    get(to + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                    get(to + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                // portable: a worker has no card of its own (cudaSetDevice())
                if (m.registered && cudaHostRegister(m.base, m.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) !=
                                        cudaSuccess) {
                    cudaGetLastError();
                    host_free(m.base);
                    failed = true;
                    return;
                }
                got[(size_t) k] = m;
            });
        }
        if (!failed.load()) break;
        (void) cudaGetLastError();
        free_pieces(got);
        (void) cudaGetLastError();  // clear cudaErrorHostMemoryNotRegistered if host_alloc failed before cudaHostRegister
        if (attempt == 0 && persist_plan.persistent_keep && (persist_pre_added > 0 || persist_extra_spares > 0)) {
            std::fprintf(stderr,
                         "strata-poly: persistent mirror pinning failed; retrying base mirror without resident "
                         "pre-mirror/extra spares\n");
            for (size_t c = 0; c < (size_t) n_trade_; ++c) want[c].resize(base_want_sizes[c]);
            spares = base_spares;
            total = base_total;
            persist_plan = PersistentMirrorPlan{};
            persist_pre_added = 0;
            persist_extra_spares = 0;
            continue;
        }
#if !defined(STRATA_GPU_SYCL)
        if (auto_win_persist && bulk_pin_mirror_enabled()) {
            std::fprintf(stderr,
                         "strata-poly: auto persistent mirror pinning failed; falling back to bulk pinned mirror\n");
            build_bulk_pin_mirror();
            return;
        }
#endif
        std::fprintf(stderr, "strata-poly: no pinned copy of the experts outside VRAM: no memory for it%s\n",
                     opt_.lock_experts ? ", so --lock-experts locks their pages in the model file" : "");
        return;
    }
    std::vector<uint8_t*> table(layers_.size() * ne, nullptr);
    std::vector<std::vector<uint8_t*>> spare((size_t) n_trade_);
    size_t n = 0;
    for (size_t k = 0; k < pieces.size(); ++k) {
        const Piece& p = pieces[k];
        for (size_t i = p.first; i < p.first + p.n; ++i) {
            uint8_t* s = got[k].base + (i - p.first) * stride[p.c];
            if (i < want[p.c].size()) {
                table[(size_t) want[p.c][i].il * ne + (size_t) want[p.c][i].e] = s;
                ++n;
            } else {
                spare[p.c].push_back(s);
            }
        }
    }
    // the mapping's pages of every routed expert leave the working set: the mirror has the ones outside VRAM
    for (const Layer& L : layers_) {
        if (!L.moe_cache || L.exp_owned_mem) continue;
        if (use_fast_win_slab && used_direct_io && !had_unmapped_copies) {
            expert_runs(L, n_expert_, [&](int e) { return L.slot[(size_t) e] != nullptr; }, drop_pages);
        } else {
            expert_bytes(L, 0, n_expert_, drop_pages);
        }
    }
    drain_retiring_mirrors();
    mirror_blocks_ = std::move(got);
    got.clear();
    mirror_of_ = std::move(table);
    mirror_spare_ = std::move(spare);
    mirror_base_spares_ = base_spares;
    mirror_stride_ = std::move(stride);
    mirror_registered_ = (same != 0) || use_fast_win_slab;
    mirror_mapped_ = !use_fast_win_slab;
    mirror_persistent_keep_ = persist_plan.persistent_keep;
    win_direct_mirror_ = win_direct && used_direct_io;
    if (used_direct_io) {
        if (use_fast_win_slab) {
            std::fprintf(stderr,
                         "strata-poly: the %zu experts outside VRAM in %.1f GiB of pinned memory in %.1f s "
                         "(direct I/O %s, alloc_pin=%.0f ms, io=%.0f ms, d2h=%.1f MiB, coalesced_chunks=%llu, "
                         "bounce=%.1f MiB)\n",
                         n, (double) total / (1 << 30), ms_since(t0) / 1000.0,
                         dir_stats.unbuffered ? "cache-less" : "buffered", alloc_pin_ms, io_ms,
                         (double) d2h_bytes / (1 << 20), (unsigned long long) dir_stats.direct_pieces,
                         (double) dir_stats.bounce_bytes / (1 << 20));
        } else {
            std::fprintf(stderr,
                         "strata-poly: the %zu experts outside VRAM in %.1f GiB of pinned memory in %.1f s "
                         "(direct I/O %s, direct=%.1f MiB, bounce=%.1f MiB)\n",
                         n, (double) total / (1 << 30), ms_since(t0) / 1000.0,
                         dir_stats.unbuffered ? "cache-less" : "buffered", (double) dir_stats.direct_bytes / (1 << 20),
                         (double) dir_stats.bounce_bytes / (1 << 20));
        }
    } else {
        std::fprintf(stderr, "strata-poly: the %zu experts outside VRAM in %.1f GiB of pinned memory in %.1f s\n", n,
                     (double) total / (1 << 30), ms_since(t0) / 1000.0);
    }
    if (mirror_persistent_keep_) {
        std::fprintf(stderr, "strata-poly: persistent mirror: +%zu resident pre-mirrored, +%zu spares\n",
                     persist_pre_added, persist_extra_spares);
    }
    if (opt_.lock_experts) {
        std::fprintf(stderr, "strata-poly: --lock-experts: copied the %zu experts outside VRAM into %.1f GiB of RAM and "
                             "locked all of it: pinned for the card, which the system does not page out%s; one that "
                             "leaves VRAM later is copied in too, from the model file, between requests\n",
                     n, (double) total / (1 << 30), memlock_note().c_str());
        lock_asked_.assign(layers_.size() * ne, 0);
        lock_thread_ = std::thread([this] { lock_loop(); });
    }

    // card_far_: an answer's few tokens route on the card as with every expert cached, and the card copies the
    // picks it lacks from the mirror itself: a layer does not wait for the host, and a window is one recording.  The
    // staging buffer holds a call's picks.  Its answers are the ones every expert in VRAM gives.
    //
    // A token routed on the card copies what the cache lacks of its picks over the bus; routed on the host, it costs
    // each MoE layer a round trip: the router's scores to the host, the card waiting for the host's launches.  Both
    // are measured here, the copy as far_pull() makes it, the round trip as moe_router() and moe() make it, and the
    // way that takes less a token is the one taken.  The bytes are the profile's: each layer's picks times the share
    // of its picks the cache lacks.  With no profile, nothing to say what an answer misses: on the host.  On a 24 GB RTX 4090 D's
    // RTX 4090 D (PCIe 4.0 x8: 12.6 GB/s, round trips of 11-12 us) Qwen3.6 UD-Q3_K_M goes to the host with 95% and
    // 97% of the profile's picks cached, where the card wrote 10-25% slower, and to the card with 99%, where it wrote
    // as fast or faster.  STRATA_POLY_CARD_FAR=1 takes the card, any other value the host.
    ahead_stride_ = (slot_max_ + 4095) / 4096 * 4096;
    if (!mirror_mapped_) {
        card_far_ = false;
    } else {
        double far_bytes = 0;   // a token's, by the profile
        int moe_layers = 0, il_moe = -1;
        size_t bytes = 0;       // a far_pull() of the measure's: the largest slot's
        for (int il = 0; il < n_layer_; ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe_cache) continue;
            ++moe_layers;
            if (il_moe < 0) il_moe = il;
            bytes = std::max(bytes, (L.gu2() + L.d_bytes + 15) / 16 * 16);
            double all = 0, lacks = 0;
            for (int e = 0; e < n_expert_; ++e) {
                const double u = prior_.empty() ? 0.0 : (double) prior_[(size_t) il * n_expert_ + e];
                all += u;
                if (!L.slot[(size_t) e]) lacks += u;
            }
            if (all > 0) far_bytes += n_used_ * lacks / all * (double) (L.gu2() + L.d_bytes);
        }
        // the copy's picks: experts of the mirror of that size, each once, so that no copy reads what one before it read
        constexpr int kPicks = 4;   // a call's misses, as a layer of an answer has them
        std::vector<FarFetch> fetch;
        const int fcap = far_rows();
        for (int il = 0; il < n_layer_ && (int) fetch.size() < fcap; ++il) {
            const Layer& L = layers_[(size_t) il];
            for (int e = 0; L.moe_cache && (L.gu2() + L.d_bytes + 15) / 16 * 16 == bytes && e < n_expert_ &&
                            (int) fetch.size() < fcap; ++e)
                if (const uint8_t* m = !L.slot[(size_t) e] ? mirror(il, e) : nullptr)
                    fetch.push_back({m, stage_ + (fetch.size() % kPicks) * ahead_stride_});
        }
        const char* cf = strata::poly::env::env_str("STRATA_POLY_CARD_FAR");
        const bool fits = d_far_ && opt_.batch == 0 && (size_t) fcap * ahead_stride_ <= stage_narrow_;
        const int groups = (int) fetch.size() / kPicks;
#if defined(STRATA_GPU_SYCL)
        // far_plan/far_pull are unported stubs on SYCL: skip the startup far_pull probe so partial VRAM caches
        // stay on the host-routed path instead of exiting with status 3.
        const bool probe_far = false;
#else
        const bool probe_far = fits && !cf && !prior_.empty() && groups >= 2;
#endif
        if (probe_far) {
            // each group of kPicks timed on its own, after one that wakes the bus; the median
            h2d(d_fetch_, fetch.data(), fetch.size() * sizeof(fetch[0]));
            h2d(d_nfetch_, &kPicks, sizeof(int));
            sync_st("far copy");
            std::vector<cudaEvent_t> ev((size_t) groups);
            for (cudaEvent_t& e : ev) ck(cudaEventCreate(&e), "cudaEventCreate");
            far_pull(d_fetch_, d_nfetch_, kPicks, bytes, st_);
            ck(cudaEventRecord(ev[0], cs(st_)), "far copy");
            for (int g = 1; g < groups; ++g) {
                far_pull(d_fetch_ + (size_t) g * kPicks, d_nfetch_, kPicks, bytes, st_);
                ck(cudaEventRecord(ev[(size_t) g], cs(st_)), "far copy");
            }
            ck(cudaEventSynchronize(ev.back()), "far copy");
            std::vector<float> copy;
            for (int g = 1; g < groups; ++g) {
                float ms = 0.f;
                ck(cudaEventElapsedTime(&ms, ev[(size_t) g - 1], ev[(size_t) g]), "far copy");
                copy.push_back(ms);
            }
            std::sort(copy.begin(), copy.end());
            const float copy_ms = copy[copy.size() / 2];
            // the round trip: the router's copy to the host, the host waiting for it, routing the token, and on to the
            // next launch
            ck(cudaMemsetAsync(rl_, 0, (size_t) n_expert_ * sizeof(float), cs(st_)), "round trip");
            std::vector<float> tmp(2 * (size_t) n_expert_);
            int ids[kMaxUsed];
            float w[kMaxUsed];
            std::vector<double> trip;
            for (int k = 0; k < 36; ++k) {
                const Clock::time_point t0 = Clock::now();
                copy2(rl_, h_rl_, n_expert_, xn_, h_x_, n_embd_, st_);
                ck(cudaEventRecord(ev[0], cs(st_)), "round trip");
                ck(cudaEventSynchronize(ev[0]), "round trip");
                route(il_moe, h_rl_, -1, ids, w, tmp.data());
                if (k >= 4) trip.push_back(ms_since(t0));
            }
            for (cudaEvent_t e : ev) cudaEventDestroy(e);
            std::sort(trip.begin(), trip.end());
            const double gbs = copy_ms > 0.f ? (double) kPicks * (double) bytes / copy_ms / 1e6 : 0.0;
            const double far_ms = gbs > 0 ? far_bytes / gbs / 1e6 : 0.0, host_ms = moe_layers * trip[trip.size() / 2];
            card_far_ = gbs > 0 && far_ms < host_ms;
            std::fprintf(stderr, "strata-poly: a token's experts the card lacks: %.1f MiB by the profile, %.2f ms at "
                                 "%.1f GB/s; routed on the host, %d round trips of %.0f us, %.2f ms: routed on the %s\n",
                         far_bytes / (1 << 20), far_ms, gbs, moe_layers, 1000.0 * trip[trip.size() / 2], host_ms,
                         card_far_ ? "card" : "host");
        } else {
#if defined(STRATA_GPU_SYCL)
            (void) fits;
            (void) groups;
            card_far_ = false;
            if (cf && cf[0] == '1')
                std::fprintf(stderr, "strata-poly: SYCL: STRATA_POLY_CARD_FAR=1 ignored (far_plan/far_pull unported)\n");
#else
            card_far_ = fits && cf && cf[0] == '1';
#endif
            if (card_far_)
                std::fprintf(stderr, "strata-poly: experts the card lacks: copied by the card from the mirror "
                                     "(STRATA_POLY_CARD_FAR=1)\n");
        }
    }

    // vram_ahead(): one sequence's answer (step() mixes the staging buffer with other sequences' prompt reads).
    // Whether an upload has arrived decides where an expert is computed, so a cache asked to stay as it is
    // (--expert-swaps 0, the regression tests' way to get the same answer twice) gets none.  STRATA_POLY_AHEAD=0
    // turns it off.
    const char* ahead = strata::poly::env::env_str("STRATA_POLY_AHEAD");
#ifdef _WIN32
    // On Windows WDDM, vram_ahead()'s per-layer cross-stream H2D + event syncs and loss of fuse_sh_gate()
    // measured ~15-20% slower on AR decode and ~6% slower on DFlash2 than keeping the pinned mirror for
    // prompt staging + cache swaps alone; require explicit STRATA_POLY_AHEAD=1 when WIN_DIRECT enables the mirror.
    const bool win_skip_ahead = win_direct_mirror_ && !(ahead && ahead[0] == '1');
#else
    const bool win_skip_ahead = false;
#endif
    ahead_slots_ = std::min<int>(Ahead::kSlots, (int) (stage_narrow_ / ahead_stride_ / (kAheadGroups + 1)));
    if ((ahead && ahead[0] == '0') || win_skip_ahead || opt_.batch > 0 || opt_.expert_swaps <= 0 || card_far_ ||
        !up_ || !ahead_dev_ || ahead_slots_ < 4) {
        ahead_slots_ = 0;
        return;
    }
    for (Ahead& g : ahead_) {
        for (void** e : {&g.up, &g.read}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        for (void*& e : g.arrived) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            e = ev;
        }
    }
    prefetch_k_ = kAheadGuesses;   // moe_router() scores the next layer's router
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
void Engine::init_hybrid_cold_split() {
    hybrid_cold_ready_ = false;
    hybrid_cold_pre_rung_ = false;
    hybrid_cold_pre_rung_stage_ = 0;
    hybrid_cold_captured_bytes_ = 0;
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!cuda_hybrid_cold_enabled()) return;
    if (all_cached() || split_ || ecard_ || opt_.dump || !h_bell_ || !stage_ || !d_tab_ || !d_nfetch_ ||
        !zero_slot_ || n_expert_ <= 0 || n_layer_ <= 0 || slot_max_ == 0 || !workers_) {
        return;
    }
    // Restrict hybrid cold split strictly to immutable bulk-pinned slabs (never mutable mirror_of_
    // buffers, and never concurrent with vram_ahead() uploads to stage_).
    if (!bulk_pin_.any_mapped || ahead_slots_ != 0) return;

    hybrid_cold_stride_ = (slot_max_ + 4095u) / 4096u * 4096u;
    if (hybrid_cold_stride_ == 0 || stage_bytes_ < hybrid_cold_stride_) return;

    const size_t table_n = static_cast<size_t>(n_layer_) * static_cast<size_t>(n_expert_);
    if (!d_hybrid_gu_) d_hybrid_gu_ = (void**) dmalloc(table_n * sizeof(void*), "hybrid cold gu table");
    if (!d_hybrid_d_) d_hybrid_d_ = (void**) dmalloc(table_n * sizeof(void*), "hybrid cold d table");
    if (!d_hybrid_fetch_) {
        d_hybrid_fetch_ = (HybridColdFetch*) dmalloc(
            static_cast<size_t>(kHybridColdMaxStage) * sizeof(HybridColdFetch), "hybrid cold fetch");
    }

    h_hybrid_gu_.assign(table_n, nullptr);
    h_hybrid_d_.assign(table_n, nullptr);
    size_t n_mapped_cold = 0;
    size_t n_total_cold = 0;
    size_t bytes_sum = 0;
    size_t bytes_cnt = 0;
    struct ColdProbeItem {
        int il;
        int e;
    };
    std::vector<ColdProbeItem> probe_items;
    probe_items.reserve(96);
    int probe_gu_type = -1, probe_u_type = -1, probe_d_type = -1;
    size_t probe_gu2 = 0, probe_d_bytes = 0;

    for (int il = 0; il < n_layer_; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe_cache || L.mxfp8_slots) continue;
        const size_t eb = L.gu2() + L.d_bytes;
        if (eb == 0 || eb > hybrid_cold_stride_) continue;
        bytes_sum += eb;
        ++bytes_cnt;
        int taken_this_layer = 0;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
            const void* gu_p = bulk_pin_.dev_gu(il, e);
            const void* d_p = bulk_pin_.dev_d(il, e);
            h_hybrid_gu_[idx] = gu_p;
            h_hybrid_d_[idx] = d_p;
            if (!L.slot[(size_t) e]) {
                ++n_total_cold;
                if (gu_p && d_p) {
                    ++n_mapped_cold;
                    // Sample earliest slabs first (evicted from CPU L3 by later slab copies),
                    // matching identical quant types and byte sizes for both GPU pull and CPU probes.
                    if (probe_items.size() < 96u && taken_this_layer < 6) {
                        if (probe_gu_type < 0) {
                            probe_gu_type = (int) L.gu_type;
                            probe_u_type = (int) L.u_type;
                            probe_d_type = (int) L.d_type;
                            probe_gu2 = L.gu2();
                            probe_d_bytes = L.d_bytes;
                        }
                        if ((int) L.gu_type == probe_gu_type && (int) L.u_type == probe_u_type &&
                            (int) L.d_type == probe_d_type && L.gu2() == probe_gu2 && L.d_bytes == probe_d_bytes) {
                            probe_items.push_back({il, e});
                            ++taken_this_layer;
                        }
                    }
                }
            }
        }
    }
    if (n_mapped_cold == 0 || bytes_cnt == 0) return;

    h2d(d_hybrid_gu_, h_hybrid_gu_.data(), table_n * sizeof(void*));
    h2d(d_hybrid_d_, h_hybrid_d_.data(), table_n * sizeof(void*));
    sync_st("hybrid cold tables");

    if (h2d_gbps_ <= 0.0) h2d_gbps_ = probe_h2d_gbps();
    const size_t avg_expert_bytes = bytes_sum / bytes_cnt;

    if (!hc_st_) {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) hc_st_ = s;
        else (void) cudaGetLastError();
    }
    if (!ev_hc_fork_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ev_hc_fork_ = ev;
        else (void) cudaGetLastError();
    }
    if (!ev_hc_join_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ev_hc_join_ = ev;
        else (void) cudaGetLastError();
    }

    size_t safe_stage = stage_bytes_;
    if (stage_narrow_ > 0) safe_stage = std::min(safe_stage, stage_narrow_);
    if (stage_lend_decode_ && stage_decode_floor_ > 0) safe_stage = std::min(safe_stage, stage_decode_floor_);

    // 1. Direct GPU hardware timing of hybrid_far_pull_kernel (< 1 ms, immune to host CPU load).
    double measured_pull_us = 0.0;
    const int probe_slots =
        static_cast<int>(std::min<size_t>({safe_stage / hybrid_cold_stride_, probe_items.size(), size_t(4)}));
    if (probe_slots >= 1 && hc_st_ && probe_gu2 > 0 && probe_d_bytes > 0) {
        std::vector<HybridColdFetch> h_pf((size_t) probe_slots);
        int valid_pf = 0;
        for (int i = 0; i < probe_slots; ++i) {
            const ColdProbeItem& it = probe_items[(size_t) i];
            const size_t idx = (size_t) it.il * (size_t) n_expert_ + (size_t) it.e;
            if (!h_hybrid_gu_[idx] || !h_hybrid_d_[idx]) continue;
            h_pf[(size_t) valid_pf].gu_src = h_hybrid_gu_[idx];
            h_pf[(size_t) valid_pf].d_src = h_hybrid_d_[idx];
            h_pf[(size_t) valid_pf].dst = stage_ + (size_t) valid_pf * hybrid_cold_stride_;
            ++valid_pf;
        }
        if (valid_pf >= 1) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                if (cudaMemcpyAsync(d_hybrid_fetch_, h_pf.data(), (size_t) valid_pf * sizeof(HybridColdFetch),
                                    cudaMemcpyHostToDevice, cs(hc_st_)) == cudaSuccess &&
                    cudaMemcpyAsync(d_nfetch_, &valid_pf, sizeof(int), cudaMemcpyHostToDevice, cs(hc_st_)) ==
                        cudaSuccess) {
                    hybrid_far_pull(d_hybrid_fetch_, d_nfetch_, valid_pf, probe_gu2, probe_d_bytes, hc_st_);
                    std::vector<double> pull_samples;
                    for (int rep = 0; rep < 5; ++rep) {
                        if (cudaEventRecord(ev0, cs(hc_st_)) != cudaSuccess) break;
                        hybrid_far_pull(d_hybrid_fetch_, d_nfetch_, valid_pf, probe_gu2, probe_d_bytes, hc_st_);
                        if (cudaEventRecord(ev1, cs(hc_st_)) != cudaSuccess) break;
                        if (cudaEventSynchronize(ev1) != cudaSuccess) break;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) {
                            pull_samples.push_back((double(ms) * 1000.0) / double(valid_pf));
                        }
                    }
                    if (!pull_samples.empty()) {
                        std::sort(pull_samples.begin(), pull_samples.end());
                        measured_pull_us = pull_samples[pull_samples.size() / 2];
                    }
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            int zero_nf = 0;
            (void) cudaMemcpyAsync(d_nfetch_, &zero_nf, sizeof(int), cudaMemcpyHostToDevice, cs(hc_st_));
            (void) cudaStreamSynchronize(cs(hc_st_));
        }
    }

    // 2. Interleaved cold-DRAM CPU micro-probe (< 15 ms): stream distinct cold experts across early
    // slabs in interleaved (1x1, 4x1, 1x4) triplets so all three shapes experience identical host
    // CPU load and never reuse L3-cached weights during timed iterations.
    double t_1x1_us = 200.0;
    double t_1x4_us = 320.0;
    double t_4x1_us = 760.0;
    if (!probe_items.empty() && n_embd_ > 0 && n_ff_exp_ > 0) {
        std::vector<float> px((size_t) 4 * (size_t) n_embd_, 0.05f);
        std::vector<float> pout((size_t) 4 * (size_t) n_embd_, 0.0f);
        auto make_cpu_job = [&](const ColdProbeItem& it, int row) -> CpuExpert {
            const Layer& PL = layers_[(size_t) it.il];
            const size_t eu = static_cast<size_t>(it.e);
            const float gs = PL.h_s_gate.empty() ? 1.f : PL.h_s_gate[eu];
            const float us = PL.h_s_up.empty() ? 1.f : PL.h_s_up[eu];
            if (const uint8_t* bg = bulk_pin_gu(it.il, it.e))
                return {bg, bg + PL.gu_bytes, bulk_pin_d(it.il, it.e), 0.25f, row, gs, us};
            return {PL.exp_gate + eu * PL.gu_stride, PL.exp_up + eu * PL.u_stride,
                    PL.exp_down + eu * PL.d_bytes, 0.25f, row, gs, us};
        };
        auto run_one = [&](const Layer& PL, int il_ref, CpuExpert* jobs, int n_jobs, int rows) -> double {
            const Clock::time_point ts = Clock::now();
            cpu_experts(*workers_, jobs, n_jobs, rows, (int) PL.gu_type, (int) PL.u_type, (int) PL.d_type,
                        n_embd_, n_ff_exp_, px.data(), clamp_exp_[(size_t) il_ref], gelu_, pout.data(),
                        nullptr, nullptr, nullptr, situ_beta_, situ_lb_);
            return ms_since(ts) * 1000.0;
        };
        auto median_of = [](std::vector<double>& v, double fallback) -> double {
            if (v.empty()) return fallback;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };

        // Warm up workers on item 0 (discarded).
        {
            CpuExpert wj[1] = {make_cpu_job(probe_items[0], 0)};
            (void) run_one(layers_[(size_t) probe_items[0].il], probe_items[0].il, wj, 1, 1);
        }
        size_t cursor = std::min<size_t>(1, probe_items.size() - 1);

        std::vector<double> u1x1, u4x1, u1x4;
        for (int round = 0; round < 7 && cursor < probe_items.size(); ++round) {
            // 1 expert x 1 tok
            {
                const ColdProbeItem& it = probe_items[cursor++];
                CpuExpert j[1] = {make_cpu_job(it, 0)};
                u1x1.push_back(run_one(layers_[(size_t) it.il], it.il, j, 1, 1));
            }
            // 4 distinct experts x 1 tok
            if (cursor + 4u <= probe_items.size()) {
                const ColdProbeItem& it0 = probe_items[cursor];
                CpuExpert j[4] = {make_cpu_job(probe_items[cursor], 0), make_cpu_job(probe_items[cursor + 1u], 0),
                                  make_cpu_job(probe_items[cursor + 2u], 0), make_cpu_job(probe_items[cursor + 3u], 0)};
                u4x1.push_back(run_one(layers_[(size_t) it0.il], it0.il, j, 4, 1));
                cursor += 4u;
            }
            // 1 distinct expert x 4 tok
            if (cursor < probe_items.size()) {
                const ColdProbeItem& it = probe_items[cursor++];
                CpuExpert j[4] = {make_cpu_job(it, 0), make_cpu_job(it, 1),
                                  make_cpu_job(it, 2), make_cpu_job(it, 3)};
                u1x4.push_back(run_one(layers_[(size_t) it.il], it.il, j, 4, 4));
            }
        }
        t_1x1_us = median_of(u1x1, 200.0);
        t_4x1_us = median_of(u4x1, t_1x1_us * 3.6);
        t_1x4_us = median_of(u1x4, t_1x1_us * 1.45);
    }

    hybrid_cold_cost_ =
        build_hybrid_cold_cost_model(h2d_gbps_, avg_expert_bytes, t_1x1_us, t_1x4_us, t_4x1_us, measured_pull_us);
    if (hybrid_cold_cost_.gpu_pcie_us == 0u) return;

    hybrid_cold_ready_ = true;
    const int eff_max = (int) std::min<size_t>(safe_stage / hybrid_cold_stride_, (size_t) kHybridColdMaxStage);
    std::fprintf(stderr,
                 "strata-poly: hybrid cold split ready: %zu/%zu mapped cold experts (bulk-pin), PCIe=%.1f GB/s "
                 "(pull=%u us/exp), CPU=(fixed=%u us, exp=%u us, tok=%u us), max_stage=%d\n",
                 n_mapped_cold, n_total_cold, h2d_gbps_,
                 hybrid_cold_cost_.gpu_pcie_us, hybrid_cold_cost_.cpu_fixed_us,
                 hybrid_cold_cost_.cpu_exp_us, hybrid_cold_cost_.cpu_tok_us, eff_max);
#endif
}

void Engine::sync_hybrid_cold_stream() noexcept {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (hc_st_) (void) cudaStreamSynchronize(cs(hc_st_));
#endif
}

void Engine::reset_hybrid_cold_pre_rung() noexcept {
    hybrid_cold_pre_rung_ = false;
    hybrid_cold_pre_rung_stage_ = 0;
}

void Engine::on_hybrid_cold_stage_shrink() {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    sync_hybrid_cold_stream();
    invalidate_card_moe_graphs();
    if (hybrid_cold_captured_bytes_ > 0 && stage_bytes_ < hybrid_cold_captured_bytes_) {
        ++rec_call_;
        (void) drop_recordings();
        trim_step_graphs(0, true);
        hybrid_cold_captured_bytes_ = 0;
    }
#else
    invalidate_card_moe_graphs();
#endif
}

int Engine::hybrid_cold_max_stage(const Layer& L, int n, bool defer_active) const noexcept {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!hybrid_cold_ready_ || !cuda_hybrid_cold_enabled()) return 0;
    if (!bulk_pin_.any_mapped || ahead_slots_ != 0) return 0;
    if (!bell_ || defer_active || ecard_ || split_ || all_cached() || opt_.dump) return 0;
    if (L.mxfp8_slots || !stage_ || hybrid_cold_stride_ == 0) return 0;
    if (!d_hybrid_gu_ || !d_hybrid_d_ || !d_hybrid_fetch_ || !d_tab_ || !d_nfetch_ || !zero_slot_) return 0;
    if (n < 1 || n * n_used_ > kBellJobs) return 0;
    if (bell_chunk_rows_ > 0 && n > bell_chunk_rows_ && h_bell2_ && d_bell_seq2_) return 0;
    if (L.gu2() + L.d_bytes > hybrid_cold_stride_) return 0;
    size_t safe_stage = stage_bytes_;
    if (stage_narrow_ > 0) safe_stage = std::min(safe_stage, stage_narrow_);
    if (stage_lend_decode_ && stage_decode_floor_ > 0) safe_stage = std::min(safe_stage, stage_decode_floor_);
    const size_t avail_slots = safe_stage / hybrid_cold_stride_;
    if (avail_slots == 0) return 0;
    const int cap = static_cast<int>(std::min<size_t>(avail_slots, static_cast<size_t>(kHybridColdMaxStage)));
    return std::min(cap, n * n_used_);
#else
    (void) L;
    (void) n;
    (void) defer_active;
    return 0;
#endif
}

bool Engine::hybrid_cold_pre_ring(Layer& L, int il, int n, bool defer_active, const void* const* table,
                                  int skip_from, const float* esc_dev) {
    hybrid_cold_pre_rung_ = false;
    hybrid_cold_pre_rung_stage_ = 0;
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int hc_stage = hybrid_cold_max_stage(L, n, defer_active);
    if (hc_stage <= 0) return false;
    if (recording_) {
        const size_t used_bytes = static_cast<size_t>(hc_stage) * hybrid_cold_stride_;
        if (used_bytes > hybrid_cold_captured_bytes_) hybrid_cold_captured_bytes_ = used_bytes;
    }
    staged_il_ = -1;
    ring_il_ = -1;
    if (!recording_) {
        drop_ring_next();
    } else {
        ring_next_il_ = -1;
        next_up_il_ = -1;
    }
    hybrid_bell_plan_and_ring(table, d_hybrid_gu_ + (size_t) il * (size_t) n_expert_,
                              d_hybrid_d_ + (size_t) il * (size_t) n_expert_, zero_slot_, d_ids_, d_wts_,
                              n_expert_, n_used_, skip_from, il, xn_, h_x_, n_embd_, n, stage_,
                              hybrid_cold_stride_, hc_stage, d_tab_, d_hybrid_fetch_, d_nfetch_, h_bell_,
                              d_bell_seq_, hybrid_cold_cost_, st_, opt_.tail_renorm, esc_dev);
    if (hc_st_ && ev_hc_fork_ && ev_hc_join_) {
        // Fork-join 3-way overlap (100% CUDA-Graph capturable): hybrid_far_pull on hc_st_
        // runs concurrently with moe_shared() on st_ and cpu_experts() on host.
        ck(cudaEventRecord((cudaEvent_t) ev_hc_fork_, cs(st_)), "hybrid cold fork");
        ck(cudaStreamWaitEvent(cs(hc_st_), (cudaEvent_t) ev_hc_fork_, 0), "hybrid cold wait fork");
        hybrid_far_pull(d_hybrid_fetch_, d_nfetch_, hc_stage, L.gu2(), L.d_bytes, hc_st_);
        ck(cudaEventRecord((cudaEvent_t) ev_hc_join_, cs(hc_st_)), "hybrid cold join rec");
        hybrid_cold_pre_rung_stage_ = -hc_stage;  // negative sentinel: already pulled on hc_st_
    } else {
        hybrid_cold_pre_rung_stage_ = hc_stage;
    }
    hybrid_cold_pre_rung_ = true;
    return true;
#else
    (void) L; (void) il; (void) n; (void) defer_active; (void) table; (void) skip_from; (void) esc_dev;
    return false;
#endif
}

bool Engine::hybrid_cold_consume_or_ring(Layer& L, int il, int n, bool defer_active, bool pre_rung, int rr,
                                         const void* const*& table) {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    int hc_stage = 0;
    if (pre_rung) {
        if (hybrid_cold_pre_rung_) {
            hc_stage = hybrid_cold_pre_rung_stage_;
            hybrid_cold_pre_rung_ = false;
            hybrid_cold_pre_rung_stage_ = 0;
        }
    } else {
        hybrid_cold_pre_rung_ = false;
        hybrid_cold_pre_rung_stage_ = 0;
        hc_stage = hybrid_cold_max_stage(L, n, defer_active);
        if (hc_stage > 0) {
            if (recording_) {
                const size_t used_bytes = static_cast<size_t>(hc_stage) * hybrid_cold_stride_;
                if (used_bytes > hybrid_cold_captured_bytes_) hybrid_cold_captured_bytes_ = used_bytes;
            }
            record_card_moe_picks(il, n, rr);
            const int skip_from = opt_.tail_skip > 0 ? opt_.tail_skip : n_used_;
            const float* esc_dev = opt_.tail_renorm ? expert_route_scale_dev(il) : nullptr;
            staged_il_ = -1;
            ring_il_ = -1;
            if (!recording_) {
                drop_ring_next();
            } else {
                ring_next_il_ = -1;
                next_up_il_ = -1;
            }
            hybrid_bell_plan_and_ring(table, d_hybrid_gu_ + (size_t) il * (size_t) n_expert_,
                                      d_hybrid_d_ + (size_t) il * (size_t) n_expert_, zero_slot_, d_ids_, d_wts_,
                                      n_expert_, n_used_, skip_from, il, xn_, h_x_, n_embd_, n, stage_,
                                      hybrid_cold_stride_, hc_stage, d_tab_, d_hybrid_fetch_, d_nfetch_, h_bell_,
                                      d_bell_seq_, hybrid_cold_cost_, st_, opt_.tail_renorm, esc_dev);
            if (!recording_ || direct_) bell_pending_ = true;
        }
    }
    if (hc_stage < 0) {
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_hc_join_, 0), "hybrid cold join");
        table = d_tab_;
        return true;
    }
    if (hc_stage > 0) {
        hybrid_far_pull(d_hybrid_fetch_, d_nfetch_, hc_stage, L.gu2(), L.d_bytes, st_);
        table = d_tab_;
        return true;
    }
    return false;
#else
    (void) L; (void) il; (void) n; (void) defer_active; (void) pre_rung; (void) rr; (void) table;
    return false;
#endif
}
#endif

DraftPrefillScale Engine::compute_engine_draft_prefill_scale() const noexcept {
    if (!draft_ || n_expert_ <= 0 || n_layer_ < 0 || (size_t) n_layer_ >= layers_.size()) return {};
    if (layers_[(size_t) n_layer_].trade < 0) return {};
    const size_t ne = (size_t) n_expert_;
    DraftPrefillInputs in{};
    in.has_prior = !prior_.empty();
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        if (il < n_layer_) {
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = (size_t) il * ne + (size_t) e;
                if (i < prior_.size()) in.trunk_prior_sum += (double) prior_[i];
                if (i < use_.size()) in.trunk_use_sum += (double) use_[i];
                if (i < recent_.size()) in.trunk_recent_sum += (double) recent_[i];
                if (i < prompt_use_.size()) in.trunk_prompt_use_sum += (double) prompt_use_[i];
                ++in.trunk_count;
            }
        } else if (il == n_layer_) {
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = (size_t) il * ne + (size_t) e;
                if (i < prior_.size()) in.draft_prior_sum += (double) prior_[i];
                if (i < use_.size()) in.draft_use_sum += (double) use_[i];
                if (i < recent_.size()) in.draft_recent_sum += (double) recent_[i];
                ++in.draft_count;
            }
        }
    }
    return compute_draft_prefill_scale(in);
}

bool Engine::defer_gpu_window_picks(int n) const noexcept {
#if !defined(STRATA_GPU_METAL)
    // Single-pass architectures (reads_by_layer() == true) visit each layer at most once per
    // window(), so one slice per layer in d_win_ids_ is exact. Multi-pass looped-core models
    // (reads_by_layer() == false) revisit layers across passes and would overwrite earlier passes'
    // slices; keep direct count_picks() for those.
    const int cap = std::min(win_ids_max_rows_, kWinKeepMaxRows);
    return windowed_ && !in_halves_ && !block_pass_ && !keep_replaying_ && reads_by_layer() &&
           d_win_ids_ != nullptr && n > 0 && n <= cap;
#else
    (void) n;
    return false;
#endif
}

void Engine::reset_win_deferred_picks() {
    h_win_picks_.clear();
#if !defined(STRATA_GPU_METAL)
    if (win_deferred_gpu_) {
        win_deferred_gpu_ = false;
        if (d_win_ids_ && win_ids_bytes_ > 0 && st_) {
            ck(cudaMemsetAsync(d_win_ids_, 0xFF, win_ids_bytes_, cs(st_)), "window picks");
        }
    }
#else
    win_deferred_gpu_ = false;
#endif
}

void Engine::record_host_moe_pick(int il, int row, size_t e) {
    if (block_pass_ || keep_replaying_) return;
    if (windowed_ && !in_halves_) {
        if (h_win_picks_.capacity() == 0)
            h_win_picks_.reserve((size_t) std::max(1, n_moe_) * (size_t) kWinKeepMaxRows *
                                 (size_t) std::max(1, n_used_));
        h_win_picks_.push_back({il, row, (int32_t) e});
    } else {
        ++use_[(size_t) il * n_expert_ + e];
        if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
    }
}

void Engine::record_card_moe_picks(int il, int n, int rr) {
#if !defined(STRATA_GPU_METAL)
    if (block_pass_ || keep_replaying_) return;
    if (defer_gpu_window_picks(n)) {
        record_window_picks(d_ids_, rr, d_win_ids_ + (size_t) il * win_ids_stride_, st_);
        if (!recording_) win_deferred_gpu_ = true;
    } else {
        count_picks(d_ids_, rr, n_expert_, d_use_ + (size_t) il * n_expert_, st_);
    }
#else
    (void) il;
    (void) n;
    (void) rr;
#endif
}

bool Engine::flush_win_deferred_picks(int n, const PolyCommitPath* path) {
    const WinKeepRows kr = build_win_keep_rows(n, win_tree_verify_, path ? path->idx : nullptr);
    bool did_gpu_flush = false;
#if !defined(STRATA_GPU_METAL)
    if (win_deferred_gpu_) {
        win_deferred_gpu_ = false;
        if (d_win_ids_ && d_use_ && win_ids_max_rows_ > 0 && n_used_ > 0 && n_expert_ > 0) {
            count_window_picks_accepted(d_win_ids_, (int) layers_.size(), win_ids_max_rows_, n_used_, n_expert_, kr,
                                        d_use_, st_);
            if (!all_cached() || card_far_) bell_counts_ = true;
            did_gpu_flush = true;
        }
    }
#endif
    bool did_host_flush = false;
    if (!h_win_picks_.empty()) {
        const size_t ne = (size_t) n_expert_;
        for (const WinHostPick& p : h_win_picks_) {
            if (!win_keep_contains_row(kr, p.row)) continue;
            if (p.il < 0 || (size_t) p.il >= layers_.size() || p.e < 0 || p.e >= n_expert_) continue;
            const size_t idx = (size_t) p.il * ne + (size_t) p.e;
            if (idx < use_.size()) ++use_[idx];
            if (n_swap_ > 0 && idx < recent_.size()) recent_[idx] += 1.f;
        }
        h_win_picks_.clear();
        did_host_flush = true;
    }
    return did_gpu_flush || did_host_flush;
}

uint8_t* Engine::mirror_take(int il) {
    const int c = layers_[(size_t) il].trade;
    if (mirror_spare_.empty() || c < 0 || (size_t) c >= mirror_spare_.size()) return nullptr;
#if !defined(STRATA_GPU_METAL)
    if (mirror_spare_[(size_t) c].empty() && !mirror_retiring_.empty()) {
        reclaim_retiring_mirrors(c);
    }
#endif
    if (mirror_spare_[(size_t) c].empty()) return nullptr;
    uint8_t* s = mirror_spare_[(size_t) c].back();
    mirror_spare_[(size_t) c].pop_back();
    return s;
}

size_t Engine::count_retiring_for_trade(int c) const noexcept {
    if (c < 0) return 0;
    size_t n = 0;
    for (const RetiringMirror& r : mirror_retiring_) {
        if (r.trade == c && r.ptr != nullptr) ++n;
    }
    return n;
}

bool Engine::should_keep_mirror_persistent(int c, size_t pending_returns) const noexcept {
    if (!mirror_persistent_keep_ || c < 0) return false;
    const size_t uc = (size_t) c;
    if (uc >= mirror_spare_.size() || uc >= mirror_base_spares_.size()) return false;
    const size_t spares_avail = mirror_spare_[uc].size() + count_retiring_for_trade(c) + pending_returns;
    return should_keep_persistent_mirror_for_trade(mirror_persistent_keep_, spares_avail, mirror_base_spares_[uc]);
}

void* Engine::acquire_retire_event() {
#if defined(STRATA_GPU_METAL)
    return nullptr;
#else
    if (!mirror_retire_ev_pool_.empty()) {
        void* ev = mirror_retire_ev_pool_.back();
        mirror_retire_ev_pool_.pop_back();
        return ev;
    }
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "the expert cache");
    return ev;
#endif
}

void Engine::release_retire_event(void*& ev) noexcept {
    if (!ev) return;
    void* const e = ev;
    ev = nullptr;
    try {
        mirror_retire_ev_pool_.push_back(e);
    } catch (...) {
#if !defined(STRATA_GPU_METAL)
        (void) cudaEventDestroy((cudaEvent_t) e);
        (void) cudaGetLastError();
#endif
    }
}

void Engine::mirror_give_async(int il, int e) {
#if defined(STRATA_GPU_METAL)
    mirror_give(il, e);
#else
    // #1066: never query/record st_ events or recycle a pinned mirror buffer while st_ is capturing.
    if (st_is_capturing()) return;
    if (mirror_of_.empty()) return;
    uint8_t*& m = mirror_of_[(size_t) il * (size_t) n_expert_ + (size_t) e];
    const int c = layers_[(size_t) il].trade;
    if (!m || c < 0) {
        m = nullptr;
        return;
    }
    uint8_t* const ptr = m;
    m = nullptr;
    RetiringMirror r{};
    r.trade = c;
    r.ptr = ptr;
    const auto record_if_busy = [&](void* stream, void*& ev_out, bool& wait_out) {
        if (!stream) return;
        const cudaError_t q = cudaStreamQuery(cs(stream));
        if (q == cudaSuccess) return;
        if (q != cudaErrorNotReady) ck(q, "the expert cache");
        void* ev = acquire_retire_event();
        const cudaError_t rec = cudaEventRecord((cudaEvent_t) ev, cs(stream));
        if (rec != cudaSuccess) {
            release_retire_event(ev);
            ck(rec, "the expert cache");
        }
        ev_out = ev;
        wait_out = true;
    };
    try {
        record_if_busy(st_, r.ev_st, r.wait_st);
        record_if_busy(up_, r.ev_up, r.wait_up);
        record_if_busy(swap_st_, r.ev_swap, r.wait_swap);
        if (!r.wait_st && !r.wait_up && !r.wait_swap) {
            if ((size_t) c < mirror_spare_.size()) mirror_spare_[(size_t) c].push_back(ptr);
            return;
        }
        mirror_retiring_.push_back(r);
    } catch (...) {
        release_retire_event(r.ev_st);
        release_retire_event(r.ev_up);
        release_retire_event(r.ev_swap);
        m = ptr;
        throw;
    }
#endif
}

void Engine::reclaim_retiring_mirrors(int block_for_trade) {
#if defined(STRATA_GPU_METAL)
    (void) block_for_trade;
#else
    if (mirror_retiring_.empty()) return;
    // #1066: never query or synchronize st_ events while st_ is actively capturing.
    if (st_is_capturing()) return;
    // Pass 1 (non-blocking): poll active events and return completed mirrors to mirror_spare_.
    size_t write = 0;
    for (size_t i = 0; i < mirror_retiring_.size(); ++i) {
        RetiringMirror& r = mirror_retiring_[i];
        const auto poll = [&](void*& ev, bool& wait) {
            if (!wait) return;
            const cudaError_t q = cudaEventQuery((cudaEvent_t) ev);
            if (q == cudaSuccess) {
                wait = false;
                release_retire_event(ev);
            } else if (q != cudaErrorNotReady) {
                ck(q, "the expert cache");
            }
        };
        poll(r.ev_st, r.wait_st);
        poll(r.ev_up, r.wait_up);
        poll(r.ev_swap, r.wait_swap);
        if (!r.wait_st && !r.wait_up && !r.wait_swap) {
            uint8_t* const ptr = r.ptr;
            const int trade = r.trade;
            r = RetiringMirror{};
            if (ptr && trade >= 0 && (size_t) trade < mirror_spare_.size()) {
                mirror_spare_[(size_t) trade].push_back(ptr);
            }
        } else {
            if (write != i) {
                mirror_retiring_[write] = r;
                r = RetiringMirror{};
            }
            ++write;
        }
    }
    mirror_retiring_.resize(write);

    // Pass 2 (targeted blocking fallback): only if block_for_trade >= 0 and its spare stack is still empty.
    if (block_for_trade < 0 || (size_t) block_for_trade >= mirror_spare_.size() ||
        !mirror_spare_[(size_t) block_for_trade].empty()) {
        return;
    }
    for (size_t i = 0; i < mirror_retiring_.size(); ++i) {
        if (mirror_retiring_[i].trade != block_for_trade) continue;
        RetiringMirror r = mirror_retiring_[i];
        mirror_retiring_.erase(mirror_retiring_.begin() + (std::ptrdiff_t) i);
        const auto sync_ev = [&](void*& ev, bool& wait) {
            if (!wait) return;
            const cudaError_t err = cudaEventSynchronize((cudaEvent_t) ev);
            wait = false;
            release_retire_event(ev);
            if (err != cudaSuccess) ck(err, "the expert cache");
        };
        try {
            sync_ev(r.ev_st, r.wait_st);
            sync_ev(r.ev_up, r.wait_up);
            sync_ev(r.ev_swap, r.wait_swap);
        } catch (...) {
            release_retire_event(r.ev_st);
            release_retire_event(r.ev_up);
            release_retire_event(r.ev_swap);
            throw;
        }
        if (r.ptr) mirror_spare_[(size_t) block_for_trade].push_back(r.ptr);
        return;
    }
#endif
}

void Engine::drain_retiring_mirrors() noexcept {
#if !defined(STRATA_GPU_METAL)
    for (RetiringMirror& r : mirror_retiring_) {
        if (r.wait_st && r.ev_st) (void) cudaEventSynchronize((cudaEvent_t) r.ev_st);
        if (r.wait_up && r.ev_up) (void) cudaEventSynchronize((cudaEvent_t) r.ev_up);
        if (r.wait_swap && r.ev_swap) (void) cudaEventSynchronize((cudaEvent_t) r.ev_swap);
        release_retire_event(r.ev_st);
        release_retire_event(r.ev_up);
        release_retire_event(r.ev_swap);
        if (r.ptr && r.trade >= 0 && (size_t) r.trade < mirror_spare_.size()) {
            try {
                mirror_spare_[(size_t) r.trade].push_back(r.ptr);
            } catch (...) {
            }
        }
    }
    mirror_retiring_.clear();
    (void) cudaGetLastError();
#endif
}


void Engine::start_async_ranker() {
    if (shutting_down_) return;   // teardown: a ranker started here would be destroyed with its worker still running
    if (!async_swap_ || async_rank_ || n_swap_ == 0) return;
    auto ar = std::make_unique<AsyncRank>();
    AsyncRank* const p = ar.get();
    p->worker = std::thread([this, p] {
        lower_background_thread_priority();
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(p->mu);
        for (;;) {
            p->cv.wait(lk, [&] { return p->quit || p->req_seq != seen; });
            if (p->quit) return;
            const uint64_t my_seq = p->req_seq;
            p->work_slots = p->pending_slots;
            p->work_written[0] = p->pending_written[0];
            p->work_written[1] = p->pending_written[1];
            p->work_n_free = p->pending_n_free;
            p->work_n_trade = p->pending_n_trade;
            p->work_direct_bulk = p->pending_direct_bulk;
            p->work_recent_in.swap(p->pending_recent_in);
            p->work_resident.swap(p->pending_resident);
            p->work_coming.swap(p->pending_coming);
            p->work_trade.swap(p->pending_trade);
            seen = my_seq;
            lk.unlock();

            const int slots = p->work_slots;
            const int written[2] = {p->work_written[0], p->work_written[1]};
            const int n_free = p->work_n_free;
            const int n_trade = p->work_n_trade;
            const bool work_direct_bulk = p->work_direct_bulk;

            const auto rank_slot = [&](int slot) {
                const float keep = std::exp2(-(float) written[slot] / (float) swap_half());
                auto& rec = p->work_done_recent[slot];
                rec.resize(p->work_recent_in.size());
                for (size_t i = 0; i < rec.size(); ++i) rec[i] = p->work_recent_in[i] * keep;
                const SwapRankThresholds thr = resolve_swap_rank_thresholds(kSwapMin, keep, work_direct_bulk);
                auto& out = p->work_result[slot];
                out.clear();
                if (n_free <= 0 || n_trade <= 0) return;
                const size_t ne = (size_t) n_expert_;
                auto& sc = p->worker_scratch;
                sc.cand.resize((size_t) n_trade);
                sc.vict.resize((size_t) n_trade);
                sc.once.resize((size_t) n_trade);
                for (int c = 0; c < n_trade; ++c) {
                    sc.cand[(size_t) c].clear();
                    sc.vict[(size_t) c].clear();
                    sc.once[(size_t) c].clear();
                }
                const auto more = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
                    if (a.recent != b.recent) return a.recent > b.recent;
                    if (a.prior != b.prior) return a.prior > b.prior;
                    return a.il != b.il ? a.il < b.il : a.e < b.e;
                };
                const auto less = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
                    if (a.recent != b.recent) return a.recent < b.recent;
                    if (a.prior != b.prior) return a.prior < b.prior;
                    return a.il != b.il ? a.il < b.il : a.e < b.e;
                };
                const auto sort_prefix = [](std::vector<AsyncRank::PickEntry>& v, size_t n, auto cmp) {
                    if (n == 0 || v.empty()) return;
                    const size_t k = std::min(n, v.size());
                    const auto mid = v.begin() + (ptrdiff_t) k;
                    if (mid != v.end()) std::nth_element(v.begin(), mid, v.end(), cmp);
                    std::sort(v.begin(), mid, cmp);
                };
                const int n_layers = (int) p->work_trade.size();
                const float eff_draft_boost = effective_draft_cache_boost();
                for (int il = 0; il < n_layers; ++il) {
                    const int c = p->work_trade[(size_t) il];
                    if (c < 0 || c >= n_trade) continue;
                    const float draft_boost = (draft_ && il == n_layer_) ? eff_draft_boost : 1.0f;
                    auto& vc = sc.vict[(size_t) c];
                    auto& cc = sc.cand[(size_t) c];
                    auto& oc = sc.once[(size_t) c];
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t i = (size_t) il * ne + (size_t) e;
                        const float r = draft_boost > 1.0f ? rec[i] * draft_boost : rec[i];
                        const int64_t pr = prior_.empty() ? 0 : prior_[i];
                        if (p->work_resident[i]) {
                            vc.push_back({il, e, r, pr});
                        } else if (!p->work_coming[i]) {
                            if (r >= thr.swap_min) cc.push_back({il, e, r, pr});
                            else if (r >= thr.once_min) oc.push_back({il, e, r, pr});
                        }
                    }
                }
                const size_t cap = (size_t) n_free;
                for (int c = 0; c < n_trade; ++c) {
                    auto& cc = sc.cand[(size_t) c];
                    auto& vc = sc.vict[(size_t) c];
                    auto& oc = sc.once[(size_t) c];
                    const size_t pairs = std::min({cc.size(), vc.size(), cap});
                    const size_t vneed = oc.empty() ? pairs : std::min(vc.size(), cap);
                    sort_prefix(cc, pairs, more);
                    sort_prefix(vc, vneed, less);
                }
                sc.trade_at.assign((size_t) n_trade, 0);
                sc.vict_at.assign((size_t) n_trade, 0);
                for (int rem = n_free; rem > 0; --rem) {
                    int best = -1;
                    float gain = 0.f;
                    for (int c = 0; c < n_trade; ++c) {
                        const size_t ci = sc.trade_at[(size_t) c];
                        const size_t vi = sc.vict_at[(size_t) c];
                        if (ci >= sc.cand[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
                        const auto& in = sc.cand[(size_t) c][ci];
                        const auto& victim = sc.vict[(size_t) c][vi];
                        if (in.recent < 2.f * victim.recent + thr.swap_min) continue;
                        const float g = in.recent - victim.recent;
                        if (best < 0 || g > gain) {
                            best = c;
                            gain = g;
                        }
                    }
                    if (best < 0) break;
                    const auto& in = sc.cand[(size_t) best][sc.trade_at[(size_t) best]++];
                    const auto& victim = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
                    out.push_back({in.il, in.e, victim.il, victim.e, in.recent - victim.recent});
                }
                constexpr size_t kOnceCap = 16;
                if (out.size() < cap) {
                    const size_t once_room = std::min(cap - out.size(), kOnceCap);
                    sc.once_at.assign((size_t) n_trade, 0);
                    for (int c = 0; c < n_trade; ++c) {
                        auto& oc = sc.once[(size_t) c];
                        if (!oc.empty()) sort_prefix(oc, std::min(oc.size(), once_room), more);
                    }
                    for (size_t k = 0; k < once_room; ++k) {
                        int best = -1;
                        float gain = 0.f;
                        for (int c = 0; c < n_trade; ++c) {
                            const size_t oi = sc.once_at[(size_t) c];
                            const size_t vi = sc.vict_at[(size_t) c];
                            if (oi >= sc.once[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
                            const auto& in = sc.once[(size_t) c][oi];
                            const auto& victim = sc.vict[(size_t) c][vi];
                            if (!(victim.recent < 0.5f) || in.recent < victim.recent + 1.0f) continue;
                            const float g = in.recent - victim.recent;
                            if (best < 0 || g > gain) {
                                best = c;
                                gain = g;
                            }
                        }
                        if (best < 0) break;
                        const auto& in = sc.once[(size_t) best][sc.once_at[(size_t) best]++];
                        const auto& victim = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
                        out.push_back({in.il, in.e, victim.il, victim.e, in.recent - victim.recent});
                    }
                }
            };
            bool aborted = false;
            for (int slot = 0; slot < slots && slot < 2; ++slot) {
                if (p->latest_req_seq.load(std::memory_order_acquire) != my_seq) {
                    aborted = true;
                    break;
                }
                rank_slot(slot);
            }

            lk.lock();
            if (p->quit) return;
            if (!aborted && p->req_seq == my_seq) {
                p->done_slots = p->work_slots;
                p->done_written[0] = p->work_written[0];
                p->done_written[1] = p->work_written[1];
                p->done_n_free = p->work_n_free;
                p->done_n_trade = p->work_n_trade;
                p->done_direct_bulk = p->work_direct_bulk;
                p->done_resident.swap(p->work_resident);
                p->done_coming.swap(p->work_coming);
                for (int slot = 0; slot < p->work_slots && slot < 2; ++slot) {
                    p->done_recent[slot].swap(p->work_done_recent[slot]);
                    p->done_result[slot].swap(p->work_result[slot]);
                }
                p->done_seq = my_seq;
                p->done_cv.notify_all();
            }
        }
    });
    async_rank_ = std::move(ar);
}

void Engine::stop_async_ranker() {
    if (!async_rank_) return;
    async_rank_.reset();   // ~AsyncRank sets quit and joins the worker
    if (async_rank_hits_ + async_rank_misses_ > 0) {
        std::fprintf(stderr, "strata-poly: async swap ranker: %lld hits, %lld misses\n",
                     (long long) async_rank_hits_, (long long) async_rank_misses_);
    }
}

void Engine::rank_swaps_fast(const std::vector<float>& recent, const std::vector<uint8_t>& resident,
                             const std::vector<uint8_t>& coming, int n_free, std::vector<SwapPair>& out, float keep) {
    out.clear();
    if (n_free <= 0 || n_trade_ <= 0) return;
    const size_t ne = (size_t) n_expert_;
    AsyncRank::Scratch local_sc;
    AsyncRank::Scratch& sc = async_rank_ ? async_rank_->main_scratch : local_sc;
    sc.cand.resize((size_t) n_trade_);
    sc.vict.resize((size_t) n_trade_);
    sc.once.resize((size_t) n_trade_);
    for (int c = 0; c < n_trade_; ++c) {
        sc.cand[(size_t) c].clear();
        sc.vict[(size_t) c].clear();
        sc.once[(size_t) c].clear();
    }
    const auto more = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
        if (a.recent != b.recent) return a.recent > b.recent;
        if (a.prior != b.prior) return a.prior > b.prior;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    };
    const auto less = [](const AsyncRank::PickEntry& a, const AsyncRank::PickEntry& b) {
        if (a.recent != b.recent) return a.recent < b.recent;
        if (a.prior != b.prior) return a.prior < b.prior;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    };
    const auto sort_prefix = [](std::vector<AsyncRank::PickEntry>& v, size_t n, auto cmp) {
        if (n == 0 || v.empty()) return;
        const size_t k = std::min(n, v.size());
        const auto mid = v.begin() + (ptrdiff_t) k;
        if (mid != v.end()) std::nth_element(v.begin(), mid, v.end(), cmp);
        std::sort(v.begin(), mid, cmp);
    };
    const float eff_draft_boost = effective_draft_cache_boost();
    const bool direct_bulk_swap_active =
        should_use_direct_swap(direct_bulk_swap_enabled(), !bulk_pin_empty(), mirror_persistent_keep_);
    const SwapRankThresholds thr = resolve_swap_rank_thresholds(kSwapMin, keep, direct_bulk_swap_active);
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0 || L.trade >= n_trade_) continue;
        const float draft_boost = (draft_ && il == n_layer_) ? eff_draft_boost : 1.0f;
        auto& vc = sc.vict[(size_t) L.trade];
        auto& cc = sc.cand[(size_t) L.trade];
        auto& oc = sc.once[(size_t) L.trade];
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * ne + (size_t) e;
            const float r = draft_boost > 1.0f ? recent[i] * draft_boost : recent[i];
            const int64_t pr = prior_.empty() ? 0 : prior_[i];
            if (resident[i]) {
                vc.push_back({il, e, r, pr});
            } else if (!coming[i]) {
                if (r >= thr.swap_min) cc.push_back({il, e, r, pr});
                else if (r >= thr.once_min) oc.push_back({il, e, r, pr});
            }
        }
    }
    const size_t cap = (size_t) n_free;
    for (int c = 0; c < n_trade_; ++c) {
        auto& cc = sc.cand[(size_t) c];
        auto& vc = sc.vict[(size_t) c];
        auto& oc = sc.once[(size_t) c];
        const size_t pairs = std::min({cc.size(), vc.size(), cap});
        const size_t vneed = oc.empty() ? pairs : std::min(vc.size(), cap);
        sort_prefix(cc, pairs, more);
        sort_prefix(vc, vneed, less);
    }
    sc.trade_at.assign((size_t) n_trade_, 0);
    sc.vict_at.assign((size_t) n_trade_, 0);
    for (int rem = n_free; rem > 0; --rem) {
        int best = -1;
        float gain = 0.f;
        for (int c = 0; c < n_trade_; ++c) {
            const size_t ci = sc.trade_at[(size_t) c];
            const size_t vi = sc.vict_at[(size_t) c];
            if (ci >= sc.cand[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
            const auto& in = sc.cand[(size_t) c][ci];
            const auto& victim = sc.vict[(size_t) c][vi];
            if (in.recent < 2.f * victim.recent + thr.swap_min) continue;
            const float g = in.recent - victim.recent;
            if (best < 0 || g > gain) {
                best = c;
                gain = g;
            }
        }
        if (best < 0) break;
        const auto& in = sc.cand[(size_t) best][sc.trade_at[(size_t) best]++];
        const auto& victim = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
        out.push_back({in.il, in.e, victim.il, victim.e, in.recent - victim.recent});
    }
    constexpr size_t kOnceCap = 16;
    if (out.size() < cap) {
        const size_t once_room = std::min(cap - out.size(), kOnceCap);
        sc.once_at.assign((size_t) n_trade_, 0);
        for (int c = 0; c < n_trade_; ++c) {
            auto& oc = sc.once[(size_t) c];
            if (!oc.empty()) sort_prefix(oc, std::min(oc.size(), once_room), more);
        }
        for (size_t k = 0; k < once_room; ++k) {
            int best = -1;
            float gain = 0.f;
            for (int c = 0; c < n_trade_; ++c) {
                const size_t oi = sc.once_at[(size_t) c];
                const size_t vi = sc.vict_at[(size_t) c];
                if (oi >= sc.once[(size_t) c].size() || vi >= sc.vict[(size_t) c].size()) continue;
                const auto& in = sc.once[(size_t) c][oi];
                const auto& victim = sc.vict[(size_t) c][vi];
                if (!(victim.recent < 0.5f) || in.recent < victim.recent + 1.0f) continue;
                const float g = in.recent - victim.recent;
                if (best < 0 || g > gain) {
                    best = c;
                    gain = g;
                }
            }
            if (best < 0) break;
            const auto& in = sc.once[(size_t) best][sc.once_at[(size_t) best]++];
            const auto& victim = sc.vict[(size_t) best][sc.vict_at[(size_t) best]++];
            out.push_back({in.il, in.e, victim.il, victim.e, in.recent - victim.recent});
        }
    }
}

void Engine::kick_async_rank(int predicted_written, int alt_written) {
    const AsyncRankWindowPlan plan = plan_async_rank_windows(predicted_written, alt_written);
    if (!async_swap_ || !async_rank_ || n_swap_ == 0 || freeze_experts_ || all_cached() || n_trade_ <= 0 ||
        recent_.empty() || !refill_.empty() || plan.count <= 0 || loan_ret_.active())
        return;
    const bool direct_bulk_swap_active =
        should_use_direct_swap(direct_bulk_swap_enabled(), !bulk_pin_empty(), mirror_persistent_keep_);
    int nf = n_swap_;
    if (bulk_pin_empty() && !mirror_persistent_keep_ && direct_bulk_base_swaps_ > 0)
        nf = std::min(nf, direct_bulk_base_swaps_);
    if (card_far_) nf = std::max(0, std::min(nf, kFarTrades));
    nf = std::min(nf, warm_trades_ > 0 ? warm_trades_ : kSwapTrades);
    if (nf <= 0) return;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    std::unique_lock<std::mutex> lk(async_rank_->mu);
    if (async_rank_->quit) return;
    async_rank_->latest_slots = async_rank_->pending_slots = plan.count;
    async_rank_->latest_written[0] = async_rank_->pending_written[0] = plan.written[0];
    async_rank_->latest_written[1] = async_rank_->pending_written[1] = plan.written[1];
    async_rank_->latest_n_free = async_rank_->pending_n_free = nf;
    async_rank_->latest_n_trade = async_rank_->pending_n_trade = n_trade_;
    async_rank_->latest_direct_bulk = async_rank_->pending_direct_bulk = direct_bulk_swap_active;
    async_rank_->pending_recent_in = recent_;
    async_rank_->pending_resident.assign(total, 0);
    async_rank_->pending_trade.resize(layers_.size());
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        async_rank_->pending_trade[il] = L.trade;
        if (L.trade < 0) continue;
        for (size_t e = 0; e < ne; ++e)
            if (L.slot[e]) async_rank_->pending_resident[il * ne + e] = 1;
    }
    // Predict settle_swaps() before the next follow(): every active swap lands into VRAM and clears coming_.
    if (swap_) {
        for (int j = 0; j < n_swap_; ++j) {
            const Swap& s = swap_[(size_t) j];
            if (s.at.load() != Swap::kFree && s.il >= 0 && (size_t) s.il < layers_.size() && s.e >= 0 &&
                s.e < n_expert_)
                async_rank_->pending_resident[(size_t) s.il * ne + (size_t) s.e] = 1;
        }
    }
    async_rank_->pending_coming.assign(total, 0);
    const uint64_t next_seq = ++async_rank_->req_seq;
    async_rank_->latest_req_seq.store(next_seq, std::memory_order_release);
    lk.unlock();
    async_rank_->cv.notify_one();
}

bool Engine::take_async_rank(int written, int n_free, std::vector<SwapPair>& out) {
    if (!async_rank_) return false;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    const bool direct_bulk_swap_active =
        should_use_direct_swap(direct_bulk_swap_enabled(), !bulk_pin_empty(), mirror_persistent_keep_);
    std::unique_lock<std::mutex> lk(async_rank_->mu);
    if (async_rank_->latest_direct_bulk != direct_bulk_swap_active ||
        select_async_rank_slot(async_rank_->req_seq, async_rank_->latest_slots,
                               async_rank_->latest_written, async_rank_->latest_n_free,
                               async_rank_->latest_n_trade, written, n_free, n_trade_) < 0) {
        ++async_rank_misses_;
        return false;
    }
    async_rank_->done_cv.wait(lk, [&] { return async_rank_->done_seq == async_rank_->req_seq || async_rank_->quit; });
    if (async_rank_->quit || async_rank_->done_direct_bulk != direct_bulk_swap_active) {
        ++async_rank_misses_;
        return false;
    }
    const int slot = select_async_rank_slot(async_rank_->done_seq, async_rank_->done_slots,
                                            async_rank_->done_written, async_rank_->done_n_free,
                                            async_rank_->done_n_trade, written, n_free, n_trade_);
    if (slot < 0) {
        ++async_rank_misses_;
        return false;
    }
    async_rank_->main_resident.assign(total, 0);
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (L.trade < 0) continue;
        for (size_t e = 0; e < ne; ++e)
            if (L.slot[e]) async_rank_->main_resident[il * ne + e] = 1;
    }
    const auto& slot_recent = async_rank_->done_recent[slot];
    const bool same = slot_recent.size() == recent_.size() &&
                      async_rank_->done_resident.size() == total && async_rank_->done_coming.size() == coming_.size() &&
                      (recent_.empty() ||
                       std::memcmp(slot_recent.data(), recent_.data(), recent_.size() * sizeof(float)) == 0) &&
                      (total == 0 ||
                       std::memcmp(async_rank_->done_resident.data(), async_rank_->main_resident.data(), total) == 0) &&
                      (coming_.empty() ||
                       std::memcmp(async_rank_->done_coming.data(), coming_.data(), coming_.size()) == 0);
    if (!same) {
        ++async_rank_misses_;
        return false;
    }
    // rank_swaps_fast() is strictly prefix-monotone in n_free (Phase 1 greedy cand pairs, then Phase 2 greedy once
    // pairs up to min(cap - P1, kOnceCap)), so slicing the precomputed done_n_free >= n_free ranking to n_free yields
    // the bit-exact output of rank_swaps_fast(..., n_free).
    const auto& slot_result = async_rank_->done_result[slot];
    const size_t take = std::min<size_t>(slot_result.size(), (size_t) n_free);
    out.assign(slot_result.begin(), slot_result.begin() + (ptrdiff_t) take);
    ++async_rank_hits_;
    return true;
}

#if !defined(STRATA_GPU_METAL)
void Engine::sort_plan_ahead_experts(Layer& L, int il, bool uncapped, bool bulk_prioritized, bool ring_ok, int half) {
    if (L.ahead.empty()) return;
    if (!bulk_pin_empty()) {
        // Sort each staged chunk by ascending bulk_pin_ [gu] address (pinned first, unpinned last) so cold
        // experts stay in one contiguous DMA run and any evicted lent experts coalesce right after them.
        if (bulk_prioritized && ring_ok && half > 0) {
            const size_t n = L.ahead.size();
            const size_t split = std::min(n, (size_t) half);
            sort_bulk_pin_experts(il, L.ahead.data(), L.ahead.data() + split);
            if (n > split) sort_bulk_pin_experts(il, L.ahead.data() + split, L.ahead.data() + n);
        } else {
            sort_bulk_pin_experts(il, L.ahead.data(), L.ahead.data() + L.ahead.size());
        }
    } else if (!mirror_of_.empty()) {
        const uint8_t* const* layer_ptrs =
            (il >= 0 && n_expert_ > 0 && ((size_t) il + 1u) * (size_t) n_expert_ <= mirror_of_.size())
                ? (mirror_of_.data() + (size_t) il * (size_t) n_expert_)
                : nullptr;
        // Preserve which experts are prioritized into Half 0 vs Half 1, while sorting each staged chunk by
        // ascending mirror_of_ address (mirrored first, unmirrored last) so stage() coalesces 2D DMA runs.
        if (!uncapped && ring_ok && half > 0) {
            const size_t n = L.ahead.size();
            const size_t split = std::min(n, (size_t) half);
            sort_experts_by_mirror_ptr(L.ahead.data(), L.ahead.data() + split, layer_ptrs, n_expert_);
            if (n > split) {
                sort_experts_by_mirror_ptr(L.ahead.data() + split, L.ahead.data() + n, layer_ptrs, n_expert_);
            }
        } else {
            sort_experts_by_mirror_ptr(L.ahead.data(), L.ahead.data() + L.ahead.size(), layer_ptrs, n_expert_);
        }
    }
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    else if ((win_pvm_stage_mode() & 1) != 0) {
        // Preserve which experts are prioritized into Half 0 vs Half 1, while sorting each staged chunk
        // ascending by expert ID so coalesced PrefetchVirtualMemory and memcpy hit contiguous file offsets.
        if (!uncapped && ring_ok && half > 0) {
            const size_t n = L.ahead.size();
            const size_t split = std::min(n, (size_t) half);
            std::sort(L.ahead.begin(), L.ahead.begin() + (ptrdiff_t) split);
            if (n > split) std::sort(L.ahead.begin() + (ptrdiff_t) split, L.ahead.end());
        } else {
            std::sort(L.ahead.begin(), L.ahead.end());
        }
    }
#endif
}
#endif

void Engine::prefetch_expert_pages(const Layer& L, const int32_t* experts, int m) const {
    if (!experts || m <= 0 || L.exp_owned_mem || !L.exp_gate || !L.exp_up || !L.exp_down || pool_uncached_ ||
        stage_uncached_ || views_.empty())
        return;
    const int il = (!layers_.empty() && &L >= layers_.data() && &L < layers_.data() + layers_.size())
                       ? (int) (&L - layers_.data())
                       : -1;
    const int cap = std::min(m, 64);

#if defined(_WIN32)
    const bool use_async_pf = async_expert_prefetch_enabled() && !win_prefill_read_ahead_on();
#else
    const bool use_async_pf = async_expert_prefetch_enabled();
#endif
    if (use_async_pf) {
        if (!async_prefetch_) {
            async_prefetch_ = std::make_unique<AsyncExpertPrefetcher>();
            std::vector<PrefetchFileView> pviews;
            pviews.reserve(views_.size());
            for (const FileView& fv : views_) {
                pviews.push_back(PrefetchFileView{fv.base, fv.bytes, fv.path});
            }
            async_prefetch_->configure(std::move(pviews));
        }
        if ((prefetch_avail_tick_++ & 31u) == 0u || prefetch_avail_cache_ == 0u) {
            prefetch_avail_cache_ = static_cast<uint64_t>(ram_available_phys());
        }
        const uint64_t avail = prefetch_avail_cache_;
        const uint64_t floor_b = std::max<uint64_t>(uint64_t(2) << 30, (uint64_t) host_min_free_bytes_);
        const size_t budget = (avail > 0) ? compute_uma_prefetch_budget(avail, floor_b, 32ULL << 20)
                                          : (32ULL << 20);
        if (budget == 0u) return;

        prefetch_raw_scratch_.clear();
        if (prefetch_raw_scratch_.capacity() < (size_t) cap * 3u) {
            prefetch_raw_scratch_.reserve((size_t) cap * 3u);
        }
        const auto add_slice = [&](const uint8_t* ptr, size_t len) {
            PrefetchSpan sp{};
            if (async_prefetch_->resolve_slice(ptr, len, sp)) prefetch_raw_scratch_.push_back(sp);
        };
        for (int i = 0; i < cap; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            if ((size_t) e < L.slot.size() && L.slot[(size_t) e]) continue;
            if (il >= 0 && (pool_has(il, e) || mirror(il, e) || bulk_pin_has(il, e))) continue;
            const size_t ue = (size_t) e;
            add_slice(L.exp_gate + ue * L.gu_stride, L.gu_bytes);
            add_slice(L.exp_up + ue * L.u_stride, L.u_bytes);
            add_slice(L.exp_down + ue * L.d_bytes, L.d_bytes);
        }
        if (prefetch_raw_scratch_.empty()) return;
        auto spans = coalesce_prefetch_spans(prefetch_raw_scratch_, /*max_gap=*/131072u,
                                             /*max_span=*/16777216u, budget);
        if (!spans.empty()) (void) async_prefetch_->enqueue_spans(il, std::move(spans));
        return;
    }

#if defined(_WIN32)
    (void) cap;
    (void) il;
#else
    const auto find_view = [&](const uint8_t* ptr, size_t len) -> const FileView* {
        if (!ptr || len == 0) return nullptr;
        for (const FileView& f : views_) {
            if (f.base && ptr >= f.base && len <= f.bytes && (size_t) (ptr - f.base) <= f.bytes - len)
                return &f;
        }
        return nullptr;
    };
#if defined(__APPLE__) || defined(__linux__)
    struct PrefetchFds {
        std::map<std::string, int> fd;
        ~PrefetchFds() {
            for (auto& [path, f] : fd)
                if (f >= 0) ::close(f);
        }
    };
    thread_local PrefetchFds mine;
    const auto open_view_fd = [&](const FileView& v) -> int {
        auto it = mine.fd.find(v.path);
        if (it == mine.fd.end()) it = mine.fd.emplace(v.path, ::open(v.path.c_str(), O_RDONLY | O_CLOEXEC)).first;
        return it->second;
    };
#endif
#if defined(__APPLE__)
    const auto advise = [&](const uint8_t* ptr, size_t len) {
        const FileView* v = find_view(ptr, len);
        if (!v) return;
        const int fd = open_view_fd(*v);
        if (fd < 0) return;
        size_t off = (size_t) (ptr - v->base);
        size_t rem = len;
        while (rem > 0) {
            const int chunk = (int) std::min<size_t>(rem, (size_t) INT_MAX);
            struct radvisory ra;
            ra.ra_offset = (off_t) off;
            ra.ra_count = chunk;
            (void) ::fcntl(fd, F_RDADVISE, &ra);
            off += (size_t) chunk;
            rem -= (size_t) chunk;
        }
    };
#else
    const size_t pg = (size_t) std::max<long>(::sysconf(_SC_PAGESIZE), 4096);
    const auto advise = [&](const uint8_t* ptr, size_t len) {
        if (!find_view(ptr, len)) return;
        const uintptr_t a = (uintptr_t) ptr & ~(uintptr_t) (pg - 1);
        const uintptr_t b = ((uintptr_t) ptr + len + pg - 1) & ~(uintptr_t) (pg - 1);
        if (b > a) (void) ::madvise((void*) a, b - a, MADV_WILLNEED);
    };
#endif
    for (int i = 0; i < cap; ++i) {
        const int32_t e = experts[i];
        if (e < 0 || e >= n_expert_) continue;
        if (L.slot[(size_t) e]) continue;
        if (il >= 0 && (pool_has(il, e) || mirror(il, e) || bulk_pin_has(il, e))) continue;
        const size_t ue = (size_t) e;
        advise(L.exp_gate + ue * L.gu_stride, L.gu_bytes);
        advise(L.exp_up + ue * L.u_stride, L.u_bytes);
        advise(L.exp_down + ue * L.d_bytes, L.d_bytes);
    }
#endif
}

void Engine::prefetch_layer_cold_experts(int il) const {
    if (!(opt_.prefill_prefetch || async_expert_prefetch_enabled()) ||
        host_pages_dropped_.load(std::memory_order_relaxed) || pool_uncached_ ||
        stage_uncached_ || views_.empty()) return;
    if (il < 0 || il >= n_layer_ || (size_t) il >= layers_.size()) return;
    const Layer& L = layers_[(size_t) il];
    if (!L.moe_cache || L.slot.empty() || !L.exp_gate || !L.exp_up || !L.exp_down) return;
    const int n_exp = std::min(n_expert_, (int) L.slot.size());
    std::vector<int32_t> cold;
    cold.reserve((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        if (L.slot[(size_t) e]) continue;
        if (pool_has(il, e) || mirror(il, e) || bulk_pin_has(il, e)) continue;
        cold.push_back(e);
    }
    if (cold.empty()) return;
    if (!prior_.empty() && (size_t) (il + 1) * (size_t) n_expert_ <= prior_.size()) {
        const int64_t* used = prior_.data() + (size_t) il * (size_t) n_expert_;
        std::stable_sort(cold.begin(), cold.end(), [used](int32_t a, int32_t b) { return used[a] > used[b]; });
    }
    const int cap = std::min<int>((int) cold.size(), 64);
    prefetch_expert_pages(L, cold.data(), cap);
}

void Engine::prefetch_coact_next_layer(int il, const int32_t* ids, int n_ids) const {
    if (!ids || n_ids <= 0 || all_cached() || !async_expert_prefetch_enabled() ||
        host_pages_dropped_.load(std::memory_order_relaxed) || pool_uncached_ ||
        stage_uncached_ || views_.empty()) {
        return;
    }
    if (il < 0 || il >= n_layer_ || n_expert_ <= 0) return;
    if (!coact_pred_.ready() && n_layer_ > 1) {
        coact_pred_.reset(n_layer_, n_expert_);
    }
    if (coact_prev_il_ >= 0 && coact_prev_il_ + 1 == il && !coact_prev_ids_.empty()) {
        coact_pred_.observe_transition(coact_prev_il_,
                                       coact_prev_ids_.data(), (int) coact_prev_ids_.size(),
                                       ids, n_ids);
    }
    coact_prev_il_ = il;
    coact_prev_ids_.assign(ids, ids + n_ids);

    const int next_il = il + 1;
    if (next_il >= n_layer_ || (size_t) next_il >= layers_.size()) return;
    const Layer& NL = layers_[(size_t) next_il];
    if (!NL.moe_cache || NL.slot.empty() || !NL.exp_gate || !NL.exp_up || !NL.exp_down) return;
    const int n_exp = std::min(n_expert_, (int) NL.slot.size());
    coact_resident_scratch_.assign((size_t) n_exp, 0u);
    for (int e = 0; e < n_exp; ++e) {
        if (NL.slot[(size_t) e] || pool_has(next_il, e) || mirror(next_il, e) || bulk_pin_has(next_il, e)) {
            coact_resident_scratch_[(size_t) e] = 1u;
        }
    }
    const int64_t* next_prior =
        (!prior_.empty() && (size_t) (next_il + 1) * (size_t) n_expert_ <= prior_.size())
            ? (prior_.data() + (size_t) next_il * (size_t) n_expert_)
            : nullptr;
    coact_predicted_scratch_.clear();
    coact_pred_.predict_next_cold(il, ids, n_ids, next_prior, n_exp, coact_resident_scratch_.data(),
                                  /*cap=*/8, coact_predicted_scratch_);
    if (!coact_predicted_scratch_.empty()) {
        prefetch_expert_pages(NL, coact_predicted_scratch_.data(), (int) coact_predicted_scratch_.size());
    }
}

}  // namespace strata::poly
