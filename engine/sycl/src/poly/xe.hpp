// engine/sycl/src/poly/xe.hpp - the Xe dpas and 2D block load built-ins, for mmvq.cpp and blas.cpp.
#pragma once

#include "xe_caps.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

// Xe built-ins, as SYCL-TLA's SPIR-V path declares them (cute/arch/mma_xe_legacy_spirv.hpp, copy_xe_legacy_spirv.hpp):
// the fp16 dpas of 8 x 16 x 16 with float sums, and the 2D block load of 8 rows x 2 x 16 halves.  Operands, for a
// sub-group of 16: a, lane k holds A[r][k] in element r; b, lane n holds (B[2i][n], B[2i+1][n]) in int i; the sums,
// lane n holds C[r][n] in element r.  The same dpas as joint_matrix_mad, so the same bits.
namespace strata::poly::xe {
typedef short s8v __attribute__((ext_vector_type(8)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef unsigned short u16x16 __attribute__((ext_vector_type(16)));
typedef int i2v __attribute__((ext_vector_type(2)));
// 4 and 2 dwords at a 4-byte aligned address: one load a lane of 16 or 8 bytes
typedef uint32_t u4a __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u2a __attribute__((ext_vector_type(2), aligned(4)));
constexpr int kFp16AB = 0x400 | 0x800;           // MatrixAFp16INTEL | MatrixBFp16INTEL
constexpr int kBf16AB = 0x1000 | 0x2000;         // MatrixAPackedBFloat16INTEL | MatrixBPackedBFloat16INTEL
constexpr int kI8S8S8 = 0x1 | 0x2 | 0x10 | 0x20;   // s8 A x s8 B -> s32 C (K=32 packed int8 dpas.8x8)
constexpr int kI8S8U8 = 0x1 | 0x10 | 0x20;         // s8 A x u8 B -> s32 C (K=32 packed int8 dpas.8x8)
constexpr int kI8U8S8 = 0x2 | 0x10 | 0x20;         // u8 A x s8 B -> s32 C (K=32 packed int8 dpas.8x8)

// #775: cached per-device Intel GPU generation & SG16 DPAS capability probe so Xe2-only 2D block I/O / SG16 DPAS
// kernels never run on Intel Arc Alchemist (DG2 / ACM-G10/G11/G12) where IGC rejects SPV_INTEL_2d_block_io, while
// avoiding per-dispatch Level Zero/UR queries and getenv calls on the hot path.
inline xe_caps::IntelGpuGen detect_intel_gen(const sycl::device& d) {
    thread_local std::optional<sycl::device> cached_dev;
    thread_local xe_caps::IntelGpuGen cached_gen = xe_caps::IntelGpuGen::Unknown;
    if (cached_dev.has_value() && *cached_dev == d) return cached_gen;

    xe_caps::IntelGpuGen gen = xe_caps::IntelGpuGen::Unknown;
    if (d.is_gpu()) {
        static const int override_gen = xe_caps::parse_intel_gen_override(std::getenv("STRATA_INTEL_GEN"));
        if (override_gen >= 0) {
            gen = (xe_caps::IntelGpuGen) override_gen;
        } else {
            bool matched = false;
            try {
                namespace exp = sycl::ext::oneapi::experimental;
                const auto a = d.get_info<exp::info::device::architecture>();
                if (a == exp::architecture::intel_gpu_bmg_g21 || a == exp::architecture::intel_gpu_bmg_g31 ||
                    a == exp::architecture::intel_gpu_ptl_h || a == exp::architecture::intel_gpu_ptl_u) {
                    gen = xe_caps::IntelGpuGen::Battlemage;
                    matched = true;
                } else if (a == exp::architecture::intel_gpu_acm_g10 || a == exp::architecture::intel_gpu_acm_g11 ||
                           a == exp::architecture::intel_gpu_acm_g12) {
                    gen = xe_caps::IntelGpuGen::Alchemist;
                    matched = true;
                }
            } catch (...) {
            }
            if (!matched) {
                try {
                    const std::string name = d.get_info<sycl::info::device::name>();
                    gen = xe_caps::classify_intel_gpu_name(name.c_str());
                } catch (...) {
                    gen = xe_caps::IntelGpuGen::Unknown;
                }
            }
        }
    }
    cached_dev = d;
    cached_gen = gen;
    return gen;
}

inline bool has_sg16_dpas(const sycl::device& d) {
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;

    bool found = false;
    try {
        for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>()) {
            if (c.nsize == 16) {
                found = true;
                break;
            }
        }
    } catch (...) {
    }
    cached_dev = d;
    cached_val = found;
    return found;
}

inline bool has_2d_block_io(const sycl::device& d) {
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;

    const xe_caps::IntelGpuGen gen = detect_intel_gen(d);
    bool supported = false;
    if (gen == xe_caps::IntelGpuGen::Alchemist) {
        supported = false;
    } else if (gen == xe_caps::IntelGpuGen::Battlemage) {
        supported = true;
    } else {
        supported = xe_caps::xe2_2d_block_supported(gen, has_sg16_dpas(d));
    }
    cached_dev = d;
    cached_val = supported;
    return supported;
}

inline bool device_has_matrix(const sycl::device& d, sycl::ext::oneapi::experimental::matrix::matrix_type at,
                              sycl::ext::oneapi::experimental::matrix::matrix_type bt, size_t n, size_t k) {
    try {
        for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>())
            if (c.atype == at && c.btype == bt && c.nsize == n && c.ksize == k) return true;
    } catch (...) {
    }
    return false;
}

inline bool has_sg8_dpas(const sycl::device& d) {
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;

    bool found = false;
    try {
        for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>()) {
            if (c.nsize == 8) {
                found = true;
                break;
            }
        }
    } catch (...) {
    }
    cached_dev = d;
    cached_val = found;
    return found;
}

inline bool has_xmx_fp16_n8(const sycl::device& d) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;
    const bool ok = device_has_matrix(d, mx::matrix_type::fp16, mx::matrix_type::fp16, 8, 16);
    cached_dev = d;
    cached_val = ok;
    return ok;
}

inline bool has_xmx_bf16_n8(const sycl::device& d) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;
    const bool ok = device_has_matrix(d, mx::matrix_type::bf16, mx::matrix_type::bf16, 8, 16);
    cached_dev = d;
    cached_val = ok;
    return ok;
}

inline bool has_xmx_fp16_n16(const sycl::device& d) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;
    const bool ok = has_2d_block_io(d) && has_sg16_dpas(d) &&
                    device_has_matrix(d, mx::matrix_type::fp16, mx::matrix_type::fp16, 16, 16);
    cached_dev = d;
    cached_val = ok;
    return ok;
}

inline bool has_xmx_tf32_n16(const sycl::device& d) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    thread_local std::optional<sycl::device> cached_dev;
    thread_local bool cached_val = false;
    if (cached_dev.has_value() && *cached_dev == d) return cached_val;
    const bool ok = has_2d_block_io(d) && has_sg16_dpas(d) &&
                    device_has_matrix(d, mx::matrix_type::tf32, mx::matrix_type::tf32, 16, 8);
    cached_dev = d;
    cached_val = ok;
    return ok;
}
}
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL strata::poly::xe::f8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::s8v,
                                                                                  strata::poly::xe::i8v,
                                                                                  strata::poly::xe::f8v, int32_t);
SYCL_EXTERNAL strata::poly::xe::f8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::i8v,
                                                                                  strata::poly::xe::i8v,
                                                                                  strata::poly::xe::f8v, int32_t);
SYCL_EXTERNAL strata::poly::xe::i8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::i8v,
                                                                                  strata::poly::xe::i8v,
                                                                                  strata::poly::xe::i8v, int32_t);
SYCL_EXTERNAL __attribute__((convergent)) void __spirv_Subgroup2DBlockLoadINTEL(
    int element_size, int block_width, int block_height, int block_count, const void* base, int width_bytes, int height,
    int pitch_bytes, strata::poly::xe::i2v coord, void* dst);
SYCL_EXTERNAL __attribute__((convergent)) void __spirv_Subgroup2DBlockLoadTransposeINTEL(
    int element_size, int block_width, int block_height, int block_count, const void* base, int width_bytes, int height,
    int pitch_bytes, strata::poly::xe::i2v coord, void* dst);
SYCL_EXTERNAL __attribute__((convergent)) void __spirv_Subgroup2DBlockLoadTransformINTEL(   // VNNI: rows in pairs
    int element_size, int block_width, int block_height, int block_count, const void* base, int width_bytes, int height,
    int pitch_bytes, strata::poly::xe::i2v coord, void* dst);
#else   // the host compiles the kernels' bodies too; never called there
inline strata::poly::xe::f8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::s8v, strata::poly::xe::i8v,
                                                                           strata::poly::xe::f8v c, int32_t) { std::abort(); return c; }
inline strata::poly::xe::f8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::i8v, strata::poly::xe::i8v,
                                                                           strata::poly::xe::f8v c, int32_t) { std::abort(); return c; }
inline strata::poly::xe::i8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::i8v, strata::poly::xe::i8v,
                                                                           strata::poly::xe::i8v c, int32_t) { std::abort(); return c; }
inline void __spirv_Subgroup2DBlockLoadINTEL(int, int, int, int, const void*, int, int, int, strata::poly::xe::i2v, void*) {
    std::abort();
}
inline void __spirv_Subgroup2DBlockLoadTransposeINTEL(int, int, int, int, const void*, int, int, int, strata::poly::xe::i2v, void*) {
    std::abort();
}
inline void __spirv_Subgroup2DBlockLoadTransformINTEL(int, int, int, int, const void*, int, int, int, strata::poly::xe::i2v, void*) {
    std::abort();
}
#endif
