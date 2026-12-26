#pragma once

#include "internal.cuh"

// BF16 Tensor Core fragments and matching shared-memory layouts for SM80+.
namespace uinfer {

__device__ __forceinline__ void split_pack_bf16x2(float a, float b, uint32_t &hi, uint32_t &lo) {
  __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  float2 hf = __bfloat1622float2(h);
  __nv_bfloat162 l = __float22bfloat162_rn(make_float2(a - hf.x, b - hf.y));
  hi = *reinterpret_cast<uint32_t *>(&h);
  lo = *reinterpret_cast<uint32_t *>(&l);
}

__device__ __forceinline__ uint32_t smem_u32addr(const void *ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

template <int kCols> __device__ __forceinline__ int swz_bf16(int r, int c) {
  static_assert(kCols == 128 || kCols == 256);
  return c ^ ((r & 7) << 3);
}
template <> __device__ __forceinline__ int swz_bf16<32>(int r, int c) {
  return c ^ (((r >> 1) & 3) << 3);
}

template <int kCols>
__device__ __forceinline__ uint32_t load_bf16x2_swz(const __nv_bfloat16 *base, int r, int c) {
  return *reinterpret_cast<const uint32_t *>(base + r * kCols + swz_bf16<kCols>(r, c));
}

template <int kCols>
__device__ __forceinline__ void store_bf16x2_swz(__nv_bfloat16 *base, int r, int c, uint32_t val) {
  *reinterpret_cast<uint32_t *>(base + r * kCols + swz_bf16<kCols>(r, c)) = val;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float &d0, float &d1, float &d2, float &d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

template <int kCols>
__device__ __forceinline__ void ldmatrix_A_row(const __nv_bfloat16 *mat, int r0, int c0, int lane,
                                               uint32_t &a0, uint32_t &a1, uint32_t &a2,
                                               uint32_t &a3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int r = r0 + (lane & 15);
  const int c = c0 + ((lane >> 4) << 3);
  const uint32_t addr = smem_u32addr(mat + r * kCols + swz_bf16<kCols>(r, c));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(addr));
#else
  a0 = a1 = a2 = a3 = 0u;
#endif
}

template <int kCols>
__device__ __forceinline__ void ldmatrix_B_rowBT(const __nv_bfloat16 *mat, int n0, int k0, int lane,
                                                 uint32_t &b0, uint32_t &b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int r = n0 + (lane & 7);
  const int c = k0 + (((lane >> 3) & 1) << 3);
  const uint32_t addr = smem_u32addr(mat + r * kCols + swz_bf16<kCols>(r, c));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(b0), "=r"(b1)
               : "r"(addr));
#else
  b0 = b1 = 0u;
#endif
}

template <int kCols>
__device__ __forceinline__ void ldmatrix_B_rowB(const __nv_bfloat16 *mat, int k0, int n0, int lane,
                                                uint32_t &b0, uint32_t &b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int r = k0 + (lane & 15);
  const uint32_t addr = smem_u32addr(mat + r * kCols + swz_bf16<kCols>(r, n0));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(b0), "=r"(b1)
               : "r"(addr));
#else
  b0 = b1 = 0u;
#endif
}

template <int kCols>
__device__ __forceinline__ void ldmatrix_A_col(const __nv_bfloat16 *mat, int r0, int k0, int lane,
                                               uint32_t &a0, uint32_t &a1, uint32_t &a2,
                                               uint32_t &a3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int r = k0 + ((lane >> 4) << 3) + (lane & 7);
  const int c = r0 + (((lane >> 3) & 1) << 3);
  const uint32_t addr = smem_u32addr(mat + r * kCols + swz_bf16<kCols>(r, c));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(addr));
#else
  a0 = a1 = a2 = a3 = 0u;
#endif
}

} // namespace uinfer
