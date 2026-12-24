#include "internal.cuh"

#include <cub/block/block_scan.cuh>
#include <algorithm>
#include <cmath>

namespace {

constexpr int kRows = 16;
constexpr int kWidth = 256;
constexpr int kBins = kWidth * kWidth;

// Kernel arguments are copied at launch. No device parameter allocation or
// lifetime constraint on the caller's host slices.
struct Params {
  // Compact stochastic rows so greedy and masked rows cost no histogram work.
  int index[kRows];
  uinfer_sample_row row[kRows];
};

struct Prefix {
  double mass;
  int count;

  __device__ Prefix operator+(const Prefix &other) const {
    return {mass + other.mass, count + other.count};
  }
};

struct Histogram {
  int count[kBins];
  int peak;
  Prefix groups[kWidth];
  double mass[kBins];
};
static_assert(sizeof(Histogram) <= 1024 * 1024);

// BF16 has only 65536 bit patterns. Order them by descending score, coalesce
// signed zeros, and exclude NaN and -inf (masked tokens).
__device__ int bin_of(__nv_bfloat16 value) {
  unsigned bits = __bfloat16_as_ushort(value);
  if ((bits & 0x7fff) == 0)
    bits = 0;
  if ((bits & 0x7fff) > 0x7f80 || bits == 0xff80)
    return -1;
  return (bits & 0x8000) ? bits : (0x7fff - bits);
}

__device__ float score(int bin) {
  return __bfloat162float(__ushort_as_bfloat16((bin & 0x8000) ? bin : 0x7fff - bin));
}

__device__ double probability(int bin, int best, float temperature) {
  if (bin == best)
    return 1.0;
  return exp((double(score(bin)) - double(score(best))) / double(temperature));
}

__global__ void histogram_kernel(const __nv_bfloat16 *logits, int vocab, Params params,
                                 Histogram *hist) {
  const int row = blockIdx.y;
  const auto *x = logits + int64_t(params.index[row]) * vocab;
  auto &h = hist[row];
  int peak = 0;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab;
       i += blockDim.x * gridDim.x) {
    int bin = bin_of(x[i]);
    if (bin >= 0) {
      atomicAdd(&h.count[bin], 1);
      peak = max(peak, kBins - bin);
    }
  }
  for (int delta = 16; delta; delta >>= 1)
    peak = max(peak, __shfl_down_sync(0xffffffffu, peak, delta));
  if ((threadIdx.x & 31) == 0)
    atomicMax(&h.peak, peak);
}

using Scan = cub::BlockScan<Prefix, kWidth>;

// Build a two-level CDF. Each block scans one high byte of the BF16 order.
// Counts give exact top-k boundaries, masses give top-p and draw boundaries.
__global__ void scan_bins_kernel(Histogram *hist, Params params) {
  const int row = blockIdx.y;
  const float temperature = params.row[row].temperature;
  auto &h = hist[row];
  const int bin = blockIdx.x * kWidth + threadIdx.x;
  const int count = h.count[bin];
  if (!__syncthreads_or(count))
    return; // Empty groups were zeroed with the histogram.
  const double mass = count ? count * probability(bin, kBins - h.peak, temperature) : 0;
  __shared__ Scan::TempStorage tmp;
  Prefix sum;
  Scan(tmp).InclusiveSum(Prefix{mass, count}, sum);
  h.count[bin] = sum.count;
  h.mass[bin] = sum.mass;
  if (threadIdx.x == kWidth - 1)
    h.groups[blockIdx.x] = sum;
}

struct Cut {
  int bin;
  int ordinal;
  double mass;
};

// Locate the first prefix reaching a positive target. A boundary may fall
// inside a tie, so keep only the required number of tokens in the last bin.
template <bool ByCount>
__device__ Cut locate(const Histogram &h, const Prefix *groups, double target, float temperature) {
  int group = 0;
  for (int step = kWidth / 2; step; step >>= 1) {
    const Prefix p = groups[group + step - 1];
    if ((ByCount ? double(p.count) : p.mass) < target)
      group += step;
  }
  const Prefix before = group ? groups[group - 1] : Prefix{0, 0};
  const int first = group * kWidth;
  int bin = first;
  for (int step = kWidth / 2; step; step >>= 1) {
    const int i = bin + step - 1;
    const double prefix = ByCount ? double(before.count + h.count[i]) : before.mass + h.mass[i];
    if (prefix < target)
      bin += step;
  }
  const int count_before = bin == first ? 0 : h.count[bin - 1];
  const double mass_before = before.mass + (bin == first ? 0 : h.mass[bin - 1]);
  const double unit = probability(bin, kBins - h.peak, temperature);
  const int available = h.count[bin] - count_before;
  int ordinal = ByCount ? int(target) - before.count - count_before
                        : int(ceil((target - mass_before) / unit));
  ordinal = max(1, min(available, ordinal));
  return {bin, ordinal, mass_before + ordinal * unit};
}

// Each warp owns a contiguous range of token IDs. Count matches first, then
// only the winning warp revisits its range to resolve ties in token-ID order.
__device__ void resolve_token(const __nv_bfloat16 *x, int vocab, int bin, int ordinal,
                              int64_t *out) {
  constexpr int kWarps = kWidth / 32;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t begin = int64_t(vocab) * warp / kWarps;
  const int64_t end = int64_t(vocab) * (warp + 1) / kWarps;
  __shared__ int counts[kWarps];
  int count = 0;
  for (int64_t i = begin; i < end; i += 32) {
    const bool match = i + lane < end && bin_of(x[i + lane]) == bin;
    count += __popc(__ballot_sync(0xffffffffu, match));
  }
  if (lane == 0)
    counts[warp] = count;
  __syncthreads();
  for (int w = 0; w < warp; ++w)
    ordinal -= counts[w];
  if (ordinal <= 0 || ordinal > count)
    return;
  for (int64_t i = begin; i < end; i += 32) {
    const bool match = i + lane < end && bin_of(x[i + lane]) == bin;
    const unsigned mask = __ballot_sync(0xffffffffu, match);
    if (ordinal <= __popc(mask)) {
      if (match && __popc(mask & ((1u << lane) - 1)) == ordinal - 1)
        *out = i + lane;
      return;
    }
    ordinal -= __popc(mask);
  }
}

__global__ void draw_kernel(const __nv_bfloat16 *logits, int vocab, Params params,
                            const Histogram *hist, int64_t *out) {
  const int row = blockIdx.x;
  const auto p = params.row[row];
  const int source = params.index[row];
  const auto &h = hist[row];
  if (h.peak == 0) {
    if (threadIdx.x == 0)
      out[source] = 0;
    return;
  }
  __shared__ Scan::TempStorage tmp;
  __shared__ Prefix groups[kWidth];
  __shared__ Cut chosen;
  Prefix prefix;
  Scan(tmp).InclusiveSum(h.groups[threadIdx.x], prefix);
  groups[threadIdx.x] = prefix;
  __syncthreads();
  if (threadIdx.x == 0) {
    const auto total = groups[kWidth - 1];
    double mass = total.mass;
    if (p.top_k > 0 && p.top_k < total.count)
      mass = locate<true>(h, groups, p.top_k, p.temperature).mass;
    if (p.top_p < 1)
      mass = locate<false>(h, groups, mass * p.top_p, p.temperature).mass;
    chosen = p.uniform == 0 ? Cut{kBins - h.peak, 1, 1}
                            : locate<false>(h, groups, mass * p.uniform, p.temperature);
  }
  __syncthreads();
  resolve_token(logits + int64_t(source) * vocab, vocab, chosen.bin, chosen.ordinal, out + source);
}

} // namespace

extern "C" int uinfer_op_sample_bf16(const void *logits, int64_t *out_tokens,
                                     const uinfer_sample_row *rows, const bool *active,
                                     int32_t batch, int32_t vocab_size, void *workspace,
                                     size_t workspace_bytes, void *stream) {
  if (batch <= 0 || vocab_size <= 0 || !rows)
    return cudaErrorInvalidValue;
  const auto s = static_cast<cudaStream_t>(stream);
  auto *hist = static_cast<Histogram *>(workspace);
  for (int64_t base = 0; base < batch; base += kRows) {
    const int n = std::min(batch - int(base), kRows);
    const auto *x = static_cast<const __nv_bfloat16 *>(logits) + int64_t(base) * vocab_size;
    auto *out = out_tokens + base;
    Params params{};
    int samples = 0;
    for (int i = 0; i < n; ++i) {
      if (active && !active[base + i])
        continue;
      const auto &p = rows[base + i];
      if (p.temperature > 0 && p.top_k != 1) {
        params.index[samples] = i;
        params.row[samples++] = p;
      }
    }
    // Fill the whole output for mixed batches, then overwrite stochastic IDs
    // on the same stream. The caller masks inactive IDs after the single copy.
    if (samples < n) {
      int err = uinfer_op_argmax_bf16(x, out, n, vocab_size, stream);
      if (err)
        return err;
    }
    if (!samples)
      continue;
    if (!hist || workspace_bytes < samples * sizeof(Histogram))
      return cudaErrorInvalidValue;
    // Only the counters and group totals need clearing. A selected group
    // always has its full mass prefix written by scan_bins_kernel.
    auto err = cudaMemset2DAsync(hist, sizeof(Histogram), 0, offsetof(Histogram, mass), samples, s);
    if (err != cudaSuccess)
      return err;
    histogram_kernel<<<dim3(64, samples), kWidth, 0, s>>>(x, vocab_size, params, hist);
    if ((err = cudaGetLastError()) != cudaSuccess)
      return err;
    scan_bins_kernel<<<dim3(kWidth, samples), kWidth, 0, s>>>(hist, params);
    if ((err = cudaGetLastError()) != cudaSuccess)
      return err;
    draw_kernel<<<samples, kWidth, 0, s>>>(x, vocab_size, params, hist, out);
    if ((err = cudaGetLastError()) != cudaSuccess)
      return err;
  }
  return cudaSuccess;
}
