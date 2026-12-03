/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/bloom_filter_policies.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/type_traits>
#include <hip/hip_cooperative_groups.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cstddef>
#include <cstdint>

namespace cuco::detail::bloom_filter_ns {

template <class Policy>
inline constexpr bool has_coverage_mask = false;

template <class Hash>
inline constexpr bool has_coverage_mask<cuco::default_filter_policy<Hash, std::uint32_t, 8>> =
  cuda::std::is_same_v<typename cuco::default_filter_policy<Hash, std::uint32_t, 8>::hash_result_type,
                       std::uint64_t>;

template <class Iterator>
inline constexpr bool integral_counting_iterator = false;

template <class T, class System, class Traversal, class Difference>
inline constexpr bool integral_counting_iterator<thrust::counting_iterator<T, System, Traversal, Difference>> =
  cuda::std::is_integral_v<T>;

// The output suffix is temporarily reused for flags. An overlapping source or filter must use the
// regular single-pass query. Compare distances to avoid overflowing the end address.
inline bool disjoint_bytes(void const volatile* a,
                           std::uint64_t na,
                           void const volatile* b,
                           std::uint64_t nb)
{
  auto const x = reinterpret_cast<std::uintptr_t>(a);
  auto const y = reinterpret_cast<std::uintptr_t>(b);
  return x <= y ? y - x >= na : x - y >= nb;
}

// The eight word positions use successive 5-bit slices of the hash. A power-of-two block index
// fixes its low hash bits. Each mask enumerates all positions possible for this word in this block.
__host__ __device__ constexpr std::uint32_t reachable_word_mask(std::uint32_t block,
                                                               unsigned int fixed_bits,
                                                               unsigned int word)
{
  constexpr std::uint32_t patterns[]{0xffffffffu, 0x55555555u, 0x11111111u,
                                     0x01010101u, 0x00010001u, 0x00000001u};
  auto const shift = 5 * word;
  auto const known = fixed_bits > shift ? cuda::std::min(5u, fixed_bits - shift) : 0u;
  auto const digit = (std::uint64_t{block} >> shift) & ((1u << known) - 1);
  return patterns[known] << digit;
}

__device__ inline bool covers_all_queries(std::uint32_t const* words,
                                          std::uint32_t block,
                                          unsigned int fixed_bits)
{
#pragma unroll
  for (unsigned int i = 0; i < 8; ++i) {
    auto const mask = reachable_word_mask(block, fixed_bits, i);
    if ((words[std::size_t{block} * 8 + i] & mask) != mask) { return false; }
  }
  return true;
}

// All hashes in this block require the same bit of word zero.
__device__ inline bool rejects_all_queries(std::uint32_t const* words, std::uint32_t block)
{
  return (words[std::size_t{block} * 8] & (1u << (block & 31))) == 0;
}

template <class Output>
CUCO_KERNEL void select_block_coverage(std::uint32_t const* words,
                                       std::uint32_t count,
                                       unsigned int fixed_bits,
                                       Output flags)
{
  // Sample only to choose the path. Each flag subsequently used for membership is exact.
  // Multiplicative spacing samples low as well as high block-index bits.
  auto const sample = static_cast<std::uint32_t>(
    (std::uint64_t{threadIdx.x} * 0x9e3779b97f4a7c15ull) >> (64 - fixed_bits));
  auto const full   = __syncthreads_count(covers_all_queries(words, sample, fixed_bits));
  auto const empty  = __syncthreads_count(rejects_all_queries(words, sample));
  if (threadIdx.x == 0) {
    // Mixed flags spread scalar fallback loads across a wave. Keep cooperative probes in that case.
    flags[count]     = full >= static_cast<int>(blockDim.x * 7 / 8) ||
                       empty >= static_cast<int>(blockDim.x * 3 / 4);
    flags[count + 1] = full >= empty;
  }
}

template <class Output>
CUCO_KERNEL void build_block_coverage(std::uint32_t const* words,
                                      std::uint32_t count,
                                      unsigned int fixed_bits,
                                      Output flags)
{
  auto const block = blockIdx.x * blockDim.x + threadIdx.x;
  if (block < count && flags[count]) {
    flags[block] = flags[count + 1] ? covers_all_queries(words, block, fixed_bits)
                                    : rejects_all_queries(words, block);
  }
}

// A smaller filter can be completely saturated. Certify every block, and keep only
// two flags per group in the caller's output suffix. No result depends on sampling.
template <class Output>
CUCO_KERNEL void summarize_uniform_groups(std::uint32_t const* words, std::uint32_t count,
                                          unsigned int fixed_bits, Output flags)
{
  auto const b = blockIdx.x * blockDim.x + threadIdx.x;
  auto const full = __syncthreads_and(b >= count || covers_all_queries(words, b, fixed_bits));
  auto const empty = __syncthreads_and(b >= count || rejects_all_queries(words, b));
  if (threadIdx.x == 0) {
    flags[3 + 2 * blockIdx.x] = full;
    flags[4 + 2 * blockIdx.x] = empty;
  }
}

template <class Output>
CUCO_KERNEL void finish_uniform_coverage(Output flags, std::uint32_t groups)
{
  bool full = true, empty = true, all_known = true;
  for (auto i = threadIdx.x; i < groups; i += blockDim.x) {
    bool const accepts = flags[3 + 2 * i];
    bool const rejects = flags[4 + 2 * i];
    full &= accepts;
    empty &= rejects;
    all_known &= accepts || rejects;
  }
  auto const all_full = __syncthreads_and(full);
  auto const all_empty = __syncthreads_and(empty);
  auto const known_stripes = __syncthreads_count(all_known);
  if (threadIdx.x == 0) {
    flags[0] = all_full || all_empty;
    flags[1] = all_full;
    // A few exceptional groups can still use the index. Mixed groups always check the real filter.
    flags[2] = known_stripes >= static_cast<int>(blockDim.x / 2);
  }
}

template <class Output>
__device__ inline void fill_uniform_prefix(Output out, cuco::detail::index_type n, bool value)
{
  using index_type = cuco::detail::index_type;
  using value_type = typename cuda::std::iterator_traits<Output>::value_type;
  static_assert(sizeof(value_type) == 1);
  constexpr unsigned width = 16;
  auto const tid   = global_thread_id();
  if constexpr (cuda::std::is_volatile_v<cuda::std::remove_pointer_t<Output>>) {
    for (auto i = tid; i < n; i += grid_stride()) { out[i] = value; }
  } else {
    auto const lead = cuda::std::min<index_type>((-reinterpret_cast<std::uintptr_t>(out)) % width, n);
    auto const packs = (n - lead) / width;
    if (tid < lead) { out[tid] = value; }
    alignas(width) value_type bytes[width];
#pragma unroll
    for (unsigned i = 0; i < width; ++i) { bytes[i] = value; }
    for (auto i = tid; i < packs; i += grid_stride()) {
      __builtin_memcpy(__builtin_assume_aligned(out + lead + i * width, width), bytes, width);
    }
    auto const tail = lead + packs * width + tid;
    if (tail < n) { out[tail] = value; }
  }
}

template <class Input, class Output, class Ref>
CUCO_KERNEL void write_covered_result(Input first, Output out, cuco::detail::index_type n,
                                      Output flags, Ref ref)
{
  if (flags[0]) {
    fill_uniform_prefix(out, n, static_cast<bool>(flags[1]));
  } else if (flags[2]) {
    for (auto i = global_thread_id(); i < n; i += grid_stride()) {
      out[i] = ref.contains_with_group_coverage(*(first + i), flags + 3);
    }
  }
}

template <int Threads, class Input, class Output, class Ref>
CUCO_KERNEL __launch_bounds__(Threads) void probe_nonuniform(Input first, cuco::detail::index_type n,
                                                            Output out, Output flags, Ref ref)
{
  if (flags[0] || flags[2]) { return; }
  for (auto i = global_thread_id(); i < n; i += grid_stride()) { out[i] = ref.contains(*(first + i)); }
}

template <int Threads, class Input, class Output, class Ref>
CUCO_KERNEL __launch_bounds__(Threads) void probe_block_coverage(Input first,
                                                                cuco::detail::index_type n,
                                                                Output out,
                                                                Output flags,
                                                                std::uint32_t count,
                                                                Ref ref)
{
  if (flags[count]) {
    auto const covered_result = static_cast<bool>(flags[count + 1]);
    for (auto i = global_thread_id(); i < n; i += grid_stride()) {
      out[i] = ref.contains_with_coverage(first[i], flags, covered_result);
    }
  } else {
    auto const tile = cooperative_groups::tiled_partition<4>(cooperative_groups::this_thread_block());
    for (auto i = global_thread_id() / 4; i < n; i += grid_stride() / 4) {
      auto const hit = ref.contains(tile, first[i]);
      if (tile.thread_rank() == 0) { out[i] = hit; }
    }
  }
}

}  // namespace cuco::detail::bloom_filter_ns
