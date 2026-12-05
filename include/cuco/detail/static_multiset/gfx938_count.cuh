/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/std/atomic>
#include <hip/hip_cooperative_groups.h>
#include <hipcub/block/block_reduce.hpp>

#include <cstdint>

namespace cuco::detail::gfx938_multiset {

inline constexpr int count_block_size = 256;
inline constexpr int slots_per_window = 8;

template <int Width, class InputIt, class View, class Hash, class Counter>
CUCO_KERNEL __launch_bounds__(count_block_size) void count_windows(
  InputIt first,
  std::int64_t n,
  View view,
  Hash primary,
  Hash secondary,
  gfx938_bucket_divisor windows,
  gfx938_bucket_divisor steps,
  Counter* counter)
{
  namespace cg = cooperative_groups;
  using size_type = typename View::size_type;
  using reducer = hipcub::BlockReduce<size_type, count_block_size>;
  __shared__ typename reducer::TempStorage scratch;

  auto const tile = cg::tiled_partition<Width>(cg::this_thread_block());
  auto const* slots = view.storage_ref().data();
  auto const empty = view.empty_key_sentinel();
  constexpr auto slots_per_lane = slots_per_window / Width;
  constexpr auto queries_per_block = count_block_size / Width;
  auto const stride = static_cast<std::int64_t>(gridDim.x) * queries_per_block;
  auto const start = static_cast<std::int64_t>(blockIdx.x) * queries_per_block + threadIdx.x / Width;
  size_type count{};
  for (auto i = start; i < n; i += stride) {
    auto const key = static_cast<std::int32_t>(*(first + i));
    if (key == empty) { continue; }
    auto const home = windows.remainder(primary(key));
    auto window = home;
    std::uint32_t step = 0;
    do {
      auto const* cells =
        slots + std::size_t{window} * slots_per_window + tile.thread_rank() * slots_per_lane;
      std::int32_t keys[slots_per_lane];
      __builtin_memcpy(
        keys, __builtin_assume_aligned(cells, slots_per_lane * sizeof(*cells)), sizeof(keys));
      bool stop = false;
#pragma unroll
      for (int pair = 0; pair < slots_per_lane; pair += 2) {
        auto const head_empty = keys[pair] == empty;
        auto const tail_empty = keys[pair + 1] == empty;
        // The two slots are the original bucket. Count its occupied prefix before stopping.
        count += (keys[pair] == key) + (!head_empty & (keys[pair + 1] == key));
        stop |= head_empty | tail_empty;
      }
      if (tile.any(stop)) { break; }
      if (step == 0) { step = 1 + steps.remainder(secondary(key)); }
      auto const wrap = windows.divisor - step;
      window = window >= wrap ? window - wrap : window + step;
    } while (window != home);
  }
  auto const total = reducer{scratch}.Sum(count);
  if (threadIdx.x == 0 && total != 0) { counter->fetch_add(total, cuda::std::memory_order_relaxed); }
}

}  // namespace cuco::detail::gfx938_multiset
