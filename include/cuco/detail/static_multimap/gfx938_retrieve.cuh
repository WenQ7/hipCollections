/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/utility/cuda.cuh>
#include <cuco/pair.cuh>

#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>

#include <cuda/std/atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cuco::detail::gfx938_multimap {

// Construct on the host for a divisor >= 2. The high product gives the exact quotient or one less.
struct bucket_divisor {
  explicit constexpr bucket_divisor(std::uint32_t d)
    : divisor{d}, reciprocal{static_cast<std::uint32_t>((std::uint64_t{1} << 32) / d)}
  {
  }

  [[nodiscard]] __host__ __device__ constexpr std::uint32_t remainder(std::uint32_t hash) const
  {
    auto const quotient = static_cast<std::uint32_t>((std::uint64_t{hash} * reciprocal) >> 32);
    auto const result   = hash - quotient * divisor;
    return result >= divisor ? result - divisor : result;
  }

  std::uint32_t divisor;
  std::uint32_t reciprocal;
};

template <int Threads, class InputIt, class OutputIt, class Counter, class View, class Hash, class Eq>
CUCO_KERNEL __launch_bounds__(Threads) void retrieve(InputIt first,
                                                     std::int64_t n,
                                                     OutputIt output,
                                                     Counter* count,
                                                     View view,
                                                     Hash primary,
                                                     Hash secondary,
                                                     Eq equal,
                                                     bucket_divisor buckets,
                                                     bucket_divisor step_divisor)
{
  namespace cg           = cooperative_groups;
  using pair_type        = typename View::value_type;
  constexpr int lanes    = 8;
  constexpr int wave_size = 64;
  constexpr int bucket_slots = 16;
  constexpr int buffer_slots = 128;  // at most two matches per lane in one probe window
  static_assert(Threads % wave_size == 0 && sizeof(pair_type) == 8);

  auto const wave  = cg::tiled_partition<wave_size, cg::thread_block>(cg::this_thread_block());
  auto const tile  = cg::tiled_partition<lanes, cg::thread_block>(cg::this_thread_block());
  auto const lane  = wave.thread_rank();
  auto const lower = (1ull << lane) - 1;
  auto const slots = view.get_slots();
  auto const empty = view.get_empty_key_sentinel();

  __shared__ pair_type storage[Threads / wave_size][buffer_slots];
  auto* buffer = storage[threadIdx.x / wave_size];
  std::uint32_t used = 0;
  auto flush = [&] __device__ {
    std::size_t begin = 0;
    if (lane == 0) { begin = count->fetch_add(used, cuda::std::memory_order_relaxed); }
    begin = wave.shfl(begin, 0);
    wave.sync();
    for (auto i = lane; i < used; i += wave_size) { *(output + begin + i) = buffer[i]; }
    wave.sync();
    used = 0;
  };

  auto const stride = static_cast<std::int64_t>(gridDim.x) * Threads / lanes;
  auto const start  = (static_cast<std::int64_t>(blockIdx.x) * Threads + threadIdx.x - lane) / lanes;
  for (auto base = start; base < n; base += stride) {
    auto const query = base + lane / lanes;
    bool active      = query < n;
    std::int32_t const key = active ? static_cast<std::int32_t>(*(first + query)) : empty;
    auto bucket = buckets.remainder(primary(key));
    std::uint32_t step = 0;
    do {
      pair_type pairs[2];
      bool match0 = false;
      bool match1 = false;
      if (active) {
        // The existing double-hash table stores sixteen slots per bucket, two per probing lane.
        auto const* addr = slots + std::size_t{bucket} * bucket_slots + 2 * tile.thread_rank();
        auto const words = *reinterpret_cast<uint4 const*>(addr);
        memcpy(pairs, &words, sizeof(words));
        auto const empty0 = pairs[0].first == empty;
        auto const empty1 = pairs[1].first == empty;
        match0 = !empty0 && equal(pairs[0].first, key);
        match1 = !empty1 && equal(pairs[1].first, key);
        active = !tile.any(empty0 || empty1);
        if (active) {
          // A lookup that ends in the first bucket never needs the second hash.
          if (step == 0) { step = 1 + step_divisor.remainder(secondary(key)); }
          auto const wrap = buckets.divisor - step;
          bucket = bucket >= wrap ? bucket - wrap : bucket + step;
        }
      }

      auto const mask0 = __ballot(match0);
      auto const mask1 = __ballot(match1);
      auto const size0 = static_cast<std::uint32_t>(__popcll(mask0));
      auto const total = size0 + static_cast<std::uint32_t>(__popcll(mask1));
      if (used + total > buffer_slots) { flush(); }
      if (match0) { buffer[used + __popcll(mask0 & lower)] = cuco::make_pair(key, pairs[0].second); }
      if (match1) {
        buffer[used + size0 + __popcll(mask1 & lower)] = cuco::make_pair(key, pairs[1].second);
      }
      used += total;
    } while (__any(active));
  }
  if (used != 0) { flush(); }
}

}  // namespace cuco::detail::gfx938_multimap
