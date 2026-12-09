/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/std/atomic>
#include <hip/hip_cooperative_groups.h>
#include <cstddef>
#include <cstdint>

namespace cuco::detail::gfx938_multimap {

template <int Threads,
          int QueriesPerBlock = 0,
          class InputIt,
          class OutputProbeIt,
          class OutputMatchIt,
          class Counter,
          class View,
          class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void retrieve(InputIt first,
                                                     std::int64_t n,
                                                     OutputProbeIt probes,
                                                     OutputMatchIt matches,
                                                     Counter* count,
                                                     View view,
                                                     Hash primary,
                                                     Hash secondary,
                                                     gfx938_bucket_divisor buckets,
                                                     gfx938_bucket_divisor step_divisor)
{
  namespace cg = cooperative_groups;
  using pair_type = typename View::value_type;
  using size_type = typename View::size_type;
  constexpr int lanes = 8;
  constexpr int wave_size = 64;
  constexpr int slots_per_window = 2 * lanes;
  constexpr int buffer_slots = 2 * wave_size;
  constexpr int tiles_per_block = Threads / lanes;
  constexpr bool consecutive = QueriesPerBlock != 0;
  static_assert(Threads % wave_size == 0 && sizeof(pair_type) == 8);
  static_assert(QueriesPerBlock % tiles_per_block == 0);

  auto const block = cg::this_thread_block();
  auto const wave = cg::tiled_partition<wave_size>(block);
  auto const tile = cg::tiled_partition<lanes>(block);
  auto const lane = wave.thread_rank();
  auto const lower = (1ull << lane) - 1;
  auto const* slots = view.storage_ref().data();
  auto const empty = view.empty_key_sentinel();

  __shared__ pair_type storage[Threads / wave_size][buffer_slots];
  auto* buffer = storage[threadIdx.x / wave_size];
  std::uint32_t used = 0;
  auto flush = [&] __device__ {
    size_type begin{};
    if (lane == 0) { begin = count->fetch_add(used, cuda::std::memory_order_relaxed); }
    begin = wave.shfl(begin, 0);
    wave.sync();
    for (auto i = lane; i < used; i += wave_size) {
      auto const pair = buffer[i];
      *(probes + begin + i) = pair.first;
      *(matches + begin + i) = pair;
    }
    wave.sync();
    used = 0;
  };

  auto const first_query =
    static_cast<std::int64_t>(blockIdx.x) * (consecutive ? QueriesPerBlock : tiles_per_block);
  auto const start = first_query + (threadIdx.x - lane) / lanes;
  auto const stride =
    consecutive ? tiles_per_block : static_cast<std::int64_t>(gridDim.x) * tiles_per_block;
  auto const end =
    consecutive && first_query + QueriesPerBlock < n ? first_query + QueriesPerBlock : n;
  for (auto base = start; base < end; base += stride) {
    auto const query = base + lane / lanes;
    auto const key = query < end ? static_cast<std::int32_t>(*(first + query)) : empty;
    bool active = key != empty;
    auto const home = buckets.remainder(primary(key));
    auto bucket = home;
    std::uint32_t step = 0;
    do {
      pair_type pairs[2];
      bool match0 = false;
      bool match1 = false;
      if (active) {
        auto const* addr =
          slots + std::size_t{bucket} * slots_per_window + 2 * tile.thread_rank();
        __builtin_memcpy(pairs, __builtin_assume_aligned(addr, 16), sizeof(pairs));
        auto const empty0 = pairs[0].first == empty;
        auto const empty1 = pairs[1].first == empty;
        match0 = pairs[0].first == key;
        match1 = !empty0 && pairs[1].first == key;
        active = !tile.any(empty0 || empty1);
        if (active) {
          if (step == 0) { step = 1 + step_divisor.remainder(secondary(key)); }
          auto const wrap = buckets.divisor - step;
          bucket = bucket >= wrap ? bucket - wrap : bucket + step;
          active = bucket != home;
        }
      }
      auto const mask0 = __ballot(match0);
      auto const mask1 = __ballot(match1);
      auto const size0 = static_cast<std::uint32_t>(__popcll(mask0));
      auto const total = size0 + static_cast<std::uint32_t>(__popcll(mask1));
      if (used + total > buffer_slots) { flush(); }
      if (match0) { buffer[used + __popcll(mask0 & lower)] = pairs[0]; }
      if (match1) { buffer[used + size0 + __popcll(mask1 & lower)] = pairs[1]; }
      used += total;
    } while (__any(active));
  }
  if (used != 0) { flush(); }
}

}  // namespace cuco::detail::gfx938_multimap
