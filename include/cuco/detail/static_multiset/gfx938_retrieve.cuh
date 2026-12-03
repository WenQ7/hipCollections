/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/utility/cuda.cuh>

#include <cuda/std/atomic>
#include <hip/hip_cooperative_groups.h>
#include <cstdint>

namespace cuco::detail::gfx938_multiset {

// One wave handles several batches of queries. With exact integer equality every matched key
// is the probe key, so the original probe's per-lane match count determines the output exactly.
inline constexpr int block_size = 64;
inline constexpr int queries_per_tile = 4;

template <class Input, class ProbeOutput, class MatchOutput, class Counter, class Ref>
CUCO_KERNEL __launch_bounds__(block_size) void retrieve(Input first,
                                                        cuco::detail::index_type n,
                                                        ProbeOutput probes,
                                                        MatchOutput matches,
                                                        Counter* counter,
                                                        Ref ref)
{
  namespace cg = cooperative_groups;
  using size_type = typename Ref::size_type;
  constexpr auto tile_size = Ref::cg_size;
  constexpr auto tiles = block_size / tile_size;
  auto const block = cg::this_thread_block();
  auto const tile = cg::tiled_partition<tile_size>(block);
  auto const wave = cg::tiled_partition<block_size>(block);
  auto const lane = wave.thread_rank();
  auto const start = static_cast<cuco::detail::index_type>(blockIdx.x) * tiles * queries_per_tile;

  for (auto batch = start; batch < start + tiles * queries_per_tile && batch < n; batch += tiles) {
    auto const i = batch + lane / tile_size;
    std::int32_t key{};
    size_type count{};
    if (i < n) {
      key = *(first + i);
      count = ref.count(tile, key);
    }

    auto prefix = count;
#pragma unroll
    for (unsigned delta = 1; delta < block_size; delta *= 2) {
      auto const preceding = wave.shfl_up(prefix, delta);
      if (lane >= delta) { prefix += preceding; }
    }
    auto const total = wave.shfl(prefix, block_size - 1);
    if (total == 0) { continue; }
    size_type start_offset{};
    if (lane == 0) { start_offset = counter->fetch_add(total, cuda::memory_order_relaxed); }
    auto const offset = wave.shfl(start_offset, 0) + (prefix - count);
    for (size_type j = 0; j < count; ++j) {
      *(probes + offset + j) = key;
      *(matches + offset + j) = key;
    }
  }
}

}  // namespace cuco::detail::gfx938_multiset
