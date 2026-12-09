/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/utility/cuda.cuh>

#include <cuda/std/atomic>
#include <hipcub/hipcub.hpp>
#include <hip/hip_cooperative_groups.h>
#include <cstdint>

namespace cuco::detail::wave64_multiset {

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

  std::int32_t keys[queries_per_tile]{};
  size_type counts[queries_per_tile]{};
  size_type lane_total{};
#pragma unroll
  for (int batch = 0; batch < queries_per_tile; ++batch) {
    auto const i = start + batch * tiles + lane / tile_size;
    if (i < n) {
      keys[batch] = *(first + i);
      counts[batch] = ref.count(tile, keys[batch]);
      lane_total += counts[batch];
    }
  }

  // Output ordering is unspecified. Reserve a single output range for all batches in the wave.
  using scan_type = hipcub::WarpScan<size_type, block_size>;
  __shared__ typename scan_type::TempStorage scratch;
  size_type prefix, total;
  scan_type{scratch}.InclusiveSum(lane_total, prefix, total);
  if (total == 0) { return; }
  size_type start_offset{};
  if (lane == 0) { start_offset = counter->fetch_add(total, cuda::memory_order_relaxed); }
  auto offset = wave.shfl(start_offset, 0) + (prefix - lane_total);
#pragma unroll
  for (int batch = 0; batch < queries_per_tile; ++batch) {
    for (size_type j = 0; j < counts[batch]; ++j) {
      *(probes + offset + j) = keys[batch];
      *(matches + offset + j) = keys[batch];
    }
    offset += counts[batch];
  }
}

}  // namespace cuco::detail::wave64_multiset
