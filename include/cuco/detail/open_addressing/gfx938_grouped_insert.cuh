/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/open_addressing/kernels.cuh>
#include <cuco/detail/probing_scheme/gfx938_grouped_batch.cuh>

#include <cuda/iterator>
#include <cuda/std/functional>

namespace cuco::detail::open_addressing_ns {

template <class Slot, class Ref>
bool try_grouped_insert(Slot const* input, index_type count, gfx938_bucket_divisor windows,
                        Ref ref, cuda::stream_ref stream) noexcept
{
  auto const key_of = [] __device__(Slot const& slot) { return slot.first; };
  auto const consume = [&](Slot* sorted, index_type items) {
    constexpr int threads = 256;
    constexpr auto tile_size = Ref::cg_size;
    auto const grid = grid_stride_launch_limit(grid_size(items, tile_size, 1, threads), threads);
    insert_if_n<tile_size, threads, true><<<grid, threads, 0, stream.get()>>>(
      sorted, items, cuda::constant_iterator<bool>{true}, cuda::std::identity{}, ref);
  };
  return group_by_home_windows(input, count, count, windows, key_of, ref.hash_function(),
                               stream, consume) == count;
}

}  // namespace cuco::detail::open_addressing_ns
