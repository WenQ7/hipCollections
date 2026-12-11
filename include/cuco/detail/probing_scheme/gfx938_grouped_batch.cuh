/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#include <cuco/detail/utility/cuda.cuh>
#include <cuco/detail/utility/cuda.hpp>

#include <cuda/std/__algorithm/min.h>
#include <cuda/std/bit>
#include <cuda/stream_ref>
#include <hipcub/device/device_radix_sort.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace cuco::detail {

template <int Threads, class Item, class KeyOf, class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void mark_home_windows(
  Item const* input, index_type count, std::uint8_t* ids, unsigned shift,
  gfx938_bucket_divisor windows, KeyOf key_of, Hash hash)
{
  auto const stride = grid_stride();
  for (auto i = global_thread_id(); i < count; i += stride) {
    ids[i] = static_cast<std::uint8_t>(windows.remainder(hash(key_of(input[i]))) >> shift);
  }
}

// Order contiguous input by home-window ranges. Reuse the scratch between chunks on the stream.
// Return how many items were submitted to consume, so the remainder can use the ordinary path.
template <class Item, class KeyOf, class Hash, class Consume>
index_type group_by_home_windows(Item const* input, index_type count, index_type chunk_limit,
                                 gfx938_bucket_divisor windows, KeyOf key_of, Hash hash,
                                 cuda::stream_ref stream, Consume consume) noexcept
{
  auto const queue = stream.get();
  hipStreamCaptureStatus capture{};
  if (hipStreamIsCapturing(queue, &capture) != hipSuccess ||
      capture != hipStreamCaptureStatusNone) {
    return 0;
  }

  constexpr int group_bits = 7;
  auto const high = static_cast<int>(cuda::std::bit_width(windows.divisor - 1));
  auto const bits = high < group_bits ? high : group_bits;
  auto const shift = static_cast<unsigned>(high - bits);
  auto const chunk = static_cast<int>(cuda::std::min(count, chunk_limit));
  using sort = hipcub::DeviceRadixSort;
  std::size_t scratch_bytes{};
  if (sort::SortPairs(nullptr, scratch_bytes, static_cast<std::uint8_t const*>(nullptr),
                      static_cast<std::uint8_t*>(nullptr), input,
                      static_cast<Item*>(nullptr), chunk, 0, bits, queue) != hipSuccess) {
    return 0;
  }

  constexpr std::size_t alignment = 256;
  constexpr auto item_alignment = alignof(Item);
  auto const ids_bytes = 2 * static_cast<std::size_t>(chunk);
  auto const items_offset = (ids_bytes + item_alignment - 1) & ~(item_alignment - 1);
  auto const bytes = items_offset + static_cast<std::size_t>(chunk) * sizeof(Item);
  if (scratch_bytes > std::numeric_limits<std::size_t>::max() - bytes - (alignment - 1)) {
    return 0;
  }
  void* allocation{};
  if (hipMallocAsync(&allocation, bytes + scratch_bytes + alignment - 1, queue) != hipSuccess) {
    static_cast<void>(hipGetLastError());
    return 0;
  }
  auto const release = [queue](void* ptr) noexcept { static_cast<void>(hipFreeAsync(ptr, queue)); };
  std::unique_ptr<void, decltype(release)> storage{allocation, release};
  auto* ids = static_cast<std::uint8_t*>(storage.get());
  auto* sorted_ids = ids + chunk;
  auto* sorted = reinterpret_cast<Item*>(ids + items_offset);
  auto const end = reinterpret_cast<std::uintptr_t>(sorted + chunk);
  auto* scratch = reinterpret_cast<void*>((end + alignment - 1) & ~(alignment - 1));

  constexpr int threads = 256;
  for (index_type offset = 0; offset < count; offset += chunk) {
    auto const items = static_cast<int>(cuda::std::min(count - offset, static_cast<index_type>(chunk)));
    auto const grid = bulk_grid_limit_gfx938(grid_size(items, 1, 1, threads));
    mark_home_windows<threads><<<grid, threads, 0, queue>>>(
      input + offset, items, ids, shift, windows, key_of, hash);
    auto available_bytes = scratch_bytes;
    if (sort::SortPairs(scratch, available_bytes, ids, sorted_ids, input + offset, sorted,
                        items, 0, bits, queue) != hipSuccess) {
      return offset;
    }
    consume(sorted, items);
  }
  return count;
}

}  // namespace cuco::detail
