/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/static_multimap/gfx938_bucket.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/atomic>
#include <cuda/std/bit>
#include <hip/hip_cooperative_groups.h>

namespace cuco::detail::gfx938_multimap {

template <cuda::thread_scope Scope, class Tile, class Slot>
__device__ inline bool claim_window(Tile tile,
                                    Slot* slots,
                                    std::uint32_t bucket,
                                    unsigned preferred,
                                    std::uint64_t empty,
                                    std::uint64_t value)
{
  using atomic_slot = cuda::atomic_ref<std::uint64_t, Scope>;
  auto const lane = tile.thread_rank();
  auto const first_group  = (preferred + 2 * lane) & 7u;
  auto const second_group = (first_group + 1) & 7u;
  auto* first = reinterpret_cast<std::uint64_t*>(slots + std::size_t{bucket} * 16 + first_group * 2);
  auto* second = reinterpret_cast<std::uint64_t*>(slots + std::size_t{bucket} * 16 + second_group * 2);
  auto const is_empty = [empty](std::uint64_t& slot) {
    return static_cast<unsigned>(atomic_slot{slot}.load(cuda::memory_order_relaxed) == empty);
  };
  auto free = is_empty(first[0]) | (is_empty(first[1]) << 1) | (is_empty(second[0]) << 2) |
              (is_empty(second[1]) << 3);
  while (auto const available = tile.ballot(free != 0)) {
    auto const owner = static_cast<unsigned>(__ffs(static_cast<int>(available)) - 1);
    bool inserted = false;
    if (lane == owner) {
      // Each lane claims the earlier empty slot in a two-slot group first.
      auto const which = __ffs(static_cast<int>(free)) - 1;
      free &= ~(1u << which);
      auto* address = which < 2 ? first + which : second + (which - 2);
      auto expected = empty;
      inserted =
        atomic_slot{*address}.compare_exchange_strong(expected, value, cuda::memory_order_relaxed);
    }
    if (tile.any(inserted)) { return true; }
  }
  return false;
}

template <int Threads, cuda::thread_scope Scope, class InputIt, class Ref, class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void insert(InputIt first,
                                                   std::int64_t n,
                                                   Ref ref,
                                                   Hash primary_hash,
                                                   Hash secondary_hash,
                                                   bucket_divisor buckets,
                                                   bucket_divisor steps)
{
  namespace cg = cooperative_groups;
  constexpr unsigned lanes = 4;
  using pair_type = typename Ref::value_type;
  using atomic_slot = cuda::atomic_ref<std::uint64_t, Scope>;
  static_assert(sizeof(pair_type) == sizeof(std::uint64_t));
  auto const tile = cg::tiled_partition<lanes>(cg::this_thread_block());
  auto const lane = tile.thread_rank();
  auto* slots     = ref.storage_ref().data();
  pair_type const empty{ref.empty_key_sentinel(), ref.empty_value_sentinel()};
  auto const empty_bits = cuda::std::bit_cast<std::uint64_t>(empty);
  auto const start = static_cast<std::int64_t>(blockIdx.x) * Threads + threadIdx.x - lane;
  auto const stride = static_cast<std::int64_t>(gridDim.x) * Threads;

  for (auto base = start; base < n; base += stride) {
    auto const i = base + lane;
    bool pending = i < n;
    auto const item = pending ? pair_type{*(first + i)} : empty;
    auto const bits = cuda::std::bit_cast<std::uint64_t>(item);
    auto const home = buckets.remainder(primary_hash(item.first));
    auto const preferred = (static_cast<std::uint32_t>(i) * 2654435761u) >> 29;

    if (pending) {
      // Scatter competing keys across the eight two-slot lanes of the primary window.
      auto* cells = reinterpret_cast<std::uint64_t*>(slots + std::size_t{home} * 16 + preferred * 2);
#pragma unroll
      for (unsigned j = 0; j < 2; ++j) {
        // Readers may stop at the first empty slot in a lane. Reserve slot one only after
        // the strong CAS on slot zero has observed an occupied slot.
        auto expected = empty_bits;
        if (atomic_slot{cells[j]}.compare_exchange_strong(expected, bits, cuda::memory_order_relaxed)) {
          pending = false;
          break;
        }
      }
    }

    // All lanes help each unresolved pair. Exhaust the current window before advancing,
    // so existing readers can still stop when they encounter an empty slot.
    auto remaining = tile.ballot(pending);
    while (remaining) {
      auto const owner = __ffs(static_cast<int>(remaining)) - 1;
      auto const pair_bits = tile.shfl(bits, owner);
      auto const key = tile.shfl(item.first, owner);
      auto const rotation = tile.shfl(preferred, owner);
      auto const initial = tile.shfl(home, owner);
      auto bucket = initial;
      std::uint32_t step = 0;
      do {
        if (claim_window<Scope>(tile, slots, bucket, rotation, empty_bits, pair_bits)) { break; }
        if (step == 0) { step = 1 + steps.remainder(secondary_hash(key)); }
        auto const wrap = buckets.divisor - step;
        bucket = bucket >= wrap ? bucket - wrap : bucket + step;
      } while (bucket != initial);
      remaining &= remaining - 1;
    }
  }
}

}  // namespace cuco::detail::gfx938_multimap
