/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/cuda_runtime_api.h>
#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/atomic>
#include <cuda/std/bit>
#include <cuda/std/type_traits>
#if defined(__HIP_PLATFORM_NVIDIA__) || defined(__HIP_PLATFORM_NVCC__)
#include <cub/block/block_reduce.cuh>
#else
#include <hipcub/block/block_reduce.hpp>
namespace cub = hipcub;
#endif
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && __clang_major__ >= 22
  auto first_head  = atomic_slot{first[0]}.load(cuda::memory_order_relaxed);
  auto first_tail  = atomic_slot{first[1]}.load(cuda::memory_order_relaxed);
  auto second_head = atomic_slot{second[0]}.load(cuda::memory_order_relaxed);
  auto second_tail = atomic_slot{second[1]}.load(cuda::memory_order_relaxed);
  // Keep all four loads live together so AICC can issue them before waiting.
  asm volatile("" : "+v"(first_head), "+v"(first_tail), "+v"(second_head), "+v"(second_tail));
  auto free = static_cast<unsigned>(first_head == empty) |
              (static_cast<unsigned>(first_tail == empty) << 1) |
              (static_cast<unsigned>(second_head == empty) << 2) |
              (static_cast<unsigned>(second_tail == empty) << 3);
#else
  auto const is_empty = [empty](std::uint64_t& slot) {
    return static_cast<unsigned>(atomic_slot{slot}.load(cuda::memory_order_relaxed) == empty);
  };
  auto free = is_empty(first[0]) | (is_empty(first[1]) << 1) | (is_empty(second[0]) << 2) |
              (is_empty(second[1]) << 3);
#endif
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

template <cuda::thread_scope Scope, class Slot, class Key, class Hash>
__device__ inline bool claim_remaining(Slot* slots,
                                      std::uint32_t home,
                                      unsigned preferred,
                                      std::uint64_t empty,
                                      std::uint64_t value,
                                      Key key,
                                      Hash secondary_hash,
                                      gfx938_bucket_divisor buckets,
                                      gfx938_bucket_divisor steps)
{
  using atomic_slot = cuda::atomic_ref<std::uint64_t, Scope>;
  auto bucket = home;
  std::uint32_t step = 0;
  do {
    auto* cells = reinterpret_cast<std::uint64_t*>(slots + std::size_t{bucket} * 16);
    // The two primary CAS attempts already observed an occupied preferred group.
    for (auto group = step == 0 ? 1u : 0u; group < 8; ++group) {
      auto* pair = cells + ((preferred + group) & 7u) * 2;
      // A filled tail implies a filled head in this erase-free layout.
      if (atomic_slot{pair[1]}.load(cuda::memory_order_relaxed) != empty) { continue; }
      auto expected = empty;
      if (atomic_slot{pair[0]}.compare_exchange_strong(expected, value, cuda::memory_order_relaxed)) {
        return true;
      }
      expected = empty;
      if (atomic_slot{pair[1]}.compare_exchange_strong(expected, value, cuda::memory_order_relaxed)) {
        return true;
      }
    }
    if (step == 0) { step = 1 + steps.remainder(secondary_hash(key)); }
    auto const wrap = buckets.divisor - step;
    bucket = bucket >= wrap ? bucket - wrap : bucket + step;
  } while (bucket != home);
  return false;
}

template <int Threads, cuda::thread_scope Scope, bool Masked, class InputIt, class Ref, class Hash,
          class StencilIt, class Predicate, class Counter>
CUCO_KERNEL __launch_bounds__(Threads) void insert(InputIt first,
                                                   std::int64_t n,
                                                   Ref ref,
                                                   Hash primary_hash,
                                                   Hash secondary_hash,
                                                   gfx938_bucket_divisor buckets,
                                                   gfx938_bucket_divisor steps,
                                                   StencilIt stencil,
                                                   Predicate pred,
                                                   Counter* counter)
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
  constexpr bool counted = !cuda::std::is_void_v<Counter>;
  using size_type = typename Ref::size_type;
  [[maybe_unused]] size_type inserted{};

  for (auto base = start; base < n; base += stride) {
    auto const i = base + lane;
    bool pending = i < n;
    if constexpr (Masked) {
      pending = pending && static_cast<bool>(pred(*(stencil + i)));
    }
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
          if constexpr (counted) { ++inserted; }
          break;
        }
      }
    }

    // Let a few unresolved lanes finish independently without tile-wide broadcasts.
    if (__popcll(__ballot(pending)) <= HIPCO_DEVICE_WAVEFRONT_SIZE / 16) {
      if (pending) {
        [[maybe_unused]] auto const success =
          claim_remaining<Scope>(slots, home, preferred, empty_bits, bits, item.first,
                                 secondary_hash, buckets, steps);
        if constexpr (counted) { inserted += success; }
      }
      continue;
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
        if (claim_window<Scope>(tile, slots, bucket, rotation, empty_bits, pair_bits)) {
          if constexpr (counted) { inserted += lane == static_cast<unsigned>(owner); }
          break;
        }
        if (step == 0) { step = 1 + steps.remainder(secondary_hash(key)); }
        auto const wrap = buckets.divisor - step;
        bucket = bucket >= wrap ? bucket - wrap : bucket + step;
      } while (bucket != initial);
      remaining &= remaining - 1;
    }
  }

  if constexpr (counted) {
    using reduction = cub::BlockReduce<size_type, Threads>;
    __shared__ typename reduction::TempStorage scratch;
    auto const total = reduction(scratch).Sum(inserted);
    if (threadIdx.x == 0 && total != 0) {
      counter->fetch_add(total, cuda::memory_order_relaxed);
    }
  }
}

}  // namespace cuco::detail::gfx938_multimap
