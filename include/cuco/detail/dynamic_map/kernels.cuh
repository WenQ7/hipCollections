/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <cuco/detail/bitwise_compare.cuh>
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#endif
#include <cuco/detail/utility/cuda.cuh>

#if defined(__HIP_PLATFORM_NVIDIA__) or defined(__HIP_PLATFORM_NVCC__)
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#else
#include <hipcub/block/block_reduce.hpp>
#include <hipcub/block/block_scan.hpp>
namespace cub = hipcub;
#endif

#include <cuda/atomic>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/bit>
#include <cuda/std/iterator>

#if defined(__HIP_PLATFORM_NVIDIA__) or defined(__HIP_PLATFORM_NVCC__)
#include <cooperative_groups.h>
#else
#include <hip/hip_cooperative_groups.h>
#endif

namespace cuco::detail::dynamic_map_ns {
namespace cg = cooperative_groups;

CUCO_SUPPRESS_KERNEL_WARNINGS

/**
 * @brief Inserts key/value pairs into the map, checking all submaps for duplicates.
 *
 * For each key, checks all submaps except the target for existing keys. Only inserts
 * if the key doesn't exist in any other submap.
 *
 * @tparam CGSize Cooperative group size
 * @tparam BlockSize The number of threads in the thread block
 * @tparam InputIt Device accessible input iterator
 * @tparam AtomicT Atomic counter type
 * @tparam Ref Type of submap device ref with both contains and insert capabilities
 *
 * @param first Beginning of the sequence of key/value pairs
 * @param n Number of keys
 * @param num_successes Pointer to atomic counter for successful insertions
 * @param submap_refs Array of submap refs (with contains and insert ops)
 * @param insert_idx Index of the submap we're inserting into
 * @param num_submaps Total number of submaps
 */
template <int CGSize, int BlockSize, typename InputIt, typename AtomicT, typename Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void insert(
  InputIt first,
  cuco::detail::index_type n,
  AtomicT* num_successes,
  Ref* submap_refs,
  uint32_t insert_idx,
  uint32_t num_submaps)
{
  using BlockReduce = cub::BlockReduce<std::size_t, BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  std::size_t thread_num_successes = 0;

  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  while (idx < n) {
    typename cuda::std::iterator_traits<InputIt>::value_type const pair{*(first + idx)};
    bool exists = false;

    if constexpr (CGSize == 1) {
      for (uint32_t i = 0; i < num_submaps && !exists; ++i) {
        if (i != insert_idx) { exists = submap_refs[i].contains(pair.first); }
      }

      if (!exists) {
        if (submap_refs[insert_idx].insert(pair)) { ++thread_num_successes; }
      }
    } else {
      auto const tile = cg::tiled_partition<CGSize>(cg::this_thread_block());

      for (uint32_t i = 0; i < num_submaps && !exists; ++i) {
        if (i != insert_idx) { exists = submap_refs[i].contains(tile, pair.first); }
      }
      tile.sync();

      if (!exists) {
        if (submap_refs[insert_idx].insert(tile, pair) && tile.thread_rank() == 0) {
          ++thread_num_successes;
        }
      }
    }
    idx += loop_stride;
  }

  // Aggregate success count
  std::size_t const block_num_successes = BlockReduce(temp_storage).Sum(thread_num_successes);
  if (threadIdx.x == 0) {
    num_successes->fetch_add(block_num_successes, cuda::std::memory_order_relaxed);
  }
}

/**
 * @brief Inserts or assigns key/value pairs, checking all submaps.
 *
 * For each key, checks all submaps. If found, assigns the new value. If not found,
 * inserts into the target submap. Only counts new insertions (not assignments).
 *
 * @tparam CGSize Cooperative group size
 * @tparam BlockSize The number of threads in the thread block
 * @tparam InputIt Device accessible input iterator
 * @tparam AtomicT Atomic counter type
 * @tparam Ref Type of submap device ref with contains, insert, and insert_or_assign capabilities
 *
 * @param first Beginning of the sequence of key/value pairs
 * @param n Number of keys
 * @param num_insertions Pointer to atomic counter for new insertions (not assignments)
 * @param submap_refs Array of submap refs
 * @param insert_idx Index of the submap to insert into if key not found
 * @param num_submaps Total number of submaps
 */
template <int CGSize, int BlockSize, typename InputIt, typename AtomicT, typename Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void insert_or_assign(
  InputIt first,
  cuco::detail::index_type n,
  AtomicT* num_insertions,
  Ref* submap_refs,
  uint32_t insert_idx,
  uint32_t num_submaps)
{
  using BlockReduce = cub::BlockReduce<std::size_t, BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  std::size_t thread_num_insertions = 0;

  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  while (idx < n) {
    typename cuda::std::iterator_traits<InputIt>::value_type const pair{*(first + idx)};
    bool found = false;

    if constexpr (CGSize == 1) {
      for (uint32_t i = 0; i < num_submaps && !found; ++i) {
        if (submap_refs[i].contains(pair.first)) {
          submap_refs[i].insert_or_assign(pair);
          found = true;
        }
      }

      if (!found) {
        if (submap_refs[insert_idx].insert(pair)) { ++thread_num_insertions; }
      }
    } else {
      auto const tile = cg::tiled_partition<CGSize>(cg::this_thread_block());

      for (uint32_t i = 0; i < num_submaps && !found; ++i) {
        if (submap_refs[i].contains(tile, pair.first)) {
          submap_refs[i].insert_or_assign(tile, pair);
          found = true;
        }
      }
      tile.sync();

      if (!found) {
        if (submap_refs[insert_idx].insert(tile, pair) && tile.thread_rank() == 0) {
          ++thread_num_insertions;
        }
      }
    }
    idx += loop_stride;
  }

  // Aggregate insertion count
  std::size_t const block_num_insertions = BlockReduce(temp_storage).Sum(thread_num_insertions);
  if (threadIdx.x == 0) {
    num_insertions->fetch_add(block_num_insertions, cuda::std::memory_order_relaxed);
  }
}

/**
 * @brief Erases keys from all submaps.
 *
 * For each key, attempts to erase from all submaps. Tracks total erased count.
 *
 * @tparam CGSize Cooperative group size
 * @tparam BlockSize The number of threads in the thread block
 * @tparam InputIt Device accessible input iterator
 * @tparam AtomicT Atomic counter type
 * @tparam Ref Type of submap device ref with erase capability
 *
 * @param first Beginning of the sequence of keys
 * @param n Number of keys
 * @param num_successes Pointer to atomic counter for successful erasures
 * @param submap_refs Array of submap refs for erase operations
 * @param num_submaps Total number of submaps
 */
template <int CGSize, int BlockSize, typename InputIt, typename AtomicT, typename Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void erase(
  InputIt first,
  cuco::detail::index_type n,
  AtomicT* num_successes,
  Ref* submap_refs,
  uint32_t num_submaps)
{
  using BlockReduce = cub::BlockReduce<std::size_t, BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  std::size_t thread_num_successes = 0;

  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  while (idx < n) {
    typename cuda::std::iterator_traits<InputIt>::value_type const key{*(first + idx)};

    if constexpr (CGSize == 1) {
      for (uint32_t i = 0; i < num_submaps; ++i) {
        if (submap_refs[i].erase(key)) {
          ++thread_num_successes;
          break;
        }
      }
    } else {
      auto const tile = cg::tiled_partition<CGSize>(cg::this_thread_block());

      for (uint32_t i = 0; i < num_submaps; ++i) {
        if (submap_refs[i].erase(tile, key)) {
          if (tile.thread_rank() == 0) { ++thread_num_successes; }
          break;
        }
      }
    }
    idx += loop_stride;
  }

  // Aggregate success count
  std::size_t const block_num_successes = BlockReduce(temp_storage).Sum(thread_num_successes);
  if (threadIdx.x == 0) {
    num_successes->fetch_add(block_num_successes, cuda::std::memory_order_relaxed);
  }
}

/**
 * @brief Finds the values corresponding to all keys in the range `[first, last)`.
 *
 * If the key `*(first + i)` exists in any submap, copies its associated value to `(output_begin +
 * i)`. Else, copies the empty value sentinel.
 *
 * @tparam CGSize Cooperative group size
 * @tparam BlockSize The number of threads in the thread block
 * @tparam InputIt Device accessible input iterator
 * @tparam OutputIt Device accessible output iterator
 * @tparam Ref Type of submap device ref
 *
 * @param first Beginning of the sequence of keys
 * @param n Number of keys
 * @param output_begin Beginning of the sequence of values retrieved for each key
 * @param submap_refs Array of submap device refs
 * @param num_submaps The number of submaps in the map
 */
template <int CGSize, int BlockSize, typename InputIt, typename OutputIt, typename Ref>
CUCO_KERNEL void find(InputIt first,
                      cuco::detail::index_type n,
                      OutputIt output_begin,
                      Ref const* submap_refs,
                      uint32_t num_submaps)
{
  auto const empty_value_sentinel = submap_refs[0].empty_value_sentinel();

  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  while (idx < n) {
    typename cuda::std::iterator_traits<InputIt>::value_type const key{*(first + idx)};
    auto found_value = empty_value_sentinel;

    if constexpr (CGSize == 1) {
      bool found = false;
      for (uint32_t i = 0; i < num_submaps && !found; ++i) {
        auto const result = submap_refs[i].find(key);
        if (result != submap_refs[i].end()) {
          found_value = result->second;
          found       = true;
        }
      }
      *(output_begin + idx) = found_value;
    } else {
      auto const tile = cg::tiled_partition<CGSize>(cg::this_thread_block());

#if defined(__HIP_PLATFORM_AMD__)
      if constexpr (Ref::bulk_find_payload_enabled) {
        for (uint32_t i = 0; i < num_submaps; ++i) {
          found_value = submap_refs[i].find_payload(tile, key);
          // The mapped sentinel is reserved. A hit can reuse the packed bucket's loaded value.
          if (found_value != empty_value_sentinel) { break; }
        }
      } else
#endif
      {
        bool found = false;
        for (uint32_t i = 0; i < num_submaps && !found; ++i) {
          auto const result = submap_refs[i].find(tile, key);
          if (result != submap_refs[i].end()) {
            found_value = result->second;
            found       = true;
          }
        }
      }

      if (tile.thread_rank() == 0) { *(output_begin + idx) = found_value; }
    }
    idx += loop_stride;
  }
}

/**
 * @brief Indicates whether the keys in the range `[first, first + n)` are contained in any submap.
 *
 * Writes a `bool` to `(output + i)` indicating if the key `*(first + i)` exists in the map.
 *
 * @tparam CGSize Cooperative group size
 * @tparam BlockSize The number of threads in the thread block
 * @tparam InputIt Device accessible input iterator
 * @tparam OutputIt Device accessible output iterator
 * @tparam Ref Type of submap device ref
 *
 * @param first Beginning of the sequence of keys
 * @param n Number of keys
 * @param output_begin Beginning of the sequence of booleans for the presence of each key
 * @param submap_refs Array of submap device refs
 * @param num_submaps The number of submaps in the map
 */
/**
 * @brief Retrieves all key-value pairs from all submaps.
 *
 * Iterates through all slots across all submaps, outputting non-empty/non-erased pairs.
 *
 * @tparam BlockSize The number of threads in the thread block
 * @tparam Key Key type
 * @tparam Value Mapped value type
 * @tparam KeyOut Device accessible output iterator for keys
 * @tparam ValueOut Device accessible output iterator for values
 * @tparam SlotT Slot type (cuco::pair<Key, Value>)
 * @tparam AtomicT Atomic counter type
 *
 * @param keys_out Beginning output iterator for keys
 * @param values_out Beginning output iterator for values
 * @param slot_arrays Array of pointers to each submap's slot storage
 * @param num_submaps Number of submaps
 * @param total_capacity Total number of slots across all submaps
 * @param num_out Pointer to atomic counter for number of retrieved pairs
 * @param capacity_prefix_sum Prefix sum of submap capacities
 * @param empty_key_sentinel Sentinel value for empty key
 * @param erased_key_sentinel Sentinel value for erased key
 */
template <int BlockSize,
          typename Key,
          typename Value,
          typename KeyOut,
          typename ValueOut,
          typename SlotT,
          typename AtomicT>
CUCO_KERNEL void retrieve_all(KeyOut keys_out,
                              ValueOut values_out,
                              SlotT const* const* slot_arrays,
                              uint32_t num_submaps,
                              cuco::detail::index_type total_capacity,
                              AtomicT* num_out,
                              cuco::detail::index_type const* capacity_prefix_sum,
                              Key empty_key_sentinel,
                              Key erased_key_sentinel)
{
  using BlockScan = cub::BlockScan<unsigned int, BlockSize>;
  __shared__ typename BlockScan::TempStorage scan_temp_storage;
  __shared__ unsigned int block_base;

  auto idx = cuco::detail::global_thread_id();

  while ((idx - threadIdx.x) < total_capacity) {
    // Determine which submap this slot belongs to
    uint32_t submap_idx = 0;
    auto submap_offset  = idx;

    if (idx < total_capacity) {
      while (submap_idx < num_submaps && idx >= capacity_prefix_sum[submap_idx]) {
        ++submap_idx;
      }
      if (submap_idx > 0) { submap_offset = idx - capacity_prefix_sum[submap_idx - 1]; }
    }

    // Check if slot is filled (not empty and not erased)
    bool is_filled = false;
    Key key{};
    Value value{};

    if (idx < total_capacity && submap_idx < num_submaps) {
      auto const& slot = slot_arrays[submap_idx][submap_offset];
      // Use atomic_ref for thread-safe read
      cuda::atomic_ref<Key const, cuda::thread_scope_device> key_ref(slot.first);
      key       = key_ref.load(cuda::std::memory_order_relaxed);
      is_filled = !cuco::detail::bitwise_compare(key, empty_key_sentinel) &&
                  !cuco::detail::bitwise_compare(key, erased_key_sentinel);
      if (is_filled) {
        cuda::atomic_ref<Value const, cuda::thread_scope_device> value_ref(slot.second);
        value = value_ref.load(cuda::std::memory_order_relaxed);
      }
    }

    // Block scan to compute output positions
    unsigned int local_idx   = 0;
    unsigned int block_valid = 0;
    BlockScan(scan_temp_storage).ExclusiveSum(is_filled ? 1u : 0u, local_idx, block_valid);

    if (threadIdx.x == 0) {
      block_base = num_out->fetch_add(block_valid, cuda::std::memory_order_relaxed);
    }
    __syncthreads();

    if (is_filled) {
      keys_out[block_base + local_idx]   = key;
      values_out[block_base + local_idx] = value;
    }

    idx += cuco::detail::grid_stride();
  }
}

#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
template <class Slot>
struct packed_find_submap {
  Slot const* slots;
  gfx938_bucket_divisor windows;
};

struct cached_probe_hash {
  std::uint32_t value;
  __device__ std::uint32_t operator()(std::int32_t) const { return value; }
};

template <int Threads, class InputIt, class Counter, class Ref>
CUCO_KERNEL __launch_bounds__(Threads) void insert_two_submaps(
  InputIt first, cuco::detail::index_type n, Counter* counter, Ref target, Ref other)
{
  constexpr int tile_size = 4;
  auto const tile = cg::tiled_partition<tile_size>(cg::this_thread_block());
  auto const stride = cuco::detail::grid_stride() / tile_size;
  std::size_t local_count = 0;
  for (auto i = cuco::detail::global_thread_id() / tile_size; i < n; i += stride) {
    typename Ref::value_type const pair{*(first + i)};
    auto const hash = cached_probe_hash{target.hash_function()(pair.first)};
    if (!other.rebind_hash_function(hash).contains(tile, pair.first)) {
      if (target.rebind_hash_function(hash).insert(tile, pair) && tile.thread_rank() == 0) {
        ++local_count;
      }
    }
  }
  using reducer = cub::BlockReduce<std::size_t, Threads>;
  __shared__ typename reducer::TempStorage scratch;
  auto const count = reducer(scratch).Sum(local_count);
  if (threadIdx.x == 0 && count != 0) {
    counter->fetch_add(count, cuda::memory_order_relaxed);
  }
}

template <int Threads, class Slot, class InputIt, class OutputIt, class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void find_parallel_submaps(
  InputIt first,
  cuco::detail::index_type n,
  OutputIt output,
  packed_find_submap<Slot> first_map,
  packed_find_submap<Slot> second_map,
  Hash hash,
  std::int32_t empty_key,
  std::int32_t erased_key,
  std::int32_t empty_value)
{
  auto const block = cg::this_thread_block();
  auto const tile = cg::tiled_partition<4>(block);
  auto const half = cg::tiled_partition<2>(block);
  auto const rank = tile.thread_rank();
  auto const map = rank < 2 ? first_map : second_map;
  auto const stride = cuco::detail::grid_stride() / 4;
  for (auto i = cuco::detail::global_thread_id() / 4; i < n; i += stride) {
    auto const key = *(first + i);
    auto result = empty_value;
    if (key != empty_key && key != erased_key) {
      auto const home = map.windows.remainder(hash(key));
      auto window = home;
      bool active = true;
      do {
        bool matched = false;
        auto value = empty_value;
        if (active) {
          Slot slots[2];
          auto const* address = map.slots + std::size_t{window} * 4 + half.thread_rank() * 2;
          __builtin_memcpy(slots, __builtin_assume_aligned(address, 16), sizeof(slots));
          auto const first_match = slots[0].first == key;
          matched = first_match || slots[1].first == key;
          value = first_match ? slots[0].second : slots[1].second;
          active = !half.any(slots[0].first == empty_key || slots[1].first == empty_key);
          if (++window == map.windows.divisor) { window = 0; }
          active &= window != home;
        }
        auto const hits = tile.ballot(matched);
        if (hits != 0) {
          result = tile.shfl(value, __ffs(static_cast<int>(hits)) - 1);
          break;
        }
      } while (tile.any(active));
    }
    if (rank == 0) { *(output + i) = result; }
  }
}

template <int Threads, class Slot, class InputIt, class OutputIt, class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void find_quad_submaps(
  InputIt first,
  cuco::detail::index_type n,
  OutputIt output,
  packed_find_submap<Slot> first_map,
  packed_find_submap<Slot> second_map,
  Hash hash,
  std::int32_t empty_key,
  std::int32_t erased_key,
  std::int32_t empty_value)
{
  using bits_type   = std::uint64_t;
  using atomic_slot = cuda::atomic_ref<bits_type const, cuda::thread_scope_device>;
  static_assert(alignof(Slot) >= atomic_slot::required_alignment);
  constexpr int tile_size         = 4;
  constexpr int queries_per_block = Threads / tile_size * 4;
  auto const tile = cg::tiled_partition<tile_size>(cg::this_thread_block());
  auto const rank = tile.thread_rank();
  auto const blocks_span = static_cast<cuco::detail::index_type>(gridDim.x) * queries_per_block;
  auto const chunk = (n / blocks_span + (n % blocks_span != 0)) * queries_per_block;
  auto const start = static_cast<cuco::detail::index_type>(blockIdx.x) * chunk;
  auto const end   = cuda::std::min(n, start + chunk);

  auto const read = [&](packed_find_submap<Slot> map, std::uint32_t window) {
    auto const* address        = map.slots + std::size_t{window} * tile_size + rank;
    auto const* packed_address = reinterpret_cast<bits_type const*>(address);
    return atomic_slot{*packed_address}.load(cuda::memory_order_relaxed);
  };
  auto const finish = [&](packed_find_submap<Slot> map,
                         std::uint32_t home,
                         std::int32_t key,
                         bits_type bits) {
    auto window = home;
    do {
      auto const slot = cuda::std::bit_cast<Slot>(bits);
      auto const hits = tile.ballot(slot.first == key);
      if (hits != 0) { return tile.shfl(slot.second, __ffs(static_cast<int>(hits)) - 1); }
      if (tile.any(slot.first == empty_key)) { return empty_value; }
      if (++window == map.windows.divisor) { window = 0; }
      if (window == home) { return empty_value; }
      bits = read(map, window);
    } while (true);
  };

  for (auto i = start + (threadIdx.x / tile_size) * 4; i < end; i += queries_per_block) {
    // Each lane loads and hashes one query, then shares it with the other lanes.
    auto const own = i + rank < end ? static_cast<std::int32_t>(*(first + i + rank)) : empty_key;
    auto const hashed = hash(own);
    std::int32_t keys[4], result[4];
    std::uint32_t hashes[4], home[4];
    bits_type words[4];
    bool active[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      keys[j] = tile.shfl(own, j);
      hashes[j] = tile.shfl(hashed, j);
      active[j] = keys[j] != empty_key && keys[j] != erased_key;
      home[j] = first_map.windows.remainder(hashes[j]);
      words[j] = active[j] ? read(first_map, home[j]) : bits_type{};
    }
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(words[0]), "+v"(words[1]), "+v"(words[2]), "+v"(words[3]));
#endif
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      result[j] = active[j] ? finish(first_map, home[j], keys[j], words[j]) : empty_value;
      active[j] &= result[j] == empty_value;
    }
    // Only queries that missed the first submap load a window from the second.
    if (active[0] || active[1] || active[2] || active[3]) {
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        home[j] = second_map.windows.remainder(hashes[j]);
        words[j] = active[j] ? read(second_map, home[j]) : bits_type{};
      }
#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("" : "+v"(words[0]), "+v"(words[1]), "+v"(words[2]), "+v"(words[3]));
#endif
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        if (active[j]) { result[j] = finish(second_map, home[j], keys[j], words[j]); }
      }
    }
    if (rank == 0) {
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        if (i + j < end) { *(output + i + j) = result[j]; }
      }
    }
  }
}

template <int Threads, class Slot, class InputIt, class OutputIt, class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void find_packed_windows(
  InputIt first,
  cuco::detail::index_type n,
  OutputIt output,
  packed_find_submap<Slot> const* submaps,
  std::uint32_t num_submaps,
  Hash hash,
  std::int32_t empty_key,
  std::int32_t erased_key,
  std::int32_t empty_value)
{
  // Four-lane linear probing visits consecutive groups of four slots.
  constexpr int slots_per_window = 4;
  auto const stride = cuco::detail::grid_stride();
  for (auto i = cuco::detail::global_thread_id(); i < n; i += stride) {
    auto const key = *(first + i);
    auto result = empty_value;
    bool found = false;
    if (key != empty_key && key != erased_key) {
      auto const hashed = hash(key);
      for (std::uint32_t map_idx = 0; map_idx < num_submaps && !found; ++map_idx) {
        auto const submap = submaps[map_idx];
        auto const first_window = submap.windows.remainder(hashed);
        auto window = first_window;
        do {
          Slot candidates[slots_per_window];
          auto const* address = submap.slots + std::size_t{window} * slots_per_window;
          __builtin_memcpy(candidates, __builtin_assume_aligned(address, 16), sizeof(candidates));
          bool saw_empty = false;
#pragma unroll
          for (int lane = 0; lane < slots_per_window; ++lane) {
            auto const slot = candidates[lane];
            if (slot.first == key) {
              result = slot.second;
              found = true;
            }
            saw_empty |= slot.first == empty_key;
          }
          if (found || saw_empty) { break; }
          if (++window == submap.windows.divisor) { window = 0; }
        } while (window != first_window);
      }
    }
    *(output + i) = result;
  }
}
#endif

template <int CGSize, int BlockSize, typename InputIt, typename OutputIt, typename Ref>
CUCO_KERNEL void contains(InputIt first,
                          cuco::detail::index_type n,
                          OutputIt output_begin,
                          Ref const* submap_refs,
                          uint32_t num_submaps)
{
  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  while (idx < n) {
    typename cuda::std::iterator_traits<InputIt>::value_type const key{*(first + idx)};
    bool found = false;

    if constexpr (CGSize == 1) {
      for (uint32_t i = 0; i < num_submaps && !found; ++i) {
        found = submap_refs[i].contains(key);
      }
      *(output_begin + idx) = found;
    } else {
      auto const tile = cg::tiled_partition<CGSize>(cg::this_thread_block());

      for (uint32_t i = 0; i < num_submaps && !found; ++i) {
        found = submap_refs[i].contains(tile, key);
      }

      if (tile.thread_rank() == 0) { *(output_begin + idx) = found; }
    }
    idx += loop_stride;
  }
}

}  // namespace cuco::detail::dynamic_map_ns
