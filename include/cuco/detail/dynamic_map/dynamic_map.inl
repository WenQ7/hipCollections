// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuco/detail/error.hpp>
#include <cuco/detail/utils.hpp>

#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
#if defined(__HIP_PLATFORM_NVIDIA__) || defined(__HIP_PLATFORM_NVCC__)
#include <cub/block/block_reduce.cuh>
#else
#include <hipcub/block/block_reduce.hpp>
namespace cub = hipcub;
#endif
#endif

#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
namespace cuco::detail {

template <int BlockSize, class InputIt, class Op, class Ref, class Counter>
CUCO_KERNEL __launch_bounds__(BlockSize) void dynamic_map_counted_insert_or_apply(
  InputIt first, cuco::detail::index_type count, Op op, Ref ref, Counter* counter)
{
  constexpr auto width = Ref::cg_size;
  auto const tile =
    cooperative_groups::tiled_partition<width>(cooperative_groups::this_thread_block());
  auto const stride = cuco::detail::grid_stride() / width;
  typename Ref::size_type inserted{};
  for (auto i = cuco::detail::global_thread_id() / width; i < count; i += stride) {
    using input_type       = typename cuda::std::iterator_traits<InputIt>::value_type;
    input_type const value = *(first + i);
    auto const added       = ref.insert_or_apply(tile, value, op);
    inserted += added && tile.thread_rank() == 0;
  }
  using reduction = cub::BlockReduce<typename Ref::size_type, BlockSize>;
  __shared__ typename reduction::TempStorage scratch;
  auto const total = reduction(scratch).Sum(inserted);
  if (threadIdx.x == 0 && total != 0) { counter->fetch_add(total, cuda::memory_order_relaxed); }
}

}  // namespace cuco::detail
#endif

namespace cuco::experimental {

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
constexpr dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::dynamic_map(
  Extent initial_capacity,
  empty_key<Key> empty_key_sentinel,
  empty_value<T> empty_value_sentinel,
  KeyEqual const& pred,
  ProbingScheme const& probing_scheme,
  cuda_thread_scope<Scope> scope,
  Storage storage,
  Allocator const& alloc,
  cuda::stream_ref stream)
  : map_{initial_capacity, empty_key_sentinel, empty_value_sentinel, storage_key_equal{pred},
         probing_scheme, scope, storage, alloc, stream}
{
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
constexpr dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::dynamic_map(
  Extent initial_capacity,
  empty_key<Key> empty_key_sentinel,
  empty_value<T> empty_value_sentinel,
  erased_key<Key> erased_key_sentinel,
  KeyEqual const& pred,
  ProbingScheme const& probing_scheme,
  cuda_thread_scope<Scope> scope,
  Storage storage,
  Allocator const& alloc,
  cuda::stream_ref stream)
  : map_{initial_capacity, empty_key_sentinel, empty_value_sentinel, erased_key_sentinel,
         storage_key_equal{pred},
         probing_scheme, scope, storage, alloc, stream}
{
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::reserve(
  size_type size, cuda::stream_ref stream)
{
  auto const slots = map_.capacity();
  if (size <= slots / 2) { return; }

  // Keep enough empty slots for unsuccessful probes, including after large batch inserts.
  constexpr auto limit = std::numeric_limits<size_type>::max();
  CUCO_EXPECTS(size <= limit / 2, "Requested dynamic map capacity overflows");
  map_.rehash(std::max(size * 2, slots <= limit / 2 ? slots * 2 : slots), stream);
  has_erased_slots_ = false;
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
template <class InputIt>
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::insert(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  auto const incoming = cuco::detail::distance(first, last);
  if (incoming == 0) { return; }
  prepare_insert(incoming, stream);
  auto const was_exact = count_is_exact_;
  count_is_exact_ = false;
  auto const successes = map_.insert(first, last, stream);
  size_bound_ -= static_cast<size_type>(incoming) - successes;
  count_is_exact_ = was_exact;
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
template <class InputIt>
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::insert_or_assign(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  auto const incoming = cuco::detail::distance(first, last);
  if (incoming == 0) { return; }
  if (prepare_upsert(first, last, incoming, stream)) { count_is_exact_ = false; }
  map_.insert_or_assign(first, last, stream);
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
template <class InputIt, class FoundIt, class InsertedIt>
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::insert_and_find(
  InputIt first, InputIt last, FoundIt found, InsertedIt inserted, cuda::stream_ref stream)
{
  auto const incoming = cuco::detail::distance(first, last);
  if (incoming == 0) { return; }
  if (prepare_upsert(first, last, incoming, stream)) { count_is_exact_ = false; }
  map_.insert_and_find(first, last, found, inserted, stream);
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
template <class InputIt, class Op>
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::insert_or_apply(
  InputIt first, InputIt last, Op op, cuda::stream_ref stream)
{
  auto const incoming = cuco::detail::distance(first, last);
  if (incoming == 0) { return; }
#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
  auto const previous_capacity = map_.capacity();
#endif
  auto const reserved = prepare_upsert(first, last, incoming, stream);
#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
  auto const was_exact = count_is_exact_;
#endif
  if (reserved != 0) { count_is_exact_ = false; }
#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
  if constexpr (map_type::cg_size == 4 &&
                cuda::std::is_same_v<Allocator, cuco::cuda_allocator<value_type>>) {
    // Near the growth boundary, counting successful inserts avoids another membership pass or
    // rehash when a subsequent batch overlaps this one.
    constexpr cuco::detail::index_type min_counted_batch = 1 << 21;
    if (was_exact && !has_erased_slots_ && reserved != 0 && incoming >= min_counted_batch &&
        previous_capacity == map_.capacity() &&
        map_.capacity() / 2 - size_bound_ < static_cast<size_type>(incoming)) {
      if (!upsert_counter_) {
        upsert_counter_type* scratch{};
        auto const status = cudaMalloc(&scratch, sizeof(upsert_counter_type));
        if (status == cudaErrorMemoryAllocation) {
          // Tracking the exact count is optional when the table already has space.
          static_cast<void>(cudaGetLastError());
        } else {
          CUCO_CUDA_TRY(status);
          upsert_counter_.reset(scratch);
        }
      }
      if (upsert_counter_) {
        static_assert(sizeof(upsert_counter_type) == sizeof(size_type));
        auto* const counter = upsert_counter_.get();
        CUCO_CUDA_TRY(cudaMemsetAsync(counter, 0, sizeof(size_type), stream.get()));
        constexpr auto threads = cuco::detail::default_block_size();
        auto const grid = cuco::detail::grid_size(incoming, map_type::cg_size, 1, threads);
        cuco::detail::dynamic_map_counted_insert_or_apply<threads>
          <<<grid, threads, 0, stream.get()>>>(
            first, incoming, op, map_.ref(cuco::op::insert_or_apply), counter);
        CUCO_CUDA_TRY(cudaGetLastError());
        size_type inserted{};
        CUCO_CUDA_TRY(cudaMemcpyAsync(
          &inserted, counter, sizeof(inserted), cudaMemcpyDeviceToHost, stream.get()));
        stream.wait();
        CUCO_EXPECTS(inserted <= static_cast<size_type>(reserved), "Invalid upsert insertion count");
        size_bound_ -= static_cast<size_type>(reserved) - inserted;
        count_is_exact_ = true;
        return;
      }
    }
  }
#endif
  map_.insert_or_apply(first, last, op, stream);
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
template <class InputIt>
cuco::detail::index_type
dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::prepare_upsert(
  [[maybe_unused]] InputIt first,
  [[maybe_unused]] InputIt last,
  cuco::detail::index_type incoming,
  cuda::stream_ref stream)
{
#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
  using input_value = typename cuda::std::iterator_traits<InputIt>::value_type;
  if constexpr (cuda::std::is_same_v<input_value, value_type>) {
    constexpr size_type samples = 1024;
    auto const load_limit = map_.capacity() / 2;
    if (load_limit >= (1u << 20) && size_bound_ != 0 && size_bound_ <= load_limit &&
        static_cast<std::uintmax_t>(incoming) <= std::numeric_limits<size_type>::max()) {
      auto const count = static_cast<size_type>(incoming);
      auto const spare = load_limit - size_bound_;
      if (count > spare) {
        auto const required_hits = count - spare;
        auto const worth_counting = [&] {
          if (count <= samples) { return true; }
          // Read one key from each interval when the incoming upper bound would force growth.
          auto const step = count / samples;
          auto const key_at = [first, step] __device__(size_type index) {
            auto const offset = (index * 0x9e3779b97f4a7c15ull) % step;
            value_type const value{*(first + index * step + offset)};
            return value.first;
          };
          auto const begin = thrust::make_transform_iterator(
            thrust::make_counting_iterator(size_type{0}), key_at);
          auto const hits = map_.count(begin, begin + samples, stream);
          auto const estimated_hits = hits * step + hits * (count % samples) / samples;
          if (required_hits <= estimated_hits) { return true; }
          auto const deficit = required_hits - estimated_hits;
          auto const sample_deficit = std::uint64_t{1} + (deficit - 1) / step;
          // Allow one estimated standard deviation near the growth boundary.
          // The precise count below still determines whether the keys fit.
          auto const variance = hits * (samples - hits);
          return sample_deficit * sample_deficit * samples <= variance;
        }();
        if (worth_counting) {
          auto const key = [] __device__(value_type const& value) { return value.first; };
          auto const hits = map_.count(thrust::make_transform_iterator(first, key),
                                       thrust::make_transform_iterator(last, key), stream);
          // Each miss reserves one slot even when the batch repeats a missing key.
          incoming -= static_cast<cuco::detail::index_type>(hits);
        }
      }
    }
  }
#endif
  prepare_insert(incoming, stream);
  // The full membership pass can prove that the batch only updates existing keys.
  return incoming;
}

template <typename Key,
          typename T,
          typename Extent,
          cuda::thread_scope Scope,
          typename KeyEqual,
          typename ProbingScheme,
          typename Allocator,
          typename Storage>
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::prepare_insert(
  cuco::detail::index_type incoming, cuda::stream_ref stream)
{
  constexpr auto max_size = std::numeric_limits<size_type>::max();
  CUCO_EXPECTS(incoming >= 0 &&
                 static_cast<std::uintmax_t>(incoming) <= max_size,
               "Invalid number of input keys for dynamic map growth");
  auto const count = static_cast<size_type>(incoming);
  auto const load_limit = map_.capacity() / 2;
  auto const needs_space = count > load_limit || size_bound_ > load_limit - count;
  auto bound = size_bound_;
  auto exact = count_is_exact_;
  if (needs_space && !exact) {
    bound = map_.size(stream);
    exact = true;
  }
  CUCO_EXPECTS(count <= max_size - bound, "Requested dynamic map size overflows");
  auto const upper = bound + count;
  reserve(upper, stream);
  if (needs_space && has_erased_slots_) {
    // Count erased slots against the load limit until a rebuild releases them.
    map_.rehash(stream);
    has_erased_slots_ = false;
  }
  // Record the upper bound before writing, in case the operation reports an error after a write.
  size_bound_ = upper;
  count_is_exact_ = exact;
}

}  // namespace cuco::experimental
