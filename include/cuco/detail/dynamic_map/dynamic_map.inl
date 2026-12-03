// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuco/detail/error.hpp>
#include <cuco/detail/utils.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>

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
  : map_{initial_capacity, empty_key_sentinel, empty_value_sentinel, pred,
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
  : map_{initial_capacity, empty_key_sentinel, empty_value_sentinel, erased_key_sentinel, pred,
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
  prepare_insert(incoming, stream);
  count_is_exact_ = false;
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
  prepare_insert(incoming, stream);
  count_is_exact_ = false;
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
  prepare_insert(incoming, stream);
  count_is_exact_ = false;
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
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::prepare_insert(
  cuco::detail::index_type incoming, cuda::stream_ref stream)
{
  constexpr auto max_size = std::numeric_limits<size_type>::max();
  CUCO_EXPECTS(incoming > 0 &&
                 static_cast<std::uintmax_t>(incoming) <= max_size,
               "Invalid number of input keys for dynamic map growth");
  auto const count = static_cast<size_type>(incoming);
  auto const load_limit = map_.capacity() / 2;
  // size() scans the slot array. Recount only when a conservative bound would force growth.
  if (!count_is_exact_ && (count > load_limit || size_bound_ > load_limit - count)) {
    size_bound_ = map_.size(stream);
    count_is_exact_ = true;
  }
  CUCO_EXPECTS(count <= max_size - size_bound_, "Requested dynamic map size overflows");
  auto const upper = size_bound_ + count;
  reserve(upper, stream);
  if (has_erased_slots_) {
    // The static upsert kernels expect an empty slot when reserving a new key.
    // Rehash once after erasing so a tombstone cannot hide an existing key later in a probe.
    map_.rehash(stream);
    has_erased_slots_ = false;
  }
  // Record the upper bound before writing, in case the operation reports an error after a write.
  size_bound_ = upper;
}

}  // namespace cuco::experimental
