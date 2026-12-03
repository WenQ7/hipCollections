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
  reserve_for_insert(incoming, stream);
  map_.insert(first, last, stream);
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
  reserve_for_insert(incoming, stream);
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
void dynamic_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>::reserve_for_insert(
  cuco::detail::index_type incoming, cuda::stream_ref stream)
{
  auto const current = map_.size(stream);
  CUCO_EXPECTS(incoming > 0 &&
                 static_cast<std::uintmax_t>(incoming) <=
                   std::numeric_limits<size_type>::max() - current,
               "Invalid number of input keys for dynamic map growth");
  reserve(current + static_cast<size_type>(incoming), stream);
}

}  // namespace cuco::experimental
