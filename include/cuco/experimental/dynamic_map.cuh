// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
#include <cuco/detail/dynamic_map/gfx938_erase.cuh>
#include <cuco/detail/dynamic_map/gfx938_grow_assign.cuh>
#include <cuco/detail/probing_scheme/gfx938_grouped_batch.cuh>
#include <thrust/type_traits/is_contiguous_iterator.h>
#endif
#include <cuco/detail/error.hpp>
#include <cuco/detail/utils.hpp>
#include <cuco/static_map.cuh>

#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/stream_ref>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace cuco::experimental {

/**
 * @brief A GPU hash map that grows by rehashing one backing table.
 *
 * The constructor accepts a slot capacity. reserve() accepts a number of live keys and
 * sizes the table for a maximum load of 50 percent. Growth can temporarily hold both the
 * old and new storage and synchronizes the supplied stream. Reserve ahead of bulk writes
 * to avoid that cost. Order operations on the same map on one stream or with stream events.
 */
template <class Key,
          class T,
          class Extent             = cuco::extent<std::size_t>,
          cuda::thread_scope Scope = cuda::thread_scope_device,
          class KeyEqual           = cuda::std::equal_to<Key>,
          class ProbingScheme      = cuco::linear_probing<4, cuco::default_hash_function<Key>>,
          class Allocator          = cuco::cuda_allocator<cuco::pair<Key, T>>,
          class Storage            = cuco::storage<1>>
class dynamic_map {
  using map_type =
    cuco::static_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>;

 public:
  using key_type    = typename map_type::key_type;
  using mapped_type = typename map_type::mapped_type;
  using value_type  = typename map_type::value_type;
  using size_type   = typename map_type::size_type;
  using key_equal   = KeyEqual;

  static constexpr auto thread_scope = map_type::thread_scope;

  constexpr dynamic_map(Extent initial_capacity,
                        empty_key<Key> empty_key_sentinel,
                        empty_value<T> empty_value_sentinel,
                        KeyEqual const& pred                = {},
                        ProbingScheme const& probing_scheme = {},
                        cuda_thread_scope<Scope> scope      = {},
                        Storage storage                     = {},
                        Allocator const& alloc              = {},
                        cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
    : map_{initial_capacity,
           empty_key_sentinel,
           empty_value_sentinel,
           pred,
           probing_scheme,
           scope,
           storage,
           alloc,
           stream}
  {
  }

  constexpr dynamic_map(Extent initial_capacity,
                        empty_key<Key> empty_key_sentinel,
                        empty_value<T> empty_value_sentinel,
                        erased_key<Key> erased_key_sentinel,
                        KeyEqual const& pred                = {},
                        ProbingScheme const& probing_scheme = {},
                        cuda_thread_scope<Scope> scope      = {},
                        Storage storage                     = {},
                        Allocator const& alloc              = {},
                        cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
    : map_{initial_capacity,
           empty_key_sentinel,
           empty_value_sentinel,
           erased_key_sentinel,
           pred,
           probing_scheme,
           scope,
           storage,
           alloc,
           stream}
  {
  }

  dynamic_map(dynamic_map const&)            = delete;
  dynamic_map& operator=(dynamic_map const&) = delete;
  dynamic_map(dynamic_map&&)                 = default;
  dynamic_map& operator=(dynamic_map&&)      = default;
  ~dynamic_map()                             = default;

  /// Ensure capacity for at least n live keys at a maximum load of 50 percent.
  void reserve(size_type n, cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    auto const slots = capacity();
    if (n <= slots / 2) { return; }
    map_.rehash(growth_capacity(n), stream);
    has_erased_slots_ = false;
  }

  template <class InputIt>
  void insert(InputIt first,
              InputIt last,
              cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    auto const count = prepare_insert(first, last, stream);
    if (count == 0) { return; }

    auto const was_exact = count_is_exact_;
    count_is_exact_      = false;
    auto const inserted  = map_.insert(first, last, stream);
    size_bound_ -= count - inserted;
    count_is_exact_ = was_exact;
  }

  template <class InputIt>
  void insert_or_assign(InputIt first,
                        InputIt last,
                        cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
    if constexpr (supports_bulk_growth<InputIt>) {
      if (try_grow_and_update<true>(first, last, stream, [](map_type&) {})) { return; }
    }
#endif
    if (prepare_insert(first, last, stream) == 0) { return; }
    count_is_exact_ = false;
    map_.insert_or_assign(first, last, stream);
  }

  template <class InputIt, class FoundIt, class InsertedIt>
  void insert_and_find(InputIt first,
                       InputIt last,
                       FoundIt found,
                       InsertedIt inserted,
                       cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
    if constexpr (supports_bulk_growth<InputIt>) {
      auto const update = [&](map_type& replacement) {
        replacement.insert_and_find(first, last, found, inserted, stream);
      };
      if (try_grow_and_update<false>(first, last, stream, update)) { return; }
    }
#endif
    if (prepare_insert(first, last, stream) == 0) { return; }
    count_is_exact_ = false;
    map_.insert_and_find(first, last, found, inserted, stream);
  }

  template <class InputIt, class Op>
  void insert_or_apply(InputIt first,
                       InputIt last,
                       Op op,
                       cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
    if constexpr (supports_bulk_growth<InputIt>) {
      auto const update = [&](map_type& replacement) {
        replacement.insert_or_apply(first, last, op, stream);
      };
      if (try_grow_and_update<false>(first, last, stream, update)) { return; }
    }
#endif
    if (prepare_insert(first, last, stream) == 0) { return; }
    count_is_exact_ = false;
    map_.insert_or_apply(first, last, op, stream);
  }

  template <class InputIt>
  void erase(InputIt first,
             InputIt last,
             cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (first == last) { return; }
    erase_async(first, last, stream);
    CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }

  template <class InputIt>
  void erase_async(InputIt first,
                   InputIt last,
                   cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (first == last) { return; }
    count_is_exact_   = false;
    has_erased_slots_ = true;
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
    using input_type = typename cuda::std::iterator_traits<InputIt>::value_type;
    if constexpr (supports_packed_table && std::is_same_v<input_type, key_type> &&
                  thrust::is_contiguous_iterator<InputIt>::value) {
      auto const count = cuco::detail::distance(first, last);
      auto const slots = capacity();
      if (count >= (1 << 22) && count <= INT32_MAX && slots >= (1u << 24) &&
          slots <= UINT32_MAX && static_cast<std::uint64_t>(count) >= slots / 8 &&
          empty_key_sentinel() != erased_key_sentinel() && cuco::detail::use_gfx938_fast_path()) {
        auto const windows = cuco::detail::gfx938_bucket_divisor{
          static_cast<std::uint32_t>(slots / 4)};
        auto const hash = hash_function();
        constexpr cuco::detail::index_type chunk_limit = 1 << 24;
        auto const erase_grouped = [&](key_type const* keys, cuco::detail::index_type items) {
          constexpr int threads = 256;
          auto const grid = cuda::std::min<cuco::detail::index_type>(
            cuco::detail::grid_size(items, 4, 1, threads), 131072);
          cuco::detail::dynamic_map_ns::erase_grouped_single_table<threads>
            <<<grid, threads, 0, stream.get()>>>(keys, items, map_.data(), windows, hash,
               empty_key_sentinel(), erased_key_sentinel(), empty_value_sentinel());
        };
        first += cuco::detail::group_by_home_windows(
          thrust::unwrap_contiguous_iterator(first), count, chunk_limit, windows,
          cuda::std::identity{}, hash, stream, erase_grouped);
        if (first == last) { return; }
      }
    }
#endif
    map_.erase_async(first, last, stream);
  }

  template <class InputIt, class OutputIt>
  void find(InputIt first,
            InputIt last,
            OutputIt output,
            cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}}) const
  {
    map_.find(first, last, output, stream);
  }

  template <class InputIt, class OutputIt>
  void find_async(InputIt first,
                  InputIt last,
                  OutputIt output,
                  cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}}) const
  {
    map_.find_async(first, last, output, stream);
  }

  template <class InputIt, class OutputIt>
  void contains(InputIt first,
                InputIt last,
                OutputIt output,
                cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}}) const
  {
    map_.contains(first, last, output, stream);
  }

  template <class InputIt, class OutputIt>
  void contains_async(InputIt first,
                      InputIt last,
                      OutputIt output,
                      cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}}) const
  {
    map_.contains_async(first, last, output, stream);
  }

  template <class KeyOut, class ValueOut>
  std::pair<KeyOut, ValueOut> retrieve_all(KeyOut keys,
                                           ValueOut values,
                                           cuda::stream_ref stream = cuda::stream_ref{
                                             cudaStream_t{nullptr}}) const
  {
    return map_.retrieve_all(keys, values, stream);
  }

  [[nodiscard]] size_type size(cuda::stream_ref stream = cuda::stream_ref{
                                 cudaStream_t{nullptr}}) const
  {
    return count_is_exact_ ? size_bound_ : map_.size(stream);
  }

  [[nodiscard]] size_type capacity() const noexcept { return map_.capacity(); }
  [[nodiscard]] float load_factor(cuda::stream_ref stream = cuda::stream_ref{
                                    cudaStream_t{nullptr}}) const
  {
    return static_cast<float>(size(stream)) / capacity();
  }

  [[nodiscard]] key_type empty_key_sentinel() const noexcept { return map_.empty_key_sentinel(); }
  [[nodiscard]] key_type erased_key_sentinel() const noexcept { return map_.erased_key_sentinel(); }
  [[nodiscard]] mapped_type empty_value_sentinel() const noexcept
  {
    return map_.empty_value_sentinel();
  }
  [[nodiscard]] key_equal key_eq() const noexcept { return map_.key_eq(); }
  [[nodiscard]] auto hash_function() const noexcept { return map_.hash_function(); }

 private:
  [[nodiscard]] size_type growth_capacity(size_type required) const
  {
    constexpr auto max_size = std::numeric_limits<size_type>::max();
    CUCO_EXPECTS(required <= max_size / 2, "Requested dynamic map capacity overflows");
    auto const slots = capacity();
    return std::max<size_type>(required * 2, slots <= max_size / 2 ? slots * 2 : slots);
  }

#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
  static constexpr bool supports_packed_table =
    std::is_same_v<Key, std::int32_t> && std::is_same_v<T, std::int32_t> &&
    std::is_same_v<Extent, cuco::extent<std::size_t>> && Scope == cuda::thread_scope_device &&
    std::is_same_v<KeyEqual, cuda::std::equal_to<Key>> &&
    std::is_same_v<ProbingScheme, cuco::linear_probing<4, cuco::default_hash_function<Key>>> &&
    std::is_same_v<Allocator, cuco::cuda_allocator<value_type>> &&
    std::is_same_v<Storage, cuco::storage<1>>;

  template <class InputIt>
  static constexpr bool supports_bulk_growth =
    supports_packed_table &&
    std::is_same_v<typename cuda::std::iterator_traits<InputIt>::value_type, value_type>;

  template <bool AssignIncomingFirst, class InputIt, class Update>
  bool try_grow_and_update(InputIt first, InputIt last, cuda::stream_ref stream, Update update)
  {
    auto const incoming = cuco::detail::distance(first, last);
    if (incoming < (1 << 20) || !cuco::detail::use_gfx938_fast_path()) { return false; }
    auto const count = static_cast<size_type>(incoming);
    auto const limit = capacity() / 2;
    // Let the existing path resolve an inexact size when the batch could fit.
    // That path can reuse its size scan for tombstone cleanup or growth.
    if (count <= limit &&
        (size_bound_ <= limit - count || (!AssignIncomingFirst && !count_is_exact_))) {
      return false;
    }

    auto const live = size(stream);
    CUCO_EXPECTS(count <= std::numeric_limits<size_type>::max() - live,
                 "Requested dynamic map size overflows");
    auto const required = live + count;
    if (required <= limit) { return false; }

    auto const new_capacity = growth_capacity(required);
    auto const extent       = cuco::make_valid_extent<ProbingScheme, Storage>(Extent{new_capacity});
    auto const windows      = static_cast<size_type>(extent) / 4;
    if (windows < 2 || windows > std::numeric_limits<std::uint32_t>::max()) { return false; }

    auto const empty  = empty_key_sentinel();
    auto const erased = erased_key_sentinel();
    auto const scheme = map_.ref(cuco::op::insert).probing_scheme();
    auto const make_replacement = [&](auto... erase_sentinel) {
      return map_type{Extent{new_capacity},
                      cuco::empty_key<Key>{empty},
                      cuco::empty_value<T>{empty_value_sentinel()},
                      erase_sentinel...,
                      key_eq(),
                      scheme,
                      {},
                      {},
                      {},
                      stream};
    };
    auto replacement = empty == erased ? make_replacement()
                                       : make_replacement(cuco::erased_key<Key>{erased});

    constexpr int threads = 256;
    auto const insert = [&](auto input, auto n, auto try_home_first) {
      auto const blocks = cuco::detail::bulk_grid_limit_gfx938(
        cuco::detail::grid_size(n, 1, 1, threads));
      auto const divisor = cuco::detail::gfx938_bucket_divisor{static_cast<std::uint32_t>(windows)};
      cuco::detail::dynamic_map_ns::insert_into_fresh_table<threads, decltype(try_home_first)::value>
        <<<blocks, threads, 0, stream.get()>>>(input, n, replacement.data(), divisor,
                                               hash_function(), empty, erased,
                                               empty_value_sentinel());
    };
    // Assignments take precedence over old payloads. Find and apply must see the old table first.
    if constexpr (AssignIncomingFirst) { insert(first, incoming, std::true_type{}); }
    if (live != 0) { insert(map_.data(), capacity(), std::false_type{}); }
    if constexpr (AssignIncomingFirst) {
      CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    } else {
      update(replacement);
    }
    map_ = std::move(replacement);
    size_bound_ = required;
    count_is_exact_ = false;
    has_erased_slots_ = false;
    return true;
  }
#endif

  template <class InputIt>
  size_type prepare_insert(InputIt first, InputIt last, cuda::stream_ref stream)
  {
    constexpr auto max_size = std::numeric_limits<size_type>::max();
    auto const incoming     = cuco::detail::distance(first, last);
    CUCO_EXPECTS(incoming >= 0 && static_cast<std::uintmax_t>(incoming) <= max_size,
                 "Invalid number of input keys for dynamic map growth");
    auto const count = static_cast<size_type>(incoming);
    if (count == 0) { return 0; }

    auto const load_limit = capacity() / 2;
    if (count <= load_limit && size_bound_ <= load_limit - count) {
      size_bound_ += count;
      return count;
    }

    auto const live = size(stream);
    CUCO_EXPECTS(count <= max_size - live, "Requested dynamic map size overflows");
    auto const required = live + count;
    if (required > load_limit) {
      reserve(required, stream);
    } else if (has_erased_slots_) {
      map_.rehash(stream);
      has_erased_slots_ = false;
    }

    // Record a conservative bound before writing so it also covers partially failed writes.
    size_bound_     = required;
    count_is_exact_ = true;
    return count;
  }

  map_type map_;
  size_type size_bound_{};  ///< Upper bound on the number of live and erased slots.
  bool count_is_exact_{true};
  bool has_erased_slots_{false};
};

}  // namespace cuco::experimental
