/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

// MIT License
//
// Modifications Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cuco/detail/error.hpp>
#include <cuco/detail/roaring_bitmap/roaring_bitmap_storage.cuh>
#include <cuco/detail/roaring_bitmap/util.cuh>
#include <cuco/detail/utility/cuda.cuh>
#include <cuco/detail/utility/cuda.hpp>
#include <cuda/functional>
#include <cuco/utility/traits.hpp>
#ifdef __HIP_PLATFORM_AMD__
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#include <cub/device/device_transform.cuh>
#endif

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/stream_ref>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/type_traits/is_contiguous_iterator.h>

namespace cuco::experimental::detail {

template <class IsLess>
__device__ cuda::std::uint32_t lower_bound_index(cuda::std::uint32_t count, IsLess is_less)
{
  cuda::std::uint32_t first = 0;
  while (count != 0) {
    auto const half = count / 2;
    auto const mid  = first + half;
    auto const less = is_less(mid);
    first = less ? mid + 1 : first;
    count = less ? count - half - 1 : half;
  }
  return first;
}

inline constexpr auto roaring_directory_entries = 256;
inline constexpr auto roaring_directory_threads = 256;
inline constexpr auto roaring_wide_query_stripes = 8;

enum class roaring_directory_mode { sorted, direct, two_ranges };

template <roaring_directory_mode Mode, bool WideStripes, class Impl, class InputIt, class OutputIt>
CUCO_KERNEL __launch_bounds__(roaring_directory_threads) void roaring_directory_contains(
  Impl impl, InputIt first, cuda::std::int64_t count, OutputIt output)
{
  __shared__ typename Impl::directory_entry entries[roaring_directory_entries];
  auto const num_entries = [&] {
    if constexpr (Mode == roaring_directory_mode::direct) {
      return impl.build_direct_directory(entries);
    } else if constexpr (Mode == roaring_directory_mode::two_ranges) {
      return impl.build_two_range_directory(entries);
    } else {
      return impl.build_directory(entries);
    }
  }();
  __syncthreads();

  auto const lookup = [&](auto key) {
    if constexpr (Mode == roaring_directory_mode::direct) {
      return impl.contains_direct_directory(key, entries, num_entries);
    } else if constexpr (Mode == roaring_directory_mode::two_ranges) {
      return impl.contains_two_range_directory(key, entries, num_entries);
    } else {
      return impl.contains_directory(key, entries, num_entries);
    }
  };
  auto const stride = static_cast<cuda::std::int64_t>(gridDim.x) * roaring_directory_threads;
  auto i = static_cast<cuda::std::int64_t>(blockIdx.x) * roaring_directory_threads +
           threadIdx.x;
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
  using key_type = cuda::std::remove_cv_t<
    typename cuda::std::iterator_traits<InputIt>::value_type>;
  if constexpr (thrust::is_contiguous_iterator_v<InputIt> &&
                thrust::is_contiguous_iterator_v<OutputIt> &&
                cuda::std::is_integral_v<key_type> &&
                (sizeof(key_type) == 4 || sizeof(key_type) == 8)) {
    auto const query_stripes = [&](auto width) {
      constexpr auto items   = decltype(width)::value;
      auto const batch_size  = items * stride;
      auto const batch_end   = (count / batch_size) * batch_size;
      for (; i < batch_end; i += batch_size) {
        key_type keys[items];
#pragma unroll
        for (int j = 0; j < items; ++j) {
          keys[j] = *(first + i + j * stride);
        }
        // Issue the coalesced loads before starting the directory searches.
        if constexpr (items == roaring_wide_query_stripes) {
          asm volatile("" : "+v"(keys[0]), "+v"(keys[1]), "+v"(keys[2]), "+v"(keys[3]),
                            "+v"(keys[4]), "+v"(keys[5]), "+v"(keys[6]), "+v"(keys[7]));
        } else {
          asm volatile("" : "+v"(keys[0]), "+v"(keys[1]));
        }
#pragma unroll
        for (int j = 0; j < items; ++j) {
          *(output + i + j * stride) = lookup(keys[j]);
        }
      }
    };

    if constexpr (WideStripes) {
      query_stripes(cuda::std::integral_constant<int, roaring_wide_query_stripes>{});
    }
    query_stripes(cuda::std::integral_constant<int, 2>{});
  }
#endif
  for (; i < count; i += stride) {
    *(output + i) = lookup(*(first + i));
  }
}

template <roaring_directory_mode Mode = roaring_directory_mode::sorted,
          class Impl,
          class InputIt,
          class OutputIt>
__host__ void launch_roaring_directory(Impl impl,
                                       InputIt first,
                                       cuda::std::int64_t count,
                                       OutputIt output,
                                       cuda::stream_ref stream)
{
  constexpr auto items_per_block = 8 * roaring_directory_threads;
  auto const full_grid = count / items_per_block + (count % items_per_block != 0);
  auto const grid = cuda::std::min<cuda::std::int64_t>(full_grid, 2048);
  if constexpr (Mode != roaring_directory_mode::two_ranges) {
    // Keep the lighter kernel when the batch cannot fill a wide group of stripes.
    if (count >= roaring_wide_query_stripes * grid * roaring_directory_threads) {
      roaring_directory_contains<Mode, true><<<grid, roaring_directory_threads, 0, stream.get()>>>(
        impl, first, count, output);
      return;
    }
  }
  roaring_directory_contains<Mode, false><<<grid, roaring_directory_threads, 0, stream.get()>>>(
    impl, first, count, output);
}

// primary template
template <class T>
class roaring_bitmap_impl {
  static_assert(cuco::dependent_false<T>, "T must be either uint32_t or uint64_t");
};

template <>
class roaring_bitmap_impl<cuda::std::uint32_t> {
  enum class offset_table { detect, stored, implicit };

 public:
  using storage_ref_type = roaring_bitmap_storage_ref<cuda::std::uint32_t>;

  static constexpr cuda::std::int32_t binary_search_threshold = 8;  // TODO determine optimal value

  struct directory_entry {
    cuda::std::uint32_t offset;
    cuda::std::uint16_t key;
    cuda::std::uint16_t kind;
  };

  // Array containers use their cardinality. Zero denotes a bitset.
  static constexpr cuda::std::uint16_t run_container_kind = 0xffff;
  static constexpr cuda::std::uint16_t unused_container_kind = 0xfffe;

  __host__ __device__ roaring_bitmap_impl(storage_ref_type const& storage_ref)
    : storage_ref_{storage_ref},
      offsets_aligned_{(reinterpret_cast<cuda::std::uintptr_t>(storage_ref_.container_offsets())) %
                         sizeof(cuda::std::uint32_t) ==
                       0},
      aligned_16_{(reinterpret_cast<cuda::std::uintptr_t>(storage_ref_.key_cards())) %
                    sizeof(cuda::std::uint16_t) ==
                  0}  // if base address of key_cards is aligned, then all containers are aligned
  {
  }

  template <class InputIt, class OutputIt>
  __host__ void contains(InputIt first,
                         InputIt last,
                         OutputIt contained,
                         cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}}) const
  {
    this->contains_async(first, last, contained, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  template <class InputIt, class OutputIt>
  __host__ void contains_async(InputIt first,
                               InputIt last,
                               OutputIt contained,
                               cuda::stream_ref stream = cuda::stream_ref{
                                 cudaStream_t{nullptr}}) const noexcept
  {
    auto const count = cuda::std::distance(first, last);
#if defined(CUCO_GFX938_ROARING_DIRECTORY) && CUCO_GFX938_ROARING_DIRECTORY
    auto const& metadata = storage_ref_.metadata();
    auto const span = metadata.last_container_key - metadata.first_container_key;
    auto const contiguous = span == metadata.num_containers - 1;
    // Building one directory per block pays off for large batches that would
    // otherwise search container keys or decode implicit offsets per query.
    if (cuco::detail::use_gfx938_fast_path() && !empty() && count >= (1 << 21) &&
        metadata.num_containers <= roaring_directory_entries &&
        (!contiguous || metadata.container_offsets == 0)) {
      if (!contiguous && span < roaring_directory_entries) {
        launch_roaring_directory<roaring_directory_mode::direct>(
          *this, first, count, contained, stream);
      } else {
        launch_roaring_directory(*this, first, count, contained, stream);
      }
      return;
    }
#endif
    if (this->empty()) {
      // contains_async is noexcept so CUCO_CUDA_TRY would terminate; match the
      // else-branch's explicit discard convention.
      (void) cub::DeviceTransform::Transform(
        cuda::constant_iterator<bool>(false),
        contained,
        count,
        cuda::proclaim_return_type<bool>([] __device__(auto /* dummy */) { return false; }),
        stream.get());
    } else if (storage_ref_.metadata().container_offsets == 0) {
      contains_bulk<offset_table::implicit>(first, count, contained, stream);
    } else {
      contains_bulk<offset_table::stored>(first, count, contained, stream);
    }
  }

  __device__ bool contains(cuda::std::uint32_t value) const
  {
    return contains_value<offset_table::detect>(value);
  }

  __device__ directory_entry describe_container(cuda::std::uint32_t index) const
  {
    auto const& metadata = storage_ref_.metadata();
    auto const* key_card = storage_ref_.key_cards() + index * 4;
    auto const key = misaligned_load<cuda::std::uint16_t>(key_card);
    auto const cardinality = 1u + misaligned_load<cuda::std::uint16_t>(key_card + 2);
    auto const offset = metadata.container_offsets == 0
                          ? metadata.computed_offsets[index]
                          : misaligned_load<cuda::std::uint32_t>(
                              storage_ref_.container_offsets() + index * 4);
    auto const is_run =
      metadata.has_run && check_bit(storage_ref_.run_container_bitmap(), index);
    auto const array_size = cardinality <= storage_ref_type::metadata_type::max_array_container_card
                              ? static_cast<cuda::std::uint16_t>(cardinality)
                              : cuda::std::uint16_t{0};
    return {offset, key, is_run ? run_container_kind : array_size};
  }

  __device__ auto build_directory(directory_entry* entries) const
  {
    auto const size = static_cast<cuda::std::uint32_t>(storage_ref_.metadata().num_containers);
    for (auto i = threadIdx.x; i < size; i += blockDim.x) {
      entries[i] = describe_container(i);
    }
    return size;
  }

  __device__ cuda::std::uint32_t build_direct_directory(directory_entry* entries) const
  {
    auto const& metadata = storage_ref_.metadata();
    auto const span = static_cast<cuda::std::uint32_t>(
      metadata.last_container_key - metadata.first_container_key) + 1;
    for (auto i = threadIdx.x; i < span; i += blockDim.x) {
      entries[i] = {0, 0, unused_container_kind};
    }
    __syncthreads();
    auto const size = static_cast<cuda::std::uint32_t>(metadata.num_containers);
    for (auto i = threadIdx.x; i < size; i += blockDim.x) {
      auto const entry = describe_container(i);
      entries[entry.key - metadata.first_container_key] = entry;
    }
    return span;
  }

  __device__ bool contains_direct_directory(cuda::std::uint32_t value,
                                           directory_entry const* entries,
                                           cuda::std::uint32_t span) const
  {
    auto const index = (value >> 16) - storage_ref_.metadata().first_container_key;
    if (index >= span) { return false; }
    auto const entry = entries[index];
    return entry.kind != unused_container_kind &&
           contains_described_container(storage_ref_.data() + entry.offset,
                                        static_cast<cuda::std::uint16_t>(value),
                                        entry.kind,
                                        aligned_16_);
  }

  __device__ bool contains_directory(cuda::std::uint32_t value,
                                      directory_entry const* entries,
                                      cuda::std::uint32_t size) const
  {
    auto const& metadata = storage_ref_.metadata();
    auto const upper = value >> 16;
    auto const span = static_cast<cuda::std::uint32_t>(
      metadata.last_container_key - metadata.first_container_key);
    auto index = upper - metadata.first_container_key;
    if (index > span) { return false; }
    if (span != size - 1) {
      index = lower_bound_index(size, [&](auto i) { return entries[i].key < upper; });
      if (index == size || entries[index].key != upper) { return false; }
    }

    auto const entry = entries[index];
    return contains_described_container(storage_ref_.data() + entry.offset,
                                         static_cast<cuda::std::uint16_t>(value),
                                         entry.kind,
                                         aligned_16_);
  }

  __device__ static bool contains_described_container(cuda::std::byte const* container,
                                                       cuda::std::uint16_t value,
                                                       cuda::std::uint16_t kind,
                                                       bool aligned)
  {
    if (kind == run_container_kind) {
      return aligned ? contains_run_container<true>(container, value)
                     : contains_run_container<false>(container, value);
    }
    if (kind == 0) { return contains_bitset_container(container, value); }
    return aligned ? contains_array_container<true>(container, value, kind)
                   : contains_array_container<false>(container, value, kind);
  }

  template <offset_table Table, class InputIt, class OutputIt>
  __host__ void contains_bulk(InputIt first,
                              cuda::std::int64_t count,
                              OutputIt contained,
                              cuda::stream_ref stream) const
  {
    auto const& metadata = storage_ref_.metadata();
    auto const contiguous =
      metadata.last_container_key - metadata.first_container_key == metadata.num_containers - 1;
    auto const dispatch = [&](auto aligned) {
      constexpr auto aligned_keys = decltype(aligned)::value;
      if (contiguous) {
        launch_bulk<Table, aligned_keys, true>(first, count, contained, stream);
      } else {
        launch_bulk<Table, aligned_keys, false>(first, count, contained, stream);
      }
    };
    if (aligned_16_) {
      dispatch(cuda::std::true_type{});
    } else {
      dispatch(cuda::std::false_type{});
    }
  }

  template <offset_table Table, bool Aligned, bool Contiguous, class InputIt, class OutputIt>
  __host__ void launch_bulk(InputIt first,
                            cuda::std::int64_t count,
                            OutputIt contained,
                            cuda::stream_ref stream) const
  {
    (void)cub::DeviceTransform::Transform(
      first,
      contained,
      count,
      cuda::proclaim_return_type<bool>(
        [*this] __device__(cuda::std::uint32_t key) {
          if constexpr (Contiguous) {
            auto const upper = key >> 16;
            auto const& metadata = storage_ref_.metadata();
            if (upper < metadata.first_container_key || upper > metadata.last_container_key) {
              return false;
            }
            // A contiguous range maps the high bits directly to the container's index.
            return this->contains_container<Aligned, Table>(
              key & 0xffff, upper - metadata.first_container_key);
          } else {
            return this->dispatch_contains<Aligned, Table>(key);
          }
        }),
      stream.get());
  }

  template <offset_table Table>
  __device__ bool contains_value(cuda::std::uint32_t value) const
  {
    if (storage_ref_.metadata().num_keys == 0) { return false; }

    if (aligned_16_) {
      return this->dispatch_contains<true, Table>(value);
    } else {
      return this->dispatch_contains<false, Table>(value);
    }
  }

  template <bool Aligned, offset_table Table>
  __device__ bool dispatch_contains(cuda::std::uint32_t value) const
  {
    cuda::std::uint16_t const upper = value >> 16;
    cuda::std::uint16_t const lower = value & 0xFFFF;
    auto const& metadata = storage_ref_.metadata();
    if (metadata.num_containers == 0 || upper < metadata.first_container_key ||
        upper > metadata.last_container_key) {
      return false;
    }


    auto const key_at = [&](cuda::std::uint32_t index) {
      auto const* ptr = storage_ref_.key_cards() + index * 2 * sizeof(cuda::std::uint16_t);
      if constexpr (Aligned) { return aligned_load<cuda::std::uint16_t>(ptr); }
      else { return misaligned_load<cuda::std::uint16_t>(ptr); }
    };

    auto const num_containers = static_cast<cuda::std::uint32_t>(metadata.num_containers);
    if (num_containers < binary_search_threshold) {
#pragma unroll
      for (cuda::std::uint32_t i = 0; i < num_containers; ++i) {
        auto const key = key_at(i);
        if (key == upper) { return this->contains_container<Aligned, Table>(lower, i); }
        if (key > upper) { return false; }
      }
      return false;
    }

    // A single comparison per iteration lets lanes advance their own search bounds.
    auto const first = lower_bound_index(num_containers, [&](auto i) { return key_at(i) < upper; });
    return first < num_containers && key_at(first) == upper &&
           this->contains_container<Aligned, Table>(lower, first);
  }

  [[nodiscard]] __host__ __device__ cuda::std::size_t size() const noexcept
  {
    return storage_ref_.metadata().num_keys;
  }

  [[nodiscard]] __host__ __device__ bool empty() const noexcept { return this->size() == 0; }

  [[nodiscard]] __host__ __device__ cuda::std::byte const* data() const noexcept
  {
    return storage_ref_.data();
  }

  [[nodiscard]] __host__ __device__ cuda::std::size_t size_bytes() const noexcept
  {
    return storage_ref_.metadata().size_bytes;
  }

  template <bool Aligned, offset_table Table>
  __device__ bool contains_container(cuda::std::uint16_t lower, cuda::std::uint32_t index) const
  {
    cuda::std::uint32_t offset;
    bool const implicit = Table == offset_table::implicit ||
                          (Table == offset_table::detect &&
                           storage_ref_.metadata().container_offsets == 0);
    if (implicit) {
      offset = storage_ref_.metadata().computed_offsets[index];
    } else {
      cuda::std::byte const* offset_ptr =
        storage_ref_.container_offsets() + index * sizeof(cuda::std::uint32_t);
      offset = offsets_aligned_ ? aligned_load<cuda::std::uint32_t>(offset_ptr)
                                : misaligned_load<cuda::std::uint32_t>(offset_ptr);
    }
    cuda::std::byte const* container = storage_ref_.data() + offset;
    if (storage_ref_.metadata().has_run and check_bit(storage_ref_.run_container_bitmap(), index)) {
      return this->contains_run_container<Aligned>(container, lower);
    } else {
      cuda::std::uint32_t card;
      cuda::std::byte const* card_ptr =
        storage_ref_.key_cards() + (index * 2 + 1) * sizeof(cuda::std::uint16_t);
      if constexpr (Aligned) {
        card = 1u + aligned_load<cuda::std::uint16_t>(card_ptr);
      } else {
        card = 1u + misaligned_load<cuda::std::uint16_t>(card_ptr);
      }
      if (card <= storage_ref_type::metadata_type::max_array_container_card) {
        return this->contains_array_container<Aligned>(container, lower, card);
      } else {
        return this->contains_bitset_container(container, lower);
      }
    }
  }

  template <bool Aligned>
  __device__ static bool contains_array_container(cuda::std::byte const* container,
                                                   cuda::std::uint16_t lower,
                                                   cuda::std::uint32_t card)
  {
    cuda::std::uint16_t elem;
    // Use linear search for small arrays, binary search for larger ones
    if (card < binary_search_threshold) {
      for (cuda::std::uint32_t i = 0; i < card; i++) {
        cuda::std::byte const* elem_ptr = container + i * sizeof(cuda::std::uint16_t);
        if constexpr (Aligned) {
          elem = aligned_load<cuda::std::uint16_t>(elem_ptr);
        } else {
          elem = misaligned_load<cuda::std::uint16_t>(elem_ptr);
        }
        if (elem == lower) { return true; }
      }
      return false;
    } else {
      cuda::std::uint32_t left  = 0;
      cuda::std::uint32_t right = card;

      while (left < right) {
        cuda::std::uint32_t mid         = left + (right - left) / 2;
        cuda::std::byte const* elem_ptr = container + mid * sizeof(cuda::std::uint16_t);
        if constexpr (Aligned) {
          elem = aligned_load<cuda::std::uint16_t>(elem_ptr);
        } else {
          elem = misaligned_load<cuda::std::uint16_t>(elem_ptr);
        }
        if (elem == lower) {
          return true;
        } else if (elem < lower) {
          left = mid + 1;
        } else {
          right = mid;
        }
      }
      return false;
    }
  }

  __device__ static bool contains_bitset_container(cuda::std::byte const* container,
                                                    cuda::std::uint16_t lower)
  {
    return check_bit(container, lower);
  }

  template <bool Aligned>
  __device__ static bool contains_run_container(cuda::std::byte const* container,
                                                 cuda::std::uint16_t lower)
  {
    auto const load_word = [] __device__(cuda::std::byte const* ptr) {
      if constexpr (Aligned) { return aligned_load<cuda::std::uint16_t>(ptr); }
      else { return misaligned_load<cuda::std::uint16_t>(ptr); }
    };
    auto const num_runs = static_cast<cuda::std::uint32_t>(load_word(container));
    auto const run_ptr = [container] __device__(cuda::std::uint32_t i) {
      return container + (2 * i + 1) * sizeof(cuda::std::uint16_t);
    };

    if (num_runs < binary_search_threshold) {
      for (cuda::std::uint32_t i = 0; i < num_runs; ++i) {
        auto const* ptr = run_ptr(i);
        auto const start = load_word(ptr);
        if (start > lower) { break; }
        if (lower - start <= load_word(ptr + sizeof(cuda::std::uint16_t))) { return true; }
      }
      return false;
    }

    cuda::std::uint32_t left = 0;
    auto right = num_runs;
    while (left < right) {
      auto const mid = left + (right - left) / 2;
      if (load_word(run_ptr(mid)) > lower) {
        right = mid;
      } else {
        left = mid + 1;
      }
    }
    if (left == 0) { return false; }
    // The runs are disjoint. Only the last run that starts at or before lower can contain it.
    auto const* run = run_ptr(left - 1);
    return lower - load_word(run) <= load_word(run + sizeof(cuda::std::uint16_t));
  }

  storage_ref_type storage_ref_;
  bool offsets_aligned_;
  bool aligned_16_;
};

template <>
class roaring_bitmap_impl<cuda::std::uint64_t> {
 public:
  using bucket_type      = roaring_bitmap_impl<cuda::std::uint32_t>;
  using storage_ref_type = roaring_bitmap_storage_ref<cuda::std::uint64_t>;

  struct directory_entry {
    cuda::std::uint64_t prefix;
    cuda::std::byte const* container;
    cuda::std::uint16_t kind;
    bool aligned;
  };

  struct two_range_layout {
    cuda::std::uint64_t first_begin;
    cuda::std::uint64_t last_begin;
    cuda::std::uint32_t first_span;
    cuda::std::uint32_t last_span;
    cuda::std::uint32_t first_size;
    cuda::std::uint32_t total_size;
  };

  __host__ __device__ roaring_bitmap_impl(storage_ref_type const& storage_ref)
    : storage_ref_{storage_ref}
  {
  }

  template <class InputIt, class OutputIt>
  __host__ void contains(InputIt first,
                         InputIt last,
                         OutputIt contained,
                         cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}}) const
  {
    this->contains_async(first, last, contained, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  template <class InputIt, class OutputIt>
  __host__ void contains_async(InputIt first,
                               InputIt last,
                               OutputIt contained,
                               cuda::stream_ref stream = cuda::stream_ref{
                                 cudaStream_t{nullptr}}) const noexcept
  {
    auto const count = cuda::std::distance(first, last);
#if defined(CUCO_GFX938_ROARING_DIRECTORY) && CUCO_GFX938_ROARING_DIRECTORY
    auto const& metadata = storage_ref_.metadata();
    if (cuco::detail::use_gfx938_fast_path() && !empty() && count >= (1 << 20) &&
        metadata.num_containers > 0 &&
        metadata.num_containers <= roaring_directory_entries && metadata.num_buckets <= 32) {
      auto const first_end = (static_cast<cuda::std::uint64_t>(metadata.first_bucket_key) << 16) |
                             metadata.first_bucket_containers.last;
      auto const last_start = (static_cast<cuda::std::uint64_t>(metadata.last_bucket_key) << 16) |
                              metadata.last_bucket_containers.first;
      if (metadata.num_buckets == 2 && first_end + 1 < last_start) {
        launch_roaring_directory<roaring_directory_mode::two_ranges>(
          *this, first, count, contained, stream);
      } else {
        launch_roaring_directory(*this, first, count, contained, stream);
      }
      return;
    }
#endif
    if (this->empty()) {
      // contains_async is noexcept so CUCO_CUDA_TRY would terminate; match the
      // else-branch's explicit discard convention.
      (void) cub::DeviceTransform::Transform(
        cuda::constant_iterator<bool>(false),
        contained,
        count,
        cuda::proclaim_return_type<bool>([] __device__(auto /* dummy */) { return false; }),
        stream.get());
    } else {
      (void) cub::DeviceTransform::Transform(
        first,
        contained,
        count,
        cuda::proclaim_return_type<bool>(
          [*this] __device__(auto key) { return this->contains(key); }),
        stream.get());
    }
  }

  __device__ auto build_directory(directory_entry* entries) const
  {
    auto const* buckets = storage_ref_.buckets();
    auto const num_buckets = static_cast<cuda::std::uint32_t>(storage_ref_.metadata().num_buckets);
    cuda::std::uint32_t size = 0;
    for (cuda::std::uint32_t i = 0; i < num_buckets; ++i) {
      auto const& bucket = buckets[i];
      auto const count = static_cast<cuda::std::uint32_t>(bucket.second.metadata().num_containers);
      auto const* data = bucket.second.data();
      auto const prefix = static_cast<cuda::std::uint64_t>(bucket.first) << 16;
      bucket_type const impl{bucket.second};
      for (auto j = threadIdx.x; j < count; j += blockDim.x) {
        auto const descriptor = impl.describe_container(j);
        auto const* container = data + descriptor.offset;
        auto const aligned = (reinterpret_cast<cuda::std::uintptr_t>(container) & 1u) == 0;
        entries[size + j] = {prefix | descriptor.key, container, descriptor.kind, aligned};
      }
      size += count;
    }
    return size;
  }

  __device__ two_range_layout build_two_range_directory(directory_entry* entries) const
  {
    auto const size = build_directory(entries);
    auto const first_size = storage_ref_.buckets()[0].second.metadata().num_containers;
    auto const& metadata = storage_ref_.metadata();
    auto const first = metadata.first_bucket_containers;
    auto const last = metadata.last_bucket_containers;
    return {(static_cast<cuda::std::uint64_t>(metadata.first_bucket_key) << 16) | first.first,
            (static_cast<cuda::std::uint64_t>(metadata.last_bucket_key) << 16) | last.first,
            static_cast<cuda::std::uint32_t>(first.last - first.first),
            static_cast<cuda::std::uint32_t>(last.last - last.first),
            static_cast<cuda::std::uint32_t>(first_size),
            size};
  }

  __device__ bool contains_two_range_directory(cuda::std::uint64_t value,
                                               directory_entry const* entries,
                                               two_range_layout layout) const
  {
    auto const prefix = value >> 16;
    auto const first_bucket =
      layout.first_size != 0 && prefix - layout.first_begin <= layout.first_span;
    if (!first_bucket && prefix - layout.last_begin > layout.last_span) { return false; }
    auto const key = static_cast<cuda::std::uint16_t>(prefix);

    auto const* bucket_entries = entries + (first_bucket ? 0 : layout.first_size);
    auto const size = first_bucket ? layout.first_size : layout.total_size - layout.first_size;
    auto const key_at = [&](auto i) {
      return static_cast<cuda::std::uint16_t>(bucket_entries[i].prefix);
    };
    auto const index = lower_bound_index(size, [&](auto i) { return key_at(i) < key; });
    if (index == size || key_at(index) != key) { return false; }

    auto const& entry = bucket_entries[index];
    return bucket_type::contains_described_container(entry.container,
                                                     static_cast<cuda::std::uint16_t>(value),
                                                     entry.kind,
                                                     entry.aligned);
  }

  __device__ bool contains_directory(cuda::std::uint64_t value,
                                      directory_entry const* entries,
                                      cuda::std::uint32_t size) const
  {
    auto const prefix = value >> 16;
    auto const first = entries[0].prefix;
    if (prefix - first > entries[size - 1].prefix - first) { return false; }
    auto const index = lower_bound_index(size, [&](auto i) { return entries[i].prefix < prefix; });
    if (index == size || entries[index].prefix != prefix) { return false; }

    auto const& entry = entries[index];
    return bucket_type::contains_described_container(entry.container,
                                                      static_cast<cuda::std::uint16_t>(value),
                                                      entry.kind,
                                                      entry.aligned);
  }

  __device__ bool contains(cuda::std::uint64_t value) const
  {
    cuda::std::uint32_t bucket_key   = value >> 32;
    cuda::std::uint32_t bucket_value = value & 0xFFFFFFFF;

    // binary search in storage_ref_.buckets()
    cuda::std::uint32_t left  = 0;
    auto const& metadata = storage_ref_.metadata();
    cuda::std::uint32_t right = metadata.num_buckets;
    auto const prefix = value >> 16;
    auto const first = static_cast<cuda::std::uint64_t>(metadata.first_bucket_key) << 16;
    auto const last  = static_cast<cuda::std::uint64_t>(metadata.last_bucket_key) << 16;
    if (right == 0 || prefix < (first | metadata.first_bucket_containers.first) ||
        prefix > (last | metadata.last_bucket_containers.last)) {
      return false;
    }
    if (right == 2 && prefix > (first | metadata.first_bucket_containers.last) &&
        prefix < (last | metadata.last_bucket_containers.first)) {
      return false;
    }
    // The portable format bounds the bucket count to 32 bits and orders the bucket keys.
    if (metadata.last_bucket_key - metadata.first_bucket_key == right - 1) {
      auto const index = bucket_key - metadata.first_bucket_key;
      return bucket_type{storage_ref_.buckets()[index].second}.contains(bucket_value);
    }
#if defined(__gfx938__)
    // Dense, zero-based bucket keys can be located directly. Gaps use the normal search.
    if (bucket_key < right && storage_ref_.buckets()[bucket_key].first == bucket_key) {
      return bucket_type{storage_ref_.buckets()[bucket_key].second}.contains(bucket_value);
    }
#endif
    if (right >= bucket_type::binary_search_threshold) {
      auto const* buckets = storage_ref_.buckets();
      auto const first =
        lower_bound_index(right, [&](auto i) { return buckets[i].first < bucket_key; });
      return first < right && buckets[first].first == bucket_key &&
             bucket_type{buckets[first].second}.contains(bucket_value);
    }
    while (left < right) {
      cuda::std::uint32_t mid = left + (right - left) / 2;
      if (storage_ref_.buckets()[mid].first == bucket_key) {
        return bucket_type{storage_ref_.buckets()[mid].second}.contains(
          bucket_value);  // TODO is constructing the ref in-place a bad idea?
      } else if (storage_ref_.buckets()[mid].first < bucket_key) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    return false;
  }

  [[nodiscard]] __host__ __device__ cuda::std::size_t size() const noexcept
  {
    return storage_ref_.metadata().num_keys;
  }

  [[nodiscard]] __host__ __device__ bool empty() const noexcept { return this->size() == 0; }

  [[nodiscard]] __host__ __device__ cuda::std::byte const* data() const noexcept
  {
    return storage_ref_.data();
  }

  [[nodiscard]] __host__ __device__ cuda::std::size_t size_bytes() const noexcept
  {
    return storage_ref_.metadata().size_bytes;
  }

  storage_ref_type storage_ref_;
};

}  // namespace cuco::experimental::detail
