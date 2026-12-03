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
    if (this->empty()) {
      // contains_async is noexcept so CUCO_CUDA_TRY would terminate; match the
      // else-branch's explicit discard convention.
      (void) cub::DeviceTransform::Transform(
        cuda::constant_iterator<bool>(false),
        contained,
        cuda::std::distance(first, last),
        cuda::proclaim_return_type<bool>([] __device__(auto /* dummy */) { return false; }),
        stream.get());
    } else if (storage_ref_.metadata().container_offsets == 0) {
      contains_bulk<offset_table::implicit>(first, last, contained, stream);
    } else {
      contains_bulk<offset_table::stored>(first, last, contained, stream);
    }
  }

  __device__ bool contains(cuda::std::uint32_t value) const
  {
    return contains_value<offset_table::detect>(value);
  }

  template <offset_table Table, class InputIt, class OutputIt>
  __host__ void contains_bulk(InputIt first,
                              InputIt last,
                              OutputIt contained,
                              cuda::stream_ref stream) const
  {
    auto const& metadata = storage_ref_.metadata();
    auto const contiguous =
      metadata.last_container_key - metadata.first_container_key == metadata.num_containers - 1;
    auto const count = cuda::std::distance(first, last);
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
      offset = storage_ref_.metadata().implicit_container_offset(storage_ref_.data(), index);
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
  __device__ bool contains_array_container(cuda::std::byte const* container,
                                           cuda::std::uint16_t lower,
                                           cuda::std::uint32_t card) const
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

  __device__ bool contains_bitset_container(cuda::std::byte const* container,
                                            cuda::std::uint16_t lower) const
  {
    return check_bit(container, lower);
  }

  template <bool Aligned>
  __device__ bool contains_run_container(cuda::std::byte const* container,
                                         cuda::std::uint16_t lower) const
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
    if (this->empty()) {
      // contains_async is noexcept so CUCO_CUDA_TRY would terminate; match the
      // else-branch's explicit discard convention.
      (void) cub::DeviceTransform::Transform(
        cuda::constant_iterator<bool>(false),
        contained,
        cuda::std::distance(first, last),
        cuda::proclaim_return_type<bool>([] __device__(auto /* dummy */) { return false; }),
        stream.get());
    } else {
      (void) cub::DeviceTransform::Transform(
        first,
        contained,
        cuda::std::distance(first, last),
        cuda::proclaim_return_type<bool>(
          [*this] __device__(auto key) { return this->contains(key); }),
        stream.get());
    }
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
