// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuco/bucket_storage.cuh>
#include <cuco/detail/roaring_bitmap/util.cuh>
#include <cuco/detail/utility/cuda.cuh>
#include <cuco/detail/utils.hpp>

#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/system/hip/execution_policy.h>
#include <thrust/unique.h>

#include <cstdint>

namespace cuco::experimental::detail {

enum class roaring_input_order { unsorted, sorted, sorted_unique };

__device__ inline std::uint64_t lower_index(std::uint32_t const* keys,
                                             std::uint64_t first,
                                             std::uint64_t last,
                                             std::uint64_t key)
{
  while (first < last) {
    auto const middle = first + (last - first) / 2;
    if (keys[middle] < key) {
      first = middle + 1;
    } else {
      last = middle;
    }
  }
  return first;
}

static CUCO_KERNEL void write_roaring_containers(std::uint32_t const* keys,
                                         std::uint64_t const* bounds,
                                         std::uint32_t const* active,
                                         std::uint32_t const* offsets,
                                         std::uint32_t count,
                                         cuda::std::byte* serialized)
{
  auto const container = blockIdx.x;
  auto const high      = active[container];
  auto const begin     = bounds[high];
  auto const end       = bounds[high + 1];
  auto const size      = end - begin;
  auto const offset    = 8u + 8u * count + offsets[high];

  if (threadIdx.x == 0) {
    auto* const header = reinterpret_cast<std::uint32_t*>(serialized);
    if (container == 0) {
      header[0] = 12346;  // Roaring portable format without run containers
      header[1] = count;
    }
    header[2 + container]         = high | (static_cast<std::uint32_t>(size - 1) << 16);
    header[2 + count + container] = offset;
  }

  auto* const data = reinterpret_cast<std::uint16_t*>(serialized + offset);
  if (size <= roaring_bitmap_metadata<std::uint32_t>::max_array_container_card) {
    for (auto i = begin + threadIdx.x; i < end; i += blockDim.x) {
      data[i - begin] = static_cast<std::uint16_t>(keys[i]);
    }
  } else {
    // A container can start at a two-byte boundary. Write disjoint 16-bit chunks.
    for (auto word = threadIdx.x; word < 4096; word += blockDim.x) {
      auto const base = (static_cast<std::uint64_t>(high) << 16) + word * 16u;
      std::uint16_t mask = 0;
      for (auto i = lower_index(keys, begin, end, base); i < end && keys[i] < base + 16u; ++i) {
        mask |= std::uint16_t{1} << (keys[i] - base);
      }
      data[word] = mask;
    }
  }
}

template <class Allocator>
class roaring_bitmap_builder {
  template <class T>
  using buffer_type = cuco::bucket_storage<T, 1, cuco::extent<std::size_t>, Allocator>;

  static constexpr std::uint32_t buckets = 1u << 16;

 public:
  using metadata_type = roaring_bitmap_metadata<std::uint32_t>;

  template <class InputIt>
  roaring_bitmap_builder(
    InputIt first, InputIt last, roaring_input_order order, Allocator const& alloc,
    cuda::stream_ref stream)
    : keys_{checked_size(first, last), alloc, stream},
      bounds_{keys_.capacity() == 0 ? 0u : buckets + 1, alloc, stream},
      ranks_{keys_.capacity() == 0 ? 0u : buckets + 1, alloc, stream},
      offsets_{keys_.capacity() == 0 ? 0u : buckets + 1, alloc, stream},
      active_{keys_.capacity() == 0 ? 0u : buckets, alloc, stream}
  {
    if (keys_.capacity() == 0) {
      metadata_.size_bytes        = 8;
      metadata_.key_cards         = 8;
      metadata_.container_offsets = 8;
      metadata_.valid             = true;
      return;
    }

    auto policy = thrust::hip::par.on(stream.get());
    auto const keys_begin = thrust::device_pointer_cast(keys_.data());
    auto const keys_end = keys_begin + keys_.capacity();
    thrust::copy(policy, first, last, keys_begin);
    if (order == roaring_input_order::unsorted) {
      thrust::sort(policy, keys_begin, keys_end);
    }
    auto const last_unique = order == roaring_input_order::sorted_unique
                               ? keys_end
                               : thrust::unique(policy, keys_begin, keys_end);
    auto const count = static_cast<std::uint64_t>(last_unique - keys_begin);
    auto const* keys = keys_.data();
    auto* bounds     = bounds_.data();
    auto* ranks      = ranks_.data();
    auto* offsets    = offsets_.data();
    auto* active     = active_.data();

    auto const zero = thrust::counting_iterator<std::uint32_t>{0};
    thrust::for_each_n(policy, zero, buckets + 1, [=] __device__(std::uint32_t i) {
      bounds[i] = lower_index(keys, 0, count, static_cast<std::uint64_t>(i) << 16);
    });
    thrust::for_each_n(policy, zero, buckets + 1, [=] __device__(std::uint32_t i) {
      auto const size = i < buckets ? bounds[i + 1] - bounds[i] : 0;
      ranks[i] = size != 0;
      offsets[i] = size > metadata_type::max_array_container_card ? 8192u : size * 2u;
    });
    thrust::exclusive_scan(policy, ranks, ranks + buckets + 1, ranks);
    thrust::exclusive_scan(policy, offsets, offsets + buckets + 1, offsets);
    thrust::for_each_n(policy, zero, buckets, [=] __device__(std::uint32_t i) {
      if (bounds[i + 1] != bounds[i]) { active[ranks[i]] = i; }
    });

    std::uint32_t containers{};
    std::uint32_t data_bytes{};
    std::uint32_t first_key{};
    std::uint32_t last_key{};
    CUCO_CUDA_TRY(cudaMemcpyAsync(&containers, ranks + buckets, sizeof(containers),
                                cudaMemcpyDeviceToHost, stream.get()));
    CUCO_CUDA_TRY(cudaMemcpyAsync(&data_bytes, offsets + buckets, sizeof(data_bytes),
                                cudaMemcpyDeviceToHost, stream.get()));
    CUCO_CUDA_TRY(cudaMemcpyAsync(&first_key, keys, sizeof(first_key),
                                cudaMemcpyDeviceToHost, stream.get()));
    CUCO_CUDA_TRY(cudaMemcpyAsync(&last_key, keys + count - 1, sizeof(last_key),
                                cudaMemcpyDeviceToHost, stream.get()));
    stream.wait();
    metadata_.num_keys            = count;
    metadata_.num_containers      = containers;
    metadata_.first_container_key = static_cast<std::uint16_t>(first_key >> 16);
    metadata_.last_container_key  = static_cast<std::uint16_t>(last_key >> 16);
    metadata_.key_cards           = 8;
    metadata_.container_offsets   = 8 + 4 * containers;
    metadata_.size_bytes          = 8 + 8 * containers + data_bytes;
    metadata_.valid               = true;
  }

  [[nodiscard]] metadata_type const& metadata() const noexcept { return metadata_; }

  void write(cuda::std::byte* data, cuda::stream_ref stream) const
  {
    auto const count = metadata_.num_containers;
    if (count == 0) {
      std::uint32_t const header[]{12346, 0};
      CUCO_CUDA_TRY(cudaMemcpyAsync(data, header, sizeof(header), cudaMemcpyHostToDevice,
                                  stream.get()));
      stream.wait();
      return;
    }
    write_roaring_containers<<<count, 128, 0, stream.get()>>>(
      keys_.data(), bounds_.data(),
      active_.data(), offsets_.data(),
      count, data);
    CUCO_CUDA_TRY(cudaGetLastError());
    stream.wait();
  }

 private:
  template <class It>
  static std::size_t checked_size(It first, It last)
  {
    static_assert(cuda::std::is_same_v<typename cuda::std::iterator_traits<It>::value_type,
                                      std::uint32_t>,
                  "Roaring bitmap input keys must be uint32_t");
    auto const size = cuco::detail::distance(first, last);
    CUCO_EXPECTS(size >= 0, "Invalid Roaring bitmap input range");
    return size;
  }

  buffer_type<std::uint32_t> keys_;
  buffer_type<std::uint64_t> bounds_;
  buffer_type<std::uint32_t> ranks_;
  buffer_type<std::uint32_t> offsets_;
  buffer_type<std::uint32_t> active_;
  metadata_type metadata_;
};

}  // namespace cuco::experimental::detail
