/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

// Modifications Copyright (c) 2025 Advanced Micro Devices, Inc.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include <cuco/detail/storage/functors.cuh>
#include <cuco/detail/utility/cuda.hpp>
#include <cuco/extent.cuh>

#ifdef __HIP_PLATFORM_AMD__
#  include <hipcub/hipcub.hpp>
namespace cub = hipcub;
#else
#  include <cub/device/device_for.cuh>
#endif

#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream_ref>

#include <cassert>
#include <cstdint>
#include <memory>

namespace cuco {

#if defined(CUCO_GFX938_VECTOR_INIT) && CUCO_GFX938_VECTOR_INIT
namespace detail {

template <class T>
CUCO_KERNEL void initialize_contiguous_slots(T* slots, std::size_t size, T value)
{
  constexpr std::size_t items_per_pack = 16 / sizeof(T);
  auto const packed_value = [&]<std::size_t... I>(cuda::std::index_sequence<I...>) {
    struct alignas(16) slot_pack {
      T values[items_per_pack];
    };
    return slot_pack{{(static_cast<void>(I), value)...}};
  }(cuda::std::make_index_sequence<items_per_pack>{});

  auto const packs  = size / items_per_pack;
  auto const thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto pack = thread; pack < packs; pack += stride) {
    auto* output =
      __builtin_assume_aligned(slots + pack * items_per_pack, alignof(decltype(packed_value)));
    __builtin_memcpy(output, &packed_value, sizeof(packed_value));
  }
  if (thread < size % items_per_pack) { slots[packs * items_per_pack + thread] = value; }
}

}  // namespace detail
#endif

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr bucket_storage_ref<T, BucketSize, Extent>::bucket_storage_ref(
  Extent size, value_type* slots) noexcept
  : extent_{size}, slots_{slots}
{
  static_assert(cuda::std::has_single_bit(alignment), "Alignment must be a power of 2");
  assert(reinterpret_cast<cuda::std::uintptr_t>(slots) % alignment == 0 &&
         "Storage must be properly aligned");
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::iterator
bucket_storage_ref<T, BucketSize, Extent>::end() noexcept
{
  return iterator{reinterpret_cast<value_type*>(this->data() + this->capacity())};
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::iterator
bucket_storage_ref<T, BucketSize, Extent>::end() const noexcept
{
  return iterator{reinterpret_cast<value_type*>(this->data() + this->capacity())};
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::value_type*
bucket_storage_ref<T, BucketSize, Extent>::data() noexcept
{
  return slots_;
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::value_type*
bucket_storage_ref<T, BucketSize, Extent>::data() const noexcept
{
  return slots_;
}

template <typename T, int BucketSize, typename Extent>
__device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::bucket_type
bucket_storage_ref<T, BucketSize, Extent>::operator[](size_type index) const noexcept
{
  return *reinterpret_cast<bucket_type*>(this->data() + index);
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::size_type
bucket_storage_ref<T, BucketSize, Extent>::num_buckets() const noexcept
{
  return static_cast<size_type>(extent_) / bucket_size;
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::size_type
bucket_storage_ref<T, BucketSize, Extent>::capacity() const noexcept
{
  return static_cast<size_type>(extent_);
}

template <typename T, int BucketSize, typename Extent>
__host__ __device__ constexpr typename bucket_storage_ref<T, BucketSize, Extent>::extent_type
bucket_storage_ref<T, BucketSize, Extent>::extent() const noexcept
{
  return extent_;
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
constexpr bucket_storage<T, BucketSize, Extent, Allocator>::bucket_storage(
  Extent size, Allocator const& allocator, cuda::stream_ref stream)
  : extent_{size}, slots_{[this, &allocator, stream]() {
      constexpr std::size_t align  = ref_type::alignment;
      constexpr std::size_t extra  = (align - 1) / sizeof(value_type) + 1;
      std::size_t const alloc_size = static_cast<std::size_t>(capacity()) + extra;
      aligned_deleter deleter{nullptr, alloc_size, allocator, stream};
      auto* const raw_ptr = deleter.allocator_.allocate(alloc_size, stream);
      deleter.raw_ptr_    = raw_ptr;
      auto* const aligned_ptr      = reinterpret_cast<value_type*>(
        (reinterpret_cast<cuda::std::uintptr_t>(raw_ptr) + align - 1) & ~(align - 1));
      return std::unique_ptr<value_type, aligned_deleter>{aligned_ptr, std::move(deleter)};
    }()}
{
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
constexpr typename bucket_storage<T, BucketSize, Extent, Allocator>::value_type*
bucket_storage<T, BucketSize, Extent, Allocator>::data() const noexcept
{
  return slots_.get();
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
constexpr typename bucket_storage<T, BucketSize, Extent, Allocator>::allocator_type
bucket_storage<T, BucketSize, Extent, Allocator>::allocator() const noexcept
{
  return slots_.get_deleter().allocator_;
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
constexpr typename bucket_storage<T, BucketSize, Extent, Allocator>::ref_type
bucket_storage<T, BucketSize, Extent, Allocator>::ref() const noexcept
{
  return ref_type{this->extent(), this->data()};
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
void bucket_storage<T, BucketSize, Extent, Allocator>::initialize(value_type key,
                                                                  cuda::stream_ref stream)
{
  this->initialize_async(key, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
  stream.sync();
#else
  stream.wait();
#endif
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
void bucket_storage<T, BucketSize, Extent, Allocator>::initialize_async(value_type key,
                                                                        cuda::stream_ref stream)
{
  if (this->capacity() == 0) { return; }

#if defined(CUCO_GFX938_VECTOR_INIT) && CUCO_GFX938_VECTOR_INIT
  if constexpr (cuda::std::is_trivially_copyable_v<T> && 16 % sizeof(T) == 0) {
    if (detail::use_gfx938_fast_path() &&
        reinterpret_cast<std::uintptr_t>(this->data()) % 16 == 0) {
      constexpr int block_size = 256;
      auto const blocks = detail::bulk_grid_limit_gfx938(
        detail::grid_size(this->capacity(), 1, 16 / sizeof(T), block_size));
      detail::initialize_contiguous_slots<<<blocks, block_size, 0, stream.get()>>>(
        this->data(), this->capacity(), key);
      CUCO_CUDA_TRY(cudaGetLastError());
      return;
    }
  }
#endif

  auto ftor = cuco::detail::initialize_functor<size_type, T>{this->data(), key};
  CUCO_CUDA_TRY(cub::DeviceFor::Bulk(this->capacity(), ftor, stream.get()));
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
__host__ __device__ constexpr typename bucket_storage<T, BucketSize, Extent, Allocator>::size_type
bucket_storage<T, BucketSize, Extent, Allocator>::num_buckets() const noexcept
{
  return static_cast<size_type>(extent_) / bucket_size;
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
__host__ __device__ constexpr typename bucket_storage<T, BucketSize, Extent, Allocator>::size_type
bucket_storage<T, BucketSize, Extent, Allocator>::capacity() const noexcept
{
  return static_cast<size_type>(extent_);
}

template <typename T, int BucketSize, typename Extent, typename Allocator>
__host__ __device__ constexpr typename bucket_storage<T, BucketSize, Extent, Allocator>::extent_type
bucket_storage<T, BucketSize, Extent, Allocator>::extent() const noexcept
{
  return extent_;
}

}  // namespace cuco
