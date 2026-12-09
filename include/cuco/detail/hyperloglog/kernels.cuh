/*
 * Copyright (c) 2024-2025, NVIDIA CORPORATION.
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

#include <cuco/detail/utility/cuda.cuh>
#include <cuco/utility/cuda_thread_scope.cuh>

#include <cuda/atomic>
#include <cuda/std/array>
#include <cuda/std/span>
#include <cuda/utility>

#include <hip/hip_cooperative_groups.h>

#include <cstddef>
#include <cstdint>
#include <new>

namespace cuco::hyperloglog_ns::detail {
CUCO_SUPPRESS_KERNEL_WARNINGS

template <class RefType>
CUCO_KERNEL void clear(RefType ref)
{
  auto const block = cooperative_groups::this_thread_block();
  if (block.group_index().x == 0) { ref.clear(block); }
}

template <class InputIt, class StencilIt, class Predicate, class RefType>
CUCO_KERNEL void add_if_gmem(
  InputIt first, cuco::detail::index_type n, StencilIt stencil, Predicate pred, RefType ref)
{
  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();

  while (idx < n) {
    if (pred(*(stencil + idx))) { ref.add(*(first + idx)); }
    idx += loop_stride;
  }
}

template <class InputIt, class StencilIt, class Predicate, class RefType>
CUCO_KERNEL void add_if_shmem(
  InputIt first, cuco::detail::index_type n, StencilIt stencil, Predicate pred, RefType ref)
{
  using local_ref_type = typename RefType::template with_scope<cuda::thread_scope_block>;

  extern __shared__ cuda::std::byte local_sketch[];

  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();
  auto const block       = cooperative_groups::this_thread_block();

  local_ref_type local_ref(cuda::std::span{local_sketch, ref.sketch_bytes()}, ref.hash_function());
  local_ref.clear(block);
  block.sync();

  while (idx < n) {
    if (pred(*(stencil + idx))) { local_ref.add(*(first + idx)); }
    idx += loop_stride;
  }
  block.sync();

  ref.merge(block, local_ref);
}

template <int32_t VectorSize, class StencilIt, class Predicate, class RefType>
CUCO_KERNEL void add_if_shmem_vectorized(typename RefType::value_type const* first,
                                         cuco::detail::index_type n,
                                         StencilIt stencil,
                                         Predicate pred,
                                         RefType ref)
{
  using value_type     = typename RefType::value_type;
  using vector_type    = cuda::std::array<value_type, VectorSize>;
  using local_ref_type = typename RefType::template with_scope<cuda::thread_scope_block>;

  extern __shared__ cuda::std::byte local_sketch[];

  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();
  auto const grid        = cooperative_groups::this_grid();
  auto const block       = cooperative_groups::this_thread_block();

  local_ref_type local_ref(cuda::std::span{local_sketch, ref.sketch_bytes()}, ref.hash_function());
  local_ref.clear(block);
  block.sync();

  vector_type vec;
  while (idx < n / VectorSize) {
    vec = *reinterpret_cast<vector_type*>(
      __builtin_assume_aligned(first + idx * VectorSize, sizeof(vector_type)));
    for (auto i = 0; i < VectorSize; ++i) {
      if (pred(*(stencil + idx * VectorSize + i))) { local_ref.add(vec[i]); }
    }
    idx += loop_stride;
  }

#if defined(CUCO_HAS_CG_INVOKE_ONE)
  cooperative_groups::invoke_one(grid, [&]() {
    auto const remainder = n % VectorSize;
    cuda::static_for<VectorSize>([&] __device__(auto i) {
      auto const item_idx = n - i() - 1;
      if (i() < remainder && pred(*(stencil + item_idx))) { local_ref.add(*(first + item_idx)); }
    });
  });
#else
  if (grid.thread_rank() == 0) {
    auto const remainder = n % VectorSize;
    cuda::static_for<VectorSize>([&] __device__(auto i) {
      auto const item_idx = n - i() - 1;
      if (i() < remainder && pred(*(stencil + item_idx))) { local_ref.add(*(first + item_idx)); }
    });
  }
#endif
  block.sync();

  ref.merge(block, local_ref);
}

// Store temporary LDS registers in bytes and update the containing word atomically.
// The destination sketch retains its original register layout.
template <class RefType>
class packed_local_sketch {
 public:
  __device__ packed_local_sketch(cuda::std::byte* scratch, RefType const& ref)
    : words_{reinterpret_cast<std::uint32_t*>(scratch)},
      word_count_{ref.sketch_bytes() / sizeof(typename RefType::register_type) / registers_per_word},
      ref_{ref}
  {
  }

  template <class Block>
  __device__ void clear(Block block)
  {
    for (auto i = block.thread_rank(); i < word_count_; i += block.size()) {
      new (words_ + i) std::uint32_t{0};
    }
  }

  __device__ void add_shared(typename RefType::value_type const& item)
  {
    auto const [index, rank] = ref_.register_for(item);
    auto const shift = (index % registers_per_word) * bits_per_rank;
    auto const value = static_cast<std::uint32_t>(rank);
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    using lds_word = std::uint32_t __attribute__((address_space(3)));
    auto* const word = (lds_word*)words_ + index / registers_per_word;
    auto old = __hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_block> word{words_[index / registers_per_word]};
    auto old = word.load(cuda::memory_order_relaxed);
#endif
    while (((old >> shift) & rank_mask) < value) {
      auto const updated = (old & ~(rank_mask << shift)) | (value << shift);
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
      if (__hip_atomic_compare_exchange_weak(
            word, &old, updated, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)) {
        return;
      }
#else
      if (word.compare_exchange_weak(old, updated, cuda::memory_order_relaxed)) { return; }
#endif
    }
  }

  template <class Block>
  __device__ void merge_into(Block block, RefType& output) const
  {
    for (auto i = block.thread_rank(); i < word_count_; i += block.size()) {
      auto const packed = words_[i];
#pragma unroll
      for (unsigned j = 0; j < registers_per_word; ++j) {
        auto const rank = static_cast<int>((packed >> (j * bits_per_rank)) & rank_mask);
        if (rank != 0) { output.update_max(i * registers_per_word + j, rank); }
      }
    }
  }

 private:
  static constexpr unsigned registers_per_word = 4;
  static constexpr unsigned bits_per_rank = 8;
  static constexpr std::uint32_t rank_mask = (1u << bits_per_rank) - 1;
  std::uint32_t* words_;
  std::size_t word_count_;
  RefType const& ref_;
};

template <bool Packed, class RefType>
__device__ auto make_local_sketch(cuda::std::byte* scratch, RefType const& ref)
{
  if constexpr (Packed) {
    return packed_local_sketch<RefType>{scratch, ref};
  } else {
    using local_ref_type = typename RefType::template with_scope<cuda::thread_scope_block>;
    return local_ref_type{cuda::std::span{scratch, ref.sketch_bytes()}, ref.hash_function()};
  }
}

template <int32_t VectorSize, class RefType, int MaxThreads = 256, bool Packed = false>
CUCO_KERNEL __launch_bounds__(MaxThreads) void add_shmem_vectorized(typename RefType::value_type const* first,
                                      cuco::detail::index_type n,
                                      RefType ref)
{
  using value_type  = typename RefType::value_type;
  using vector_type = cuda::std::array<value_type, VectorSize>;

  // Base address of dynamic shared memory is guaranteed to be aligned to at least 16 bytes which is
  // sufficient for this purpose
  extern __shared__ cuda::std::byte local_sketch[];

  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();
  auto const grid        = cooperative_groups::this_grid();
  auto const block       = cooperative_groups::this_thread_block();

  auto local_ref = make_local_sketch<Packed>(local_sketch, ref);
  local_ref.clear(block);
  block.sync();

  // each thread processes VectorSize-many items per iteration
  vector_type vec;
  while (idx < n / VectorSize) {
    vec = *reinterpret_cast<vector_type*>(
      __builtin_assume_aligned(first + idx * VectorSize, sizeof(vector_type)));
    // Keep the vector lanes in registers while applying the sketch updates.
#pragma unroll
    for (int i = 0; i < VectorSize; ++i) {
      local_ref.add_shared(vec[i]);
    }
    idx += loop_stride;
  }
  // a single thread processes the remaining items
#if defined(CUCO_HAS_CG_INVOKE_ONE)
  cooperative_groups::invoke_one(grid, [&]() {
    auto const remainder = n % VectorSize;
    for (int i = 0; i < remainder; ++i) {
      local_ref.add_shared(*(first + n - i - 1));
    }
  });
#else
  if (grid.thread_rank() == 0) {
    auto const remainder = n % VectorSize;
    for (int i = 0; i < remainder; ++i) {
      local_ref.add_shared(*(first + n - i - 1));
    }
  }
#endif
  block.sync();

  if constexpr (Packed) {
    local_ref.merge_into(block, ref);
  } else {
    ref.merge(block, local_ref);
  }
}

template <class InputIt, class RefType, int MaxThreads = 256, bool Packed = false>
CUCO_KERNEL __launch_bounds__(MaxThreads) void add_shmem(InputIt first, cuco::detail::index_type n, RefType ref)
{
  extern __shared__ cuda::std::byte local_sketch[];

  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();
  auto const block       = cooperative_groups::this_thread_block();

  auto local_ref = make_local_sketch<Packed>(local_sketch, ref);
  local_ref.clear(block);
  block.sync();

  while (idx < n) {
    local_ref.add_shared(*(first + idx));
    idx += loop_stride;
  }
  block.sync();

  if constexpr (Packed) {
    local_ref.merge_into(block, ref);
  } else {
    ref.merge(block, local_ref);
  }
}

template <class InputIt, class RefType>
CUCO_KERNEL __launch_bounds__(256) void add_gmem(InputIt first, cuco::detail::index_type n, RefType ref)
{
  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();

  while (idx < n) {
#if defined(CUCO_GFX938_HLL_TUNING) && CUCO_GFX938_HLL_TUNING
    ref.template add<true>(*(first + idx));
#else
    ref.add(*(first + idx));
#endif
    idx += loop_stride;
  }
}

template <class OtherRefType, class RefType>
CUCO_KERNEL void merge(OtherRefType other_ref, RefType ref)
{
  auto const block = cooperative_groups::this_thread_block();
  if (block.group_index().x == 0) { ref.merge(block, other_ref); }
}

// TODO this kernel currently isn't being used
template <class RefType>
CUCO_KERNEL void estimate(std::size_t* cardinality, RefType ref)
{
  auto const block = cooperative_groups::this_thread_block();
  if (block.group_index().x == 0) {
    auto const estimate = ref.estimate(block);
    if (block.thread_rank() == 0) { *cardinality = estimate; }
  }
}
}  // namespace cuco::hyperloglog_ns::detail
