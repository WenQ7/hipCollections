/*
 * Copyright (c) 2024, NVIDIA CORPORATION.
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

#include <cuco/detail/storage/storage_base.cuh>
#include <cuco/utility/cuda_thread_scope.cuh>

#include <cuda/atomic>
#include <cuda/stream_ref>

#include <cstddef>

namespace cuco {

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr bloom_filter<Key, Extent, Scope, Policy, Allocator>::bloom_filter(
  Extent num_blocks,
  cuda_thread_scope<Scope>,
  Policy const& policy,
  Allocator const& alloc,
  cuda::stream_ref stream)
  : allocator_{alloc},
    data_{allocator_.allocate(num_blocks, stream),
          detail::custom_deleter<std::size_t, allocator_type>{num_blocks, allocator_, stream}},
    ref_{data_.get(), num_blocks, {}, policy}
{
  this->clear_async(stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::clear(
  cuda::stream_ref stream)
{
  clear_async(stream);
  stream.wait();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::clear_async(
  cuda::stream_ref stream)
{
  ref_.clear_async(stream);
#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>{submitted_keys_}.store(
    0, cuda::memory_order_relaxed);
#endif
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::add(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  add_async(first, last, stream);
  stream.wait();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::add_async(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  ref_.add_async(first, last, stream);
#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  note_bulk_insert(cuco::detail::distance(first, last));
#endif
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class StencilIt, class Predicate>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::add_if(
  InputIt first, InputIt last, StencilIt stencil, Predicate pred, cuda::stream_ref stream)
{
  ref_.add_if(first, last, stencil, pred, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class StencilIt, class Predicate>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::add_if_async(
  InputIt first, InputIt last, StencilIt stencil, Predicate pred, cuda::stream_ref stream) noexcept
{
  ref_.add_if_async(first, last, stencil, pred, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::contains(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream) const
{
  contains_async(first, last, output_begin, stream);
  stream.wait();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::contains_async(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream) const noexcept
{
#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  // About seven submitted hashes per bit of a 32-bit word. The GPU still checks actual coverage.
  auto const blocks = static_cast<std::uint64_t>(ref_.block_extent());
  if (blocks >= (1u << 22) && blocks <= (1u << 26) &&
      cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>{submitted_keys_}.load(
        cuda::memory_order_relaxed) >= blocks * 224 &&
      ref_.impl_.try_bulk_coverage(first, last, output_begin, stream)) {
    return;
  }
#endif
  ref_.contains_async(first, last, output_begin, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class StencilIt, class Predicate, class OutputIt>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::contains_if(
  InputIt first,
  InputIt last,
  StencilIt stencil,
  Predicate pred,
  OutputIt output_begin,
  cuda::stream_ref stream) const
{
  ref_.contains_if(first, last, stencil, pred, output_begin, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class StencilIt, class Predicate, class OutputIt>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::contains_if_async(
  InputIt first,
  InputIt last,
  StencilIt stencil,
  Predicate pred,
  OutputIt output_begin,
  cuda::stream_ref stream) const noexcept
{
  ref_.contains_if_async(first, last, stencil, pred, output_begin, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::merge(
  bloom_filter<Key, Extent, Scope, Policy, Allocator> const& other, cuda::stream_ref stream)
{
  ref_.merge(other.ref_, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::merge_async(
  bloom_filter<Key, Extent, Scope, Policy, Allocator> const& other, cuda::stream_ref stream)
{
  ref_.merge_async(other.ref_, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::intersect(
  bloom_filter<Key, Extent, Scope, Policy, Allocator> const& other, cuda::stream_ref stream)
{
  ref_.intersect(other.ref_, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ constexpr void bloom_filter<Key, Extent, Scope, Policy, Allocator>::intersect_async(
  bloom_filter<Key, Extent, Scope, Policy, Allocator> const& other, cuda::stream_ref stream)
{
  ref_.intersect_async(other.ref_, stream);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ constexpr
  typename bloom_filter<Key, Extent, Scope, Policy, Allocator>::word_type*
  bloom_filter<Key, Extent, Scope, Policy, Allocator>::data() noexcept
{
  return ref_.data();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ constexpr
  typename bloom_filter<Key, Extent, Scope, Policy, Allocator>::word_type const*
  bloom_filter<Key, Extent, Scope, Policy, Allocator>::data() const noexcept
{
  return ref_.data();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ constexpr
  typename bloom_filter<Key, Extent, Scope, Policy, Allocator>::extent_type
  bloom_filter<Key, Extent, Scope, Policy, Allocator>::block_extent() const noexcept
{
  return ref_.block_extent();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ constexpr
  typename bloom_filter<Key, Extent, Scope, Policy, Allocator>::allocator_type
  bloom_filter<Key, Extent, Scope, Policy, Allocator>::allocator() const noexcept
{
  return allocator_;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ constexpr
  typename bloom_filter<Key, Extent, Scope, Policy, Allocator>::template ref_type<>
  bloom_filter<Key, Extent, Scope, Policy, Allocator>::ref() const noexcept
{
  return ref_;
}

}  // namespace cuco
