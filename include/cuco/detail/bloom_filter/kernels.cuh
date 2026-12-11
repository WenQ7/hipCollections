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

// Modifications Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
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

#include <cuco/cuda_runtime_api.h>
#include <cuco/detail/utility/cuda.cuh>
#include <cuco/detail/utility/math.cuh>

#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>

#include <hip/hip_cooperative_groups.h>
#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cstdint>

namespace cuco::detail::bloom_filter_ns {

CUCO_SUPPRESS_KERNEL_WARNINGS

template <int32_t BlockSize,
          class InputIt,
          class Ref,
          int32_t GroupSize = 0,
          bool SampleExisting = false,
          bool SingleBit = false,
          bool Striped = false,
          bool PairBatches = false>
CUCO_KERNEL __launch_bounds__(BlockSize) void add(InputIt first,
                                                  cuco::detail::index_type n,
                                                  Ref ref)
{
  namespace cg = cooperative_groups;

  constexpr auto tile_size = [] {
    if constexpr (Striped) {
      return 8;
    } else if constexpr (GroupSize != 0) {
      return GroupSize;
    } else {
#if defined(__gfx938__)
      // For 32-byte blocks, give each word its own lane and process eight tiles per wave.
      if constexpr (Ref::words_per_block == 8 && sizeof(typename Ref::word_type) == 4) {
        return 8;
      }
#endif
      return static_cast<int32_t>(HIPCO_DEVICE_WAVEFRONT_SIZE);
    }
  }();
  auto const thread         = cuco::detail::global_thread_id();
  auto const tile_idx       = thread / tile_size;
  auto const n_tiles        = gridDim.x * BlockSize / tile_size;
  auto const items_per_tile = cuco::detail::int_div_ceil(n, n_tiles);
  auto const tile_start     = tile_idx * items_per_tile;
  [[maybe_unused]] bool coalesce_runs = false;

  if constexpr (Striped) {
    using index_type = cuco::detail::index_type;
    constexpr auto width = HIPCO_DEVICE_WAVEFRONT_SIZE;
    constexpr auto tiles_per_wave = width / tile_size;
    auto const wave_tile  = tile_idx % tiles_per_wave;
    auto const wave_start = (tile_idx - wave_tile) * items_per_tile;
    auto const wave_span  = items_per_tile * tiles_per_wave;
    auto const remaining  = n - wave_start;
    auto const wave_items = remaining < wave_span ? remaining : wave_span;
    auto const lane       = thread % width;

    // Sample nearby keys before changing their assignment to tiles. Clustered duplicates
    // can otherwise make many lanes issue atomics to the same filter words at once.
    auto const has_diverse_keys = [&](index_type start) {
      auto const key = static_cast<unsigned long long>(*(first + start + lane));
      auto const neighbor = __shfl_xor(key, 1, width);
      auto const other_tile = __shfl_xor(key, tile_size, width);
      return __popcll(__ballot(key == neighbor || key == other_tile)) <= width / 8;
    };
    if (wave_items >= width && has_diverse_keys(wave_start) &&
        has_diverse_keys(wave_start + (wave_items - width) / 2)) {
      // Keep the wave's key range and give neighboring tiles adjacent keys within it.
      auto const start = wave_tile * tile_size;
      auto const tail  = wave_items % width - start;
      auto const extra = tail <= 0 ? 0 : (tail >= tile_size ? tile_size : tail);
      auto const items = wave_items / width * tile_size + extra;
      using input_type = typename cuda::std::iterator_traits<InputIt>::value_type;
      auto const load_key = [=] __device__(index_type i) -> input_type {
        auto const index = wave_start + start + (i / tile_size) * width + i % tile_size;
        return *(first + index);
      };
      auto const input = cuda::make_transform_iterator(cuda::counting_iterator<index_type>{0}, load_key);
      auto const tile  = cg::tiled_partition<tile_size, cg::thread_block>(cg::this_thread_block());
      ref.template add<SampleExisting, SingleBit, PairBatches>(tile, input, input + items);
      return;
    }

    if constexpr (PairBatches) {
      auto const count_runs = [&](index_type start) {
        auto const key      = static_cast<unsigned long long>(*(first + start + lane));
        auto const previous = __shfl_up(key, 1, width);
        return __popcll(__ballot(lane == 0 || key != previous));
      };
      // Only try coalescing when both ends of the wave's range contain long runs.
      constexpr auto max_sampled_runs = width / (2 * tile_size) + 1;
      coalesce_runs = wave_items >= width &&
                      count_runs(wave_start) <= max_sampled_runs &&
                      count_runs(wave_start + wave_items - width) <= max_sampled_runs;
    }
  }
  if (tile_start >= n) { return; }
  auto const tile_stop = (tile_start + items_per_tile < n) ? tile_start + items_per_tile : n;
  auto const tile = cg::tiled_partition<tile_size, cg::thread_block>(cg::this_thread_block());
  if constexpr (SampleExisting || SingleBit) {
    ref.template add<SampleExisting, SingleBit, PairBatches>(
      tile, first + tile_start, first + tile_stop, coalesce_runs);
  } else {
    ref.add(tile, first + tile_start, first + tile_stop);
  }
}

template <int32_t CGSize,
          int32_t BlockSize,
          class InputIt,
          class StencilIt,
          class Predicate,
          class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void add_if_n(
  InputIt first, cuco::detail::index_type n, StencilIt stencil, Predicate pred, Ref ref)
{
  namespace cg = cooperative_groups;

  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  [[maybe_unused]] auto const tile =
    cg::tiled_partition<CGSize, cg::thread_block>(cg::this_thread_block());

  while (idx < n) {
    if (pred(*(stencil + idx))) {
      typename cuda::std::iterator_traits<InputIt>::value_type const& insert_element{
        *(first + idx)};
      ref.add(tile, insert_element);
    }
    idx += loop_stride;
  }
}

template <int32_t CGSize,
          int32_t BlockSize,
          bool UseTileSize = false,
          class InputIt,
          class StencilIt,
          class Predicate,
          class OutputIt,
          class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void contains_if_n(InputIt first,
                                                            cuco::detail::index_type n,
                                                            StencilIt stencil,
                                                            Predicate pred,
                                                            OutputIt out,
                                                            Ref ref)
{
  namespace cg = cooperative_groups;

  auto const loop_stride = cuco::detail::grid_stride() / CGSize;
  auto idx               = cuco::detail::global_thread_id() / CGSize;

  [[maybe_unused]] auto const tile =
    cg::tiled_partition<CGSize, cg::thread_block>(cg::this_thread_block());

  if constexpr (CGSize == 1) {
    while (idx < n) {
      typename cuda::std::iterator_traits<InputIt>::value_type const& key = *(first + idx);
      *(out + idx) = pred(*(stencil + idx)) ? ref.contains(key) : false;
      idx += loop_stride;
    }
  } else {
    auto const tile = cg::tiled_partition<CGSize, cg::thread_block>(cg::this_thread_block());
    while (idx < n) {
      typename cuda::std::iterator_traits<InputIt>::value_type const& key = *(first + idx);
      auto const matches = [&] {
        if constexpr (UseTileSize) {
          return ref.template contains<true>(tile, key);
        } else {
          return ref.contains(tile, key);
        }
      };
      auto const found = pred(*(stencil + idx)) ? matches() : false;
      if (tile.thread_rank() == 0) { *(out + idx) = found; }
      idx += loop_stride;
    }
  }
}

template <class OutputIt>
__device__ __forceinline__ void write_query_pair(cuco::detail::index_type i,
                                                cuco::detail::index_type n,
                                                OutputIt output,
                                                unsigned matches)
{
  if constexpr (thrust::is_contiguous_iterator<OutputIt>::value) {
    using value_type = typename cuda::std::iterator_traits<OutputIt>::value_type;
    if constexpr (cuda::std::is_same_v<value_type, bool> ||
                  cuda::std::is_same_v<value_type, std::uint8_t>) {
      auto* const out = thrust::unwrap_contiguous_iterator(output) + i;
      if (i + 1 < n) {
        // Store both contiguous results with the representation of the output type.
        value_type const pair[]{static_cast<value_type>(matches & 1u),
                                static_cast<value_type>((matches >> 1) & 1u)};
        __builtin_memcpy(out, pair, sizeof(pair));
      } else {
        *out = static_cast<value_type>(matches & 1u);
      }
      return;
    }
  }
  *(output + i) = static_cast<bool>(matches & 1u);
  if (i + 1 < n) { *(output + i + 1) = static_cast<bool>(matches & 2u); }
}

template <int BlockSize, bool PackedLoads = false, class InputIt, class OutputIt, class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void contains_interleaved_pairs(
  InputIt first, cuco::detail::index_type n, OutputIt output, Ref ref)
{
  auto const tile =
    cooperative_groups::tiled_partition<2>(cooperative_groups::this_thread_block());
  auto const stride = cuco::detail::grid_stride();
  for (auto i = cuco::detail::global_thread_id() & ~cuco::detail::index_type{1}; i < n;
       i += stride) {
    auto const matches = ref.template contains_interleaved_pair<PackedLoads>(tile, first, i, n);
    if (tile.thread_rank() == 0) { write_query_pair(i, n, output, matches); }
  }
}

template <int BlockSize, class InputIt, class StencilIt, class Predicate, class OutputIt, class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void contains_paired_stencil_n(
  InputIt first,
  cuco::detail::index_type n,
  StencilIt stencil,
  Predicate pred,
  OutputIt output,
  Ref ref)
{
  auto const tile =
    cooperative_groups::tiled_partition<2>(cooperative_groups::this_thread_block());
  auto const stride = cuco::detail::grid_stride();
  for (auto i = cuco::detail::global_thread_id() & ~cuco::detail::index_type{1}; i < n;
       i += stride) {
    auto const j = i + tile.thread_rank();
    bool const selected = j < n && static_cast<bool>(pred(*(stencil + j)));
    auto const active_wave = __popcll(__ballot(selected));
    unsigned matches = 0;
    if (active_wave <= HIPCO_DEVICE_WAVEFRONT_SIZE / 4) {
      // In a sparse wave, the selected lanes can issue their own lookups.
      if (active_wave != 0) {
        matches = tile.ballot(selected && ref.contains_single_bits(*(first + j)));
      }
    } else {
      auto const active = tile.ballot(selected);
      if (active == 3u) {
        matches = ref.template contains_interleaved_pair<true>(tile, first, i, n);
      } else if (active != 0) {
        auto const index = i + (active == 2u);
        if (ref.contains_stencil_tile(tile, *(first + index))) { matches = active; }
      }
    }
    if (tile.thread_rank() == 0) { write_query_pair(i, n, output, matches); }
  }
}

#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT && \
  defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY && \
  defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
template <int BlockSize, class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void prepare_compact(
  uint32_t num_blocks, unsigned char* projection, Ref ref)
{
  auto const block = BlockSize * blockIdx.x + threadIdx.x;
  if (block < num_blocks) { ref.compact_block(block, projection); }
}

template <int BlockSize, class InputIt, class Output, class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void probe_compact(
  InputIt first, uint32_t count, uint32_t projection_bytes, Output* output,
  uint32_t block_mask, Ref ref)
{
  auto* const bytes = reinterpret_cast<unsigned char*>(output);
  auto const stride = static_cast<uint32_t>(cuco::detail::grid_stride());
  for (auto i = static_cast<uint32_t>(cuco::detail::global_thread_id());
       i < count - projection_bytes;
       i += stride) {
    auto const remaining = projection_bytes + i;
    auto const found = ref.compact_contains(*(first + remaining), bytes, block_mask);
    if (i < projection_bytes) {
      auto const first_found = ref.compact_contains(*(first + i), bytes, block_mask);
      bytes[remaining] = static_cast<unsigned char>(found | (first_found << 1));
    } else {
      output[remaining] = static_cast<Output>(found);
    }
  }
}

template <int BlockSize>
CUCO_KERNEL __launch_bounds__(BlockSize) void unpack_compact_results(
  uint32_t projection_bytes, unsigned char* output)
{
  constexpr auto bytes_per_vector = 16u;
  constexpr auto low_bit_mask = 0x01010101u;
  auto const stride = static_cast<uint32_t>(cuco::detail::grid_stride()) * bytes_per_vector;
  auto const start = static_cast<uint32_t>(cuco::detail::global_thread_id()) * bytes_per_vector;
  for (auto offset = start; offset < projection_bytes; offset += stride) {
    auto* const first = __builtin_assume_aligned(output + offset, bytes_per_vector);
    auto* const second = __builtin_assume_aligned(output + projection_bytes + offset, bytes_per_vector);
    uint32_t packed[4], first_values[4], second_values[4];
    __builtin_memcpy(packed, second, bytes_per_vector);
#pragma unroll
    for (unsigned word = 0; word < 4; ++word) {
      first_values[word] = (packed[word] >> 1) & low_bit_mask;
      second_values[word] = packed[word] & low_bit_mask;
    }
    __builtin_memcpy(first, first_values, bytes_per_vector);
    __builtin_memcpy(second, second_values, bytes_per_vector);
  }
}
#endif

template <int BlockSize, class InputIt, class StencilIt, class Predicate, class OutputIt, class Ref>
CUCO_KERNEL __launch_bounds__(BlockSize) void contains_single_bits_if(
  InputIt first, cuco::detail::index_type n, StencilIt stencil, Predicate pred, OutputIt output,
  Ref ref)
{
  auto const stride = cuco::detail::grid_stride();
  for (auto i = cuco::detail::global_thread_id(); i < n; i += stride) {
    *(output + i) = pred(*(stencil + i)) ? ref.contains_single_bits(*(first + i)) : false;
  }
}

}  // namespace cuco::detail::bloom_filter_ns
