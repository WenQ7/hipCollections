/*
 * Copyright (c) 2021-2025, NVIDIA CORPORATION.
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

#include <cuco/detail/error.hpp>
#include <cuco/detail/utility/cuda.cuh>

#include <cstdint>
#if defined(CUCO_HCU_MIXED_ARCHITECTURES)
#include <cstring>
#endif

namespace cuco {
namespace detail {

constexpr std::int32_t default_block_size() noexcept { return 128; }

[[nodiscard]] inline bool use_gfx938_fast_path() noexcept
{
#if defined(CUCO_HCU_MIXED_ARCHITECTURES)
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) { return false; }
  static thread_local int cached_device = -1;
  static thread_local bool cached_gfx938 = false;
  if (device != cached_device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess) { return false; }
    cached_gfx938 =
      std::strncmp(props.gcnArchName, "gfx938", 6) == 0 &&
      (props.gcnArchName[6] == '\0' || props.gcnArchName[6] == ':');
    cached_device = device;
  }
  return cached_gfx938;
#else
  return true;
#endif
}

// These bulk kernels iterate by grid stride; limiting the grid bounds scheduling overhead.
constexpr index_type bulk_grid_limit_gfx938(index_type blocks) noexcept
{
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
  return blocks > 32768 ? 32768 : blocks;
#else
  return blocks;
#endif
}

// HIP requires the total number of threads in a launch dimension to fit in 32 bits.
// A grid-stride loop still covers the full range when it launches fewer blocks.
constexpr index_type grid_stride_launch_limit(index_type blocks, std::int32_t block_size) noexcept
{
  auto const limit = static_cast<index_type>(UINT32_MAX) / block_size;
  return blocks > limit ? bulk_grid_limit_gfx938(limit) : blocks;
}

/// Default stride
constexpr std::int32_t default_stride() noexcept { return 1; }

/**
 * @brief Computes the desired 1D grid size with the given parameters
 *
 * @param num Number of elements to handle in the kernel
 * @param cg_size Number of threads per CUDA Cooperative Group
 * @param stride Number of elements to be handled by each thread
 * @param block_size Number of threads in each thread block
 *
 * @return The resulting grid size
 */
constexpr auto grid_size(index_type num,
                         std::int32_t cg_size    = 1,
                         std::int32_t stride     = default_stride(),
                         std::int32_t block_size = default_block_size()) noexcept
{
  return (cg_size * num + stride * block_size - 1) / (stride * block_size);
}

/**
 * @brief Computes the ideal 1D grid size with the given parameters
 *
 * @tparam Kernel Kernel type
 *
 * @param block_size Number of threads in each thread block
 * @param kernel CUDA kernel to launch
 * @param dynamic_shm_size Dynamic shared memory size
 *
 * @return The grid size that delivers the highest occupancy
 */
template <typename Kernel>
constexpr auto max_occupancy_grid_size(std::int32_t block_size,
                                       Kernel kernel,
                                       std::size_t dynamic_shm_size = 0)
{
  int device = 0;
  CUCO_CUDA_TRY(cudaGetDevice(&device));

  int num_multiprocessors = -1;
  CUCO_CUDA_TRY(
    cudaDeviceGetAttribute(&num_multiprocessors, cudaDevAttrMultiProcessorCount, device));

  int max_active_blocks_per_multiprocessor{};
  CUCO_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &max_active_blocks_per_multiprocessor, kernel, block_size, dynamic_shm_size));

  return max_active_blocks_per_multiprocessor * num_multiprocessors;
}

}  // namespace detail
}  // namespace cuco
