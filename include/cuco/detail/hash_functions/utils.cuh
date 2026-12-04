/*
 * Copyright (c) 2023-2025, NVIDIA CORPORATION.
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

#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

namespace cuco::detail {

template <typename T, typename U, typename Extent>
constexpr __host__ __device__ T load_chunk(U const* const data, Extent index) noexcept
{
  auto const bytes = reinterpret_cast<cuda::std::byte const*>(data);
  T chunk;
  memcpy(&chunk, bytes + index * sizeof(T), sizeof(T));
  return chunk;
}

constexpr __host__ __device__ cuda::std::uint32_t rotl32(cuda::std::uint32_t x,
                                                         cuda::std::int8_t r) noexcept
{
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
  if (!__builtin_is_constant_evaluated()) {
    // Keep a rotate after multiplication as one instruction on gfx938.
    return __builtin_amdgcn_alignbit(x, x, 32 - static_cast<unsigned>(r));
  }
#endif
  return (x << r) | (x >> (32 - r));
}

constexpr __host__ __device__ cuda::std::uint64_t rotl64(cuda::std::uint64_t x,
                                                         cuda::std::int8_t r) noexcept
{
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
  if (!__builtin_is_constant_evaluated()) {
    // Each alignbit extracts one half of the 64-bit right rotation.
    auto const right = (0u - static_cast<unsigned>(r)) & 63u;
    auto const shift = right & 31u;
    auto const lo    = static_cast<std::uint32_t>(x);
    auto const hi    = static_cast<std::uint32_t>(x >> 32);
    auto const low   = (right & 32u) ? hi : lo;
    auto const high  = (right & 32u) ? lo : hi;
    return (std::uint64_t{__builtin_amdgcn_alignbit(low, high, shift)} << 32) |
           __builtin_amdgcn_alignbit(high, low, shift);
  }
#endif
  return (x << r) | (x >> (64 - r));
}

};  // namespace cuco::detail
