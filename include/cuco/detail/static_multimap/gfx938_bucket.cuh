/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace cuco::detail::gfx938_multimap {

// Construct on the host for a divisor >= 2. The high product gives the exact quotient or one less.
struct bucket_divisor {
  explicit constexpr bucket_divisor(std::uint32_t d)
    : divisor{d}, reciprocal{static_cast<std::uint32_t>((std::uint64_t{1} << 32) / d)}
  {
  }

  [[nodiscard]] __host__ __device__ constexpr std::uint32_t remainder(std::uint32_t hash) const
  {
    auto const quotient = static_cast<std::uint32_t>((std::uint64_t{hash} * reciprocal) >> 32);
    auto const result   = hash - quotient * divisor;
    return result >= divisor ? result - divisor : result;
  }

  std::uint32_t divisor;
  std::uint32_t reciprocal;
};

}  // namespace cuco::detail::gfx938_multimap
