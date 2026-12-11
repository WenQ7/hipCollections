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

// Modifications Copyright (c) 2024-2025 Advanced Micro Devices, Inc.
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

#include <cuco/detail/hash_functions/utils.cuh>
#include <cuco/extent.cuh>

#include <cuda/std/cstddef>

#include <cstdint>
#include <type_traits>

namespace cuco::detail {

/**
 * @brief A `XXHash_32` hash function to hash the given argument on host and device.
 *
 * XXHash_32 implementation from
 * https://github.com/Cyan4973/xxHash
 * -----------------------------------------------------------------------------
 * xxHash - Extremely Fast Hash algorithm
 * Header File
 * Copyright (C) 2012-2021 Yann Collet
 *
 * BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met:
 *
 *    * Redistributions of source code must retain the above copyright
 *      notice, this list of conditions and the following disclaimer.
 *    * Redistributions in binary form must reproduce the above
 *      copyright notice, this list of conditions and the following disclaimer
 *      in the documentation and/or other materials provided with the
 *      distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * @tparam Key The type of the values to hash
 */
template <typename Key>
struct XXHash_32 {
 private:
  static constexpr std::uint32_t prime1 = 0x9e3779b1u;
  static constexpr std::uint32_t prime2 = 0x85ebca77u;
  static constexpr std::uint32_t prime3 = 0xc2b2ae3du;
  static constexpr std::uint32_t prime4 = 0x27d4eb2fu;
  static constexpr std::uint32_t prime5 = 0x165667b1u;

 public:
  using argument_type = Key;            ///< The type of the values taken as argument
  using result_type   = std::uint32_t;  ///< The type of the hash values produced

  /**
   * @brief Constructs a XXH32 hash function with the given `seed`.
   *
   * @param seed A custom number to randomize the resulting hash value
   */
  __host__ __device__ constexpr XXHash_32(std::uint32_t seed = 0) : seed_{seed} {}

  /**
   * @brief Returns a hash value for its argument, as a value of type `result_type`.
   *
   * @param key The input argument to hash
   * @return The resulting hash value for `key`
   */
  constexpr result_type __host__ __device__ operator()(Key const& key) const noexcept
  {
    if constexpr (sizeof(Key) <= 16) {
      Key const key_copy = key;
      return compute_hash(reinterpret_cast<cuda::std::byte const*>(&key_copy),
                          cuco::extent<std::size_t, sizeof(Key)>{});
    } else {
      return compute_hash(reinterpret_cast<cuda::std::byte const*>(&key),
                          cuco::extent<std::size_t, sizeof(Key)>{});
    }
  }

  /**
   * @brief Returns a hash value for its argument, as a value of type `result_type`.
   *
   * @tparam Extent The extent type
   *
   * @param bytes The input argument to hash
   * @param size The extent of the data in bytes
   * @return The resulting hash value
   */
  template <typename Extent>
  constexpr result_type __host__ __device__ compute_hash(cuda::std::byte const* bytes,
                                                         Extent size) const noexcept
  {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    // Issue tail reads before the 16-byte stripe loop so they can overlap its arithmetic.
    auto const tail_size = static_cast<unsigned>(size % 4);
    auto const suffix = static_cast<std::size_t>(size) & ~std::size_t{3};
    std::uint32_t two_bytes{};
    std::uint32_t last_byte{};
    if (tail_size >= 2) { two_bytes = load_chunk<std::uint16_t>(bytes + suffix, 0); }
    if (tail_size & 1u) {
      last_byte = cuda::std::to_integer<std::uint32_t>(bytes[suffix + (tail_size & 2u)]);
    }

    auto const tail_bytes = static_cast<std::size_t>(size) & 15u;
    auto const tail_offset = static_cast<std::size_t>(size) - tail_bytes;
    std::uint64_t word_pair{};
    std::uint32_t word{};
    if (tail_bytes & 8u) { word_pair = load_chunk<std::uint64_t>(bytes + tail_offset, 0); }
    if (tail_bytes & 4u) {
      word = load_chunk<std::uint32_t>(bytes + tail_offset + (tail_bytes & 8u), 0);
    }
#endif

    std::size_t offset = 0;
    std::uint32_t h32{};

    // data can be processed in 16-byte chunks
    if (size >= 16) {
      auto const limit = size - 16;
      std::uint32_t v1 = seed_ + prime1 + prime2;
      std::uint32_t v2 = seed_ + prime2;
      std::uint32_t v3 = seed_;
      std::uint32_t v4 = seed_ - prime1;

      do {
        // pipeline 4*4byte computations
        auto const pipeline_offset = offset / 4;
        v1 = multiply_add<Extent, prime2>(load_chunk<std::uint32_t>(bytes, pipeline_offset + 0), v1);
        v1 = rotl32(v1, 13);
        v1 *= prime1;
        v2 = multiply_add<Extent, prime2>(load_chunk<std::uint32_t>(bytes, pipeline_offset + 1), v2);
        v2 = rotl32(v2, 13);
        v2 *= prime1;
        v3 = multiply_add<Extent, prime2>(load_chunk<std::uint32_t>(bytes, pipeline_offset + 2), v3);
        v3 = rotl32(v3, 13);
        v3 *= prime1;
        v4 = multiply_add<Extent, prime2>(load_chunk<std::uint32_t>(bytes, pipeline_offset + 3), v4);
        v4 = rotl32(v4, 13);
        v4 *= prime1;
        offset += 16;
      } while (offset <= limit);

      h32 = rotl32(v1, 1) + rotl32(v2, 7) + rotl32(v3, 12) + rotl32(v4, 18);
    } else {
      h32 = seed_ + prime5;
    }

    h32 += size;

#if (defined(__gfx936__) || defined(__gfx938__)) && defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx938__)
    if (tail_bytes & 8u) {
      h32 = rotl32(h32 + static_cast<std::uint32_t>(word_pair) * prime3, 17) * prime4;
      h32 = rotl32(h32 + static_cast<std::uint32_t>(word_pair >> 32) * prime3, 17) * prime4;
    }
    if (tail_bytes & 4u) {
      h32 = rotl32(h32 + word * prime3, 17) * prime4;
    }
#else
    // Start the suffix reads before mixing the remaining complete words.
    auto const tail_size = static_cast<unsigned>(size % 4);
    auto const suffix    = static_cast<std::size_t>(size) & ~std::size_t{3};
    std::uint32_t two_bytes{};
    std::uint32_t last_byte{};
    if (tail_size >= 2) { two_bytes = load_chunk<std::uint16_t>(bytes + suffix, 0); }
    if (tail_size & 1u) {
      last_byte = cuda::std::to_integer<std::uint32_t>(bytes[suffix + (tail_size & 2u)]);
    }

    auto const tail_bytes = static_cast<std::size_t>(size) & 15u;
    if (tail_bytes & 8u) {
      auto const first_word  = load_chunk<std::uint32_t>(bytes, offset / 4);
      auto const second_word = load_chunk<std::uint32_t>(bytes, offset / 4 + 1);
      h32 = rotl32(h32 + first_word * prime3, 17) * prime4;
      h32 = rotl32(h32 + second_word * prime3, 17) * prime4;
      offset += 8;
    }
    if (tail_bytes & 4u) {
      auto const word = load_chunk<std::uint32_t>(bytes, offset / 4);
      h32 = rotl32(h32 + word * prime3, 17) * prime4;
    }
#endif

    if (tail_size >= 2) {
      h32 = rotl32(multiply_add<Extent, prime5>(two_bytes & 255u, h32), 11) * prime1;
      h32 = rotl32(multiply_add<Extent, prime5>(two_bytes >> 8, h32), 11) * prime1;
    }
    if (tail_size & 1u) {
      h32 = rotl32(multiply_add<Extent, prime5>(last_byte, h32), 11) * prime1;
    }
#else
    // remaining data can be processed in 4-byte chunks
    if ((size % 16) >= 4) {
      for (; offset <= size - 4; offset += 4) {
        h32 += load_chunk<std::uint32_t>(bytes, offset / 4) * prime3;
        h32 = rotl32(h32, 17) * prime4;
      }
    }

    // the following loop is only needed if the size of the key is not a multiple of the block size
    if (size % 4) {
      while (offset < size) {
        h32 += (cuda::std::to_integer<std::uint32_t>(bytes[offset]) & 255) * prime5;
        h32 = rotl32(h32, 11) * prime1;
        ++offset;
      }
    }
#endif

    return finalize(h32);
  }

  /**
   * @brief Returns a hash value for its argument, as a value of type `result_type`.
   *
   * @note This API is to ensure backward compatibility with existing use cases using `std::byte`.
   * Users are encouraged to use the appropriate `cuda::std::byte` overload whenever possible for
   * better support and performance on the device.
   *
   * @tparam Extent The extent type
   *
   * @param bytes The input argument to hash
   * @param size The extent of the data in bytes
   * @return The resulting hash value
   */
  template <typename Extent>
  constexpr result_type __host__ __device__ compute_hash(std::byte const* bytes,
                                                         Extent size) const noexcept
  {
    return this->compute_hash(reinterpret_cast<cuda::std::byte const*>(bytes), size);
  }

 private:
  template <typename Extent, std::uint32_t Factor>
  static constexpr __host__ __device__ std::uint32_t multiply_add(std::uint32_t value,
                                                                  std::uint32_t addend) noexcept
  {
#if (defined(__gfx936__) || defined(__gfx938__)) && defined(__HIP_DEVICE_COMPILE__)
    if constexpr (!std::is_empty_v<Extent>) {
      if (!__builtin_is_constant_evaluated()) {
        // The low word of the native multiply-add implements arithmetic modulo 2^32.
        std::uint64_t result;
        auto const accumulator = static_cast<std::uint64_t>(addend);
        asm("v_mad_u64_u32 %0, vcc, %1, %2, %3"
            : "=v"(result)
            : "v"(value), "s"(Factor), "v"(accumulator)
            : "vcc");
        return static_cast<std::uint32_t>(result);
      }
    }
#endif
    return value * Factor + addend;
  }

  // avalanche helper
  constexpr __host__ __device__ std::uint32_t finalize(std::uint32_t h) const noexcept
  {
    h ^= h >> 15;
    h *= prime2;
    h ^= h >> 13;
    h *= prime3;
    h ^= h >> 16;
    return h;
  }

  std::uint32_t seed_;
};

/**
 * @brief A `XXHash_64` hash function to hash the given argument on host and device.
 *
 * XXHash_64 implementation from
 * https://github.com/Cyan4973/xxHash
 * -----------------------------------------------------------------------------
 * xxHash - Extremely Fast Hash algorithm
 * Header File
 * Copyright (C) 2012-2021 Yann Collet
 *
 * BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met:
 *
 *    * Redistributions of source code must retain the above copyright
 *      notice, this list of conditions and the following disclaimer.
 *    * Redistributions in binary form must reproduce the above
 *      copyright notice, this list of conditions and the following disclaimer
 *      in the documentation and/or other materials provided with the
 *      distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * You can contact the author at:
 *   - xxHash homepage: https://www.xxhash.com
 *   - xxHash source repository: https://github.com/Cyan4973/xxHash
 *
 * @tparam Key The type of the values to hash
 */
template <typename Key>
struct XXHash_64 {
 private:
  static constexpr std::uint64_t prime1 = 11400714785074694791ull;
  static constexpr std::uint64_t prime2 = 14029467366897019727ull;
  static constexpr std::uint64_t prime3 = 1609587929392839161ull;
  static constexpr std::uint64_t prime4 = 9650029242287828579ull;
  static constexpr std::uint64_t prime5 = 2870177450012600261ull;

 public:
  using argument_type = Key;            ///< The type of the values taken as argument
  using result_type   = std::uint64_t;  ///< The type of the hash values produced

  /**
   * @brief Constructs a XXH64 hash function with the given `seed`.
   *
   * @param seed A custom number to randomize the resulting hash value
   */
  __host__ __device__ constexpr XXHash_64(std::uint64_t seed = 0) : seed_{seed} {}

  /**
   * @brief Returns a hash value for its argument, as a value of type `result_type`.
   *
   * @param key The input argument to hash
   * @return The resulting hash value for `key`
   */
  constexpr result_type __host__ __device__ operator()(Key const& key) const noexcept
  {
    if constexpr (sizeof(Key) <= 16) {
      Key const key_copy = key;
      return compute_hash(reinterpret_cast<cuda::std::byte const*>(&key_copy),
                          cuco::extent<std::size_t, sizeof(Key)>{});
    } else {
      return compute_hash(reinterpret_cast<cuda::std::byte const*>(&key),
                          cuco::extent<std::size_t, sizeof(Key)>{});
    }
  }

  /**
   * @brief Returns a hash value for its argument, as a value of type `result_type`.
   *
   * @tparam Extent The extent type
   *
   * @param bytes The input argument to hash
   * @param size The extent of the data in bytes
   * @return The resulting hash value
   */
  template <typename Extent>
  constexpr result_type __host__ __device__ compute_hash(cuda::std::byte const* bytes,
                                                         Extent size) const noexcept
  {
    std::size_t offset = 0;
    std::uint64_t h64{};

    // data can be processed in 32-byte chunks
    if (size >= 32) {
      auto const limit = size - 32;
      std::uint64_t v1 = seed_ + prime1 + prime2;
      std::uint64_t v2 = seed_ + prime2;
      std::uint64_t v3 = seed_;
      std::uint64_t v4 = seed_ - prime1;

      do {
        // pipeline 4*8byte computations
        auto const pipeline_offset = offset / 8;
        v1 += load_chunk<std::uint64_t>(bytes, pipeline_offset + 0) * prime2;
        v1 = rotl64(v1, 31);
        v1 *= prime1;
        v2 += load_chunk<std::uint64_t>(bytes, pipeline_offset + 1) * prime2;
        v2 = rotl64(v2, 31);
        v2 *= prime1;
        v3 += load_chunk<std::uint64_t>(bytes, pipeline_offset + 2) * prime2;
        v3 = rotl64(v3, 31);
        v3 *= prime1;
        v4 += load_chunk<std::uint64_t>(bytes, pipeline_offset + 3) * prime2;
        v4 = rotl64(v4, 31);
        v4 *= prime1;
        offset += 32;
      } while (offset <= limit);

      h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);

      v1 *= prime2;
      v1 = rotl64(v1, 31);
      v1 *= prime1;
      h64 ^= v1;
      h64 = h64 * prime1 + prime4;

      v2 *= prime2;
      v2 = rotl64(v2, 31);
      v2 *= prime1;
      h64 ^= v2;
      h64 = h64 * prime1 + prime4;

      v3 *= prime2;
      v3 = rotl64(v3, 31);
      v3 *= prime1;
      h64 ^= v3;
      h64 = h64 * prime1 + prime4;

      v4 *= prime2;
      v4 = rotl64(v4, 31);
      v4 *= prime1;
      h64 ^= v4;
      h64 = h64 * prime1 + prime4;
    } else {
      h64 = seed_ + prime5;
    }

    h64 += size;

    // remaining data can be processed in 8-byte chunks
    if ((size % 32) >= 8) {
      for (; offset <= size - 8; offset += 8) {
        std::uint64_t k1 = load_chunk<std::uint64_t>(bytes, offset / 8) * prime2;
        k1               = rotl64(k1, 31) * prime1;
        h64 ^= k1;
        h64 = rotl64(h64, 27) * prime1 + prime4;
      }
    }

    // remaining data can be processed in 4-byte chunks
    if ((size % 8) >= 4) {
      for (; offset <= size - 4; offset += 4) {
        h64 ^= (load_chunk<std::uint32_t>(bytes, offset / 4) & 0xffffffffull) * prime1;
        h64 = rotl64(h64, 23) * prime2 + prime3;
      }
    }

    // the following loop is only needed if the size of the key is not a multiple of a previous
    // block size
    if (size % 4) {
      while (offset < size) {
        h64 ^= (cuda::std::to_integer<std::uint32_t>(bytes[offset]) & 0xff) * prime5;
        h64 = rotl64(h64, 11) * prime1;
        ++offset;
      }
    }
    return finalize(h64);
  }

  /**
   * @brief Returns a hash value for its argument, as a value of type `result_type`.
   *
   * @note This API is to ensure backward compatibility with existing use cases using `std::byte`.
   * Users are encouraged to use the appropriate `cuda::std::byte` overload whenever possible for
   * better support and performance on the device.
   *
   * @tparam Extent The extent type
   *
   * @param bytes The input argument to hash
   * @param size The extent of the data in bytes
   * @return The resulting hash value
   */
  template <typename Extent>
  constexpr result_type __host__ __device__ compute_hash(std::byte const* bytes,
                                                         Extent size) const noexcept
  {
    return this->compute_hash(reinterpret_cast<cuda::std::byte const*>(bytes), size);
  }

 private:
  // avalanche helper
  constexpr __host__ __device__ std::uint64_t finalize(std::uint64_t h) const noexcept
  {
    h ^= h >> 33;
    h *= prime2;
    h ^= h >> 29;
    h *= prime3;
    h ^= h >> 32;
    return h;
  }

  std::uint64_t seed_;
};

}  // namespace cuco::detail
