// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuco/hash_functions.cuh>

#include <cuda/std/array>
#include <cuda/std/type_traits>

#include <cstdint>

namespace cuco::experimental {

/**
 * @brief Independent insert and lookup layouts for a sectorized Bloom filter.
 *
 * The thread count is the number of lanes that cooperate on a key. Each lane processes
 * the given number of contiguous words per step. Both products must divide the block's
 * word count, so a layout may cover the block over several steps.
 */
template <std::uint32_t AddThreads,
          std::uint32_t AddWordsPerThread,
          std::uint32_t ContainsThreads,
          std::uint32_t ContainsWordsPerThread>
struct sectorized_bloom_layout {
  static constexpr auto add_threads               = AddThreads;
  static constexpr auto add_words_per_thread      = AddWordsPerThread;
  static constexpr auto contains_threads          = ContainsThreads;
  static constexpr auto contains_words_per_thread = ContainsWordsPerThread;
};

/**
 * @brief Sectorized Bloom fingerprint policy with 32- or 64-bit words.
 *
 * @tparam Key Default hasher's input type.
 * @tparam Hash Hasher that returns a 64-bit unsigned integer.
 * @tparam WordBytes Size of each word in the filter.
 * @tparam WordsPerBlock Number of words in a block. Must be a power of two.
 * @tparam PatternBits Number of salt-based fingerprint bits requested per key.
 * @tparam FastL2Add Skip a hash-selected word in the first 32-byte sector. This changes the
 * fingerprint, so inserts and lookups must use the same setting.
 * @tparam ConditionalAdd Skip atomic OR when all fingerprint bits are already set.
 * @tparam EarlyExitContains Stop each lookup lane after its first missing fingerprint word.
 * @tparam Layout A sectorized_bloom_layout, or void to use the library's default scheduling.
 */
template <class Key,
          class Hash = cuco::xxhash_64<Key>,
          std::uint32_t WordBytes = 4,
          std::uint32_t WordsPerBlock = 32 / WordBytes,
          std::uint32_t PatternBits = WordsPerBlock,
          bool FastL2Add = false,
          bool ConditionalAdd = false,
          bool EarlyExitContains = false,
          class Layout = void>
class sectorized_bloom_filter_policy {
  static constexpr bool valid_layout(std::uint32_t lanes, std::uint32_t words)
  {
    return lanes != 0 && lanes <= WordsPerBlock && words != 0 && words <= WordsPerBlock &&
           WordsPerBlock % (lanes * words) == 0;
  }

 public:
  using word_type        = cuda::std::conditional_t<WordBytes == 4, unsigned int, unsigned long long>;
  using hash_result_type = std::uint64_t;
  using layout_type      = Layout;

  static constexpr auto words_per_block      = WordsPerBlock;
  static constexpr bool fast_l2_add          = FastL2Add && WordBytes * WordsPerBlock >= 32;
  static constexpr bool conditional_add      = ConditionalAdd;
  static constexpr bool early_exit_contains  = EarlyExitContains;

  static_assert(WordBytes == 4 || WordBytes == 8, "Bloom word size must be 4 or 8 bytes");
  static_assert(WordsPerBlock != 0 && WordsPerBlock <= 32 &&
                  (WordsPerBlock & (WordsPerBlock - 1)) == 0,
                "The number of Bloom words per block must be a power of two up to 32");
  static_assert(PatternBits >= WordsPerBlock && PatternBits <= 64,
                "The number of fingerprint bits must be between the word count and 64");
  static_assert(
    [] {
      if constexpr (cuda::std::is_void_v<Layout>) {
        return true;
      } else {
        return valid_layout(Layout::add_threads, Layout::add_words_per_thread) &&
               valid_layout(Layout::contains_threads, Layout::contains_words_per_thread);
      }
    }(),
    "Each Bloom layout's threads times words per step must evenly divide the block's word count");

  __host__ __device__ constexpr sectorized_bloom_filter_policy() = default;
  __host__ __device__ explicit constexpr sectorized_bloom_filter_policy(Hash hash) : hash_{hash} {}

  [[nodiscard]] __host__ __device__ constexpr std::uint32_t pattern_bits() const noexcept
  {
    return PatternBits;
  }

  template <class Probe>
  [[nodiscard]] __device__ constexpr hash_result_type hash(Probe const& key) const
  {
    static_assert(cuda::std::is_same_v<decltype(hash_(key)), hash_result_type>,
                  "Sectorized Bloom policy requires a 64-bit unsigned hash");
    return hash_(key);
  }

  template <class Extent>
  [[nodiscard]] __device__ constexpr auto block_index(hash_result_type hash, Extent blocks) const
  {
    using size_type  = typename Extent::value_type;
    auto const count = static_cast<size_type>(blocks);
    auto const upper = hash >> 32;
    auto const low   = (upper * static_cast<std::uint32_t>(count)) >> 32;
    if constexpr (sizeof(size_type) > sizeof(std::uint32_t)) {
      // Split the multiplication so a 64-bit extent cannot overflow the intermediate result.
      return static_cast<size_type>(low + upper * (static_cast<std::uint64_t>(count) >> 32));
    } else {
      return static_cast<size_type>(low);
    }
  }

  [[nodiscard]] __device__ constexpr word_type word_pattern(hash_result_type hash,
                                                           std::uint32_t word) const
  {
    auto const lower = static_cast<std::uint32_t>(hash);
    if constexpr (fast_l2_add) {
      constexpr auto skipped_word_shift = WordBytes == 4 ? 29u : 30u;
      if (word == (lower >> skipped_word_shift)) { return 0; }
    }

    constexpr auto bits_per_word = (PatternBits + WordsPerBlock - 1) / WordsPerBlock;
    constexpr auto bit_index_shift = WordBytes == 4 ? 27u : 26u;
    word_type result{0};
    for (std::uint32_t i = 0; i < bits_per_word; ++i) {
      auto const salt_index = word * bits_per_word + i;
      if (salt_index < PatternBits) {
        auto const bit = (salts_[salt_index] * lower) >> bit_index_shift;
        result |= word_type{1} << bit;
      }
    }
    return result;
  }

 private:
  Hash hash_{};

  // Salt sequence from the cuCollections sectorized policy (9f69f1f).
  static constexpr cuda::std::array<std::uint32_t, 64> salts_{
    0x47b6137bU, 0x44974d91U, 0x8824ad5bU, 0xa2b7289dU, 0x705495c7U, 0x2df1424bU,
    0x9efc4947U, 0x5c6bfb31U, 0xb24bcdffU, 0xb6843d6dU, 0x6db04543U, 0x3a12efddU,
    0xb0ddd463U, 0x8d22f6e7U, 0xb82f1e53U, 0x7db9f86bU, 0xc7afe639U, 0xfb135cd7U,
    0x693256e1U, 0x9466d871U, 0x23d3d02fU, 0x6461d049U, 0x66a91621U, 0xbaa3006fU,
    0x52fb8d99U, 0x3ea88b4fU, 0xf470cfdU, 0xb1db79a5U, 0x9809fcd1U, 0xbced4445U,
    0x2eb7c737U, 0x2cea6803U, 0x156f1955U, 0x8813c027U, 0xa26819f9U, 0x4c3b57bdU,
    0x7df94487U, 0xb975e769U, 0xb8f20cb5U, 0x5c9e2e77U, 0x5fb1735fU, 0x3a6f759bU,
    0x3c090923U, 0xfced424dU, 0xa187a6a9U, 0x6f070a41U, 0x2c85233bU, 0x7e62258bU,
    0x2771ef17U, 0x13bbf093U, 0x4ff059e5U, 0xe3ce3d0fU, 0xf1b4789fU, 0x9fbb6173U,
    0x6a320cf5U, 0x1be2c481U, 0x7ba8222bU, 0x6fd619b3U, 0x7b1bbf0dU, 0x8b8993adU,
    0x448eca95U, 0x82ab09d9U, 0x2ce53909U, 0x4f548685U
  };
};

}  // namespace cuco::experimental
