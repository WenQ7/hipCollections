/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

#include <cuco/detail/bloom_filter/kernels.cuh>
#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
#include <cuco/detail/bloom_filter/block_coverage.cuh>
#endif
#include <cuco/detail/error.hpp>
#include <cuco/detail/utility/cuda.cuh>
#include <cuco/detail/utility/cuda.hpp>
#include <cuco/detail/utility/math.cuh>
#include <cuco/detail/utils.hpp>
#include <cuco/utility/cuda_thread_scope.cuh>

#if defined(__HIP_PLATFORM_NVIDIA__) or defined(__HIP_PLATFORM_NVCC__)
#include <cub/device/device_for.cuh>
#include <cub/device/device_transform.cuh>
#else
#include <hipcub/hipcub.hpp>
namespace cub = hipcub;
// NOTE(HIP/AMD): rocprim's DeviceTransform doesn't accept cuda::std::tuple of
// input pointers; bloom_filter merge/intersect falls back to thrust::transform.
// TODO(#101): revert to cub::DeviceTransform::Transform once rocPRIM accepts a
// cuda::std::tuple of input iterators.
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#endif
#include <cuda/atomic>
#include <cuda/iterator>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>  // TODO #include <cuda/std/algorithm> once available
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/stream_ref>
#include <cuda/utility>

#include <hip/hip_cooperative_groups.h>

#include <cstdint>

namespace cuco::detail {

/**
 * @brief Device functor for adding a single key to the bloom filter
 *
 * This functor is used with cuda::static_for to iterate over all words in a filter block
 * and set the appropriate bits for a given key's hash value. Each iteration processes
 * one word in the block using atomic operations to ensure thread safety.
 *
 * @tparam HashValue Type of the hash value (typically uint64_t)
 * @tparam BlockIndex Type of the block index (typically size_t or uint32_t)
 * @tparam Policy Filter policy type that provides word pattern generation
 * @tparam WordType Underlying word type of the filter (typically uint64_t)
 * @tparam Scope CUDA thread scope for atomic operations
 */
template <typename HashValue,
          typename BlockIndex,
          typename Policy,
          typename WordType,
          cuda::thread_scope Scope>
struct add_impl_functor {
  HashValue hash_value;    ///< Hash value of the key being added
  BlockIndex block_index;  ///< Index of the filter block to modify
  Policy policy_;          ///< Filter policy for generating bit patterns
  WordType* words_;        ///< Pointer to the filter's word array
  size_t words_per_block;  ///< Number of words in each filter block

  /**
   * @brief Processes one word in the filter block for key insertion
   *
   * @tparam I Type of the integral constant passed by cuda::static_for
   * @param i Integral constant representing the word index within the block
   */
  template <typename I>
  __device__ void operator()(I i) const
  {
    auto const word = policy_.word_pattern(hash_value, i());
    if (word != 0) {
      auto atom_word =
        cuda::atomic_ref<WordType, Scope>{*(words_ + (block_index * words_per_block + i()))};
      atom_word.fetch_or(word, cuda::memory_order_relaxed);
    }
  }
};

/**
 * @brief Device functor for cooperative group-based batch key insertion
 *
 * This functor is used with cuda::static_for to process multiple keys in parallel
 * within a cooperative group. Each thread in the group processes a different key
 * using shuffle operations to share hash values and block indices across threads.
 *
 * @tparam CG Cooperative group type (e.g., thread_block_tile)
 * @tparam HashValue Type of the hash value
 * @tparam BlockIndex Type of the block index
 * @tparam BloomFilterImpl Type of the bloom filter implementation
 */
template <typename CG, typename HashValue, typename BlockIndex, typename BloomFilterImpl>
struct add_group_functor {
  CG group;                ///< Cooperative group for parallel processing
  HashValue hash_value;    ///< Hash value of the current thread's key
  BlockIndex block_index;  ///< Block index of the current thread's key
  size_t i;                ///< Starting index in the key batch
  size_t num_keys;         ///< Total number of keys to process
  size_t num_threads;      ///< Number of threads in the group
  BloomFilterImpl* self;   ///< Pointer to the bloom filter implementation

  /**
   * @brief Processes one thread's key in the cooperative group batch insertion
   *
   * @tparam J Type of the integral constant passed by cuda::static_for
   * @param j Integral constant representing the thread index within the group
   */
  template <typename J>
  __device__ void operator()(J j) const
  {
    if ((j() < num_threads) and (i + j() < num_keys)) {
      self->add_impl(group, group.shfl(hash_value, j()), group.shfl(block_index, j()));
    }
  }
};

/**
 * @brief Device functor for worker group-based batch key insertion
 *
 * This functor is used with cuda::static_for to process multiple keys in parallel
 * within a worker group (subdivision of a larger cooperative group). Similar to
 * add_group_functor but operates on a smaller worker group with offset handling
 * for processing different portions of the key batch.
 *
 * @tparam WorkerGroup Worker group type (subdivision of cooperative group)
 * @tparam HashValue Type of the hash value
 * @tparam BlockIndex Type of the block index
 * @tparam BloomFilterImpl Type of the bloom filter implementation
 */
template <typename WorkerGroup, typename HashValue, typename BlockIndex, typename BloomFilterImpl>
struct add_worker_group_functor {
  WorkerGroup worker_group;   ///< Worker group (subdivision of cooperative group)
  HashValue hash_value;       ///< Hash value of the current thread's key
  BlockIndex block_index;     ///< Block index of the current thread's key
  size_t i;                   ///< Starting index in the key batch
  size_t worker_offset;       ///< Offset for this worker group within the batch
  size_t num_keys;            ///< Total number of keys to process
  size_t worker_num_threads;  ///< Number of threads in the worker group
  BloomFilterImpl* self;      ///< Pointer to the bloom filter implementation

  /**
   * @brief Processes one thread's key in the worker group batch insertion
   *
   * @tparam J Type of the integral constant passed by cuda::static_for
   * @param j Integral constant representing the thread index within the worker group
   */
  template <typename J>
  __device__ void operator()(J j) const
  {
    if ((j() < worker_num_threads) and (i + worker_offset + j() < num_keys)) {
      self->add_impl(
        worker_group, worker_group.shfl(hash_value, j()), worker_group.shfl(block_index, j()));
    }
  }
};

/**
 * @brief Device functor for cooperative group-based single key insertion
 *
 * This functor is used with cuda::static_for to add a single key to the bloom filter
 * using a cooperative group. Each thread in the group processes different words in
 * the filter block based on thread rank and stride pattern. Used when the group size
 * doesn't match the number of words per block.
 *
 * @tparam HashValue Type of the hash value
 * @tparam BlockIndex Type of the block index
 * @tparam WordType Underlying word type of the filter
 * @tparam Scope CUDA thread scope for atomic operations
 * @tparam Policy Filter policy type that provides word pattern generation
 */
template <typename HashValue,
          typename BlockIndex,
          typename WordType,
          cuda::thread_scope Scope,
          typename Policy>
struct add_impl_group_functor {
  HashValue hash_value;    ///< Hash value of the key being added
  BlockIndex block_index;  ///< Index of the filter block to modify
  WordType* words_;        ///< Pointer to the filter's word array
  size_t words_per_block;  ///< Number of words in each filter block
  size_t rank;             ///< Thread rank within the cooperative group
  size_t num_threads;      ///< Number of threads in the cooperative group
  Policy policy_;          ///< Filter policy for generating bit patterns

  /**
   * @brief Processes one word in the filter block using cooperative group stride pattern
   *
   * @tparam I Type of the integral constant passed by cuda::static_for
   * @param i Integral constant representing the word index within the block
   */
  template <typename I>
  __device__ void operator()(I i) const
  {
    if (i() >= rank && (i() - rank) % num_threads == 0) {
      auto atom_word =
        cuda::atomic_ref<WordType, Scope>{*(words_ + (block_index * words_per_block + i()))};
      atom_word.fetch_or(policy_.word_pattern(hash_value, i()), cuda::memory_order_relaxed);
    }
  }
};

/**
 * @brief Device functor for checking if a key exists in the bloom filter
 *
 * This functor is used with cuda::static_for to iterate over all words in a filter block
 * and check if the expected bit patterns for a given key's hash value are present.
 * If any expected bit is missing, the result is set to false, indicating the key
 * is definitely not in the set.
 *
 * @tparam HashValue Type of the hash value
 * @tparam StoredPattern Type of the stored pattern array (typically array of WordType)
 * @tparam Policy Filter policy type that provides word pattern generation
 */
template <typename HashValue, typename StoredPattern, typename Policy>
struct contains_functor {
  HashValue hash_value;          ///< Hash value of the key being queried
  StoredPattern stored_pattern;  ///< Array of stored bit patterns from the filter block
  Policy policy_;                ///< Filter policy for generating expected bit patterns
  bool* result;                  ///< Pointer to result flag (set to false if key not found)

  /**
   * @brief Checks one word in the filter block for the expected bit pattern
   *
   * @tparam I Type of the integral constant passed by cuda::static_for
   * @param i Integral constant representing the word index within the block
   */
  template <typename I>
  __device__ void operator()(I i) const
  {
    auto const expected_pattern = policy_.word_pattern(hash_value, i());
    if ((stored_pattern[i()] & expected_pattern) != expected_pattern) { *result = false; }
  }
};

template <class Policy, class = void>
struct bloom_filter_policy_layout {
  using type = void;
};

template <class Policy>
struct bloom_filter_policy_layout<Policy, cuda::std::void_t<typename Policy::layout_type>> {
  using type = typename Policy::layout_type;
};

template <class Policy, class = void>
struct bloom_filter_policy_options {
  static constexpr bool conditional_add     = false;
  static constexpr bool fast_l2_add         = false;
  static constexpr bool early_exit_contains = false;
};

template <class Policy>
struct bloom_filter_policy_options<
  Policy,
  cuda::std::void_t<decltype(Policy::conditional_add),
                    decltype(Policy::fast_l2_add),
                    decltype(Policy::early_exit_contains)>> {
  static constexpr bool conditional_add     = Policy::conditional_add;
  static constexpr bool fast_l2_add         = Policy::fast_l2_add;
  static constexpr bool early_exit_contains = Policy::early_exit_contains;
};

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
class bloom_filter_impl {
 public:
  using key_type    = Key;
  using extent_type = Extent;
  using size_type   = typename extent_type::value_type;
  using policy_type = Policy;
  using word_type   = typename policy_type::word_type;
  using layout_type = typename bloom_filter_policy_layout<Policy>::type;

  static constexpr auto thread_scope    = Scope;
  static constexpr auto words_per_block = policy_type::words_per_block;
  static constexpr bool has_configured_layout = !cuda::std::is_void_v<layout_type>;

  __host__ __device__ static constexpr size_t max_vec_bytes() noexcept
  {
    constexpr auto word_bytes  = sizeof(word_type);
    constexpr auto block_bytes = word_bytes * words_per_block;
    return cuda::std::min(cuda::std::max(word_bytes, 32ul),
                          block_bytes);  // aiming for 2xLDG128 -> 1 sector per thread
  }

  struct alignas(max_vec_bytes()) filter_block_type {
   private:
    word_type data_[words_per_block];
  };

  static_assert(cuda::std::has_single_bit(words_per_block) and words_per_block <= 32,
                "Number of words per block must be a power-of-two and less than or equal to 32");

  static_assert(
    cuda::std::is_constructible_v<cuda::atomic_ref<word_type, Scope>, word_type&> &&
      cuda::std::is_invocable_r_v<word_type,
                                  decltype(&cuda::atomic_ref<word_type, Scope>::fetch_or),
                                  cuda::atomic_ref<word_type, Scope>*,
                                  word_type,
                                  cuda::std::memory_order>,
    "Invalid word type");

  __host__ __device__ explicit constexpr bloom_filter_impl(filter_block_type* filter,
                                                           Extent num_blocks,
                                                           cuda_thread_scope<Scope>,
                                                           Policy policy) noexcept
    : words_{reinterpret_cast<word_type*>(filter)}, num_blocks_{num_blocks}, policy_{policy}
  {
  }

  __host__ __device__ explicit constexpr bloom_filter_impl(word_type* filter,
                                                           Extent num_blocks,
                                                           cuda_thread_scope<Scope>,
                                                           Policy policy) noexcept
    : words_{filter}, num_blocks_{num_blocks}, policy_{policy}
  {
  }

  template <class CG>
  __device__ constexpr void clear(CG group)
  {
    for (int i = group.thread_rank(); i < num_blocks_ * words_per_block; i += group.size()) {
      words_[i] = 0;
    }
  }

  __host__ constexpr void clear(cuda::stream_ref stream)
  {
    this->clear_async(stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  __host__ constexpr void clear_async(cuda::stream_ref stream)
  {
    CUCO_CUDA_TRY(cub::DeviceFor::ForEachN(
      words_,
      num_blocks_ * words_per_block,
      [] __device__(word_type & word) { word = 0; },
      stream.get()));
  }

  template <class ProbeKey>
  __device__ void add(ProbeKey const& key)
  {
    auto const hash_value = policy_.hash(key);
    this->add_impl(hash_value, policy_.block_index(hash_value, num_blocks_));
  }

  template <class InputIt>
  __device__ void add(InputIt first, InputIt last)
  {
    auto const num_keys = cuco::detail::distance(first, last);
    for (decltype(num_keys) i = 0; i < num_keys; ++i) {
      auto const hash_value = policy_.hash(*(first + i));
      this->add_impl(hash_value, policy_.block_index(hash_value, num_blocks_));
    }
  }

  template <class HashValue, class BlockIndex>
  __device__ void add_impl(HashValue const& hash_value, BlockIndex block_index)
  {
    if constexpr (has_configured_layout) {
      add_in_layout<1>(hash_value, block_index, 0);
    } else {
#pragma unroll words_per_block
      for (uint32_t i = 0; i < words_per_block; ++i) {
        auto const word = policy_.word_pattern(hash_value, i);
        if (word != 0) {
          auto atom_word = cuda::atomic_ref<word_type, thread_scope>{
            *(words_ + (block_index * words_per_block + i))};
          if (should_update_word(atom_word, word)) {
            atom_word.fetch_or(word, cuda::memory_order_relaxed);
          }
        }
      }
    }
  }

  template <class CG, class ProbeKey>
  __device__ void add(CG group, ProbeKey const& key)
  {
    constexpr auto num_threads         = tile_size_v<CG>;
    constexpr auto optimal_num_threads = add_optimal_cg_size();
    constexpr auto worker_num_threads =
      (num_threads < optimal_num_threads) ? num_threads : optimal_num_threads;

    // If single thread is optimal, use scalar add
    if constexpr (has_configured_layout) {
      auto const hash_value = policy_.hash(key);
      this->add_impl(group, hash_value, policy_.block_index(hash_value, num_blocks_));
    } else if constexpr (worker_num_threads == 1) {
      this->add(key);
    } else {
      auto const hash_value = policy_.hash(key);
      this->add_impl(hash_value, policy_.block_index(hash_value, num_blocks_));
    }
  }

  template <bool SampleExisting = false,
            bool SingleBit = false,
            bool PairBatches = false,
            class CG,
            class InputIt>
  __device__ void add(CG group, InputIt first, InputIt last, bool coalesce_runs = false)
  {
    namespace cg = cooperative_groups;

    constexpr auto num_threads         = tile_size_v<CG>;
    // FIXME(HIP/AMD): due to an internal issue with subdividing cooperative_groups
    // we have to deactivate the selection of an optimal cg size
    constexpr auto optimal_num_threads = num_threads; //add_optimal_cg_size();
    constexpr auto worker_num_threads =
      (num_threads < optimal_num_threads) ? num_threads : optimal_num_threads;

    auto const num_keys = cuco::detail::distance(first, last);
    if (num_keys == 0) { return; }

    auto const rank = group.thread_rank();

    // If single thread is optimal, use scalar add
    if constexpr (worker_num_threads == 1) {
      for (auto i = rank; i < num_keys; i += num_threads) {
        typename cuda::std::iterator_traits<InputIt>::value_type const& insert_element{
          *(first + i)};
        this->add(group, insert_element);
      }
    } else if constexpr (num_threads == worker_num_threads) {  // given CG is optimal CG
#if defined(__gfx938__)
      if constexpr (SampleExisting && num_threads == 8) {
        if (num_keys >= 32 && static_cast<cuda::std::size_t>(num_blocks_) <= (1u << 20)) {
          // Choose one loop per wave. When few sampled masks are already set, the
          // preceding loads rarely avoid an atomic OR. Both loops set the same bits.
          typename cuda::std::iterator_traits<InputIt>::value_type const& key{
            *(first + num_keys / 2)};
          auto const hash  = policy_.hash(key);
          auto const block = policy_.block_index(hash, num_blocks_);
          auto const mask  = add_word_mask<SingleBit>(hash, rank);
          auto word        = cuda::atomic_ref<word_type, thread_scope>{
            *(words_ + block * words_per_block + rank)};
          auto const present =
            __popcll(__ballot((word.load(cuda::memory_order_relaxed) & mask) == mask));
          auto const active = __popcll(__ballot(true));
          if (present * 4 >= active * 3) {
            add_group<true, SingleBit, PairBatches>(group, first, num_keys, coalesce_runs);
          } else {
            add_group<false, SingleBit, PairBatches>(group, first, num_keys, coalesce_runs);
          }
          return;
        }
      }
#endif
      add_group<true, SingleBit, PairBatches>(group, first, num_keys, coalesce_runs);
    } else {  // subdivide given CG into multiple optimal CGs
      typename policy_type::hash_result_type hash_value;
      size_type block_index;

      auto const worker_group  = cg::tiled_partition<worker_num_threads, CG>(group);
      auto const worker_offset = worker_num_threads * worker_group.meta_group_rank();

      auto const group_iters = cuco::detail::int_div_ceil(num_keys, num_threads);

      for (size_type i = 0; (i / num_threads) < static_cast<size_type>(group_iters); i += num_threads) {
        if (i + rank < static_cast<size_type>(num_keys)) {
          typename cuda::std::iterator_traits<InputIt>::value_type const& key{*(first + i + rank)};
          hash_value  = policy_.hash(key);
          block_index = policy_.block_index(hash_value, num_blocks_);
        }

        add_worker_group_functor<decltype(worker_group),
                                 decltype(hash_value),
                                 decltype(block_index),
                                 bloom_filter_impl>
          functor{worker_group,
                  hash_value,
                  block_index,
                  static_cast<size_t>(i),
                  static_cast<size_t>(worker_offset),
                  static_cast<size_t>(num_keys),
                  static_cast<size_t>(worker_num_threads),
                  this};
        cuda::static_for<worker_num_threads>(functor);
      }
    }
  }

  template <bool CheckExisting, bool SingleBit, bool PairBatches, class CG, class InputIt, class Size>
  __device__ void add_group(CG group, InputIt first, Size num_keys,
                            [[maybe_unused]] bool coalesce_runs)
  {
    constexpr auto num_threads = tile_size_v<CG>;
    typename policy_type::hash_result_type hash_value{};
    size_type block_index{};

    auto const rank = group.thread_rank();
    size_type i = 0;
    if constexpr (PairBatches) {
      static_assert(SingleBit && num_threads == 8);
      using input_type = typename cuda::std::iterator_traits<InputIt>::value_type;
      auto const paired_end = num_keys - num_keys % (2 * num_threads);
      auto const apply_batch = [&](auto hash, auto block) {
        for (unsigned j = 0; j < num_threads; ++j) {
          this->add_impl<CheckExisting, SingleBit>(
            group, group.shfl(hash, j), group.shfl(block, j));
        }
      };

      // A folded key already set the same bits. Remember it across neighboring pairs.
      [[maybe_unused]] unsigned coalescing_attempts = coalesce_runs ? 4 : 0;
      [[maybe_unused]] input_type last_folded{};
      [[maybe_unused]] bool folded = false;

      // Prepare two complete batches before issuing their updates in input order.
      for (; i < paired_end; i += 2 * num_threads) {
        input_type const first_key{*(first + i + rank)};
        input_type const second_key{*(first + i + rank + num_threads)};
        if constexpr (cuda::std::is_integral_v<input_type>) {
          if (coalescing_attempts != 0) {
            auto const common = group.shfl(first_key, 0);
            // Keep the choice uniform across the wave so varied tiles use the original schedule.
            if (__ballot(first_key != common || second_key != common) == 0) {
              if (!folded || common != last_folded) {
                auto const hash = policy_.hash(common);
                this->add_impl<CheckExisting, SingleBit>(
                  group, hash, policy_.block_index(hash, num_blocks_));
                last_folded = common;
                folded = true;
              }
              continue;
            }
            --coalescing_attempts;
          }
        }
        auto const first_hash   = policy_.hash(first_key);
        auto const second_hash  = policy_.hash(second_key);
        auto const first_block  = policy_.block_index(first_hash, num_blocks_);
        auto const second_block = policy_.block_index(second_hash, num_blocks_);
        apply_batch(first_hash, first_block);
        apply_batch(second_hash, second_block);
      }
    }

    auto const group_iters = cuco::detail::int_div_ceil(num_keys, num_threads);
    for (; (i / num_threads) < group_iters; i += num_threads) {
      if (i + rank < num_keys) {
        typename cuda::std::iterator_traits<InputIt>::value_type const& key{*(first + i + rank)};
        hash_value  = policy_.hash(key);
        block_index = policy_.block_index(hash_value, num_blocks_);
      }

      for (uint32_t j = 0; (j < num_threads) and (i + j < num_keys); ++j) {
        this->add_impl<CheckExisting, SingleBit>(
          group, group.shfl(hash_value, j), group.shfl(block_index, j));
      }
    }
  }

  template <bool CheckExisting = true,
            bool SingleBit = false,
            class CG,
            class HashValue,
            class BlockIndex>
  __device__ void add_impl(CG group, HashValue const& hash_value, BlockIndex block_index)
  {
    constexpr auto num_threads = tile_size_v<CG>;

    auto const rank = group.thread_rank();

    if constexpr (has_configured_layout) {
      add_in_layout<num_threads>(hash_value, block_index, rank);
    } else if constexpr (num_threads == words_per_block) {
      auto atom_word = cuda::atomic_ref<word_type, thread_scope>{
        *(words_ + (block_index * words_per_block + rank))};
      auto const mask = add_word_mask<SingleBit>(hash_value, rank);
      if (!should_update_word(atom_word, mask)) { return; }
#if defined(__gfx938__)
      if constexpr (CheckExisting && !policy_options::conditional_add && words_per_block == 8 &&
                    sizeof(word_type) == 4) {
        // Bloom insertion only sets bits. Skip an atomic OR when it would leave this word unchanged.
        if (static_cast<cuda::std::size_t>(num_blocks_) <= (1u << 20) &&
            (atom_word.load(cuda::memory_order_relaxed) & mask) == mask) {
          return;
        }
      }
#endif
      atom_word.fetch_or(mask, cuda::memory_order_relaxed);
    } else {
#pragma unroll
      for (auto i = rank; i < words_per_block; i += num_threads) {
        auto atom_word = cuda::atomic_ref<word_type, thread_scope>{
          *(words_ + (block_index * words_per_block + i))};
        auto const mask = policy_.word_pattern(hash_value, i);
        if (should_update_word(atom_word, mask)) {
          atom_word.fetch_or(mask, cuda::memory_order_relaxed);
        }
      }
    }
  }

  template <class InputIt>
  __host__ void add(InputIt first, InputIt last, cuda::stream_ref stream)
  {
    this->add_async(first, last, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  template <class InputIt>
  __host__ void add_async(InputIt first, InputIt last, cuda::stream_ref stream)
  {
    auto const num_keys = cuco::detail::distance(first, last);
    if (num_keys == 0) { return; }

    if constexpr (words_per_block == 1) {
      CUCO_CUDA_TRY(cub::DeviceFor::ForEachCopyN(
        first,
        num_keys,
        [*this] __device__(key_type const key) mutable { this->add(key); },
        stream.get()));
    } else {
      auto constexpr block_size = 256;
      auto constexpr group_size = has_configured_layout ? add_optimal_cg_size() : 0;
      constexpr auto sample_existing =
#if defined(CUCO_GFX938_BLOOM_SAMPLE_ADD) && CUCO_GFX938_BLOOM_SAMPLE_ADD
        !has_configured_layout && !policy_options::conditional_add &&
        !policy_options::fast_l2_add && words_per_block == 8 && sizeof(word_type) == 4;
#else
        false;
#endif
      auto const launch = [&](auto single_bit_tag, auto striped_tag, auto pair_batches_tag) {
        constexpr auto single_bit = decltype(single_bit_tag)::value;
        constexpr auto striped    = decltype(striped_tag)::value;
        constexpr auto pair_batches = decltype(pair_batches_tag)::value;
        void const* kernel = reinterpret_cast<void const*>(
          bloom_filter_ns::add<block_size,
                               InputIt,
                               bloom_filter_impl,
                               group_size,
                               sample_existing,
                               single_bit,
                               striped,
                               pair_batches>);
        auto const grid_size = cuco::detail::max_occupancy_grid_size(block_size, kernel);
        bloom_filter_ns::add<block_size,
                             InputIt,
                             bloom_filter_impl,
                             group_size,
                             sample_existing,
                             single_bit,
                             striped,
                             pair_batches>
          <<<grid_size, block_size, 0, stream.get()>>>(first, num_keys, *this);
      };
#if defined(CUCO_GFX938_BLOOM_SAMPLE_ADD) && CUCO_GFX938_BLOOM_SAMPLE_ADD && \
  defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
      if constexpr (bloom_filter_ns::has_coverage_mask<policy_type> && !has_configured_layout) {
        if (policy_.pattern_bits() == words_per_block) {
          using input_type = typename cuda::std::iterator_traits<InputIt>::value_type;
          if constexpr (thrust::is_contiguous_iterator<InputIt>::value &&
                        cuda::std::is_integral_v<input_type> &&
                        sizeof(input_type) <= sizeof(unsigned long long)) {
            constexpr auto blocks_per_8_mib = (8u << 20) / (words_per_block * sizeof(word_type));
            auto const blocks = static_cast<cuda::std::size_t>(num_blocks_);
            if (num_keys >= (1u << 22) && blocks >= blocks_per_8_mib) {
              // Keep the original schedule for bitmaps close to the L2 capacity.
              if (blocks >= 2 * blocks_per_8_mib) {
                launch(cuda::std::true_type{}, cuda::std::true_type{}, cuda::std::true_type{});
              } else {
                launch(cuda::std::true_type{}, cuda::std::true_type{}, cuda::std::false_type{});
              }
              return;
            }
          }
          launch(cuda::std::true_type{}, cuda::std::false_type{}, cuda::std::false_type{});
          return;
        }
      }
#endif
      launch(cuda::std::false_type{}, cuda::std::false_type{}, cuda::std::false_type{});
    }
  }

  template <class InputIt, class StencilIt, class Predicate>
  __host__ constexpr void add_if(
    InputIt first, InputIt last, StencilIt stencil, Predicate pred, cuda::stream_ref stream)
  {
    this->add_if_async(first, last, stencil, pred, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  template <class InputIt, class StencilIt, class Predicate>
  __host__ constexpr void add_if_async(InputIt first,
                                       InputIt last,
                                       StencilIt stencil,
                                       Predicate pred,
                                       cuda::stream_ref stream) noexcept
  {
    auto const num_keys = cuco::detail::distance(first, last);
    if (num_keys == 0) { return; }

    auto constexpr cg_size    = add_optimal_cg_size();
    auto constexpr block_size = 256;
    auto const grid_size =
      cuco::detail::grid_size(num_keys, cg_size, cuco::detail::default_stride(), block_size);

    detail::bloom_filter_ns::add_if_n<cg_size, block_size>
      <<<grid_size, block_size, 0, stream.get()>>>(first, num_keys, stencil, pred, *this);
  }

  template <class ProbeKey>
  [[nodiscard]] __device__ bool contains(ProbeKey const& key) const
  {
    auto const hash_value = policy_.hash(key);
    auto const block      = policy_.block_index(hash_value, num_blocks_);
    if constexpr (has_configured_layout) {
      return contains_slices<layout_type::contains_words_per_thread, 1>(hash_value, block, 0);
    } else {
      return contains_hash(hash_value, block);
    }
  }

#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  template <class ProbeKey, class Output>
  [[nodiscard]] __device__ bool contains_with_group_coverage(ProbeKey const& key, Output groups) const
  {
    auto const hash = policy_.hash(key);
    auto const block = policy_.block_index(hash, num_blocks_);
    auto const group = block / 256;
    if (groups[2 * group]) { return true; }
    if (groups[2 * group + 1]) { return false; }
    return contains_hash(hash, block);
  }

  template <class ProbeKey, class Output>
  [[nodiscard]] __device__ bool contains_with_coverage(ProbeKey const& key,
                                                       Output flags,
                                                       bool covered_result) const
  {
    auto const hash  = policy_.hash(key);
    auto const block = policy_.block_index(hash, num_blocks_);
    return flags[block] ? covered_result : contains_hash(hash, block);
  }
#endif

  template <bool UseTileSize = false, class CG, class ProbeKey>
  [[nodiscard]] __device__ bool contains(CG group, ProbeKey const& key) const
  {
    constexpr auto num_threads = tile_size_v<CG>;
    constexpr auto words_per_slice = [] {
      if constexpr (has_configured_layout) {
        return layout_type::contains_words_per_thread;
      } else {
        constexpr auto optimal_threads =
          (UseTileSize || (num_threads == 4 && words_per_block == 8 && sizeof(word_type) == 4))
            ? num_threads : contains_optimal_cg_size();
        return words_per_block / optimal_threads;
      }
    }();

    if constexpr (num_threads == 1 ||
                  (!has_configured_layout && words_per_slice == words_per_block)) {
      return this->contains(key);
    } else {
      auto const hash_value = policy_.hash(key);
      auto const block      = policy_.block_index(hash_value, num_blocks_);
      return group.all(
        contains_slices<words_per_slice, num_threads>(hash_value, block, group.thread_rank()));
    }
  }

  // TODO
  // template <class CG, class InputIt, class OutputIt>
  // __device__ void contains(CG group, InputIt first, InputIt last, OutputIt output_begin)
  // const;

  template <class InputIt, class OutputIt>
  __host__ void contains(InputIt first,
                         InputIt last,
                         OutputIt output_begin,
                         cuda::stream_ref stream) const
  {
    this->contains_async(first, last, output_begin, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  template <class InputIt, class OutputIt>
  __host__ bool try_bulk_coverage(InputIt first, InputIt last, OutputIt output_begin,
                                  cuda::stream_ref stream) const noexcept
  {
    if constexpr (bloom_filter_ns::has_coverage_mask<policy_type> &&
                  thrust::is_contiguous_iterator<OutputIt>::value &&
                  (thrust::is_contiguous_iterator<InputIt>::value ||
                   bloom_filter_ns::integral_counting_iterator<InputIt>)) {
      using value_type = typename cuda::std::iterator_traits<OutputIt>::value_type;
      if constexpr (cuda::std::is_same_v<value_type, bool> ||
                    cuda::std::is_same_v<value_type, std::uint8_t>) {
        return try_covered_query(first, last, output_begin, stream);
      }
    }
    return false;
  }
#endif

#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT && \
  defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY && \
  defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  template <class InputIt, class OutputIt>
  __host__ bool try_compact_query(InputIt first, InputIt last, OutputIt output,
                                  cuda::stream_ref stream) const noexcept
  {
    if constexpr (bloom_filter_ns::has_coverage_mask<policy_type> && !has_configured_layout &&
                  thrust::is_contiguous_iterator<InputIt>::value &&
                  thrust::is_contiguous_iterator<OutputIt>::value) {
      using value_type = typename cuda::std::iterator_traits<OutputIt>::value_type;
      using input_type = typename cuda::std::iterator_traits<InputIt>::value_type;
      if constexpr (sizeof(value_type) == 1 && (cuda::std::is_same_v<value_type, bool> ||
                                                 cuda::std::is_same_v<value_type, std::uint8_t>)) {
        auto const blocks = static_cast<cuda::std::size_t>(num_blocks_);
        auto const count = cuco::detail::distance(first, last);
        if (blocks < (1u << 20) || blocks > (1u << 22) || (blocks & (blocks - 1)) != 0 ||
            count < static_cast<cuco::detail::index_type>(32 * blocks) || count > UINT32_MAX ||
            policy_.pattern_bits() != words_per_block || !cuco::detail::use_gfx938_fast_path()) {
          return false;
        }

        auto* const out = thrust::unwrap_contiguous_iterator(output);
        auto const out_address = reinterpret_cast<std::uintptr_t>(out);
        auto const input_address =
          reinterpret_cast<std::uintptr_t>(thrust::unwrap_contiguous_iterator(first));
        auto const words_address = reinterpret_cast<std::uintptr_t>(words_);
        auto const overlaps_output = [&](std::uintptr_t address, std::size_t bytes) {
          return address <= out_address ? out_address - address < bytes
                                        : address - out_address < static_cast<std::size_t>(count);
        };
        if (overlaps_output(input_address, static_cast<std::size_t>(count) * sizeof(input_type)) ||
            overlaps_output(words_address, blocks * words_per_block * sizeof(word_type))) {
          return false;
        }

        // Use the beginning of the output as scratch. Pack the displaced results into
        // the following bytes until the compact blocks are no longer needed.
        constexpr int threads = cuco::detail::default_block_size();
        auto const projection_bytes = static_cast<uint32_t>(16 * blocks);
        if ((out_address & 15u) != 0) { return false; }

        bloom_filter_ns::prepare_compact<threads>
          <<<(blocks + threads - 1) / threads, threads, 0, stream.get()>>>(
            static_cast<uint32_t>(blocks), reinterpret_cast<unsigned char*>(out), *this);
        auto const grid = cuco::detail::bulk_grid_limit_gfx938(
          cuco::detail::grid_size(count - projection_bytes, 1, 1, threads));
        bloom_filter_ns::probe_compact<threads>
          <<<grid, threads, 0, stream.get()>>>(
            first, static_cast<uint32_t>(count), projection_bytes, out,
            static_cast<uint32_t>(blocks - 1), *this);
        auto const unpack_grid = cuco::detail::bulk_grid_limit_gfx938(
          cuco::detail::grid_size(projection_bytes / 16u, 1, 1, threads));
        bloom_filter_ns::unpack_compact_results<threads>
          <<<unpack_grid, threads, 0, stream.get()>>>(
            projection_bytes, reinterpret_cast<unsigned char*>(out));
        return true;
      }
    }
    return false;
  }
#endif

  template <class InputIt, class OutputIt>
  __host__ void contains_async(InputIt first,
                               InputIt last,
                               OutputIt output_begin,
                               cuda::stream_ref stream) const noexcept
  {
#if defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY && \
  defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT
    if (try_compact_query(first, last, output_begin, stream)) { return; }
#endif
    if constexpr (bloom_filter_ns::has_coverage_mask<policy_type> && !has_configured_layout) {
      constexpr auto blocks_per_l2 = (8u << 20) / (words_per_block * sizeof(word_type));
      auto const n = cuco::detail::distance(first, last);
      auto const blocks = static_cast<cuda::std::size_t>(num_blocks_);
      auto const aligned_words = (reinterpret_cast<std::uintptr_t>(words_) & 7u) == 0;
      auto const limit = (aligned_words ? 64u : 16u) * blocks_per_l2;
      // Two independent hashes per tile overlap reads once the batch is large
      // and the filter occupies this range of working-set sizes. Packed loads coalesce
      // both words in each lane and sustain this layout for larger filters.
      if (n >= (1u << 20) && blocks >= 7 * blocks_per_l2 && blocks <= limit &&
          policy_.pattern_bits() == words_per_block) {
        constexpr auto threads = cuco::detail::default_block_size();
        auto const grid = cuco::detail::grid_size(n, 1, cuco::detail::default_stride(), threads);
        if (grid <= UINT32_MAX / threads) {
          if (aligned_words) {
            bloom_filter_ns::contains_interleaved_pairs<threads, true>
              <<<grid, threads, 0, stream.get()>>>(first, n, output_begin, *this);
          } else {
            bloom_filter_ns::contains_interleaved_pairs<threads>
              <<<grid, threads, 0, stream.get()>>>(first, n, output_begin, *this);
          }
          return;
        }
      }
    }
#endif
    auto const always_true = cuda::constant_iterator<bool>{true};
    this->contains_if_async(first, last, always_true, cuda::std::identity{}, output_begin, stream);
  }

  template <bool PackedLoads = false, class CG, class InputIt>
  [[nodiscard]] __device__ unsigned contains_interleaved_pair(
    CG tile, InputIt first, cuco::detail::index_type i, cuco::detail::index_type n) const
  {
    auto const lane = tile.thread_rank();
    auto const second = i + 1 < n;
    auto const key_index = second ? i + lane : i;
    auto const hash = policy_.hash(*(first + key_index));
    auto const block = static_cast<std::uint32_t>(policy_.block_index(hash, num_blocks_));
    auto const hash0 = tile.shfl(hash, 0);
    auto const hash1 = tile.shfl(hash, 1);
    auto const block0 = tile.shfl(block, 0);
    auto const block1 = tile.shfl(block, 1);

    // The lanes read adjacent words, and each 32-bit word has one selected bit.
    auto const check = [&](auto h, std::uint32_t index) {
      auto const* block_words = words_ + static_cast<std::size_t>(index) * words_per_block;
      if constexpr (PackedLoads) {
        static_assert(words_per_block == 8 && sizeof(word_type) == 4);
        // Each lane reads a pair in each four-word half of the filter block.
        auto const word = 2u * lane;
        auto const read_pair = [](word_type const* ptr) {
          cuda::std::array<word_type, 2> pair;
          __builtin_memcpy(&pair, __builtin_assume_aligned(ptr, 8), sizeof(pair));
          return pair;
        };
        auto const low_words  = read_pair(block_words + word);
        auto const high_words = read_pair(block_words + word + 4);
        auto const low_bits   = static_cast<unsigned>(h >> (5u * word));
        auto const high_bits  = static_cast<unsigned>(h >> (20u + 5u * word));
        return ((low_words[0] >> (low_bits & 31u)) &
                (low_words[1] >> ((low_bits >> 5) & 31u)) &
                (high_words[0] >> (high_bits & 31u)) &
                (high_words[1] >> ((high_bits >> 5) & 31u))) & 1u;
      } else {
        auto const* data = block_words + lane;
        unsigned present = 1;
#pragma unroll
        for (unsigned word = 0; word < 4; ++word) {
          auto const bit = static_cast<unsigned>(h >> (5 * (2 * word + lane))) & 31u;
          present &= data[2 * word] >> bit;
        }
        return present;
      }
    };
    auto const first_matches = check(hash0, block0);
    auto const second_matches = check(hash1, block1);
    auto const matches = first_matches | (second_matches << 1);
    return matches & tile.shfl_xor(matches, 1);
  }

#if defined(CUCO_GFX938_GRID_LIMIT) && CUCO_GFX938_GRID_LIMIT && \
  defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY && \
  defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  __device__ void compact_block(uint32_t block, unsigned char* projection) const
  {
    auto const words = vec_load_words<8>(block * 8u);
    unsigned present = 1;
    // With at least 2^20 power-of-two blocks, the block index determines the first four bits.
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      present &= words[i] >> ((block >> (5 * i)) & 31u);
    }
    cuda::std::array<uint32_t, 4> compact;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      compact[i] = present ? words[i + 4] : 0u;
    }
    auto* const dst = projection + block * sizeof(compact);
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &compact, sizeof(compact));
  }

  template <class ProbeKey>
  [[nodiscard]] __device__ bool compact_contains(ProbeKey const& key,
                                                 unsigned char const* projection,
                                                 uint32_t block_mask) const
  {
    auto const hash = policy_.hash(key);
    auto const block = static_cast<uint32_t>(hash) & block_mask;
    auto const bits = static_cast<uint32_t>(hash >> 20);
    cuda::std::array<uint32_t, 4> words;
    auto const* src = projection + block * sizeof(words);
    __builtin_memcpy(&words, __builtin_assume_aligned(src, 16), sizeof(words));
    unsigned present = 1;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      present &= words[i] >> ((bits >> (5 * i)) & 31u);
    }
    return present != 0;
  }
#endif

  template <class ProbeKey>
  [[nodiscard]] __device__ bool contains_single_bits(ProbeKey const& key) const
  {
    auto const hash = policy_.hash(key);
    auto const block = policy_.block_index(hash, num_blocks_);
    auto const data = vec_load_words<words_per_block>(block * words_per_block);
    unsigned present = 1;
#pragma unroll
    for (unsigned i = 0; i < words_per_block; ++i) {
      auto const bit = static_cast<unsigned>(hash >> (5 * i)) & 31u;
      present &= data[i] >> bit;
    }
    return present != 0;
  }

  template <class CG, class ProbeKey>
  [[nodiscard]] __device__ bool contains_stencil_tile(CG group, ProbeKey const& key) const
  {
    static_assert(tile_size_v<CG> == 2 && words_per_block == 8 && sizeof(word_type) == 4);
    auto const hash  = policy_.hash(key);
    auto const block = policy_.block_index(hash, num_blocks_);
    auto const lane  = group.thread_rank();
    using half_type  = cuda::std::array<word_type, 4>;
    auto const* data = words_ + static_cast<std::size_t>(block) * words_per_block + lane * 4u;
    half_type words;
    __builtin_memcpy(&words, __builtin_assume_aligned(data, sizeof(half_type)), sizeof(words));
    auto const bits = static_cast<unsigned>(hash >> (lane * 20u));
    auto const present = ((words[0] >> (bits & 31u)) & (words[1] >> ((bits >> 5) & 31u)) &
                          (words[2] >> ((bits >> 10) & 31u)) & (words[3] >> ((bits >> 15) & 31u))) & 1u;
    return group.all(present != 0);
  }

  template <class InputIt, class StencilIt, class Predicate, class OutputIt>
  __host__ void contains_if(InputIt first,
                            InputIt last,
                            StencilIt stencil,
                            Predicate pred,
                            OutputIt output_begin,
                            cuda::stream_ref stream) const
  {
    this->contains_if_async(first, last, stencil, pred, output_begin, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  template <class InputIt, class StencilIt, class Predicate, class OutputIt>
  __host__ void contains_if_async(InputIt first,
                                  InputIt last,
                                  StencilIt stencil,
                                  Predicate pred,
                                  OutputIt output_begin,
                                  cuda::stream_ref stream) const noexcept
  {
    auto const num_keys = cuco::detail::distance(first, last);
    if (num_keys == 0) { return; }

#if defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY
    // On gfx938, wider reads help once the filter's working set grows beyond the
    // cache-friendly range. Keep the smaller grid for short batches and small filters.
    constexpr auto blocks_per_l2 = (8u << 20) / (words_per_block * sizeof(word_type));
    auto const filter_blocks = static_cast<cuda::std::size_t>(num_blocks_);
#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
    if constexpr (bloom_filter_ns::has_coverage_mask<policy_type> && !has_configured_layout) {
      if (num_keys >= (1u << 16) && filter_blocks >= 7 * blocks_per_l2 &&
          filter_blocks <= 64u * blocks_per_l2 && policy_.pattern_bits() == words_per_block &&
          (reinterpret_cast<std::uintptr_t>(words_) & 15u) == 0) {
        constexpr auto threads = cuco::detail::default_block_size();
        auto const grid =
          cuco::detail::grid_size(num_keys, 1, cuco::detail::default_stride(), threads);
        if (grid <= UINT32_MAX / threads) {
          bloom_filter_ns::contains_paired_stencil_n<threads>
            <<<grid, threads, 0, stream.get()>>>(first, num_keys, stencil, pred, output_begin, *this);
          return;
        }
      }
    }
#endif
    if constexpr (!has_configured_layout && words_per_block == 8 && sizeof(word_type) == 4) {
      if (num_keys >= (1u << 16) && filter_blocks >= 7 * blocks_per_l2) {
        constexpr auto threads = cuco::detail::default_block_size();
        auto const grid = cuco::detail::grid_size(num_keys, 2, cuco::detail::default_stride(), threads);
        if (grid <= UINT32_MAX / threads) {
          detail::bloom_filter_ns::contains_if_n<2, threads, true>
            <<<grid, threads, 0, stream.get()>>>(first, num_keys, stencil, pred, output_begin, *this);
          return;
        }
      }
    }
#endif

    // Use four readers per 32-byte block once the filter spans at least 128 MiB.
    if constexpr (!has_configured_layout && words_per_block == 8 && sizeof(word_type) == 4) {
      if (static_cast<cuda::std::size_t>(num_blocks_) >= (1u << 22)) {
        constexpr auto block_size = 128;
        auto const grid = cuco::detail::grid_size(num_keys, 4, cuco::detail::default_stride(), block_size);
        detail::bloom_filter_ns::contains_if_n<4, block_size>
          <<<grid, block_size, 0, stream.get()>>>(first, num_keys, stencil, pred, output_begin, *this);
        return;
      }
    }

    auto constexpr cg_size    = contains_optimal_cg_size();
    auto constexpr block_size = cuco::detail::default_block_size();
    auto const full_grid =
      cuco::detail::grid_size(num_keys, cg_size, cuco::detail::default_stride(), block_size);

    auto grid_size = words_per_block == 8 && sizeof(word_type) == 4
                       ? cuco::detail::bulk_grid_limit_gfx938(full_grid) : full_grid;
#if defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY
    if constexpr (!has_configured_layout && words_per_block == 8 && sizeof(word_type) == 4) {
      if (filter_blocks >= 5 * blocks_per_l2) {
        grid_size = cuda::std::min<cuco::detail::index_type>(full_grid, 65536);
      }
    }
#endif

#if defined(CUCO_GFX938_BLOOM_QUERY_GEOMETRY) && CUCO_GFX938_BLOOM_QUERY_GEOMETRY && \
  defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
    if constexpr (bloom_filter_ns::has_coverage_mask<policy_type> && !has_configured_layout) {
      // In the smaller working-set range, test each bit directly instead of forming a word mask.
      if (num_keys >= (1u << 16) && filter_blocks <= 6 * blocks_per_l2 &&
          policy_.pattern_bits() == words_per_block) {
        bloom_filter_ns::contains_single_bits_if<block_size>
          <<<grid_size, block_size, 0, stream.get()>>>(
            first, num_keys, stencil, pred, output_begin, *this);
        return;
      }
    }
#endif
    detail::bloom_filter_ns::contains_if_n<cg_size, block_size>
      <<<grid_size, block_size, 0, stream.get()>>>(
        first, num_keys, stencil, pred, output_begin, *this);
  }

  __host__ constexpr void merge(bloom_filter_impl<Key, Extent, Scope, Policy> const& other,
                                cuda::stream_ref stream)
  {
    this->merge_async(other, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  __host__ constexpr void merge_async(bloom_filter_impl<Key, Extent, Scope, Policy> const& other,
                                      cuda::stream_ref stream)
  {
    CUCO_EXPECTS(this->block_extent() == other.block_extent(),
                 "mismatching num_blocks in merge_async");
#if defined(__HIP_PLATFORM_NVIDIA__) or defined(__HIP_PLATFORM_NVCC__)
    CUCO_CUDA_TRY(cub::DeviceTransform::Transform(
      cuda::std::tuple{this->data(), other.data()},
      this->data(),
      this->block_extent() * words_per_block,
      [] __device__(word_type a, word_type b) { return a | b; },
      stream.get()));
#else
    thrust::transform(thrust::hip::par.on(stream.get()),
                      this->data(),
                      this->data() + this->block_extent() * words_per_block,
                      other.data(),
                      this->data(),
                      [] __device__(word_type a, word_type b) { return a | b; });
    CUCO_CUDA_TRY(cudaPeekAtLastError());
#endif
  }

  __host__ constexpr void intersect(bloom_filter_impl<Key, Extent, Scope, Policy> const& other,
                                    cuda::stream_ref stream)
  {
    this->intersect_async(other, stream);
#if CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1)
    stream.sync();
#else
    stream.wait();
#endif
  }

  __host__ constexpr void intersect_async(
    bloom_filter_impl<Key, Extent, Scope, Policy> const& other, cuda::stream_ref stream)
  {
    CUCO_EXPECTS(this->block_extent() == other.block_extent(),
                 "mismatching num_blocks in intersect_async");
#if defined(__HIP_PLATFORM_NVIDIA__) or defined(__HIP_PLATFORM_NVCC__)
    CUCO_CUDA_TRY(cub::DeviceTransform::Transform(
      cuda::std::tuple{this->data(), other.data()},
      this->data(),
      this->block_extent() * words_per_block,
      [] __device__(word_type a, word_type b) { return a & b; },
      stream.get()));
#else
    thrust::transform(thrust::hip::par.on(stream.get()),
                      this->data(),
                      this->data() + this->block_extent() * words_per_block,
                      other.data(),
                      this->data(),
                      [] __device__(word_type a, word_type b) { return a & b; });
    CUCO_CUDA_TRY(cudaPeekAtLastError());
#endif
  }

  [[nodiscard]] __host__ __device__ constexpr word_type* data() noexcept { return words_; }

  [[nodiscard]] __host__ __device__ constexpr word_type const* data() const noexcept
  {
    return words_;
  }

  [[nodiscard]] __host__ __device__ constexpr extent_type block_extent() const noexcept
  {
    return num_blocks_;
  }

  // TODO
  // [[nodiscard]] __host__ double occupancy() const;
  // [[nodiscard]] __host__ double expected_false_positive_rate(size_t unique_keys) const
  // [[nodiscard]] __host__ __device__ static uint32_t optimal_pattern_bits(size_t num_blocks)
  // template <typename CG, cuda::thread_scope NewScope = thread_scope>
  // [[nodiscard]] __device__ constexpr auto make_copy(CG group, word_type* const
  // memory_to_use, cuda_thread_scope<NewScope> scope = {}) const noexcept;

 private:
  using policy_options = bloom_filter_policy_options<Policy>;

  template <bool SingleBit, class HashValue>
  [[nodiscard]] __device__ word_type add_word_mask(HashValue hash, unsigned word) const
  {
    if constexpr (SingleBit) {
      // The default one-bit pattern uses consecutive five-bit slices of the hash.
      return word_type{1} << (static_cast<unsigned>(hash >> (5 * word)) & 31u);
    } else {
      return policy_.word_pattern(hash, word);
    }
  }

  [[nodiscard]] __device__ static bool should_update_word(
    cuda::atomic_ref<word_type, Scope> const& atom_word, word_type mask)
  {
    if constexpr (policy_options::fast_l2_add) {
      if (mask == 0) { return false; }
    }
    if constexpr (policy_options::conditional_add) {
      return (atom_word.load(cuda::memory_order_relaxed) & mask) != mask;
    }
    return true;
  }

  template <uint32_t Threads, class HashValue, class Index>
  __device__ void add_in_layout(HashValue hash, Index block, uint32_t rank)
  {
    constexpr auto words_per_slice = layout_type::add_words_per_thread;
    constexpr auto slices          = words_per_block / words_per_slice;
#pragma unroll
    for (uint32_t slice = rank; slice < slices; slice += Threads) {
      auto const first_word = slice * words_per_slice;
#pragma unroll
      for (uint32_t i = 0; i < words_per_slice; ++i) {
        auto const word = first_word + i;
        auto atom_word = cuda::atomic_ref<word_type, thread_scope>{
          *(words_ + (block * words_per_block + word))};
        auto const mask = policy_.word_pattern(hash, word);
        if (should_update_word(atom_word, mask)) {
          atom_word.fetch_or(mask, cuda::memory_order_relaxed);
        }
      }
    }
  }

  template <uint32_t WordsPerSlice, uint32_t Threads, class HashValue, class Index>
  [[nodiscard]] __device__ bool contains_slices(HashValue hash, Index block, uint32_t rank) const
  {
    constexpr auto slices = words_per_block / WordsPerSlice;
    bool found            = true;
#pragma unroll
    for (uint32_t slice = rank; slice < slices; slice += Threads) {
      auto const first_word = slice * WordsPerSlice;
      auto const stored = this->vec_load_words<WordsPerSlice>(block * words_per_block + first_word);
#pragma unroll
      for (uint32_t i = 0; i < WordsPerSlice; ++i) {
        auto const mask = policy_.word_pattern(hash, first_word + i);
        if ((stored[i] & mask) != mask) {
          found = false;
          if constexpr (policy_options::early_exit_contains) { return false; }
        }
      }
    }
    return found;
  }

  template <class HashValue, class Index>
  [[nodiscard]] __device__ bool contains_hash(HashValue hash, Index block) const
  {
    auto const stored = this->vec_load_words<words_per_block>(block * words_per_block);
#pragma unroll words_per_block
    for (std::uint32_t i = 0; i < words_per_block; ++i) {
      auto const mask = policy_.word_pattern(hash, i);
      if ((stored[i] & mask) != mask) { return false; }
    }
    return true;
  }

#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
  template <class InputIt, class OutputIt>
  __host__ bool try_covered_query(InputIt first, InputIt last, OutputIt output, cuda::stream_ref stream) const
  {
    auto const count = static_cast<std::uint64_t>(num_blocks_);
    auto const n     = cuco::detail::distance(first, last);
    // Amortize one pass over the filter and the output suffix over at least 64 queries per block.
    if (count < (1u << 20) || count > (1u << 26) || !cuda::std::has_single_bit(count) ||
        n < static_cast<std::int64_t>(count * 64) || policy_.pattern_bits() != words_per_block) {
      return false;
    }
    auto* out = thrust::unwrap_contiguous_iterator(output);
    if (!bloom_filter_ns::disjoint_bytes(out, n, words_, count * words_per_block * sizeof(word_type))) {
      return false;
    }
    if constexpr (thrust::is_contiguous_iterator<InputIt>::value) {
      auto const* keys = thrust::unwrap_contiguous_iterator(first);
      if (!bloom_filter_ns::disjoint_bytes(out, n, keys, std::uint64_t(n) * sizeof(*keys))) {
        return false;
      }
    }

    // On the caller's stream, write coverage into the output suffix, use it to probe the
    // prefix, then replace every temporary flag with its actual query result.
    if (count < (1u << 22)) {
      auto const blocks = static_cast<std::uint32_t>(count);
      auto const groups = (blocks + 255) / 256;
      auto const prefix = n - static_cast<std::int64_t>(groups) * 2 - 3;
      auto* flags = out + prefix;
      bloom_filter_ns::summarize_uniform_groups<<<groups, 256, 0, stream.get()>>>(
        words_, blocks, cuda::std::countr_zero(count), flags);
      bloom_filter_ns::finish_uniform_coverage<<<1, 256, 0, stream.get()>>>(flags, groups);
      constexpr auto threads = cuco::detail::default_block_size();
      auto const grid = cuco::detail::bulk_grid_limit_gfx938(
        cuco::detail::grid_size(prefix, 1, cuco::detail::default_stride(), threads));
      bloom_filter_ns::write_covered_result<<<grid, threads, 0, stream.get()>>>(first, out, prefix, flags, *this);
      bloom_filter_ns::probe_nonuniform<threads><<<grid, threads, 0, stream.get()>>>(
        first, prefix, out, flags, *this);
      contains_if_async(first + prefix, last, cuda::constant_iterator<bool>{true},
                        cuda::std::identity{}, flags, stream);
      return true;
    }
    auto const prefix     = n - static_cast<std::int64_t>(count) - 2;
    auto* flags           = out + prefix;
    auto const num_blocks = static_cast<std::uint32_t>(count);
    constexpr int threads = 128;
    auto const fixed_bits = cuda::std::countr_zero(count);
    bloom_filter_ns::select_block_coverage<<<1, 256, 0, stream.get()>>>(
      words_, num_blocks, fixed_bits, flags);
    bloom_filter_ns::build_block_coverage<<<(num_blocks + 255) / 256, 256, 0, stream.get()>>>(
      words_, num_blocks, fixed_bits, flags);
    auto const grid = cuco::detail::grid_size(prefix, 4, cuco::detail::default_stride(), threads);
    bloom_filter_ns::probe_block_coverage<threads>
      <<<cuda::std::min<cuco::detail::index_type>(grid, 131072), threads, 0, stream.get()>>>(
        first, prefix, out, flags, num_blocks, *this);
    contains_if_async(first + prefix, last, cuda::constant_iterator<bool>{true},
                      cuda::std::identity{}, flags, stream);
    return true;
  }
#endif

  template <uint32_t NumWords>
  __device__ constexpr cuda::std::array<word_type, NumWords> vec_load_words(size_type index) const
  {
    return *reinterpret_cast<cuda::std::array<word_type, NumWords>*>(//__builtin_assume_aligned(
      words_ + index);//, cuda::std::min(sizeof(word_type) * NumWords, max_vec_bytes())));
  }

  [[nodiscard]] __host__ __device__ static constexpr int32_t add_optimal_cg_size()
  {
    if constexpr (has_configured_layout) {
      return layout_type::add_threads;
    } else {
      return words_per_block;  // one thread per word so atomic updates can be coalesced
    }
  }

  [[nodiscard]] __host__ __device__ static constexpr int32_t contains_optimal_cg_size()
  {
    if constexpr (has_configured_layout) {
      return layout_type::contains_threads;
    } else {
      constexpr auto word_bytes  = sizeof(word_type);
      constexpr auto block_bytes = word_bytes * words_per_block;
      return block_bytes / max_vec_bytes();  // one vector load per thread
    }
  }

  word_type* words_;
  extent_type num_blocks_;
  policy_type policy_;
};

}  // namespace cuco::detail
