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

#include <test_utils.hpp>

#include <cuco/bloom_filter.cuh>

#include <cuda/functional>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include <catch2/catch_template_test_macros.hpp>
#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
#include <cuco/detail/bloom_filter/block_coverage.cuh>
#include <catch2/catch_test_macros.hpp>
#endif
#include <catch2/generators/catch_generators.hpp>

#include <exception>

using size_type = int32_t;

#if defined(CUCO_GFX938_BLOOM_COVERAGE) && CUCO_GFX938_BLOOM_COVERAGE
TEST_CASE("One incomplete Bloom group prevents a uniform bulk result")
{
  constexpr std::uint32_t groups = 513;
  thrust::device_vector<std::uint8_t> flags(3 + groups * 2, 0);
  for (unsigned i = 0; i < groups; ++i) { flags[3 + 2 * i] = 1; }
  auto uniform = [&] {
    cuco::detail::bloom_filter_ns::finish_uniform_coverage<<<1, 256>>>(
      thrust::raw_pointer_cast(flags.data()), groups);
    return static_cast<bool>(flags[0]);
  };
  REQUIRE(uniform());
  REQUIRE(static_cast<bool>(flags[1]));
  flags[3 + 2 * (groups - 1)] = 0;
  REQUIRE_FALSE(uniform());
  REQUIRE(static_cast<bool>(flags[2]));
}

TEST_CASE("Bloom block coverage includes exactly the reachable fingerprint bits")
{
  using cuco::detail::bloom_filter_ns::reachable_word_mask;
  for (unsigned int fixed_bits = 20; fixed_bits <= 26; ++fixed_bits) {
    auto const index_mask = (std::uint64_t{1} << fixed_bits) - 1;
    for (std::uint32_t sample = 0; sample < 64; ++sample) {
      auto const block = static_cast<std::uint32_t>((sample * 2654435761u) & index_mask);
      for (unsigned int word = 0; word < 8; ++word) {
        auto const shift = 5 * word;
        std::uint32_t expected = 0;
        for (std::uint64_t bit = 0; bit < 32; ++bit) {
          auto const hash = (block & ~(std::uint64_t{31} << shift)) | (bit << shift);
          if ((hash & index_mask) == block) { expected |= std::uint32_t{1} << bit; }
        }
        REQUIRE(reachable_word_mask(block, fixed_bits, word) == expected);
      }
    }
  }
}
#endif

template <typename Filter>
void test_unique_sequence(Filter& filter, size_type num_keys)
{
  using Key = typename Filter::key_type;

  // Generate keys
  thrust::device_vector<Key> keys(num_keys);
  thrust::sequence(thrust::device, keys.begin(), keys.end());

  thrust::device_vector<bool> contained(num_keys, false);

  auto is_even =
    cuda::proclaim_return_type<bool>([] __device__(auto const& i) { return i % 2 == 0; });

  SECTION("Non-inserted keys should not be contained.")
  {
    filter.contains(keys.begin(), keys.end(), contained.begin());
    REQUIRE(cuco::test::none_of(contained.begin(), contained.end(), cuda::std::identity{}));
  }

  SECTION("All inserted keys should be contained.")
  {
    filter.add(keys.begin(), keys.end());
    filter.contains(keys.begin(), keys.end(), contained.begin());
    REQUIRE(cuco::test::all_of(contained.begin(), contained.end(), cuda::std::identity{}));
  }

  SECTION("After clearing the filter no keys should be contained.")
  {
    filter.clear();
    filter.contains(keys.begin(), keys.end(), contained.begin());
    REQUIRE(cuco::test::none_of(contained.begin(), contained.end(), cuda::std::identity{}));
  }

  SECTION("All conditionally inserted keys should be contained")
  {
    filter.add_if(keys.begin(), keys.end(), thrust::counting_iterator<std::size_t>(0), is_even);
    filter.contains_if(keys.begin(),
                       keys.end(),
                       thrust::counting_iterator<std::size_t>(0),
                       is_even,
                       contained.begin());
    REQUIRE(cuco::test::equal(
      contained.begin(),
      contained.end(),
      thrust::counting_iterator<std::size_t>(0),
      cuda::proclaim_return_type<bool>([] __device__(auto const& idx_contained, auto const& idx) {
        return ((idx % 2) == 0) == idx_contained;
      })));
  }

  // TODO test FPR but how?
}

TEMPLATE_TEST_CASE_SIG(
  "bloom_filter default policy tests",
  "",
  ((class Key, class Policy, int dummy), Key, Policy, dummy),  //FIXME(hip): dummy fixes ambiguous get_wrapper calls in catch2
  (int32_t, cuco::default_filter_policy<cuco::xxhash_64<int32_t>, uint32_t, 1>, 1),
  (int32_t, cuco::default_filter_policy<cuco::xxhash_64<int32_t>, uint32_t, 8>, 1),
  (int32_t, cuco::default_filter_policy<cuco::xxhash_64<int32_t>, uint64_t, 1>, 1),
  (int32_t, cuco::default_filter_policy<cuco::xxhash_64<int32_t>, uint64_t, 8>, 1))
{
  using filter_type =
    cuco::bloom_filter<Key, cuco::extent<size_t>, cuda::thread_scope_device, Policy>;
  constexpr size_type num_keys{400};

  uint32_t pattern_bits = Policy::words_per_block + GENERATE(0, 1, 2, 3, 4);

  // some parameter combinations might be invalid so we skip them
  try {
    [[maybe_unused]] auto policy = Policy{pattern_bits};
  } catch (std::exception const& e) {
    SKIP(e.what());
  }

  auto filter = filter_type{1000, {}, {pattern_bits}};

  test_unique_sequence(filter, num_keys);
}

TEMPLATE_TEST_CASE_SIG("bloom_filter arrow policy tests",
                       "",
                       ((class Key, class Policy, int dummy), Key, Policy, dummy),  //FIXME(hip): dummy fixes ambiguous get_wrapper calls in catch2
                       (int32_t, cuco::arrow_filter_policy<int32_t>, 1),
                       (uint64_t, cuco::arrow_filter_policy<uint64_t>, 1),
                       (float, cuco::arrow_filter_policy<float>, 1))
{
  using filter_type =
    cuco::bloom_filter<Key, cuco::extent<size_t>, cuda::thread_scope_device, Policy>;
  constexpr size_type num_keys{400};

  auto filter = filter_type{1000};

  test_unique_sequence(filter, num_keys);
}
