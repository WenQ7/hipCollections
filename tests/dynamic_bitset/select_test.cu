/*
 * Copyright (c) 2023-2024, NVIDIA CORPORATION.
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

#include <test_utils.hpp>

#include <cuco/detail/trie/dynamic_bitset/dynamic_bitset.cuh>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <vector>

template <class BitsetRef, typename size_type, typename OutputIt>
__global__ void select_false_kernel(BitsetRef ref, size_type num_elements, OutputIt output)
{
  cuco::detail::index_type index  = blockIdx.x * blockDim.x + threadIdx.x;
  cuco::detail::index_type stride = gridDim.x * blockDim.x;
  while (index < static_cast<cuco::detail::index_type>(num_elements)) {
    output[index] = ref.select_false(index);
    index += stride;
  }
}

using cuco::test::modulo_bitgen;

TEST_CASE("dynamic_bitset select test", "")
{
  cuco::experimental::detail::dynamic_bitset bv;

  using size_type = std::size_t;
  constexpr size_type num_elements{4000};

  size_type num_set = 0;
  for (size_type i = 0; i < num_elements; i++) {
    bv.push_back(modulo_bitgen(i));
    num_set += modulo_bitgen(i);
  }

  // Check select
  {
    thrust::device_vector<size_type> keys(num_set);
    thrust::sequence(keys.begin(), keys.end(), 0);

    thrust::device_vector<size_type> d_selects(num_set);

    bv.select(keys.begin(), keys.end(), d_selects.begin());

    thrust::host_vector<size_type> h_selects = d_selects;

    size_type num_matches = 0;
    size_type cur_set_pos = -1lu;
    for (size_type i = 0; i < num_set; i++) {
      do {
        cur_set_pos++;
      } while (cur_set_pos < num_elements and !modulo_bitgen(cur_set_pos));

      num_matches += cur_set_pos == h_selects[i];
    }
    REQUIRE(num_matches == num_set);
  }

  // Check select_false
  {
    size_type const count = num_elements - num_set;
    auto ref = bv.ref();
    std::vector<size_type> expected;
    for (size_type i = 0; i < num_elements; ++i) {
      if (!modulo_bitgen(i)) { expected.push_back(i); }
    }
    for (int block_size : {128, 256, 512, 1024}) {
      INFO("block size=" << block_size);
      thrust::device_vector<size_type> result(count);
      select_false_kernel<<<1, block_size>>>(ref, count, result.data());
      REQUIRE(hipGetLastError() == hipSuccess);
      REQUIRE(hipDeviceSynchronize() == hipSuccess);
      thrust::host_vector<size_type> host = result;
      CHECK(std::equal(host.begin(), host.end(), expected.begin()));
    }
  }
}

TEST_CASE("dynamic_bitset select at word and rank boundaries", "")
{
  using size_type = std::size_t;
  size_type const sizes[] = {1, 63, 64, 65, 255, 256, 257, 1025, 4000};
  for (auto n : sizes) {
    for (int pattern = 0; pattern < 4; ++pattern) {
      INFO("size=" << n << ", pattern=" << pattern);
      cuco::experimental::detail::dynamic_bitset bv;
      std::vector<size_type> expected_true;
      std::vector<size_type> expected_false;
      for (size_type i = 0; i < n; ++i) {
        bool const bit = pattern == 1 || (pattern == 2 && i % 7 == 0) ||
                         (pattern == 3 && i % 11 != 0);
        bv.push_back(bit);
        (bit ? expected_true : expected_false).push_back(i);
      }

      thrust::device_vector<size_type> keys(expected_true.size());
      thrust::sequence(keys.begin(), keys.end(), 0);
      thrust::device_vector<size_type> true_results(expected_true.size());
      bv.select(keys.begin(), keys.end(), true_results.begin());
      thrust::host_vector<size_type> actual_true = true_results;
      CHECK(std::equal(actual_true.begin(), actual_true.end(), expected_true.begin()));

      if (!expected_false.empty()) {
        thrust::device_vector<size_type> false_results(expected_false.size());
        select_false_kernel<<<1, 128>>>(bv.ref(), expected_false.size(), false_results.data());
        thrust::host_vector<size_type> actual_false = false_results;
        CHECK(std::equal(actual_false.begin(), actual_false.end(), expected_false.begin()));
      }
    }
  }
}
