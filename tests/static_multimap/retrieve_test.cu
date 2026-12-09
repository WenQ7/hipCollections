/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

#include <cuco/static_multimap.cuh>

#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/sort.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#if defined(CUCO_GFX938_MULTIMAP_INSERT) && CUCO_GFX938_MULTIMAP_INSERT
#include <thrust/host_vector.h>

#include <algorithm>
#include <utility>
#include <vector>

TEST_CASE("gfx938 multimap bucket reduction agrees with unsigned remainder")
{
  for (std::uint32_t d : {2u, 3u, 127u, 128u, 129u, 12500017u, 0x80000001u, UINT32_MAX}) {
    cuco::detail::gfx938_bucket_divisor divisor{d};
    for (auto h : {0u, 1u, d-1, d, static_cast<std::uint32_t>(d+1u), UINT32_MAX}) {
      REQUIRE(divisor.remainder(h) == h % d);
    }
    std::uint32_t h = 0x7fd32a91u;
    for (int i = 0; i < 64; ++i) {
      h = h * 1664525u + 1013904223u;
      REQUIRE(divisor.remainder(h) == h % d);
    }
  }
}

TEST_CASE("gfx938 multimap retrieves duplicate values across buckets and a partial wave")
{
  using pair_type = cuco::pair<std::int32_t, std::int32_t>;
  cuco::static_multimap<std::int32_t, std::int32_t> map{
    512, cuco::empty_key<std::int32_t>{-1}, cuco::empty_value<std::int32_t>{-1}};
  thrust::host_vector<pair_type> rows(261);
  for (int i = 0; i < 261; ++i) { rows[i] = pair_type{i % 3 == 0 ? -7 : 42, i}; }
  thrust::device_vector<pair_type> stored = rows;
  map.insert(stored.begin(), stored.end());
  constexpr int num_queries = (1 << 16) + 1;
  constexpr std::int32_t missing = 12345;
  thrust::host_vector<std::int32_t> queries(num_queries, missing);
  std::vector<std::pair<int, int>> expected;
  for (int i = 0; i < num_queries; i += 64) {
    int const key = (i / 64) % 2 == 0 ? 42 : -7;
    queries[i] = key;
    for (auto const& row : rows) {
      if (row.first == key) { expected.emplace_back(key, row.second); }
    }
  }
  thrust::device_vector<std::int32_t> probes = queries;
  thrust::device_vector<std::int32_t> found_probes(expected.size());
  pair_type const guard{-5, -17};
  thrust::device_vector<pair_type> output(expected.size() + 2, guard);
  auto const begin = output.begin() + 1;
  auto const ends = map.retrieve(probes.begin(), probes.end(), found_probes.begin(), begin);
  REQUIRE(ends.first == found_probes.end());
  REQUIRE(static_cast<std::size_t>(ends.second - begin) == expected.size());
  thrust::host_vector<pair_type> host = output;
  thrust::host_vector<std::int32_t> host_probes = found_probes;
  REQUIRE(host.front() == guard);
  REQUIRE(host.back() == guard);
  std::vector<std::pair<int, int>> actual;
  bool probes_match = true;
  for (std::size_t i = 1; i + 1 < host.size(); ++i) {
    probes_match &= host_probes[i - 1] == host[i].first;
    actual.emplace_back(host[i].first, host[i].second);
  }
  REQUIRE(probes_match);
  std::sort(expected.begin(), expected.end());
  std::sort(actual.begin(), actual.end());
  REQUIRE(actual == expected);
}
#endif

TEST_CASE("Static multimap terminates read probes at full capacity")
{
  using pair_type = cuco::pair<std::int32_t, std::int32_t>;
  cuco::static_multimap<std::int32_t, std::int32_t> map{
    64, cuco::empty_key<std::int32_t>{-1}, cuco::empty_value<std::int32_t>{-1}};
  auto const capacity = map.capacity();
  auto const ids = thrust::counting_iterator<std::int32_t>{0};
  auto const pairs = thrust::make_transform_iterator(
    ids, [] __device__(std::int32_t id) { return pair_type{7, id}; });
  map.insert(pairs, pairs + capacity);
  REQUIRE(map.size() == capacity);

  auto const present = thrust::constant_iterator<std::int32_t>{7};
  auto const missing = thrust::constant_iterator<std::int32_t>{8};
  CHECK(map.count(present, present + 1) == capacity);
  CHECK(map.count(missing, missing + 1) == 0);
  thrust::device_vector<int> found(1);
  map.contains(missing, missing + 1, found.begin());
  CHECK(static_cast<int>(found.front()) == 0);

  pair_type const guard{-2, -3};
  thrust::device_vector<pair_type> values(capacity + 2, guard);
  auto const begin = values.begin() + 1;
  auto const discard = thrust::make_discard_iterator();
  CHECK(map.retrieve(missing, missing + 1, discard, begin).second == begin);
#if defined(CUCO_GFX938_MULTIMAP_RETRIEVE) && CUCO_GFX938_MULTIMAP_RETRIEVE
  CHECK(map.retrieve(missing, missing + (1 << 16) + 1, discard, begin).second == begin);
#endif
  CHECK(map.retrieve(present, present + 1, discard, begin).second - begin ==
        static_cast<std::ptrdiff_t>(capacity));
  CHECK(static_cast<pair_type>(values.front()) == guard);
  CHECK(static_cast<pair_type>(values.back()) == guard);
}

struct custom_key_eq {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs % 2 == 0 ? lhs == rhs : false;
  }
};

template <typename Map>
void test_retrieve(Map& map, std::size_t num_items)
{
  using Key   = typename Map::key_type;
  using Value = typename Map::mapped_type;

  auto const num_gold = num_items / 2;

  auto const keys_begin = cuda::counting_iterator<Key>{0};
  // multiplicity = 2
  auto const pairs_begin = cuda::make_transform_iterator(
    keys_begin, cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(auto i) {
      return cuco::pair<Key, Value>{i / 2, i / 2};
    }));

  thrust::device_vector<cuco::pair<Key, Value>> d_results(num_gold);
  auto output_begin = d_results.begin();

  map.insert(pairs_begin, pairs_begin + num_items);

  SECTION("Total count should be equal to the number of inserted pairs.")
  {
    // Count matching keys
    auto const num =
      map.count(keys_begin, keys_begin + num_items, custom_key_eq{}, map.hash_function());

    REQUIRE(num == num_gold);

    auto [_, output_end]   = map.retrieve(keys_begin,
                                        keys_begin + num_items,
                                        custom_key_eq{},
                                        map.hash_function(),
                                        cuda::discard_iterator{},
                                        output_begin);
    std::size_t const size = cuda::std::distance(output_begin, output_end);

    REQUIRE(size == num_gold);

    // sort before compare
    thrust::sort(
      thrust::device,
      d_results.begin(),
      d_results.end(),
      [] __device__(const cuco::pair<Key, Value>& lhs, const cuco::pair<Key, Value>& rhs) {
        if (lhs.first != rhs.first) { return lhs.first < rhs.first; }
        return lhs.second < rhs.second;
      });

    auto const gold_begin = cuda::make_transform_iterator(
      keys_begin, cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(auto i) {
        return cuco::pair<Key, Value>{(i / 2) * 2, (i / 2) * 2};
      }));
    REQUIRE(
      cuco::test::equal(gold_begin,
                        gold_begin + num_gold,
                        output_begin,
                        [] __device__(cuco::pair<Key, Value> lhs, cuco::pair<Key, Value> rhs) {
                          return lhs.first == rhs.first and lhs.second == rhs.second;
                        }));
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_multimap retrieve tests",
  "",
  ((typename T, cuco::test::probe_sequence Probe, int CGSize), T, Probe, CGSize),
  (int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, cuco::test::probe_sequence::double_hashing, 4),
  (int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, cuco::test::probe_sequence::double_hashing, 4),
  (int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, cuco::test::probe_sequence::linear_probing, 4),
  (int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, cuco::test::probe_sequence::linear_probing, 4))
{
  constexpr std::size_t num_items{1'000};

  using probe = std::conditional_t<
    Probe == cuco::test::probe_sequence::linear_probing,
    cuco::linear_probing<CGSize, cuco::default_hash_function<T>>,
    cuco::double_hashing<CGSize, cuco::default_hash_function<T>, cuco::default_hash_function<T>>>;

  auto map = cuco::static_multimap<T,
                                   T,
                                   cuco::extent<std::size_t>,
                                   cuda::thread_scope_device,
                                   cuda::std::equal_to<T>,
                                   probe,
                                   cuco::cuda_allocator<cuda::std::byte>,
                                   cuco::storage<2>>{
    num_items * 2, cuco::empty_key<T>{-1}, cuco::empty_value<T>{-1}};

  test_retrieve(map, num_items);
}
