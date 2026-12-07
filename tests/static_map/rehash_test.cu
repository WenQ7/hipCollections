/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

#include <cuco/static_map.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <catch2/catch_test_macros.hpp>

#include <new>

namespace {
template <class T>
struct capped_allocator : cuco::cuda_allocator<T> {
  std::size_t limit;

  explicit capped_allocator(std::size_t max_count) : limit{max_count} {}

  template <class U>
  capped_allocator(capped_allocator<U> const& other) noexcept : limit{other.limit}
  {
  }

  T* allocate(std::size_t count, cuda::stream_ref stream)
  {
    if (count > limit) { throw std::bad_alloc{}; }
    return cuco::cuda_allocator<T>::allocate(count, stream);
  }
};
}  // namespace

TEST_CASE("static_map rehash test", "")
{
  using key_type    = int;
  using mapped_type = long;

  constexpr std::size_t num_keys{400};
  constexpr std::size_t num_erased_keys{100};

  cuco::static_map map{num_keys,
                       cuco::empty_key<key_type>{-1},
                       cuco::empty_value<mapped_type>{-1},
                       cuco::erased_key<key_type>{-2}};

  auto keys_begin = cuda::counting_iterator<key_type>(1);

  auto pairs_begin = cuda::make_transform_iterator(
    keys_begin,
    cuda::proclaim_return_type<cuco::pair<key_type, mapped_type>>([] __device__(key_type const& x) {
      return cuco::pair<key_type, mapped_type>(x, static_cast<mapped_type>(x));
    }));

  map.insert(pairs_begin, pairs_begin + num_keys);

  map.rehash();
  REQUIRE(map.size() == num_keys);

  map.rehash(num_keys * 2);
  REQUIRE(map.size() == num_keys);

  map.erase(keys_begin, keys_begin + num_erased_keys);
  map.rehash();
  REQUIRE(map.size() == num_keys - num_erased_keys);
}

TEST_CASE("Rehash preserves dense multi-slot buckets")
{
  using map_type = cuco::static_map<std::int32_t, std::int32_t, cuco::extent<std::size_t>,
                                   cuda::thread_scope_device, cuda::std::equal_to<std::int32_t>,
                                   cuco::linear_probing<4, cuco::default_hash_function<std::int32_t>>,
                                   cuco::cuda_allocator<cuda::std::byte>, cuco::storage<4>>;
  constexpr int count = 24000;
  map_type map{32768, cuco::empty_key<std::int32_t>{-1}, cuco::empty_value<std::int32_t>{-1}};
  auto const first = thrust::counting_iterator<std::int32_t>{0};
  auto const pairs = thrust::make_transform_iterator(
    first, cuda::proclaim_return_type<cuco::pair<std::int32_t, std::int32_t>>(
             [] __device__(std::int32_t k) { return cuco::pair<std::int32_t, std::int32_t>{k, k}; }));
  REQUIRE(map.insert(pairs, pairs + count) == count);
  map.rehash(65536);
  thrust::device_vector<std::int32_t> values(count, -1);
  map.find(first, first + count, values.begin());
  REQUIRE(map.size() == count);
  REQUIRE(cuco::test::equal(values.begin(), values.end(), first, cuda::std::equal_to<std::int32_t>{}));
}

TEST_CASE("A failed rehash allocation preserves the original table")
{
  using map_type = cuco::static_map<int, int, cuco::extent<std::size_t>, cuda::thread_scope_device,
                                   cuda::std::equal_to<int>,
                                   cuco::linear_probing<4, cuco::default_hash_function<int>>,
                                   capped_allocator<cuda::std::byte>>;
  map_type map{1024, cuco::empty_key<int>{-1}, cuco::empty_value<int>{-1}, {}, {}, {}, {},
               capped_allocator<cuda::std::byte>{4096}};
  auto const first = thrust::counting_iterator<int>{0};
  auto const pairs = thrust::make_transform_iterator(
    first, cuda::proclaim_return_type<cuco::pair<int, int>>(
             [] __device__(int key) { return cuco::pair<int, int>{key, 2 * key}; }));
  constexpr int count = 512;
  REQUIRE(map.insert(pairs, pairs + count) == count);
  auto const capacity = map.capacity();
  auto const* slots = map.ref(cuco::op::find).storage_ref().data();
  REQUIRE_THROWS_AS(map.rehash(8192), std::bad_alloc);
  REQUIRE(map.capacity() == capacity);
  REQUIRE(map.ref(cuco::op::find).storage_ref().data() == slots);

  map.rehash(2048);
  thrust::device_vector<int> values(count);
  map.find(first, first + count, values.begin());
  auto const expected = thrust::make_transform_iterator(
    first, cuda::proclaim_return_type<int>([] __device__(int key) { return 2 * key; }));
  REQUIRE(cuco::test::equal(values.begin(), values.end(), expected, cuda::std::equal_to<int>{}));
}
