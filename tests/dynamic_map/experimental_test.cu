// SPDX-License-Identifier: Apache-2.0

#include <test_utils.hpp>

#include <cuco/dynamic_map.cuh>
#include <cuco/experimental/dynamic_map.cuh>
#include <cuco/utility/reduction_functors.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/sort.h>

#include <catch2/catch_test_macros.hpp>

#include <new>

namespace {
using pair_type = cuco::pair<int, int>;

auto make_pairs(int first, int multiplier)
{
  return cuda::make_transform_iterator(
    cuda::counting_iterator<int>{first},
    cuda::proclaim_return_type<pair_type>(
      [multiplier] __device__(int key) { return pair_type{key, key * multiplier}; }));
}

auto expected_values(int multiplier)
{
  return cuda::make_transform_iterator(
    cuda::counting_iterator<int>{0},
    cuda::proclaim_return_type<int>([multiplier] __device__(int key) { return key * multiplier; }));
}

template <class T>
struct failing_allocator : cuco::cuda_allocator<T> {
  bool* fail;

  explicit failing_allocator(bool& flag) : fail{&flag} {}

  template <class U>
  failing_allocator(failing_allocator<U> const& other) noexcept : fail{other.fail}
  {
  }

  T* allocate(std::size_t count, cuda::stream_ref stream)
  {
    if (*fail) { throw std::bad_alloc{}; }
    return cuco::cuda_allocator<T>::allocate(count, stream);
  }
};

using cuco::empty_key;
using cuco::empty_value;
using cuco::erased_key;
}  // namespace

TEST_CASE("Experimental dynamic_map migrates keys across growth and tombstone cleanup")
{
  auto map = cuco::experimental::dynamic_map<int, int>{
    16, empty_key<int>{-1}, empty_value<int>{-1}, erased_key<int>{-2}};
  auto const initial_capacity = map.capacity();
  auto const first            = cuda::counting_iterator<int>{0};
  auto const pairs            = make_pairs(0, 2);
  constexpr int count         = 2048;
  for (int offset = 0; offset < count; offset += 32) {
    map.insert(pairs + offset, pairs + offset + 32);
  }
  REQUIRE(map.capacity() > initial_capacity);
  REQUIRE(map.size() == count);

  map.erase_async(first, first + 128);
  thrust::device_vector<bool> present(count);
  map.contains(first, first + count, present.begin());
  REQUIRE(cuco::test::none_of(present.begin(), present.begin() + 128, cuda::std::identity{}));
  REQUIRE(cuco::test::all_of(present.begin() + 128, present.end(), cuda::std::identity{}));
  REQUIRE(map.size() == count - 128);

  // Reinsert erased keys and update all entries, including keys at the load boundary.
  auto const updated = make_pairs(0, 3);
  map.insert_or_assign(updated, updated + count);
  REQUIRE(map.size() == count);

  thrust::device_vector<int> keys(count), values(count);
  auto const ends = map.retrieve_all(keys.begin(), values.begin());
  REQUIRE(ends.first == keys.end());
  REQUIRE(ends.second == values.end());
  thrust::sort_by_key(keys.begin(), keys.end(), values.begin());
  REQUIRE(cuco::test::equal(keys.begin(), keys.end(), first, cuda::std::equal_to<int>{}));
  REQUIRE(cuco::test::equal(
    values.begin(), values.end(), expected_values(3), cuda::std::equal_to<int>{}));
}

TEST_CASE("Experimental dynamic_map reclaims tombstones without growing")
{
  auto map = cuco::experimental::dynamic_map<int, int>{
    1024, empty_key<int>{-1}, empty_value<int>{-1}, erased_key<int>{-2}};
  auto const capacity = map.capacity();
  auto const count    = static_cast<int>(capacity / 2);
  auto const keys     = cuda::counting_iterator<int>{0};
  auto const pairs    = make_pairs(0, 2);
  map.insert(pairs, pairs + count);
  map.erase(keys, keys + count / 2);
  map.insert(pairs, pairs + count / 2);

  REQUIRE(map.capacity() == capacity);
  REQUIRE(map.size() == count);
  thrust::device_vector<int> values(count);
  map.find(keys, keys + count, values.begin());
  REQUIRE(cuco::test::equal(
    values.begin(), values.end(), expected_values(2), cuda::std::equal_to<int>{}));
}

TEST_CASE("Experimental dynamic_map preserves unmodified keys during a growing assignment")
{
  using map_type   = cuco::experimental::dynamic_map<int, int>;
  using probe_type = cuco::linear_probing<4, cuco::default_hash_function<int>>;
  constexpr int updates = 1 << 20;
  constexpr int old_count = updates / 2;
  constexpr int erased_count = 128;
  constexpr int update_first = old_count / 2;
  constexpr int end_key = update_first + updates - 1;
  auto map = map_type{updates,
                      empty_key<int>{-1},
                      empty_value<int>{-1},
                      erased_key<int>{-2},
                      {},
                      probe_type{cuco::default_hash_function<int>{12345}}};
  auto const initial_capacity = map.capacity();
  auto const old = make_pairs(0, 2);
  auto const keys = cuda::counting_iterator<int>{0};
  map.insert(old, old + old_count);
  map.erase(keys, keys + erased_count);

  auto const pairs = cuda::make_transform_iterator(
    keys, cuda::proclaim_return_type<pair_type>([=] __device__(int i) {
      if (i == updates - 1) { return pair_type{update_first, 4 * update_first}; }
      auto const key = update_first + i;
      return pair_type{key, 3 * key};
    }));
  map.insert_or_assign(pairs, pairs + updates);
  REQUIRE(map.capacity() > initial_capacity);
  REQUIRE(map.size() == end_key - erased_count);

  thrust::device_vector<int> values(end_key);
  map.find(keys, keys + end_key, values.begin());
  REQUIRE(cuco::test::all_of(
    values.begin(), values.begin() + erased_count, [] __device__(int value) { return value == -1; }));
  REQUIRE(cuco::test::equal(values.begin() + erased_count,
                            values.begin() + update_first,
                            expected_values(2) + erased_count,
                            cuda::std::equal_to<int>{}));
  auto const duplicate_value = static_cast<int>(values[update_first]);
  REQUIRE((duplicate_value == 3 * update_first || duplicate_value == 4 * update_first));
  REQUIRE(cuco::test::equal(values.begin() + update_first + 1,
                            values.end(),
                            expected_values(3) + update_first + 1,
                            cuda::std::equal_to<int>{}));
}

TEST_CASE("Experimental dynamic_map preserves the original table after failed growth")
{
  bool fail = false;
  using map_type =
    cuco::experimental::dynamic_map<int,
                                    int,
                                    cuco::extent<std::size_t>,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<int>,
                                    cuco::linear_probing<4, cuco::default_hash_function<int>>,
                                    failing_allocator<cuda::std::byte>>;
  auto map            = map_type{1024,
                      empty_key<int>{-1},
                      empty_value<int>{-1},
                                 {},
                                 {},
                                 {},
                                 {},
                      failing_allocator<cuda::std::byte>{fail}};
  auto const first    = cuda::counting_iterator<int>{0};
  auto const pairs    = make_pairs(0, 2);
  constexpr int count = 128;
  map.insert(pairs, pairs + count);
  auto const capacity = map.capacity();

  fail = true;
  SECTION("reserve") { REQUIRE_THROWS_AS(map.reserve(capacity), std::bad_alloc); }
  SECTION("automatic growth")
  {
    auto const new_pairs = make_pairs(count, 2);
    REQUIRE_THROWS_AS(map.insert(new_pairs, new_pairs + capacity), std::bad_alloc);
  }
  fail = false;

  REQUIRE(map.capacity() == capacity);
  REQUIRE(map.size() == count);
  thrust::device_vector<int> values(count);
  map.find(first, first + count, values.begin());
  REQUIRE(cuco::test::equal(
    values.begin(), values.end(), expected_values(2), cuda::std::equal_to<int>{}));

  map.reserve(capacity);
  REQUIRE(map.capacity() > capacity);
  map.insert(pairs + count, pairs + 2 * count);
  REQUIRE(map.size() == 2 * count);
}

TEST_CASE("Experimental dynamic_map supports fused insert and update operations")
{
  auto map =
    cuco::experimental::dynamic_map<int, int>{32, empty_key<int>{-1}, empty_value<int>{-1}};
  auto const pairs    = make_pairs(0, 2);
  auto const first    = cuda::counting_iterator<int>{0};
  constexpr int count = 128;
  map.insert(pairs, pairs + count / 2);
  thrust::device_vector<int> values(count);
  thrust::device_vector<bool> inserted(count);
  map.insert_and_find(pairs, pairs + count, values.begin(), inserted.begin());
  REQUIRE(
    cuco::test::none_of(inserted.begin(), inserted.begin() + count / 2, cuda::std::identity{}));
  REQUIRE(cuco::test::all_of(inserted.begin() + count / 2, inserted.end(), cuda::std::identity{}));
  REQUIRE(cuco::test::equal(
    values.begin(), values.end(), expected_values(2), cuda::std::equal_to<int>{}));

  map.insert_or_apply(pairs, pairs + count, cuco::reduce::plus{});
  REQUIRE(map.size() == count);
  map.find(first, first + count, values.begin());
  REQUIRE(cuco::test::equal(
    values.begin(), values.end(), expected_values(4), cuda::std::equal_to<int>{}));
}

TEST_CASE("Experimental dynamic_map preserves existing values and status across bulk growth")
{
  constexpr int count        = 1 << 20;
  constexpr int old_count    = count / 2;
  constexpr int erase_count  = 128;
  constexpr int update_first = old_count / 2;
  constexpr int end_key      = update_first + count;
  auto map = cuco::experimental::dynamic_map<int, int>{
    count, empty_key<int>{-1}, empty_value<int>{-1}, erased_key<int>{-2}};
  auto const initial_capacity = map.capacity();
  auto const keys             = cuda::counting_iterator<int>{0};
  auto const old              = make_pairs(0, 2);
  auto const pairs            = make_pairs(update_first, 3);
  map.insert(old, old + old_count);
  map.erase(keys, keys + erase_count);
  int existing_multiplier = 2;

  SECTION("insert_and_find returns the existing and inserted payloads")
  {
    constexpr int existing = old_count - update_first;
    thrust::device_vector<int> found(count);
    thrust::device_vector<bool> inserted(count);
    map.insert_and_find(pairs, pairs + count, found.begin(), inserted.begin());
    REQUIRE(cuco::test::none_of(
      inserted.begin(), inserted.begin() + existing, cuda::std::identity{}));
    REQUIRE(
      cuco::test::all_of(inserted.begin() + existing, inserted.end(), cuda::std::identity{}));
    REQUIRE(cuco::test::equal(
      found.begin(), found.begin() + existing, expected_values(2) + update_first,
      cuda::std::equal_to<int>{}));
    REQUIRE(cuco::test::equal(found.begin() + existing,
                              found.end(),
                              expected_values(3) + old_count,
                              cuda::std::equal_to<int>{}));
  }
  SECTION("insert_or_apply reduces only the existing payloads")
  {
    map.insert_or_apply(pairs, pairs + count, cuco::reduce::plus{});
    existing_multiplier = 5;
  }

  REQUIRE(map.capacity() > initial_capacity);
  REQUIRE(map.size() == end_key - erase_count);
  thrust::device_vector<int> values(end_key);
  map.find(keys, keys + end_key, values.begin());
  auto const expected = cuda::make_transform_iterator(
    keys, cuda::proclaim_return_type<int>([existing_multiplier] __device__(int key) {
      if (key < erase_count) { return -1; }
      if (key < update_first) { return 2 * key; }
      return (key < old_count ? existing_multiplier : 3) * key;
    }));
  REQUIRE(cuco::test::equal(values.begin(), values.end(), expected, cuda::std::equal_to<int>{}));
}
