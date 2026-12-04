// SPDX-License-Identifier: Apache-2.0

#include <cuco/bloom_filter.cuh>
#include <cuco/dynamic_map.cuh>
#include <cuco/hyperloglog.cuh>
#include <cuco/roaring_bitmap.cuh>
#include <cuco/static_multiset.cuh>
#include <cuco/static_set.cuh>
#include <cuco/utility/reduction_functors.cuh>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/for_each.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace {

template <class Ref>
__global__ void estimate_hll(Ref ref, std::size_t* output)
{
  auto const block = cooperative_groups::this_thread_block();
  auto const estimate = ref.estimate(block);
  if (block.thread_rank() == 0) { *output = estimate; }
}

template <class T>
thrust::device_vector<T> device_values(std::initializer_list<T> values)
{
  return {values.begin(), values.end()};
}

struct even {
  __host__ __device__ bool operator()(int value) const { return value % 2 == 0; }
};

struct same_bucket {
  __host__ __device__ std::uint32_t operator()(int) const { return 0; }
};

struct bloom_predicate_result {
  bool value;
  __host__ __device__ operator bool() const { return value; }
  friend __host__ __device__ bool operator&&(bloom_predicate_result, bool) { return true; }
};

template <class T>
struct counting_allocator : cuco::cuda_allocator<T> {
  std::size_t* allocations;

  explicit counting_allocator(std::size_t* count) : allocations{count} {}

  template <class U>
  counting_allocator(counting_allocator<U> const& other) noexcept : allocations{other.allocations}
  {
  }

  T* allocate(std::size_t count)
  {
    ++*allocations;
    return cuco::cuda_allocator<T>::allocate(count);
  }
};

}  // namespace

TEST_CASE("Bloom merge and intersection support owning and reference APIs")
{
  auto a    = device_values({1, 2, 3, 4});
  auto b    = device_values({3, 4, 5, 6});
  auto keys = device_values({1, 2, 3, 4, 5, 6});
  thrust::device_vector<std::uint8_t> output(keys.size());
  cuco::bloom_filter<int> left{cuco::extent<std::size_t>{257}};
  cuco::bloom_filter<int> right{cuco::extent<std::size_t>{257}};
  left.add(a.begin(), a.end());
  right.add(b.begin(), b.end());

  left.intersect_async(right);
  left.contains(keys.begin(), keys.end(), output.begin());
  thrust::host_vector<std::uint8_t> got = output;
  CHECK(got[2]);
  CHECK(got[3]);
  CHECK_FALSE(got[0]);
  CHECK_FALSE(got[4]);

  left.add(a.begin(), a.end());
  left.ref().merge(right.ref());
  left.merge(left);
  left.contains(keys.begin(), keys.end(), output.begin());
  got = output;
  CHECK(std::all_of(got.begin(), got.end(), [](auto value) { return value != 0; }));

  cuco::bloom_filter<int> incompatible{cuco::extent<std::size_t>{17}};
  CHECK_THROWS_AS(left.merge_async(incompatible), cuco::logic_error);
  CHECK_THROWS_AS(left.ref().intersect(incompatible.ref()), cuco::logic_error);
}

TEST_CASE("Bloom bulk writes match per-key insertion for default and wider patterns")
{
  using key_type = std::int64_t;
  using hash_type = cuco::xxhash_64<key_type>;
  using policy = cuco::default_filter_policy<hash_type, std::uint32_t, 8>;
  using filter_type =
    cuco::bloom_filter<key_type, cuco::extent<std::uint32_t>, cuda::thread_scope_device, policy>;
  constexpr auto count = (1 << 20) + 17;
  auto const first = thrust::make_counting_iterator(key_type{23});
  for (auto const blocks : {32749u, 32768u}) {
    for (auto const bits : {8u, 9u, 12u}) {
      CAPTURE(blocks, bits);
      auto const filter_policy = policy{bits, hash_type{91}};
      filter_type bulk{blocks, {}, filter_policy};
      filter_type scalar{blocks, {}, filter_policy};
      auto ref = scalar.ref();
      auto const insert = [ref] __device__(key_type key) mutable { ref.add(key); };
      auto const actual = thrust::device_pointer_cast(bulk.data());
      auto const expected = thrust::device_pointer_cast(scalar.data());
      auto const words = blocks * policy::words_per_block;
      thrust::for_each(first - 511, first, insert);
      bulk.add(first - 511, first);

      thrust::for_each(first, first + count, insert);
      bulk.add(first, first + count);
      CHECK(thrust::equal(actual, actual + words, expected));

      bulk.ref().add(first, first + count);
      CHECK(thrust::equal(actual, actual + words, expected));
    }
  }
}

TEST_CASE("Bloom bulk lookups preserve odd batches and nondefault patterns")
{
  using key_type = std::int64_t;
  using policy = cuco::default_filter_policy<cuco::xxhash_64<key_type>, std::uint32_t, 8>;
  using filter_type =
    cuco::bloom_filter<key_type, cuco::extent<std::uint32_t>, cuda::thread_scope_device, policy>;
  constexpr auto count = (1 << 20) + 1;
  auto const first = thrust::make_counting_iterator(key_type{0});
  auto const present = device_values<key_type>({0, 3, count / 2, count - 1});
  for (auto const mb : {4u, 56u}) {
    for (auto const bits : {8u, 9u}) {
      CAPTURE(mb, bits);
      auto const blocks = mb * ((1u << 20) / 32);
      filter_type filter{blocks, {}, policy{bits}};
      filter.add(present.begin(), present.end());
      thrust::device_vector<std::uint8_t> output(count);
      thrust::device_vector<std::uint8_t> reference(count);
      filter.contains(first, first + count, output.begin());
      auto const ref = filter.ref();
      thrust::transform(first,
                        first + count,
                        reference.begin(),
                        [ref] __device__(key_type key) { return ref.contains(key); });
      thrust::host_vector<std::uint8_t> observed = output;
      thrust::host_vector<std::uint8_t> expected = reference;
      CHECK(observed == expected);
      CHECK(observed.front() == 1);
      CHECK(observed.back() == 1);
      CHECK(observed[3] == 1);
      CHECK(observed[count / 2] == 1);
      filter.contains_if(
        first,
        first + count,
        first,
        [] __device__(key_type index) { return bloom_predicate_result{index != 0}; },
        output.begin());
      observed = output;
      expected.front() = 0;
      CHECK(observed == expected);
    }
  }
}

TEST_CASE("HyperLogLog conditional input matches the same prefiltered input")
{
  thrust::host_vector<int> host(200);
  for (std::size_t i = 0; i < host.size(); ++i) { host[i] = 2 * i; }
  thrust::device_vector<int> selected = host;
  auto const items = thrust::counting_iterator<int>{0};
  cuco::hyperloglog<int> filtered{cuco::sketch_size_kb{16}};
  cuco::hyperloglog<int> reference{cuco::sketch_size_kb{16}};
  reference.add(selected.begin(), selected.end());
  filtered.add_if_async(items, items + 400, items, even{});
  CHECK(filtered.estimate() == reference.estimate());

  filtered.clear();
  filtered.ref().add_if_async(items, items + 400, items, even{});
  CHECK(filtered.estimate() == reference.estimate());
}

TEST_CASE("Multiset count and retrieve can filter the probes through a stencil")
{
  cuco::static_multiset<int> set{cuco::extent<std::size_t>{67}, cuco::empty_key<int>{-1}};
  auto data = device_values({1, 2, 2, 4, 4, 4});
  auto keys = device_values({2, 4, 7, 4});
  auto mask = device_values({0, 1, 0, 2});
  set.insert(data.begin(), data.end());
  auto const count = set.count_if(keys.begin(), keys.end(), mask.begin(), even{});
  REQUIRE(count == 5);

  thrust::device_vector<int> probes(count), matches(count);
  auto const end = set.retrieve_if(
    keys.begin(), keys.end(), mask.begin(), even{}, probes.begin(), matches.begin());
  CHECK(end.first - probes.begin() == 5);
  CHECK(end.second - matches.begin() == 5);
  thrust::host_vector<int> output = matches;
  std::sort(output.begin(), output.end());
  CHECK((std::vector<int>(output.begin(), output.end()) == std::vector<int>{2, 2, 4, 4, 4}));
  CHECK(set.count_if(keys.begin(), keys.begin(), mask.begin(), even{}) == 0);
}

TEST_CASE("Static map and set check for existing keys before reusing an erased slot")
{
  auto check = [](auto width) {
    using probe = cuco::linear_probing<decltype(width)::value, same_bucket>;
    using set_type = cuco::static_set<int, cuco::extent<std::size_t>, cuda::thread_scope_device,
                                      cuda::std::equal_to<int>, probe>;
    using map_type = cuco::static_map<int, int, cuco::extent<std::size_t>, cuda::thread_scope_device,
                                      cuda::std::equal_to<int>, probe>;
    using pair = cuco::pair<int, int>;
    set_type set{64, cuco::empty_key<int>{-1}, cuco::erased_key<int>{-2}};
    map_type map{64, cuco::empty_key<int>{-1}, cuco::empty_value<int>{-1}, cuco::erased_key<int>{-2}};
    auto const keys = thrust::make_counting_iterator(0);
    auto const pairs = thrust::make_transform_iterator(
      keys, [] __device__(int key) { return pair{key, key + 1}; });
    REQUIRE(set.insert(keys, keys + 4) == 4);
    REQUIRE(map.insert(pairs, pairs + 4) == 4);
    REQUIRE(set.insert(keys + 4, keys + 5) == 1);
    REQUIRE(map.insert(pairs + 4, pairs + 5) == 1);
    set.erase(keys, keys + 1);
    map.erase(keys, keys + 1);

    CHECK(set.insert(keys + 4, keys + 5) == 0);
    CHECK(map.insert(pairs + 4, pairs + 5) == 0);
    thrust::device_vector<int> result(1);
    thrust::device_vector<bool> inserted(1);
    set.insert_and_find(keys + 4, keys + 5, result.begin(), inserted.begin());
    CHECK_FALSE(static_cast<bool>(inserted.front()));
    CHECK(static_cast<int>(result.front()) == 4);
    map.insert_and_find(pairs + 4, pairs + 5, result.begin(), inserted.begin());
    CHECK_FALSE(static_cast<bool>(inserted.front()));
    CHECK(static_cast<int>(result.front()) == 5);
    CHECK(set.size() == 4);
    CHECK(map.size() == 4);

    auto const update = device_values({pair{4, 30}});
    map.insert_or_assign(update.begin(), update.end());
    map.insert_or_apply(pairs + 4, pairs + 5, cuco::reduce::plus{});
    map.find(keys + 4, keys + 5, result.begin());
    CHECK(static_cast<int>(result.front()) == 35);
    CHECK(map.size() == 4);

    CHECK(set.insert(keys + 5, keys + 6) == 1);
    map.insert_or_assign(pairs + 5, pairs + 6);
    map.find(keys + 5, keys + 6, result.begin());
    CHECK(static_cast<int>(result.front()) == 6);
    CHECK(set.size() == 5);
    CHECK(map.size() == 5);
  };
  check(cuda::std::integral_constant<int, 1>{});
  check(cuda::std::integral_constant<int, 4>{});
}

TEST_CASE("Experimental dynamic map preserves keys and values across growth and updates")
{
  using pair_type = cuco::pair<int, int>;
  using extent_type = cuco::extent<std::size_t>;
  cuco::experimental::dynamic_map<int, int> map{
    extent_type{32}, cuco::empty_key<int>{-1}, cuco::empty_value<int>{-1}, cuco::erased_key<int>{-2}};
  auto keys = device_values({0, 31, 1023, 2047, 3000});
  thrust::device_vector<std::uint8_t> present(keys.size(), 77);
  map.contains(keys.begin(), keys.end(), present.begin());
  thrust::host_vector<std::uint8_t> empty = present;
  CHECK(std::all_of(empty.begin(), empty.end(), [](auto value) { return value == 0; }));
  auto const capacity = map.capacity();

  thrust::host_vector<pair_type> host(2048);
  for (std::size_t i = 0; i < host.size(); ++i) {
    host[i] = pair_type{static_cast<int>(i), static_cast<int>(i + 5)};
  }
  thrust::device_vector<pair_type> input = host;
  map.insert(input.begin(), input.begin() + 32);
  map.insert(input.begin() + 32, input.end());
  CHECK(map.capacity() > capacity);
  REQUIRE(map.size() == host.size());
  map.insert(input.begin(), input.begin() + 32);
  CHECK(map.size() == host.size());

  auto update = device_values({pair_type{31, 99}});
  map.insert_or_assign(update.begin(), update.end());
  map.erase_async(keys.begin() + 2, keys.begin() + 3);
  thrust::device_vector<int> values(keys.size());
  map.find_async(keys.begin(), keys.end(), values.begin());
  map.contains(keys.begin(), keys.end(), present.begin());
  thrust::host_vector<int> actual = values;
  CHECK((std::vector<int>(actual.begin(), actual.end()) == std::vector<int>{5, 99, -1, 2052, -1}));
  CHECK(map.size() == host.size() - 1);
  thrust::device_vector<int> all_keys(host.size()), all_values(host.size());
  auto const ends = map.retrieve_all(all_keys.begin(), all_values.begin());
  CHECK(ends.first - all_keys.begin() == host.size() - 1);
}

TEST_CASE("Experimental dynamic map supports fused inserts through growth and deletion")
{
  using pair = cuco::pair<int, int>;
  cuco::experimental::dynamic_map<int, int> map{
    4, cuco::empty_key<int>{-1}, cuco::empty_value<int>{-1}, cuco::erased_key<int>{-2}};
  auto initial = device_values({pair{1, 10}, pair{2, 20}});
  map.insert(initial.begin(), initial.end());
  auto const initial_capacity = map.capacity();
  auto mixed = device_values({pair{1, 900}, pair{3, 30}, pair{4, 40}, pair{5, 50}});
  thrust::device_vector<int> found(mixed.size());
  thrust::device_vector<bool> inserted(mixed.size());
  map.insert_and_find(mixed.begin(), mixed.end(), found.begin(), inserted.begin());
  CHECK(map.capacity() > initial_capacity);
  CHECK(map.size() == 5);
  thrust::host_vector<int> mapped = found;
  thrust::host_vector<bool> status = inserted;
  CHECK((std::vector<int>(mapped.begin(), mapped.end()) == std::vector<int>{10, 30, 40, 50}));
  CHECK((std::vector<bool>(status.begin(), status.end()) == std::vector<bool>{false, true, true, true}));

  auto updates = device_values({pair{1, 7}, pair{6, 60}});
  map.insert_or_apply(updates.begin(), updates.end(), cuco::reduce::plus{});
  auto queries = device_values({1, 2, 3, 6});
  map.erase_async(queries.begin() + 1, queries.begin() + 2);
  map.insert_or_assign(initial.begin() + 1, initial.end());
  map.find(queries.begin(), queries.end(), found.begin());
  mapped = found;
  CHECK((std::vector<int>(mapped.begin(), mapped.end()) == std::vector<int>{17, 20, 30, 60}));
  CHECK(map.size() == 6);
}

TEST_CASE("Experimental dynamic map postpones tombstone rebuilds without hiding keys")
{
  using pair = cuco::pair<int, int>;
  using allocator = counting_allocator<cuda::std::byte>;
  using map_type = cuco::experimental::dynamic_map<
    int, int, cuco::extent<std::size_t>, cuda::thread_scope_device, cuda::std::equal_to<int>,
    cuco::linear_probing<4, same_bucket>, allocator, cuco::storage<2>>;
  std::size_t allocations = 0;
  map_type map{32, cuco::empty_key<int>{-1}, cuco::empty_value<int>{-1},
               cuco::erased_key<int>{-2}, {}, {}, {}, {}, allocator{&allocations}};
  auto const capacity = map.capacity();
  auto initial = device_values({pair{1, 11}, pair{2, 22}, pair{3, 33}});
  for (auto i = initial.begin(); i != initial.end(); ++i) { map.insert(i, i + 1); }

  auto erased = device_values({1});
  map.erase(erased.begin(), erased.end());
  auto const before = allocations;
  auto assign = device_values({pair{3, 77}});
  auto apply = device_values({pair{2, 4}, pair{5, 50}});
  auto fused = device_values({pair{3, 130}, pair{1, 100}});
  thrust::device_vector<int> values(4);
  thrust::device_vector<bool> inserted(2);
  map.insert_or_assign(assign.begin(), assign.end());
  map.insert_or_apply(apply.begin(), apply.end(), cuco::reduce::plus{});
  map.insert_and_find(fused.begin(), fused.end(), values.begin(), inserted.begin());
  CHECK(allocations == before);
  thrust::host_vector<int> found = values;
  thrust::host_vector<bool> flags = inserted;
  CHECK(found[0] == 77);
  CHECK(found[1] == 100);
  CHECK_FALSE(flags[0]);
  CHECK(flags[1]);

  for (int i = 0; i < 32; ++i) {
    map.erase(erased.begin(), erased.end());
    map.insert_or_assign(fused.begin() + 1, fused.end());
  }
  CHECK(allocations > before);
  CHECK(map.capacity() == capacity);
  CHECK(map.size() == 4);
  auto keys = device_values({1, 2, 3, 5});
  map.find(keys.begin(), keys.end(), values.begin());
  found = values;
  CHECK((std::vector<int>(found.begin(), found.end()) == std::vector<int>{100, 26, 77, 50}));
}

TEST_CASE("Legacy dynamic map queries tolerate empty submaps before and after live entries")
{
  auto verify = [](auto zero) {
    using key_type = decltype(zero);
    using pair = cuco::pair<key_type, key_type>;
    constexpr auto initial_slots = 1 << 17;
    constexpr auto first_limit   = initial_slots * 3 / 5;
    constexpr auto count         = initial_slots * 2 / 3;
    cuco::dynamic_map<key_type, key_type> map{
      initial_slots, cuco::empty_key<key_type>{-1}, cuco::empty_value<key_type>{-1},
      cuco::erased_key<key_type>{-2}};
    map.reserve(initial_slots * 5);

    auto keys = thrust::make_counting_iterator(key_type{0});
    auto values = thrust::make_transform_iterator(
      keys, [] __device__(key_type key) { return pair{key, key + 1}; });
    map.insert(values, values + count);
    auto const duplicate_values = device_values({pair{0, -10}, pair{first_limit, -11}});
    map.insert(duplicate_values.begin(), duplicate_values.end());
    REQUIRE(map.get_size() == count);
    map.erase(keys, keys + first_limit);
    REQUIRE(map.get_size() == count - first_limit);

    auto const query = device_values<key_type>({0, first_limit, count - 1, count});
    thrust::device_vector<key_type> result(query.size());
    map.find(query.begin(), query.end(), result.begin());
    thrust::host_vector<key_type> host_result = result;
    CHECK((std::vector<key_type>(host_result.begin(), host_result.end()) ==
           std::vector<key_type>{-1, first_limit + 1, count, -1}));

    thrust::device_vector<key_type> gathered_keys(count - first_limit);
    thrust::device_vector<key_type> gathered_values(count - first_limit);
    auto const ends = map.retrieve_all(gathered_keys.begin(), gathered_values.begin());
    REQUIRE(ends.first == gathered_keys.end());
    REQUIRE(ends.second == gathered_values.end());
    thrust::host_vector<key_type> host_keys = gathered_keys;
    thrust::host_vector<key_type> host_values = gathered_values;
    std::sort(host_keys.begin(), host_keys.end());
    std::sort(host_values.begin(), host_values.end());
    CHECK(std::equal(host_keys.begin(), host_keys.end(), keys + first_limit));
    CHECK(std::equal(host_values.begin(), host_values.end(), keys + first_limit + 1));

    map.erase(keys + first_limit, keys + count);
    REQUIRE(map.get_size() == 0);
    thrust::device_vector<bool> found(query.size(), true);
    map.contains(query.begin(), query.end(), found.begin());
    thrust::host_vector<bool> host_found = found;
    CHECK(std::none_of(host_found.begin(), host_found.end(), [](bool x) { return x; }));
  };
  verify(std::int32_t{0});
  verify(std::int64_t{0});
}

#if defined(CUCO_GFX938_DYNAMIC_MAP) && CUCO_GFX938_DYNAMIC_MAP
TEST_CASE("Legacy dynamic map writes every lookup in an odd-sized batch")
{
  using pair = cuco::pair<std::int32_t, std::int32_t>;
  constexpr auto count = (1 << 22) + 1;
  constexpr auto missing = -11;
  constexpr auto guard = -41;
  cuco::dynamic_map<std::int32_t, std::int32_t> map{
    6u << 20, cuco::empty_key<std::int32_t>{-1}, cuco::empty_value<std::int32_t>{missing},
    cuco::erased_key<std::int32_t>{-2}};
  auto const input = device_values({pair{17, 173}, pair{81, 817}});
  map.insert(input.begin(), input.end());
  auto const indices = thrust::make_counting_iterator(0);
  auto keys = thrust::make_transform_iterator(indices, [] __device__(int i) {
    if (i == count - 1) { return 81; }
    return i % 4 == 0 ? 17 : (i % 4 == 1 ? 111 : (i % 4 == 2 ? -1 : -2));
  });
  thrust::device_vector<std::int32_t> values(count + 2, guard);
  map.find(keys, keys + count, values.begin() + 1);

  thrust::host_vector<std::int32_t> host = values;
  CHECK(host.front() == guard);
  CHECK(host.back() == guard);
  CHECK(host[count] == 817);
  std::size_t mismatches = 0;
  for (int i = 0; i + 1 < count; ++i) {
    mismatches += host[i + 1] != (i % 4 == 0 ? 173 : missing);
  }
  CHECK(mismatches == 0);
}

TEST_CASE("Legacy dynamic map erases an odd batch across two large submaps")
{
  using key_type = std::int32_t;
  using pair = cuco::pair<key_type, key_type>;
  constexpr auto slots = 12u << 20;
  constexpr auto count = (1 << 23) + 3;
  constexpr auto base = key_type{-20'000'000};
  constexpr auto first_erased = base + (1 << 22) - 16;
  constexpr auto erased_count = (count + 1) / 2;
  constexpr auto last_erased = first_erased + erased_count - 1;
  constexpr auto miss = key_type{-71};
  auto const hash = cuco::default_hash_function<key_type>{239};
  cuco::dynamic_map<key_type, key_type> map{
    slots, cuco::empty_key<key_type>{-1}, cuco::empty_value<key_type>{miss},
    cuco::erased_key<key_type>{-2}};
  auto const keys = thrust::make_counting_iterator(base);
  auto const pairs = thrust::make_transform_iterator(
    keys, [] __device__(key_type key) { return pair{key, key + 17}; });
  map.insert(pairs, pairs + count, hash);
  REQUIRE(map.get_size() == count);
  auto const capacity = map.get_capacity();
  auto const repeated = thrust::make_constant_iterator(first_erased);
  map.erase(repeated, repeated + count, hash);
  CHECK(map.get_size() == count - 1);

  auto const indices = thrust::make_counting_iterator(0);
  auto const requests = thrust::make_transform_iterator(indices, [] __device__(int i) {
    if (i % 2 == 0) { return first_erased + i / 2; }
    if (i % 8 == 1) { return key_type{-1}; }
    if (i % 8 == 3) { return key_type{-2}; }
    if (i % 8 == 5) { return first_erased; }
    return key_type{99};
  });
  map.erase(requests, requests + count, hash);
  CHECK(map.get_size() == count - erased_count);
  CHECK(map.get_capacity() == capacity);

  auto const probes = device_values<key_type>(
    {first_erased - 1, first_erased, last_erased, last_erased + 1, base + count - 1, 99});
  thrust::device_vector<key_type> values(probes.size());
  map.find(probes.begin(), probes.end(), values.begin(), hash);
  thrust::host_vector<key_type> found = values;
  CHECK((std::vector<key_type>(found.begin(), found.end()) ==
         std::vector<key_type>{first_erased + 16, miss, miss, last_erased + 18, base + count + 16, miss}));

  map.erase(requests, requests + count, hash);
  CHECK(map.get_size() == count - erased_count);
}

TEST_CASE("Legacy dynamic map finds an odd batch across two large submaps")
{
  using key_type = std::int32_t;
  using pair = cuco::pair<key_type, key_type>;
  constexpr auto slots = 1u << 24;
  constexpr auto stored = 1 << 24;
  constexpr auto count = 6'000'001;
  constexpr key_type miss = -71;
  constexpr key_type guard = -97;
  auto const hash = cuco::default_hash_function<key_type>{239};
  cuco::dynamic_map<key_type, key_type> map{
    slots, cuco::empty_key<key_type>{-1}, cuco::empty_value<key_type>{miss}};
  auto const keys = thrust::make_counting_iterator(key_type{0});
  auto const pairs = thrust::make_transform_iterator(
    keys, [] __device__(key_type key) { return pair{key, key + 37}; });
  map.insert(pairs, pairs + stored, hash);
  REQUIRE(map.get_size() == stored);

  auto const queries = thrust::make_transform_iterator(keys, [] __device__(key_type i) {
    if (i % 4 == 0) { return stored - 1 - i / 4; }
    if (i % 4 == 1) { return i / 4; }
    if (i % 4 == 2) { return stored + i; }
    return key_type{-1};
  });
  thrust::device_vector<key_type> values(count + 2, guard);
  map.find(queries, queries + count, values.begin() + 1, hash);
  thrust::host_vector<key_type> found = values;
  CHECK(found.front() == guard);
  CHECK(found.back() == guard);
  std::size_t mismatches = 0;
  for (key_type i = 0; i < count; ++i) {
    auto const expected = i % 4 == 0 ? stored + 36 - i / 4 : (i % 4 == 1 ? i / 4 + 37 : miss);
    mismatches += found[i + 1] != expected;
  }
  CHECK(mismatches == 0);
}

TEST_CASE("Experimental dynamic map confirms upsert capacity with an exact count")
{
  using pair = cuco::pair<int, int>;
  cuco::experimental::dynamic_map<int, int> map{
    1u << 21, cuco::empty_key<int>{-1}, cuco::empty_value<int>{-1}};
  auto const original_capacity = map.capacity();
  auto const load_limit = static_cast<int>(original_capacity / 2);
  auto const indices = thrust::make_counting_iterator(0);
  auto initial = thrust::make_transform_iterator(
    indices, [] __device__(int index) { return pair{index, index}; });
  map.insert(initial, initial + load_limit);

  constexpr auto count = 8192;
  auto updates = thrust::make_transform_iterator(
    indices, [] __device__(int index) { return pair{index, index + 1}; });
  map.insert_or_assign(updates, updates + count);
  CHECK(map.capacity() == original_capacity);
  CHECK(map.size() == load_limit);

  auto mixed = thrust::make_transform_iterator(indices, [load_limit] __device__(int index) {
    return pair{index == count - 1 ? load_limit : index, index + 2};
  });
  thrust::device_vector<int> found(count);
  thrust::device_vector<bool> inserted(count);
  map.insert_and_find(mixed, mixed + count, found.begin(), inserted.begin());
  CHECK(map.capacity() > original_capacity);
  CHECK(map.size() == load_limit + 1);
  CHECK(static_cast<int>(found.front()) == 1);
  CHECK(static_cast<int>(found.back()) == count + 1);
  CHECK_FALSE(static_cast<bool>(inserted.front()));
  CHECK(static_cast<bool>(inserted.back()));
}
#endif

TEST_CASE("HyperLogLog bulk add preserves a nondefault hash seed")
{
  using hash_type = cuco::xxhash_64<std::int32_t>;
  using estimator = cuco::hyperloglog<std::int32_t, cuda::thread_scope_device, hash_type>;
  auto const hash = hash_type{0x9d423ba753ull};
  for (auto const kb : {8, 128, 256}) {
    auto const size = cuco::sketch_size_kb{static_cast<double>(kb)};
    estimator scalar{size, hash};
    estimator vectorized{size, hash};
    auto const registers = scalar.sketch().size() / sizeof(int);
    auto const n = kb == 8 ? 1 << 16 : static_cast<int>(registers) * 128;
    auto const keys = thrust::make_counting_iterator(std::int32_t{0});
    thrust::device_vector<std::int32_t> input(n);
    thrust::sequence(input.begin(), input.end());
    scalar.add(keys, keys + n);
    vectorized.add(input.begin(), input.end());

    auto const mask = static_cast<std::uint64_t>(registers - 1);
    std::vector<int> expected(registers);
    for (int key = 0; key < n; ++key) {
      auto const hashed = hash(key);
      auto& rank = expected[hashed & mask];
      rank = std::max(rank, std::countl_zero(hashed | mask) + 1);
    }
    auto check = [&](auto const& sketch) {
      std::vector<int> actual(registers);
      REQUIRE(hipMemcpy(actual.data(), sketch.sketch().data(), sketch.sketch().size(),
                        hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(actual == expected);
    };
    check(scalar);
    check(vectorized);
  }
}

TEST_CASE("HyperLogLog host and device estimates include ranks above 31")
{
  cuco::hyperloglog<std::int32_t> sketch{cuco::sketch_size_kb{8}};
  auto const bytes = sketch.sketch();
  std::vector<int> registers(bytes.size() / sizeof(int), 9);
  std::fill_n(registers.begin(), registers.size() / 2, 41);
  double weight_sum = 0;
  for (auto const rank : registers) { weight_sum += std::ldexp(1.0, -rank); }
  auto const finalize = cuco::hyperloglog_ns::detail::finalizer(std::countr_zero(registers.size()));
  auto const expected = finalize(weight_sum, 0);

  REQUIRE(hipMemcpy(bytes.data(), registers.data(), bytes.size(), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(sketch.estimate() == expected);
  thrust::device_vector<std::size_t> actual(1);
  estimate_hll<<<1, 128>>>(sketch.ref(), actual.data().get());
  REQUIRE(hipDeviceSynchronize() == hipSuccess);
  CHECK(static_cast<std::size_t>(actual.front()) == expected);
}

TEST_CASE("HyperLogLog bulk add converts elements before hashing")
{
  constexpr auto n = 1 << 16;
  auto const size = cuco::sketch_size_kb{8};
  cuco::hyperloglog<std::int64_t> converted{size};
  cuco::hyperloglog<std::int64_t> reference{size};
  thrust::device_vector<std::int32_t> input(2 * n, 0);
  thrust::sequence(input.begin(), input.begin() + n, std::int32_t{-n / 2});
  converted.add(input.begin(), input.begin() + n);
  auto const keys = thrust::make_counting_iterator(std::int64_t{-n / 2});
  reference.add(keys, keys + n);

  auto read_sketch = [](auto const& estimator) {
    auto const bytes = estimator.sketch();
    std::vector<int> values(bytes.size() / sizeof(int));
    REQUIRE(hipMemcpy(values.data(), bytes.data(), bytes.size(), hipMemcpyDeviceToHost) == hipSuccess);
    return values;
  };
  CHECK(read_sketch(converted) == read_sketch(reference));
}

TEST_CASE("HyperLogLog block-local sketches match direct register updates")
{
  using key_type = std::int32_t;
  using hash = cuco::xxhash_64<key_type>;
  using estimator = cuco::hyperloglog<key_type, cuda::thread_scope_device, hash>;
  auto const first = thrust::make_counting_iterator(key_type{-8207});
  for (auto const kb : {8, 128}) {
    CAPTURE(kb);
    auto const last = first + (kb == 8 ? (1 << 18) + 3 : (1 << 22) + 17);
    auto const sketch_size = cuco::sketch_size_kb{static_cast<double>(kb)};
    estimator bulk{sketch_size, hash{239}};
    estimator direct{sketch_size, hash{239}};
    bulk.add(first, last);

    auto ref = direct.ref();
    thrust::for_each(thrust::device, first, last, [ref] __device__(key_type key) mutable {
      ref.add(key);
    });

    auto const compare_sketches = [](auto const& left, auto const& right) {
      auto const begin = thrust::device_pointer_cast(left.data());
      auto const expected = thrust::device_pointer_cast(right.data());
      return thrust::equal(begin, begin + left.size(), expected);
    };
    CHECK(compare_sketches(bulk.sketch(), direct.sketch()));
  }
}

TEST_CASE("GPU Roaring factories build sparse and dense containers and handle empty input")
{
  using key_type = std::uint32_t;
  using bitmap_type = cuco::experimental::roaring_bitmap<key_type>;
  std::vector<key_type> keys{1, 7, 9, 0xffffffffu};
  for (key_type i = 0; i < 5000; ++i) { keys.push_back(65536u + 2u * i); }

  auto const queries = device_values<key_type>({0, 1, 7, 65536, 65537, 75534, 75535, 0xffffffffu});
  auto const expected = std::vector<std::uint8_t>{0, 1, 1, 1, 0, 1, 0, 1};
  thrust::device_vector<std::uint8_t> output(queries.size());
  auto verify = [&](auto const& bitmap) {
    CHECK(bitmap.size() == keys.size() - 1);
    bitmap.contains(queries.begin(), queries.end(), output.begin());
    thrust::host_vector<std::uint8_t> got = output;
    CHECK(std::vector<std::uint8_t>(got.begin(), got.end()) == expected);
  };

  keys.push_back(7);
  thrust::device_vector<key_type> unsorted(keys.begin(), keys.end());
  auto bitmap = bitmap_type::from_indices(unsorted.begin(), unsorted.end());
  verify(bitmap);
  std::vector<cuda::std::byte> bytes(bitmap.size_bytes());
  REQUIRE(hipMemcpy(bytes.data(), bitmap.data(), bytes.size(), hipMemcpyDeviceToHost) == hipSuccess);
  auto roundtrip = bitmap_type::from_serialized(bytes.data());
  verify(roundtrip);

  std::sort(keys.begin(), keys.end());
  thrust::device_vector<key_type> sorted(keys.begin(), keys.end());
  verify(bitmap_type::from_sorted_indices(sorted.begin(), sorted.end()));
  auto const unique = std::unique(keys.begin(), keys.end());
  thrust::device_vector<key_type> sorted_unique(keys.begin(), unique);
  verify(bitmap_type::from_sorted_unique_indices(sorted_unique.begin(), sorted_unique.end()));

  auto no_keys = bitmap_type::from_indices(unsorted.begin(), unsorted.begin());
  CHECK(no_keys.empty());
  CHECK(no_keys.size_bytes() == 8);
  no_keys.contains(queries.begin(), queries.end(), output.begin());
  thrust::host_vector<std::uint8_t> got = output;
  CHECK(std::all_of(got.begin(), got.end(), [](auto value) { return value == 0; }));
}
