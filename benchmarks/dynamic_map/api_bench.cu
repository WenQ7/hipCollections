/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuco/dynamic_map.cuh>
#include <cuco/utility/reduction_functors.cuh>

#include <nvbench/nvbench.cuh>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using key_type = std::int32_t;
using pair_type = cuco::pair<key_type, key_type>;
using legacy_map = cuco::dynamic_map<key_type, key_type>;
using experimental_map = cuco::experimental::dynamic_map<key_type, key_type>;
constexpr auto missing = key_type{-1};
constexpr auto update_bit = key_type{1 << 29};
constexpr std::int64_t batch = 1'000'000;

template <class Map>
constexpr bool legacy = std::is_same_v<Map, legacy_map>;

enum class operation { insert, find, contains, erase, retrieve_all,
                       insert_or_assign, insert_and_find, insert_or_apply };

operation select_operation(std::string const& name)
{
  if (name == "insert") { return operation::insert; }
  if (name == "find") { return operation::find; }
  if (name == "contains") { return operation::contains; }
  if (name == "erase") { return operation::erase; }
  if (name == "retrieve_all") { return operation::retrieve_all; }
  if (name == "insert_or_assign") { return operation::insert_or_assign; }
  if (name == "insert_and_find") { return operation::insert_and_find; }
  if (name == "insert_or_apply") { return operation::insert_or_apply; }
  throw std::invalid_argument("unknown dynamic_map benchmark operation");
}

template <class Map>
std::unique_ptr<Map> make_map(std::size_t capacity, cuda::stream_ref stream);

// The ordinary and experimental interfaces differ in how they take a stream.
template <>
std::unique_ptr<legacy_map> make_map<legacy_map>(std::size_t capacity, cuda::stream_ref stream)
{
  return std::make_unique<legacy_map>(capacity, cuco::empty_key<key_type>{missing},
                                      cuco::empty_value<key_type>{missing},
                                      cuco::erased_key<key_type>{-2},
                                      cuco::cuda_allocator<char>{}, stream.get());
}

template <>
std::unique_ptr<experimental_map> make_map<experimental_map>(std::size_t capacity,
                                                            cuda::stream_ref stream)
{
  return std::make_unique<experimental_map>(
    capacity, cuco::empty_key<key_type>{missing}, cuco::empty_value<key_type>{missing},
    cuco::erased_key<key_type>{-2}, cuda::std::equal_to<key_type>{},
    cuco::linear_probing<4, cuco::default_hash_function<key_type>>{},
    cuco::cuda_thread_scope<cuda::thread_scope_device>{}, cuco::storage<1>{},
    cuco::cuda_allocator<pair_type>{}, stream);
}

template <class Map>
std::size_t map_size(Map const& map, cuda::stream_ref stream)
{
  if constexpr (legacy<Map>) { return map.get_size(); }
  else { return map.size(stream); }
}

template <class Map>
std::size_t capacity(Map const& map)
{
  if constexpr (legacy<Map>) { return map.get_capacity(); }
  else { return map.capacity(); }
}

template <class Map, class It>
void insert(Map& map, It first, It last, cuda::stream_ref stream)
{
  if constexpr (legacy<Map>) { map.insert(first, last, {}, {}, stream.get()); }
  else { map.insert(first, last, stream); }
}

template <class Map, class It, class Out>
void find(Map& map, It first, It last, Out out, cuda::stream_ref stream)
{
  if constexpr (legacy<Map>) { map.find(first, last, out, {}, {}, stream.get()); }
  else { map.find(first, last, out, stream); }
}

template <class Map, class It, class Out>
void contains(Map& map, It first, It last, Out out, cuda::stream_ref stream)
{
  if constexpr (legacy<Map>) { map.contains(first, last, out, {}, {}, stream.get()); }
  else { map.contains(first, last, out, stream); }
}

template <class Map, class It>
void erase(Map& map, It first, It last, cuda::stream_ref stream)
{
  if constexpr (legacy<Map>) { map.erase(first, last, {}, {}, stream.get()); }
  else { map.erase(first, last, stream); }
}

template <class Map, class KeyOut, class ValOut>
auto retrieve_all(Map& map, KeyOut keys, ValOut values, cuda::stream_ref stream)
{
  if constexpr (legacy<Map>) { return map.retrieve_all(keys, values, stream.get()); }
  else { return map.retrieve_all(keys, values, stream); }
}

void require(bool condition, char const* message)
{
  if (!condition) { throw std::runtime_error(message); }
}

template <class Map>
void dynamic_map_api(nvbench::state& state, nvbench::type_list<Map>)
{
  auto const n = state.get_int64("NumInputs");
  auto const op = select_operation(state.get_string("Operation"));
  auto const upsert = op == operation::insert_or_assign || op == operation::insert_and_find ||
                      op == operation::insert_or_apply;
  if constexpr (legacy<Map>) {
    if (upsert) { state.skip("This API is experimental"); return; }
  }

  thrust::device_vector<key_type> keys(n);
  thrust::device_vector<pair_type> pairs(n);
  thrust::device_vector<pair_type> updated;
  thrust::device_vector<key_type> out(n);
  thrust::device_vector<key_type> all_keys;
  thrust::device_vector<bool> flags;
  auto const ids = thrust::make_counting_iterator(std::int64_t{0});
  thrust::transform(thrust::device, ids, ids + n, keys.begin(), [n] __device__(auto i) {
    // 17 is relatively prime to the configured key count.
    return static_cast<key_type>((17 * i + 593) % n);
  });
  thrust::transform(thrust::device, keys.begin(), keys.end(), pairs.begin(), [] __device__(key_type k) {
    return pair_type{k, k ^ 0x5a5a5a};
  });

  if (upsert) {
    updated.resize(n);
    thrust::transform(thrust::device, pairs.begin(), pairs.end(), updated.begin(), [] __device__(auto p) {
      return pair_type{p.first, p.second ^ update_bit};
    });
  }
  if (op == operation::retrieve_all) { all_keys.resize(n); }
  if (op == operation::contains || op == operation::insert_and_find) { flags.resize(n); }

  auto prepare = [&](cuda::stream_ref stream) {
    auto map = make_map<Map>(n, stream);
    if (upsert) {
      insert(*map, pairs.begin(), pairs.begin() + n / 2, stream);
    } else if (op != operation::insert) {
      insert(*map, pairs.begin(), pairs.end(), stream);
    }
    return map;
  };
  auto execute = [&](Map& map, cuda::stream_ref stream) -> std::size_t {
    switch (op) {
      case operation::insert:
        for (std::int64_t i = 0; i < n; i += batch) {
          insert(map, pairs.begin() + i, pairs.begin() + std::min(i + batch, n), stream);
        }
        return 0;
      case operation::find:
        find(map, keys.begin(), keys.end(), out.begin(), stream);
        return 0;
      case operation::contains:
        contains(map, keys.begin(), keys.end(), flags.begin(), stream);
        return 0;
      case operation::erase:
        erase(map, keys.begin(), keys.end(), stream);
        return 0;
      case operation::retrieve_all: {
        auto const ends = retrieve_all(map, all_keys.begin(), out.begin(), stream);
        require(ends.first - all_keys.begin() == ends.second - out.begin(),
                "retrieve_all returned different key and value counts");
        return static_cast<std::size_t>(ends.first - all_keys.begin());
      }
      case operation::insert_or_assign:
        if constexpr (!legacy<Map>) { map.insert_or_assign(updated.begin(), updated.end(), stream); }
        return 0;
      case operation::insert_and_find:
        if constexpr (!legacy<Map>) {
          map.insert_and_find(updated.begin(), updated.end(), out.begin(), flags.begin(), stream);
        }
        return 0;
      case operation::insert_or_apply:
        if constexpr (!legacy<Map>) {
          map.insert_or_apply(updated.begin(), updated.end(), cuco::reduce::plus{}, stream);
        }
        return 0;
    }
    return 0;
  };
  auto verify_lookup = [&] {
    auto const zipped = thrust::make_zip_iterator(thrust::make_tuple(ids, keys.begin(), out.begin()));
    auto const errors = thrust::count_if(thrust::device, zipped, zipped + n,
                                       [op, n] __device__(auto p) {
      auto const value = thrust::get<1>(p) ^ 0x5a5a5a;
      auto const updated_value = value ^ update_bit;
      bool const already_present = thrust::get<0>(p) < n / 2;
      auto expected = value;
      if (op == operation::erase) { expected = missing; }
      if (op == operation::insert_or_assign ||
          (op == operation::insert_and_find && !already_present)) {
        expected = updated_value;
      }
      if (op == operation::insert_or_apply) {
        expected = already_present ? value + updated_value : updated_value;
      }
      return thrust::get<2>(p) != expected;
    });
    require(errors == 0, "dynamic_map returned an unexpected value");
  };
  {
    // A separate full-size run validates content before any timed samples are collected.
    cuda::stream_ref stream{};
    auto checked = prepare(stream);
    auto const written = execute(*checked, stream);
    auto const observed = map_size(*checked, stream);
    require(observed == static_cast<std::size_t>(op == operation::erase ? 0 : n), "incorrect map size");
    if (op == operation::retrieve_all) {
      require(written == static_cast<std::size_t>(n), "incorrect retrieve_all output count");
      thrust::sort_by_key(thrust::device, all_keys.begin(), all_keys.end(), out.begin());
      auto const zip = thrust::make_zip_iterator(thrust::make_tuple(ids, all_keys.begin(), out.begin()));
      auto const errors = thrust::count_if(thrust::device, zip, zip + n, [] __device__(auto p) {
        return thrust::get<0>(p) != thrust::get<1>(p) ||
               thrust::get<2>(p) != (thrust::get<1>(p) ^ 0x5a5a5a);
      });
      require(errors == 0, "retrieve_all lost or duplicated a key or changed a value");
    } else if (op == operation::contains) {
      require(thrust::count(thrust::device, flags.begin(), flags.end(), true) == n,
              "contains missed inserted keys");
    } else {
      if (op == operation::insert_and_find) {
        auto const status = thrust::make_zip_iterator(thrust::make_tuple(ids, flags.begin()));
        auto const errors = thrust::count_if(thrust::device, status, status + n, [n] __device__(auto p) {
          return static_cast<bool>(thrust::get<1>(p)) != (thrust::get<0>(p) >= n / 2);
        });
        require(errors == 0, "incorrect insert_and_find insertion status");
        verify_lookup();
      }
      if (op != operation::find) { find(*checked, keys.begin(), keys.end(), out.begin(), stream); }
      verify_lookup();
    }
    state.add_summary("FinalCapacity").set_int64("value", capacity(*checked));
    state.add_summary("ValidatedKeys").set_int64("value", n);
  }

  state.add_element_count(n);
  auto const mutating = op == operation::insert || op == operation::erase || upsert;
  if (mutating) {
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](auto& launch, auto& timer) {
      auto const stream = cuda::stream_ref{launch.get_stream()};
      auto map = prepare(stream);
      timer.start();
      execute(*map, stream);
      timer.stop();
    });
  } else {
    auto map = prepare({});
    state.exec(nvbench::exec_tag::sync, [&](auto& launch) {
      execute(*map, {launch.get_stream()});
    });
  }
}

}  // namespace

NVBENCH_BENCH_TYPES(dynamic_map_api, NVBENCH_TYPE_AXES(nvbench::type_list<legacy_map>))
  .set_name("dynamic_map_api_legacy")
  .set_type_axes_names({"Map"})
  .add_int64_axis("NumInputs", {50'000'000})
  .add_string_axis("Operation", {"insert", "find", "contains", "erase", "retrieve_all"});

NVBENCH_BENCH_TYPES(dynamic_map_api, NVBENCH_TYPE_AXES(nvbench::type_list<experimental_map>))
  .set_name("dynamic_map_api_experimental")
  .set_type_axes_names({"Map"})
  .add_int64_axis("NumInputs", {50'000'000})
  .add_string_axis("Operation",
                   {"insert", "find", "contains", "erase", "retrieve_all", "insert_or_assign",
                    "insert_and_find", "insert_or_apply"});
