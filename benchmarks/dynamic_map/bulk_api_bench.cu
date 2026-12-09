// SPDX-License-Identifier: Apache-2.0

#include <cuco/dynamic_map.cuh>
#include <cuco/experimental/dynamic_map.cuh>

#include <nvbench/nvbench.cuh>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace {
using key_type         = std::int32_t;
using pair_type        = cuco::pair<key_type, key_type>;
using multi_submap     = cuco::dynamic_map<key_type, key_type>;
using single_table     = cuco::experimental::dynamic_map<key_type, key_type>;
constexpr auto missing = key_type{-1};
constexpr auto salt    = key_type{0x5a5a5a};
constexpr auto update  = key_type{1 << 29};

enum class operation { retrieve_all, find, erase, insert_or_assign };

template <class Map>
void run_bulk_api(nvbench::state& state, operation op)
{
  auto const n = state.get_int64("NumInputs");
  if (n <= 0 || n > std::numeric_limits<key_type>::max()) {
    state.skip("NumInputs must be positive and fit in an INT32 key.");
    return;
  }

  auto const upsert    = op == operation::insert_or_assign;
  auto const retrieve  = op == operation::retrieve_all;
  auto const mutating  = upsert || op == operation::erase;
  auto const stride    = std::gcd(n, std::int64_t{17}) == 1 ? 17 : 1;
  auto const ids       = thrust::make_counting_iterator(std::int64_t{0});
  auto const capacity  = cuco::extent<std::size_t>{static_cast<std::size_t>(n)};
  auto const stream0   = cuda::stream_ref{cudaStream_t{nullptr}};
  thrust::device_vector<key_type> keys(n), output(n), all_keys(retrieve ? n : 0);
  thrust::device_vector<pair_type> pairs(n), updated(upsert ? n : 0);
  thrust::transform(thrust::device, ids, ids + n, keys.begin(), [=] __device__(auto i) {
    return static_cast<key_type>((stride * i + 593) % n);
  });
  thrust::transform(
    thrust::device, keys.begin(), keys.end(), pairs.begin(), [] __device__(key_type key) {
      return pair_type{key, key ^ salt};
    });
  if (upsert) {
    thrust::transform(thrust::device, pairs.begin(), pairs.end(), updated.begin(),
                     [] __device__(pair_type pair) {
                       return pair_type{pair.first, pair.second ^ update};
                     });
  }

  auto prepare = [&](cuda::stream_ref stream) {
    Map map{capacity, cuco::empty_key<key_type>{missing}, cuco::empty_value<key_type>{missing},
            cuco::erased_key<key_type>{-2}, {}, {}, {}, {}, {}, stream};
    map.insert(pairs.begin(), pairs.begin() + (upsert ? n / 2 : n), stream);
    return map;
  };
  auto execute = [&](Map& map, cuda::stream_ref stream) {
    switch (op) {
      case operation::retrieve_all: {
        auto const [keys_end, values_end] = map.retrieve_all(all_keys.begin(), output.begin(), stream);
        if (keys_end != all_keys.end() || values_end != output.end()) {
          throw std::runtime_error("Incorrect retrieve_all output size");
        }
        break;
      }
      case operation::find: map.find(keys.begin(), keys.end(), output.begin(), stream); break;
      case operation::erase: map.erase(keys.begin(), keys.end(), stream); break;
      case operation::insert_or_assign: map.insert_or_assign(updated.begin(), updated.end(), stream); break;
    }
  };

  {
    auto checked = prepare(stream0);
    execute(checked, stream0);
    auto const observed = [&] {
      if constexpr (std::is_same_v<Map, single_table>) {
        return checked.size(stream0);
      } else {
        return checked.size();
      }
    }();
    if (observed != static_cast<std::size_t>(op == operation::erase ? 0 : n)) {
      throw std::runtime_error("Incorrect final map size");
    }
    if (retrieve) {
      thrust::sort_by_key(thrust::device, all_keys.begin(), all_keys.end(), output.begin());
      auto const zip = thrust::make_zip_iterator(thrust::make_tuple(ids, all_keys.begin(), output.begin()));
      if (thrust::count_if(thrust::device, zip, zip + n, [] __device__(auto row) {
            auto const key = thrust::get<1>(row);
            return key != thrust::get<0>(row) || thrust::get<2>(row) != (key ^ salt);
          }) != 0) {
        throw std::runtime_error("retrieve_all returned incorrect keys or payloads");
      }
    } else {
      if (mutating) { checked.find(keys.begin(), keys.end(), output.begin(), stream0); }
      auto const zip = thrust::make_zip_iterator(thrust::make_tuple(keys.begin(), output.begin()));
      if (thrust::count_if(thrust::device, zip, zip + n, [=] __device__(auto row) {
            auto const expected = op == operation::erase
                                    ? missing
                                    : (thrust::get<0>(row) ^ salt ^ (upsert ? update : 0));
            return thrust::get<1>(row) != expected;
          }) != 0) {
        throw std::runtime_error("Incorrect bulk operation payload");
      }
      state.add_summary("FinalCapacity").set_int64("value", checked.capacity());
    }
    state.add_summary("ValidatedKeys").set_int64("value", n);
  }

  state.add_element_count(n);
  if (mutating) {
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](auto& launch, auto& timer) {
      auto const stream = cuda::stream_ref{launch.get_stream()};
      auto map          = prepare(stream);
      timer.start();
      execute(map, stream);
      timer.stop();
    });
  } else {
    auto map = prepare(stream0);
    state.exec(nvbench::exec_tag::sync, [&](auto& launch) {
      execute(map, cuda::stream_ref{launch.get_stream()});
    });
  }
}

void dynamic_map_retrieve_all_comparable(nvbench::state& state)
{
  run_bulk_api<multi_submap>(state, operation::retrieve_all);
}

void dynamic_map_api_experimental(nvbench::state& state)
{
  auto const op = state.get_string("Operation");
  if (op == "retrieve_all") { run_bulk_api<single_table>(state, operation::retrieve_all); }
  else if (op == "find") { run_bulk_api<single_table>(state, operation::find); }
  else if (op == "erase") { run_bulk_api<single_table>(state, operation::erase); }
  else if (op == "insert_or_assign") {
    run_bulk_api<single_table>(state, operation::insert_or_assign);
  } else {
    state.skip("Unknown dynamic_map operation.");
  }
}
}  // namespace

NVBENCH_BENCH(dynamic_map_retrieve_all_comparable).add_int64_axis("NumInputs", {50'000'000});
NVBENCH_BENCH(dynamic_map_api_experimental)
  .add_int64_axis("NumInputs", {50'000'000})
  .add_string_axis("Operation", {"retrieve_all", "find", "erase", "insert_or_assign"});
