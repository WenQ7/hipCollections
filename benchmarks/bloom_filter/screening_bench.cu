/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuco/bloom_filter.cuh>

#include <nvbench/nvbench.cuh>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#include <cstdint>
#include <stdexcept>

namespace {

using key_type = std::int64_t;
using word_type = std::uint32_t;
using policy_type = cuco::default_filter_policy<cuco::xxhash_64<key_type>, word_type, 8>;
using filter_type =
  cuco::bloom_filter<key_type, cuco::extent<std::uint32_t>, cuda::thread_scope_device, policy_type>;

constexpr auto bits_per_inserted_key = 16;
constexpr auto num_queries = std::uint32_t{1} << 25;
constexpr auto bytes_per_block = sizeof(word_type) * filter_type::words_per_block;

__host__ __device__ key_type make_key(std::uint64_t i)
{
  // The odd multiplier gives a bijection on the low 63 bits. Disjoint input ranges remain disjoint.
  return static_cast<key_type>((i * 6364136223846793005ULL + 1442695040888963407ULL) &
                               0x7fff'ffff'ffff'ffffULL);
}

struct query_workload {
  std::uint32_t inserted;
  std::uint32_t present;

  __device__ bool is_present(std::uint32_t i) const { return shuffled_index(i) < present; }

  __device__ key_type operator()(std::uint32_t i) const
  {
    auto const index = shuffled_index(i);
    if (index < present) { return make_key(std::uint64_t{index} * inserted / present); }
    return make_key(std::uint64_t{inserted} + index - present);
  }

 private:
  __device__ static std::uint32_t shuffled_index(std::uint32_t i)
  {
    // Mix hits and misses throughout the batch while retaining exactly the configured hit count.
    return (i * 2654435761U) & (num_queries - 1);
  }
};

std::uint32_t filter_blocks(nvbench::state& state)
{
  auto const bytes = state.get_int64("FilterSizeMB") * (1 << 20);
  return static_cast<std::uint32_t>(bytes / bytes_per_block);
}

std::uint32_t inserted_keys(std::uint32_t blocks)
{
  return blocks * (bytes_per_block * 8 / bits_per_inserted_key);
}

void fill_build_keys(thrust::device_vector<key_type>& keys)
{
  auto const first = thrust::make_counting_iterator(std::uint64_t{0});
  thrust::transform(thrust::device, first, first + keys.size(), keys.begin(),
                    [] __device__(std::uint64_t i) { return make_key(i); });
}

void add_count(nvbench::state& state, char const* name, std::int64_t count)
{
  state.add_summary(name).set_int64("value", count);
}

void bloom_filter_build_empty(nvbench::state& state)
{
  auto const blocks = filter_blocks(state);
  auto const n = inserted_keys(blocks);
  thrust::device_vector<key_type> inputs(n);
  fill_build_keys(inputs);
  filter_type filter{blocks};
  thrust::device_vector<bool> found(n);

  state.add_element_count(n);
  state.add_global_memory_reads<key_type>(n, "Keys");
  add_count(state, "InsertedKeys", n);
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    auto const stream = cuda::stream_ref{launch.get_stream()};
    filter.clear_async(stream);
    timer.start();
    filter.add_async(inputs.begin(), inputs.end(), stream);
    timer.stop();
  });

  filter.contains(inputs.begin(), inputs.end(), found.begin());
  auto const missing = thrust::count(found.begin(), found.end(), false);
  add_count(state, "FalseNegatives", missing);
  if (missing != 0) { throw std::runtime_error("Bloom build lost inserted keys"); }
}

void bloom_filter_screen(nvbench::state& state)
{
  auto const blocks = filter_blocks(state);
  auto const n = inserted_keys(blocks);
  auto const hit_pct = state.get_int64("PresentQueryPercent");
  auto const present = static_cast<std::uint32_t>(std::uint64_t{num_queries} * hit_pct / 100);
  query_workload workload{n, present};
  filter_type filter{blocks};
  {
    thrust::device_vector<key_type> inputs(n);
    fill_build_keys(inputs);
    filter.add(inputs.begin(), inputs.end());
  }
  thrust::device_vector<key_type> queries(num_queries);
  auto const ids = thrust::make_counting_iterator(std::uint32_t{0});
  thrust::transform(thrust::device, ids, ids + num_queries, queries.begin(), workload);
  thrust::device_vector<bool> found(num_queries);

  state.add_element_count(num_queries);
  state.add_global_memory_reads<key_type>(num_queries, "QueryKeys");
  state.add_global_memory_writes<bool>(num_queries, "Membership");
  add_count(state, "InsertedKeys", n);
  add_count(state, "PresentQueries", present);
  add_count(state, "AbsentQueries", num_queries - present);
  state.exec([&](nvbench::launch& launch) {
    filter.contains_async(queries.begin(), queries.end(), found.begin(), {launch.get_stream()});
  });

  // Measure membership against the known sets outside every GPU timing window.
  auto const results = thrust::make_zip_iterator(thrust::make_tuple(ids, found.begin()));
  auto const false_positives = thrust::count_if(
    thrust::device, results, results + num_queries, [workload] __device__(auto row) {
      return !workload.is_present(thrust::get<0>(row)) && thrust::get<1>(row);
    });
  auto const false_negatives = thrust::count_if(
    thrust::device, results, results + num_queries, [workload] __device__(auto row) {
      return workload.is_present(thrust::get<0>(row)) && !thrust::get<1>(row);
    });
  add_count(state, "FalsePositives", false_positives);
  add_count(state, "FalseNegatives", false_negatives);
  state.add_summary("MeasuredFalsePositiveRate")
    .set_float64("value", static_cast<double>(false_positives) / (num_queries - present));
  if (false_negatives != 0) { throw std::runtime_error("Bloom query lost inserted keys"); }
}

}  // namespace

NVBENCH_BENCH(bloom_filter_build_empty)
  .set_name("bloom_filter_build_empty")
  .add_int64_axis("FilterSizeMB", {32});

NVBENCH_BENCH(bloom_filter_screen)
  .set_name("bloom_filter_screen")
  .add_int64_axis("FilterSizeMB", {32, 128})
  .add_int64_axis("PresentQueryPercent", {0, 50});
