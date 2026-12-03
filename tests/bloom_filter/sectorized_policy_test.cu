// SPDX-License-Identifier: Apache-2.0

#include <cuco/bloom_filter.cuh>

#include <thrust/iterator/constant_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>

namespace {

using key_type = std::uint64_t;

struct hash64 {
  __host__ __device__ std::uint64_t operator()(key_type key) const
  {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
  }
};

enum class filter_path { bulk, conditional, device_ref };

template <class Ref>
__global__ void add_with_four_threads(Ref ref, key_type const* keys, std::size_t count)
{
  namespace cg = cooperative_groups;
  auto const tile = cg::tiled_partition<4>(cg::this_thread_block());
  auto const i    = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
  if (i < count) { ref.add(tile, keys[i]); }
}

template <class Ref>
__global__ void contains_with_two_threads(Ref ref,
                                          key_type const* keys,
                                          std::size_t count,
                                          std::uint8_t* output)
{
  namespace cg = cooperative_groups;
  auto const tile = cg::tiled_partition<2>(cg::this_thread_block());
  auto const i    = (blockIdx.x * blockDim.x + threadIdx.x) / 2;
  if (i < count) {
    auto const found = ref.contains(tile, keys[i]);
    if (tile.thread_rank() == 0) { output[i] = found; }
  }
}

template <class T>
std::uint64_t fingerprint(thrust::host_vector<T> const& data)
{
  std::uint64_t hash = 14695981039346656037ULL;
  for (auto value : data) {
    for (std::size_t i = 0; i < sizeof(T); ++i) {
      hash ^= static_cast<std::uint8_t>(static_cast<std::uint64_t>(value) >> (8 * i));
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

template <class Policy, filter_path Path = filter_path::bulk>
void check_filter(bool duplicates, std::uint64_t expected_bitmap, std::uint64_t expected_matches)
{
  using filter_type =
    cuco::bloom_filter<key_type, cuco::extent<std::size_t>, cuda::thread_scope_device, Policy>;

  constexpr std::size_t key_count = 4099;
  constexpr std::size_t block_count = 257;
  thrust::host_vector<key_type> keys(key_count * 2);
  for (std::size_t i = 0; i < key_count; ++i) {
    keys[i]             = 1023 * (duplicates ? i % 149 : i);
    keys[i + key_count] = 0x4000000000000000ULL + 17 * i;
  }
  thrust::device_vector<key_type> device_keys = keys;
  thrust::device_vector<std::uint8_t> device_matches(keys.size());

  filter_type filter{cuco::extent<std::size_t>{block_count}};
  if constexpr (Path == filter_path::conditional) {
    auto const always_true = thrust::constant_iterator<bool>{true};
    filter.add_if(
      device_keys.begin(), device_keys.begin() + key_count, always_true, cuda::std::identity{});
    filter.contains_if(device_keys.begin(),
                       device_keys.end(),
                       always_true,
                       cuda::std::identity{},
                       device_matches.begin());
  } else if constexpr (Path == filter_path::device_ref) {
    constexpr unsigned int threads = 128;
    auto const* input              = thrust::raw_pointer_cast(device_keys.data());
    auto* output                   = thrust::raw_pointer_cast(device_matches.data());
    auto const add_blocks          = (key_count * 4 + threads - 1) / threads;
    auto const contains_blocks     = (keys.size() * 2 + threads - 1) / threads;
    add_with_four_threads<<<add_blocks, threads>>>(filter.ref(), input, key_count);
    contains_with_two_threads<<<contains_blocks, threads>>>(filter.ref(), input, keys.size(), output);
    REQUIRE(hipDeviceSynchronize() == hipSuccess);
  } else {
    filter.add(device_keys.begin(), device_keys.begin() + key_count);
    filter.contains(device_keys.begin(), device_keys.end(), device_matches.begin());
  }

  thrust::host_vector<std::uint8_t> matches = device_matches;
  auto const first = thrust::device_pointer_cast(filter.data());
  thrust::host_vector<typename filter_type::word_type> bitmap(
    first, first + block_count * Policy::words_per_block);
  for (std::size_t i = 0; i < key_count; ++i) { REQUIRE(matches[i] != 0); }
  REQUIRE(fingerprint(bitmap) == expected_bitmap);
  REQUIRE(fingerprint(matches) == expected_matches);
}

}  // namespace

TEST_CASE("Sectorized Bloom filter matches the upstream bitmap and query results", "[bloom]")
{
  using cuco::experimental::sectorized_bloom_filter_policy;
  using baseline = sectorized_bloom_filter_policy<key_type, hash64, 4, 8, 8>;
  using fast     = sectorized_bloom_filter_policy<key_type, hash64, 4, 8, 8, true>;
  using small    = sectorized_bloom_filter_policy<key_type, hash64, 4, 4, 8, true>;
  using early    = sectorized_bloom_filter_policy<key_type, hash64, 4, 8, 12, false, false, true>;
  using combined = sectorized_bloom_filter_policy<key_type, hash64, 8, 4, 16, true, true, true>;

  // Reference signatures from cuCollections 9f69f1f on H200.
  check_filter<baseline>(false, 0xf2196455e3bac680ULL, 0x1ec06429d12a24bfULL);
  check_filter<fast>(false, 0x69548d9d395ec70cULL, 0xcb3bf57be44955dcULL);
  check_filter<small>(false, 0x39ea69aefea21060ULL, 0x1fc5af7c29e6d6a8ULL);
  check_filter<early>(false, 0x5003816ae3b530d4ULL, 0xe9f951483160eaa6ULL);
  check_filter<combined>(false, 0x4d2d322602df9c07ULL, 0x08f6ddf75dd5baceULL);
  check_filter<combined>(true, 0xe94762afd50f0c3cULL, 0x53afa095d267a8d6ULL);
}

TEST_CASE("Sectorized Bloom insert and lookup use independent layouts", "[bloom]")
{
  using cuco::experimental::sectorized_bloom_filter_policy;
  using cuco::experimental::sectorized_bloom_layout;
  using wide_insert = sectorized_bloom_filter_policy<
    key_type, hash64, 4, 8, 8, false, false, false, sectorized_bloom_layout<8, 1, 2, 4>>;
  using multistep = sectorized_bloom_filter_policy<
    key_type, hash64, 4, 8, 12, false, true, true, sectorized_bloom_layout<2, 2, 4, 1>>;
  using scalar = sectorized_bloom_filter_policy<
    key_type, hash64, 4, 8, 8, true, false, true, sectorized_bloom_layout<1, 2, 1, 1>>;
  using words64 = sectorized_bloom_filter_policy<
    key_type, hash64, 8, 4, 16, true, true, true, sectorized_bloom_layout<4, 1, 2, 2>>;

  check_filter<wide_insert>(false, 0xf2196455e3bac680ULL, 0x1ec06429d12a24bfULL);
  check_filter<multistep>(false, 0x5003816ae3b530d4ULL, 0xe9f951483160eaa6ULL);
  check_filter<multistep, filter_path::conditional>(
    false, 0x5003816ae3b530d4ULL, 0xe9f951483160eaa6ULL);
  check_filter<multistep, filter_path::device_ref>(
    false, 0x5003816ae3b530d4ULL, 0xe9f951483160eaa6ULL);
  check_filter<scalar>(false, 0x69548d9d395ec70cULL, 0xcb3bf57be44955dcULL);
  check_filter<words64>(true, 0xe94762afd50f0c3cULL, 0x53afa095d267a8d6ULL);
}
