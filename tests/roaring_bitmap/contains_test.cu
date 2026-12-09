/*
 * Copyright (c) 2025 NVIDIA CORPORATION.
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

#include <cuco/roaring_bitmap.cuh>
#include <cuco/utility/traits.hpp>

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/logical.h>
#include <thrust/universal_vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {
template <class Key>
void check_repeated_queries(cuco::experimental::roaring_bitmap<Key> const& bitmap,
                            std::vector<Key> const& queries,
                            std::vector<bool> const& expected,
                            cuda::std::int64_t count)
{
  constexpr auto guard = cuda::std::uint8_t{73};
  thrust::device_vector<Key> inputs(queries.begin(), queries.end());
  auto const* data = inputs.data().get();
  auto const period = static_cast<cuda::std::int64_t>(queries.size());
  auto const first = thrust::make_transform_iterator(
    thrust::make_counting_iterator(cuda::std::int64_t{0}),
    [data, period] __device__(cuda::std::int64_t i) { return data[i % period]; });

  thrust::device_vector<cuda::std::uint8_t> result(count + 2, guard);
  bitmap.contains(first, first + count, result.begin() + 1);
  thrust::host_vector<cuda::std::uint8_t> actual = result;
  CHECK(actual.front() == guard);
  CHECK(actual.back() == guard);
  std::size_t mismatches = 0;
  for (cuda::std::int64_t i = 0; i < count; ++i) {
    mismatches += actual[i + 1] != expected[i % period];
  }
  CHECK(mismatches == 0);
}

template <typename KeyType>
bool check(std::string const& bitmap_file_path)
{
  auto generate_keys = []() -> thrust::device_vector<KeyType> {
    if constexpr (cuda::std::is_same_v<KeyType, cuda::std::uint32_t>) {
      std::vector<cuda::std::uint32_t> keys;
      for (cuda::std::uint32_t k = 0; k < 100000; k += 1000) {
        keys.push_back(k);
      }
      for (int k = 100000; k < 200000; ++k) {
        keys.push_back(3 * k);
      }
      for (int k = 700000; k < 800000; ++k) {
        keys.push_back(k);
      }
      return thrust::device_vector<cuda::std::uint32_t>(keys.begin(), keys.end());
    } else if constexpr (cuda::std::is_same_v<KeyType, cuda::std::uint64_t>) {
      std::vector<cuda::std::uint64_t> keys;
      for (cuda::std::uint64_t k = 0x00000ull; k < 0x09000ull; ++k) {
        keys.push_back(k);
      }
      for (cuda::std::uint64_t k = 0x0A000ull; k < 0x10000ull; ++k) {
        keys.push_back(k);
      }
      keys.push_back(0x20000ull);
      keys.push_back(0x20005ull);
      for (cuda::std::uint64_t i = 0; i < 0x10000ull; i += 2ull) {
        keys.push_back(0x80000ull + i);
      }
      return thrust::device_vector<cuda::std::uint64_t>(keys.begin(), keys.end());
    } else {
      static_assert(cuco::dependent_false<KeyType>, "KeyType must be uint32_t or uint64_t");
      return {};
    }
  };

  std::ifstream file(bitmap_file_path, std::ios::binary);
  if (!file.is_open()) { return false; }

  auto file_size = std::filesystem::file_size(bitmap_file_path);

  thrust::universal_host_pinned_vector<cuda::std::byte> buffer(file_size);

  file.read(reinterpret_cast<char*>(thrust::raw_pointer_cast(buffer.data())), file_size);
  file.close();

  cuco::experimental::roaring_bitmap<KeyType> roaring_bitmap(
    thrust::raw_pointer_cast(buffer.data()));

  auto keys = generate_keys();
  thrust::device_vector<bool> contained(keys.size(), false);

  roaring_bitmap.contains(keys.begin(), keys.end(), contained.begin());

  bool const all_contained =
    thrust::all_of(contained.begin(), contained.end(), ::cuda::std::identity{});
  return all_contained;
}

std::vector<cuda::std::byte> make_run_container_no_offsets_bitmap()
{
  std::vector<cuda::std::byte> bytes;
  auto append_u16 = [&bytes](cuda::std::uint16_t value) {
    bytes.push_back(static_cast<cuda::std::byte>(value & 0xFF));
    bytes.push_back(static_cast<cuda::std::byte>((value >> 8) & 0xFF));
  };
  auto append_u32 = [&bytes](cuda::std::uint32_t value) {
    bytes.push_back(static_cast<cuda::std::byte>(value & 0xFF));
    bytes.push_back(static_cast<cuda::std::byte>((value >> 8) & 0xFF));
    bytes.push_back(static_cast<cuda::std::byte>((value >> 16) & 0xFF));
    bytes.push_back(static_cast<cuda::std::byte>((value >> 24) & 0xFF));
  };

  constexpr cuda::std::uint32_t serial_cookie = 12347;
  constexpr cuda::std::uint16_t key           = 0;
  constexpr cuda::std::uint16_t card_minus_1  = 2;  // card = 3
  constexpr cuda::std::uint16_t num_runs      = 1;
  constexpr cuda::std::uint16_t run_start     = 1;
  constexpr cuda::std::uint16_t run_length    = 2;  // 3 values total

  append_u32(serial_cookie);                            // 1 container encoded in cookie
  bytes.push_back(static_cast<cuda::std::byte>(0x01));  // run container bitmap (1 byte)
  append_u16(key);
  append_u16(card_minus_1);
  append_u16(num_runs);
  append_u16(run_start);
  append_u16(run_length);

  return bytes;
}
}  // namespace

TEST_CASE("roaring_bitmap run container without offsets", "[roaring_bitmap]")
{
  // When run containers are present and the bitmap has fewer than 4 containers, the
  // Roaring format omits the container offsets array. This test exercises that edge
  // case to ensure offsets are derived correctly on device without illegal access.
  auto const bytes = make_run_container_no_offsets_bitmap();
  thrust::universal_host_pinned_vector<cuda::std::byte> buffer(bytes.size());
  std::memcpy(thrust::raw_pointer_cast(buffer.data()), bytes.data(), bytes.size());

  cuco::experimental::roaring_bitmap<cuda::std::uint32_t> roaring_bitmap(
    thrust::raw_pointer_cast(buffer.data()));

  thrust::device_vector<cuda::std::uint32_t> keys{1, 2, 3, 4};
  thrust::device_vector<bool> contained(keys.size(), false);

  roaring_bitmap.contains(keys.begin(), keys.end(), contained.begin());

  thrust::host_vector<bool> contained_h = contained;
  REQUIRE(contained_h[0]);
  REQUIRE(contained_h[1]);
  REQUIRE(contained_h[2]);
  REQUIRE_FALSE(contained_h[3]);
}

TEST_CASE("roaring_bitmap bulk contains from RoaringFormatSpec testdata", "[roaring_bitmap]")
{
#ifndef CUCO_ROARING_DATA_DIR
  SKIP(
    "CUCO_ROARING_DATA_DIR is not defined. Configure with -D CUCO_DOWNLOAD_ROARING_TESTDATA=ON to "
    "run this test.");
#else
  std::string const data_dir = CUCO_ROARING_DATA_DIR;

  SECTION("32-bit: bitmapwithoutruns.bin")
  {
    std::string const path = data_dir + "/bitmapwithoutruns.bin";
    if (!std::ifstream(path).good()) {
      std::string const msg = std::string("Missing file: ") + path;
      SKIP(msg.c_str());
    }
    REQUIRE(check<cuda::std::uint32_t>(path));
  }

  SECTION("32-bit: bitmapwithruns.bin")
  {
    std::string const path = data_dir + "/bitmapwithruns.bin";
    if (!std::ifstream(path).good()) {
      std::string const msg = std::string("Missing file: ") + path;
      SKIP(msg.c_str());
    }
    REQUIRE(check<cuda::std::uint32_t>(path));
  }

  SECTION("64-bit: portable_bitmap64.bin")
  {
    std::string const path = data_dir + "/portable_bitmap64.bin";
    if (!std::ifstream(path).good()) {
      std::string const msg = std::string("Missing file: ") + path;
      SKIP(msg.c_str());
    }
    REQUIRE(check<cuda::std::uint64_t>(path));
  }
#endif
}

TEST_CASE("Roaring run containers preserve inclusive edges across search sizes", "[roaring_bitmap]")
{
  using cuda::std::byte;
  using cuda::std::size_t;
  using cuda::std::uint16_t;
  using cuda::std::uint32_t;

  constexpr std::array<uint16_t, 4> keys{11, 12, 23, 65535};
  constexpr std::array<uint16_t, 4> run_counts{1, 7, 8, 12};
  // Each pair is a start and a length minus one in the serialized run container.
  constexpr std::array<std::pair<uint16_t, uint16_t>, 12> runs{
    {{0, 0}, {2, 1}, {11, 0}, {40, 5}, {255, 7}, {812, 4},
     {2048, 0}, {4095, 4}, {8192, 5}, {12288, 0}, {35000, 81}, {65530, 5}}};
  for (size_t count = 1; count <= keys.size(); ++count) {
    CAPTURE(count);
    auto const container_key = [count, &keys](size_t i) -> uint16_t {
      return count == keys.size() ? static_cast<uint16_t>(65532 + i) : keys[i];
    };
    std::vector<byte> bytes;
    auto append = [&](uint32_t value, unsigned width) {
      for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<byte>(value & 255));
        value >>= 8;
      }
    };
    append(12347u | (static_cast<uint32_t>(count - 1) << 16), 4);
    append((1u << count) - 1u, 1);
    for (size_t i = 0; i < count; ++i) {
      uint16_t cardinality = 0;
      for (size_t j = 0; j < run_counts[i]; ++j) {
        cardinality += runs[j].second + 1;
      }
      append(container_key(i), 2);
      append(cardinality - 1, 2);
    }
    if (count == keys.size()) {
      auto offset = static_cast<uint32_t>(bytes.size() + count * sizeof(uint32_t));
      for (auto runs_in_container : run_counts) {
        append(offset, 4);
        offset += 2 + 4 * runs_in_container;
      }
    }
    for (size_t i = 0; i < count; ++i) {
      append(run_counts[i], 2);
      for (size_t j = 0; j < run_counts[i]; ++j) {
        append(runs[j].first, 2);
        append(runs[j].second, 2);
      }
    }

    std::vector<uint32_t> queries;
    std::vector<bool> expected;
    queries.push_back((uint32_t{container_key(0)} - 1) << 16);
    expected.push_back(false);
    for (size_t i = 0; i < count; ++i) {
      for (uint32_t lower = 0; lower < (1u << 16); ++lower) {
        queries.push_back((uint32_t{container_key(i)} << 16) | lower);
        expected.push_back(std::any_of(runs.begin(), runs.begin() + run_counts[i], [&](auto run) {
          return lower >= run.first && lower - run.first <= run.second;
        }));
      }
    }

    cuco::experimental::roaring_bitmap<uint32_t> bitmap{bytes.data()};
    REQUIRE(bitmap.size_bytes() == bytes.size());
    thrust::device_vector<uint32_t> keys_device(queries.begin(), queries.end());
    thrust::device_vector<bool> result(queries.size());
    bitmap.contains(keys_device.begin(), keys_device.end(), result.begin());
    thrust::host_vector<bool> actual = result;
    REQUIRE(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()));
    if (count == 3) {
      check_repeated_queries(bitmap, queries, expected, (1 << 21) + 17);
    }
  }
}

TEST_CASE("Roaring64 lookup supports shifted contiguous buckets and gaps", "[roaring_bitmap]")
{
  using cuda::std::byte;
  using cuda::std::uint32_t;
  using cuda::std::uint64_t;

  constexpr uint32_t first_bucket = 0xffffff80u;
  constexpr uint32_t first_member = (9u << 16) + 7;
  constexpr uint32_t last_member = (9u << 16) + 65535;
  for (uint32_t step : {1u, 3u}) {
    auto const count = step == 1 ? 3u : 16u;
    auto const last_bucket = first_bucket + (count - 1) * step;
    CAPTURE(step, count);
    std::vector<byte> bytes;
    auto append = [&](uint32_t value, unsigned width) {
      for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<byte>(value & 255));
        value >>= 8;
      }
    };
    append(count, 8);
    for (uint32_t i = 0; i < count; ++i) {
      append(first_bucket + i * step, 4);
      append(12346, 4);
      append(1, 4);
      append(9, 2);
      append(1, 2);
      append(16, 4);
      append(7, 2);
      append(65535, 2);
    }

    std::vector<uint64_t> queries;
    std::vector<bool> expected;
    for (uint32_t bucket = first_bucket - 1; bucket <= last_bucket + 1; ++bucket) {
      auto const prefix = uint64_t{bucket} << 32;
      auto const present =
        bucket >= first_bucket && bucket <= last_bucket &&
        (bucket - first_bucket) % step == 0;
      queries.push_back(prefix | first_member);
      queries.push_back(prefix | (first_member + 1));
      queries.push_back(prefix | last_member);
      expected.push_back(present);
      expected.push_back(false);
      expected.push_back(present);
    }

    cuco::experimental::roaring_bitmap<uint64_t> bitmap{bytes.data()};
    thrust::device_vector<uint64_t> keys_device(queries.begin(), queries.end());
    thrust::device_vector<bool> result(queries.size());
    bitmap.contains(keys_device.begin(), keys_device.end(), result.begin());
    thrust::host_vector<bool> actual = result;
    REQUIRE(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()));
    if (step == 3) {
      check_repeated_queries(bitmap, queries, expected, (1 << 20) + 1);
    }
  }
}

TEST_CASE("Roaring64 lookup checks the inner bounds of the first and last buckets", "[roaring_bitmap]")
{
  using cuda::std::byte;
  using cuda::std::uint32_t;
  using cuda::std::uint64_t;

  constexpr uint32_t first_bucket = 0xfffffffcu;
  constexpr uint32_t last_bucket  = 0xffffffffu;
  for (bool empty_first : {false, true}) {
    CAPTURE(empty_first);
    std::vector<byte> bytes;
    auto append = [&](uint32_t value, unsigned width) {
      for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<byte>(value & 255));
        value >>= 8;
      }
    };
    auto append_bucket = [&](uint32_t bucket, uint32_t upper, bool empty) {
      append(bucket, 4);
      append(12346, 4);
      append(empty ? 0 : 1, 4);
      if (!empty) {
        append(upper, 2);
        append(1, 2);
        append(16, 4);
        append(0, 2);
        append(65535, 2);
      }
    };
    append(2, 8);
    append_bucket(first_bucket, 14, empty_first);
    append_bucket(last_bucket, 65535, false);

    constexpr auto key = [](uint32_t bucket, uint32_t upper, uint32_t lower = 0) {
      return (uint64_t{bucket} << 32) | (upper << 16) | lower;
    };
    std::array<uint64_t, 10> queries{
      key(first_bucket - 1, 65535), key(first_bucket, 13), key(first_bucket, 14),
      key(first_bucket, 14, 65535), key(first_bucket, 15), key(first_bucket + 1, 14),
      key(last_bucket, 65534), key(last_bucket, 65535), key(last_bucket, 65535, 1),
      key(last_bucket, 65535, 65535)};
    std::array<bool, 10> expected{
      false, false, !empty_first, !empty_first, false, false, false, true, false, true};
    cuco::experimental::roaring_bitmap<uint64_t> bitmap{bytes.data()};
    thrust::device_vector<uint64_t> input(queries.begin(), queries.end());
    thrust::device_vector<bool> output(queries.size());
    bitmap.contains(input.begin(), input.end(), output.begin());
    thrust::host_vector<bool> actual = output;
    REQUIRE(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()));
    check_repeated_queries(bitmap,
                           std::vector<uint64_t>(queries.begin(), queries.end()),
                           std::vector<bool>(expected.begin(), expected.end()),
                           (1 << 22) + 17);
  }
}

TEST_CASE("Roaring lookup finds the last high key in a sparse directory", "[roaring_bitmap]")
{
  using cuda::std::byte;
  using cuda::std::uint32_t;

  constexpr uint32_t count = 48;
  constexpr uint32_t first = 65535 - 3 * (count - 1);
  std::vector<byte> bytes;
  auto append = [&](uint32_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
      bytes.push_back(static_cast<byte>(value & 255));
      value >>= 8;
    }
  };
  append(12346, 4);
  append(count, 4);
  for (uint32_t i = 0; i < count; ++i) {
    append(first + 3 * i, 2);
    append(0, 2);
  }
  for (uint32_t i = 0; i < count; ++i) { append(8 + count * 8 + 2 * i, 4); }
  for (uint32_t i = 0; i < count; ++i) { append(i, 2); }

  std::vector<uint32_t> queries;
  std::vector<bool> expected;
  auto add = [&](uint32_t upper, uint32_t lower, bool present) {
    queries.push_back((upper << 16) | lower);
    expected.push_back(present);
  };
  add(first - 1, 0, false);
  for (uint32_t i = 0; i < count; ++i) {
    auto const upper = first + 3 * i;
    add(upper, i, true);
    add(upper, i + 1, false);
    if (i + 1 < count) { add(upper + 1, i, false); }
  }
  cuco::experimental::roaring_bitmap<uint32_t> bitmap{bytes.data()};
  thrust::device_vector<uint32_t> input(queries.begin(), queries.end());
  thrust::device_vector<bool> output(queries.size());
  bitmap.contains(input.begin(), input.end(), output.begin());
  thrust::host_vector<bool> actual = output;
  REQUIRE(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()));
}
