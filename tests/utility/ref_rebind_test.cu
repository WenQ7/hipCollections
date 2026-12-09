/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/static_map.cuh>
#include <cuco/static_multimap.cuh>
#include <cuco/static_multiset.cuh>
#include <cuco/static_set.cuh>

#include <cuda/iterator>
#include <cuda/std/functional>

#include <hip/hip_cooperative_groups.h>
#include <thrust/device_vector.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstddef>
#include <type_traits>

namespace {
using key_type       = int;
using mapped_type    = int;
using hasher         = cuco::default_hash_function<key_type>;
using probing_scheme = cuco::linear_probing<1, hasher>;
using key_equal      = cuda::std::equal_to<key_type>;
using extent         = cuco::extent<std::size_t>;

constexpr key_type empty_key       = -1;
constexpr key_type erased_key      = -2;
constexpr mapped_type empty_mapped = -3;

template <class Container, class = void>
constexpr bool has_payload = false;

template <class Container>
constexpr bool has_payload<Container, std::void_t<typename Container::mapped_type>> = true;

template <class Container>
auto make_ref(key_type erased)
{
  using storage_ref_type = typename Container::storage_ref_type;
  using ref_type         = typename Container::template ref_type<>;
  auto const storage_ref = storage_ref_type{
    cuco::make_valid_extent<probing_scheme, cuco::storage<Container::bucket_size>>(extent{1'024}),
    nullptr};
  if constexpr (has_payload<Container>) {
    return ref_type{cuco::empty_key<key_type>{empty_key},
                    cuco::empty_value<mapped_type>{empty_mapped},
                    cuco::erased_key<key_type>{erased},
                    key_equal{},
                    probing_scheme{},
                    {},
                    storage_ref};
  } else {
    return ref_type{cuco::empty_key<key_type>{empty_key},
                    cuco::erased_key<key_type>{erased},
                    key_equal{},
                    probing_scheme{},
                    {},
                    storage_ref};
  }
}

template <class Container, class Ref>
__host__ __device__ bool has_sentinels(Ref const& ref, key_type erased)
{
  if (ref.empty_key_sentinel() != empty_key || ref.erased_key_sentinel() != erased) {
    return false;
  }
  if constexpr (has_payload<Container>) { return ref.empty_value_sentinel() == empty_mapped; }
  return true;
}

template <class Ref>
CUCO_KERNEL void copy_multiset_ref(Ref ref, typename Ref::bucket_type* buffer, key_type* result)
{
  auto const block = cooperative_groups::this_thread_block();
  auto const copy  = ref.make_copy(block, buffer, cuco::thread_scope_device);
  if (block.thread_rank() == 0) { *result = copy.erased_key_sentinel(); }
}
}  // namespace

TEMPLATE_TEST_CASE(
  "Rebinding a reference preserves its sentinels",
  "",
  (cuco::static_set<key_type, extent, cuda::thread_scope_device, key_equal, probing_scheme>),
  (cuco::static_map<key_type, mapped_type, extent, cuda::thread_scope_device, key_equal, probing_scheme>),
  (cuco::static_multiset<key_type, extent, cuda::thread_scope_device, key_equal, probing_scheme>),
  (cuco::static_multimap<key_type, mapped_type, extent, cuda::thread_scope_device, key_equal, probing_scheme>))
{
  auto const erased = GENERATE(empty_key, erased_key);
  auto const ref    = make_ref<TestType>(erased);
  auto const check  = [ref, erased] __host__ __device__(int) {
    return has_sentinels<TestType>(ref.rebind_operators(cuco::op::insert), erased) &&
           has_sentinels<TestType>(ref.rebind_key_eq(key_equal{}), erased) &&
           has_sentinels<TestType>(ref.rebind_hash_function(hasher{}), erased);
  };
  REQUIRE(check(0));
  auto const first = cuda::counting_iterator<int>{0};
  REQUIRE(cuco::test::all_of(first, first + 1, check));
}

TEST_CASE("Copying a static_multiset reference preserves its erased sentinel")
{
  cuco::static_multiset<key_type> set{
    32, cuco::empty_key<key_type>{empty_key}, cuco::erased_key<key_type>{erased_key}};
  auto const ref = set.ref(cuco::op::insert);
  thrust::device_vector<typename decltype(ref)::bucket_type> buffer(ref.storage_ref().num_buckets());
  thrust::device_vector<key_type> result(1);
  copy_multiset_ref<<<1, 128>>>(ref, buffer.data().get(), result.data().get());
  CUCO_CUDA_TRY(cudaDeviceSynchronize());
  REQUIRE(static_cast<key_type>(result[0]) == erased_key);
}
