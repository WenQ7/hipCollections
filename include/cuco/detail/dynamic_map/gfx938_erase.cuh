/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/error.hpp>
#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#include <cuco/detail/storage/counter_storage.cuh>
#include <cuco/detail/utility/cuda.hpp>

#include <cuda/atomic>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/bit>
#include <hip/hip_cooperative_groups.h>
#include <hipcub/block/block_reduce.hpp>
#include <hipcub/device/device_radix_sort.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cuco::detail::dynamic_map_ns {

inline constexpr int grouped_erase_threads = 256;
inline constexpr unsigned grouped_erase_samples = 2048;

template <class Slot, class InputIt, class Hash, class Counter>
CUCO_KERNEL void sample_grouped_erase(InputIt first,
                                     cuco::detail::index_type n,
                                     Slot const* first_map,
                                     Slot const* second_map,
                                     gfx938_bucket_divisor windows,
                                     Hash hash,
                                     std::int32_t erased_key,
                                     Counter* result)
{
  constexpr unsigned bitmap_words = 128;
  __shared__ unsigned occupied[bitmap_words];
  if (threadIdx.x < bitmap_words) { occupied[threadIdx.x] = 0; }
  __syncthreads();

  auto const step = static_cast<unsigned>(n / grouped_erase_samples);
  unsigned tombstones = 0;
  for (auto i = threadIdx.x; i < grouped_erase_samples; i += blockDim.x) {
    auto const offset = (i * 0x9e3779b9u + 0x85ebca6bu) % step;
    auto const key = static_cast<std::int32_t>(*(first + i * step + offset));
    auto const hashed = hash(key);
    auto const bit = hashed & (bitmap_words * 32 - 1);
    atomicOr(&occupied[bit / 32], 1u << (bit % 32));
    auto const slot = std::size_t{windows.remainder(hashed)} * 4;
    tombstones += (first_map[slot].first == erased_key) + (second_map[slot].first == erased_key);
  }
  __syncthreads();

  auto const set_bits = threadIdx.x < bitmap_words ? __popc(occupied[threadIdx.x]) : 0;
  using reducer = hipcub::BlockReduce<unsigned, grouped_erase_threads>;
  __shared__ typename reducer::TempStorage scratch;
  auto const total = reducer(scratch).Sum((tombstones << 16) | static_cast<unsigned>(set_bits));
  if (threadIdx.x == 0) { result->store(total, cuda::memory_order_relaxed); }
}

template <class InputIt, class Hash>
CUCO_KERNEL __launch_bounds__(grouped_erase_threads) void pack_grouped_erase_keys(
  InputIt first, cuco::detail::index_type n, gfx938_bucket_divisor windows, Hash hash,
  std::uint64_t* records)
{
  auto const stride = cuco::detail::grid_stride();
  for (auto i = cuco::detail::global_thread_id(); i < n; i += stride) {
    auto const key = static_cast<std::int32_t>(*(first + i));
    auto const window = windows.remainder(hash(key));
    records[i] = (std::uint64_t{window} << 32) | cuda::std::bit_cast<std::uint32_t>(key);
  }
}

template <int Threads, class Slot, class Counter>
CUCO_KERNEL __launch_bounds__(Threads) void erase_grouped_windows(
  std::uint64_t const* records,
  cuco::detail::index_type n,
  Slot* first_map,
  Slot* second_map,
  std::uint32_t window_count,
  std::int32_t empty_key,
  std::int32_t erased_key,
  std::int32_t empty_value,
  Counter* counter)
{
  namespace cg = cooperative_groups;
  using packed_type = std::uint64_t;
  using atomic_slot = cuda::atomic_ref<packed_type, cuda::thread_scope_device>;
  constexpr int tile_size = 4;
  constexpr auto queries_per_block = Threads / tile_size;
  auto const tile = cg::tiled_partition<tile_size>(cg::this_thread_block());
  auto const rank = tile.thread_rank();
  auto const erased = cuda::std::bit_cast<packed_type>(Slot{erased_key, empty_value});
  auto const grid_stride = cuco::detail::grid_stride() / tile_size;
  // Keep each block in one contiguous part of the reordered key range.
  auto const chunk = ((n - 1) / grid_stride + 1) * queries_per_block;
  auto const begin = static_cast<cuco::detail::index_type>(blockIdx.x) * chunk;
  auto const end = cuda::std::min(n, begin + chunk);
  std::size_t local_count = 0;
  for (auto i = begin + threadIdx.x / tile_size; i < end; i += queries_per_block) {
    auto const record = records[i];
    auto const key = cuda::std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(record));
    if (key == empty_key || key == erased_key) { continue; }
    auto const home = static_cast<std::uint32_t>(record >> 32);

    auto const home_slot = std::size_t{home} * tile_size + rank;
    auto* first_address = reinterpret_cast<packed_type*>(first_map) + home_slot;
    auto* second_address = reinterpret_cast<packed_type*>(second_map) + home_slot;
    auto first_word = atomic_slot{*first_address}.load(cuda::memory_order_relaxed);
    auto second_word = atomic_slot{*second_address}.load(cuda::memory_order_relaxed);
#if defined(__HIP_DEVICE_COMPILE__)
    // The two home windows are independent. Overlap their reads.
    asm volatile("" : "+v"(first_word), "+v"(second_word));
#endif
    auto const first_key = cuda::std::bit_cast<Slot>(first_word).first;
    auto const second_key = cuda::std::bit_cast<Slot>(second_word).first;
    auto const hits0 = tile.ballot(first_key == key);
    auto const hits1 = tile.ballot(second_key == key);
    auto const claim = [&](packed_type* address, packed_type expected) {
      auto ref = atomic_slot{*address};
      do {
        if (ref.compare_exchange_strong(expected, erased, cuda::memory_order_relaxed)) {
          ++local_count;
          break;
        }
      } while (cuda::std::bit_cast<Slot>(expected).first == key);
    };
    if (hits0 != 0 || hits1 != 0) {
      auto const from_first = hits0 != 0;
      auto const owner = __ffs(static_cast<int>(from_first ? hits0 : hits1)) - 1;
      if (rank == static_cast<unsigned>(owner)) {
        claim(from_first ? first_address : second_address, from_first ? first_word : second_word);
      }
      continue;
    }

    auto const erase_in_submap = [&](Slot* slots, std::int32_t home_key) {
      if (tile.any(home_key == empty_key)) { return false; }
      auto window = home;
      do {
        if (++window == window_count) { window = 0; }
        if (window == home) { return false; }
        auto* address = reinterpret_cast<packed_type*>(slots + std::size_t{window} * tile_size + rank);
        auto const expected = atomic_slot{*address}.load(cuda::memory_order_relaxed);
        auto const stored_key = cuda::std::bit_cast<Slot>(expected).first;
        auto const matches = tile.ballot(stored_key == key);
        if (matches != 0) {
          if (rank == static_cast<unsigned>(__ffs(static_cast<int>(matches)) - 1)) {
            claim(address, expected);
          }
          return true;
        }
        if (tile.any(stored_key == empty_key)) { return false; }
      } while (true);
    };
    if (!erase_in_submap(first_map, first_key)) { erase_in_submap(second_map, second_key); }
  }
  using reducer = hipcub::BlockReduce<std::size_t, Threads>;
  __shared__ typename reducer::TempStorage scratch;
  auto const count = reducer(scratch).Sum(local_count);
  if (threadIdx.x == 0 && count != 0) {
    counter->fetch_add(count, cuda::memory_order_relaxed);
  }
}

struct grouped_erase_deleter {
  cudaStream_t stream;
  void operator()(void* storage) const noexcept { (void)hipFreeAsync(storage, stream); }
};

template <int Threads, class Slot, class Hash>
CUCO_KERNEL __launch_bounds__(Threads) void erase_grouped_single_table(
  std::int32_t const* keys, index_type count, Slot* slots, gfx938_bucket_divisor windows,
  Hash hash, std::int32_t empty_key, std::int32_t erased_key, std::int32_t empty_value)
{
  auto const tile = cooperative_groups::tiled_partition<4>(cooperative_groups::this_thread_block());
  auto const rank = tile.thread_rank();
  using atomic_word = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>;
  auto const tombstone = cuda::std::bit_cast<std::uint64_t>(Slot{erased_key, empty_value});

  // Each block works on a contiguous part of the grouped key range.
  constexpr int tiles = Threads / 4;
  auto const all_tiles = grid_stride() / 4;
  auto const chunk = ((count - 1) / all_tiles + 1) * tiles;
  auto const start = static_cast<index_type>(blockIdx.x) * chunk;
  auto const stop = cuda::std::min(count, start + chunk);
  for (auto i = start + threadIdx.x / 4; i < stop; i += tiles) {
    auto const key = keys[i];
    if (key == empty_key || key == erased_key) { continue; }
    auto const home = windows.remainder(hash(key));
    auto window = home;
    do {
      auto* ptr = reinterpret_cast<std::uint64_t*>(slots + std::size_t{window} * 4 + rank);
      auto atom = atomic_word{*ptr};
      auto observed = atom.load(cuda::memory_order_relaxed);
      auto const stored = cuda::std::bit_cast<Slot>(observed).first;
      auto const hits = tile.ballot(stored == key);
      if (hits) {
        if (rank == static_cast<unsigned>(__ffs(static_cast<int>(hits)) - 1)) {
          while (!atom.compare_exchange_strong(observed, tombstone, cuda::memory_order_relaxed) &&
                 cuda::std::bit_cast<Slot>(observed).first == key) {}
        }
        break;
      }
      if (tile.any(stored == empty_key)) { break; }
      if (++window == windows.divisor) { window = 0; }
    } while (window != home);
  }
}

template <class Slot, class InputIt, class Hash, class Allocator>
bool try_grouped_erase(InputIt first,
                       cuco::detail::index_type n,
                       Slot* first_map,
                       Slot* second_map,
                       std::uint32_t window_count,
                       Hash hash,
                       std::int32_t empty_key,
                       std::int32_t erased_key,
                       std::int32_t empty_value,
                       Allocator const& alloc,
                       cuda::stream_ref stream,
                       std::size_t& removed)
{
  if (n < (1 << 23) || n > INT32_MAX || window_count < (3u << 20)) { return false; }
  detail::counter_storage<std::size_t, cuda::thread_scope_device, Allocator> counter{alloc, stream};
  gfx938_bucket_divisor const windows{window_count};
  sample_grouped_erase<<<1, grouped_erase_threads, 0, stream.get()>>>(
    first, n, first_map, second_map, windows, hash, erased_key, counter.data());
  auto const sample = counter.load_to_host(stream);
  // The sample only chooses the kernel. Hot keys and tombstones can defeat address locality.
  if ((sample & 0xffffu) < grouped_erase_samples / 4 ||
      (sample >> 16) >= grouped_erase_samples / 6) {
    return false;
  }

  auto const items = static_cast<int>(n);
  auto const high = 32 + cuda::std::bit_width(window_count - 1);
  auto const low = high - 8;
  std::size_t scratch_bytes{};
  hipcub::DoubleBuffer<std::uint64_t> records{nullptr, nullptr};
  CUCO_CUDA_TRY(hipcub::DeviceRadixSort::SortKeys(
    nullptr, scratch_bytes, records, items, low, high, stream.get()));
  constexpr std::uintptr_t alignment = 256;
  auto const record_bytes = 2 * static_cast<std::size_t>(n) * sizeof(std::uint64_t);
  void* allocation{};
  auto const status =
    hipMallocAsync(&allocation, record_bytes + scratch_bytes + alignment - 1, stream.get());
  if (status == hipErrorOutOfMemory || status == hipErrorNotSupported ||
      status == hipErrorInvalidValue) {
    (void)hipGetLastError();
    return false;
  }
  CUCO_CUDA_TRY(status);
  std::unique_ptr<void, grouped_erase_deleter> storage{allocation, {stream.get()}};
  auto* words = static_cast<std::uint64_t*>(storage.get());
  records = hipcub::DoubleBuffer<std::uint64_t>{words, words + n};
  auto const scratch_start = reinterpret_cast<std::uintptr_t>(words + 2 * n);
  auto* scratch = reinterpret_cast<void*>((scratch_start + alignment - 1) & ~(alignment - 1));
  auto const pack_grid =
    cuco::detail::bulk_grid_limit_gfx938(cuco::detail::grid_size(n, 1, 1, grouped_erase_threads));
  pack_grouped_erase_keys<<<pack_grid, grouped_erase_threads, 0, stream.get()>>>(
    first, n, windows, hash, words);
  CUCO_CUDA_TRY(hipcub::DeviceRadixSort::SortKeys(
    scratch, scratch_bytes, records, items, low, high, stream.get()));
  counter.reset(stream);
  constexpr int erase_threads = 512;
  auto const grid = cuco::detail::bulk_grid_limit_gfx938(
    cuco::detail::grid_size(n, 4, 1, erase_threads));
  erase_grouped_windows<erase_threads><<<grid, erase_threads, 0, stream.get()>>>(
    records.Current(), n, first_map, second_map, window_count, empty_key, erased_key, empty_value,
    counter.data());
  removed = counter.load_to_host(stream);
  return true;
}

}  // namespace cuco::detail::dynamic_map_ns
