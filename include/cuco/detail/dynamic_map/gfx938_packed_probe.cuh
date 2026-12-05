/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/dynamic_map_kernels.cuh>
#include <cuco/detail/error.hpp>
#include <cuco/hash_functions.cuh>
#include <cuco/pair.cuh>

#include <cuda/atomic>
#include <cuda/std/bit>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <thrust/device_ptr.h>
#include <thrust/iterator/transform_iterator.h>

#include <cstdint>
#include <cstddef>
#include <memory>

namespace cuco::detail::dynamic_gfx938 {

inline constexpr int probe_width = 4;
inline constexpr int block_size  = 256;
inline constexpr int max_blocks  = 32768;
inline constexpr int gather_items_per_thread = 2;
inline constexpr int gather_tile_size = block_size * gather_items_per_thread;

template <class Key, class Value, class Hash, class Equal, cuda::thread_scope Scope>
inline constexpr bool supports_packed_probe =
  cuda::std::is_same_v<Key, std::int32_t> &&
  cuda::std::is_same_v<Value, std::int32_t> &&
  cuda::std::is_same_v<Hash, cuco::default_hash_function<std::int32_t>> &&
  cuda::std::is_same_v<Equal, cuda::std::equal_to<std::int32_t>> &&
  Scope == cuda::thread_scope_device;

inline constexpr bool supports_extent(std::size_t size)
{
  // The legacy cooperative probe advances a 32-bit slot index before taking the remainder.
  return size >= probe_width && size <= UINT32_MAX - probe_width;
}

struct slot_extent {
  explicit slot_extent(std::uint32_t slots)
    : size{slots}, reciprocal{static_cast<std::uint32_t>((std::uint64_t{1} << 32) / slots)}
  {
  }

  __device__ std::uint32_t initial(std::uint32_t hash) const
  {
    // The high product is the quotient or one less.
    auto const r = hash - __umulhi(hash, reciprocal) * size;
    return r >= size ? r - size : r;
  }

  __device__ std::uint32_t advance(std::uint32_t slot) const
  {
    auto const wrap = size - probe_width;
    return slot >= wrap ? slot - wrap : slot + probe_width;
  }

  std::uint32_t size;
  std::uint32_t reciprocal;
};

using slot_bits   = std::uint64_t;
using slot_value  = cuco::pair<std::int32_t, std::int32_t>;
using slot_atomic = cuda::atomic_ref<slot_bits, cuda::thread_scope_device>;

struct probe_hit {
  slot_bits* slot{};
  slot_bits bits{};
  int owner{-1};

  __device__ explicit operator bool() const { return owner >= 0; }
};

struct probe_window {
  slot_bits* slots{};
  std::uint32_t index{};
  slot_bits bits{};
};

template <class View>
__device__ slot_bits* packed_slots(View& view)
{
  using storage_slot = cuda::std::remove_cv_t<cuda::std::remove_pointer_t<decltype(view.get_slots())>>;
  static_assert(sizeof(storage_slot) == sizeof(slot_bits));
  static_assert(alignof(storage_slot) >= slot_atomic::required_alignment);
  // Legacy INT32 maps publish keys and values together with a packed CAS.
  return reinterpret_cast<slot_bits*>(const_cast<storage_slot*>(view.get_slots()));
}

__device__ inline probe_window read_window(slot_bits* slots, slot_extent extent,
                                           std::uint32_t hash, unsigned lane)
{
  auto const index = extent.initial(hash + lane);
  return {slots, index, slot_atomic{slots[index]}.load(cuda::memory_order_relaxed)};
}

template <class Tile>
__device__ probe_hit resolve_window(Tile tile, slot_extent extent, probe_window window,
                                    std::int32_t key, std::int32_t empty)
{
  while (true) {
    auto const stored  = cuda::std::bit_cast<slot_value>(window.bits).first;
    auto const matched = tile.ballot(stored != empty && stored == key);
    if (matched) {
      return {window.slots + window.index, window.bits, __ffs(static_cast<int>(matched)) - 1};
    }
    if (tile.any(stored == empty)) { return {}; }
    window.index = extent.advance(window.index);
    window.bits  = slot_atomic{window.slots[window.index]}.load(cuda::memory_order_relaxed);
  }
}

template <int QueryWidth, class Tile, class View>
__device__ probe_hit probe(Tile tile, View& view, slot_extent extent, std::uint32_t hash,
                           std::int32_t key, std::int32_t empty)
{
  auto* slots = packed_slots(view);
  auto const rank = tile.thread_rank();
  if constexpr (QueryWidth == probe_width) {
    return resolve_window(tile, extent, read_window(slots, extent, hash, rank), key, empty);
  } else {
    static_assert(QueryWidth * 2 == probe_width);
    // Preserve the original four-slot window, including 32-bit hash wrap before reduction.
    auto index  = extent.initial(hash + rank);
    auto second = extent.initial(hash + rank + QueryWidth);
    while (true) {
      auto* first_slot   = slots + index;
      auto* second_slot  = slots + second;
      auto const first_bits  = slot_atomic{*first_slot}.load(cuda::memory_order_relaxed);
      auto const second_bits = slot_atomic{*second_slot}.load(cuda::memory_order_relaxed);
      auto const first_key   = cuda::std::bit_cast<slot_value>(first_bits).first;
      auto const second_key  = cuda::std::bit_cast<slot_value>(second_bits).first;
      auto const first_match = tile.ballot(first_key != empty && first_key == key);
      if (first_match) {
        return {first_slot, first_bits, __ffs(static_cast<int>(first_match)) - 1};
      }
      auto const second_match = tile.ballot(second_key != empty && second_key == key);
      if (second_match) {
        return {second_slot, second_bits, __ffs(static_cast<int>(second_match)) - 1};
      }
      if (tile.any(first_key == empty || second_key == empty)) { return {}; }
      index  = extent.advance(index);
      second = extent.advance(second);
    }
  }
}

template <int QueryWidth, class Tile, class View>
__device__ bool erase_probe(Tile tile,
                            View& view,
                            slot_extent extent,
                            std::uint32_t hash,
                            std::int32_t key,
                            std::int32_t empty,
                            slot_bits tombstone)
{
  if constexpr (QueryWidth == probe_width) {
    auto window = read_window(packed_slots(view), extent, hash, tile.thread_rank());
    while (true) {
      auto const stored  = cuda::std::bit_cast<slot_value>(window.bits).first;
      auto const matches = stored == key;
      // Each submap has unique keys. The matching lane can erase its own slot after
      // the same vote that determines whether the probe window ends the search.
      if (tile.any(matches || stored == empty)) {
        return matches && slot_atomic{window.slots[window.index]}.compare_exchange_strong(
                            window.bits, tombstone, cuda::memory_order_relaxed);
      }
      window.index = extent.advance(window.index);
      window.bits  = slot_atomic{window.slots[window.index]}.load(cuda::memory_order_relaxed);
    }
  } else {
    auto hit = probe<QueryWidth>(tile, view, extent, hash, key, empty);
    return hit && tile.thread_rank() == static_cast<unsigned>(hit.owner) &&
           slot_atomic{*hit.slot}.compare_exchange_strong(
             hit.bits, tombstone, cuda::memory_order_relaxed);
  }
}

template <bool Erase, bool Contains, int QueryWidth, bool Contiguous = false,
          class InputIt, class OutputIt,
          class View, class Hash, class Counter>
CUCO_KERNEL __launch_bounds__(block_size) void query(InputIt first, std::int64_t n, OutputIt output,
                                                     View a, View b, slot_extent a_extent,
                                                     slot_extent b_extent, bool two, Hash hash,
                                                     std::int32_t empty, std::int32_t erased,
                                                     std::int32_t miss, Counter* a_count,
                                                     Counter* b_count)
{
  auto const tile = cooperative_groups::tiled_partition<QueryWidth>(
    cooperative_groups::this_thread_block());
  constexpr auto queries_per_block = block_size / QueryWidth;
  auto const rank = threadIdx.x / QueryWidth;
  auto start = static_cast<std::int64_t>(blockIdx.x) * queries_per_block + rank;
  auto stride = static_cast<std::int64_t>(gridDim.x) * queries_per_block;
  auto limit = n;
  if constexpr (Contiguous) {
    auto const queries_per_chunk = ((n + stride - 1) / stride) * queries_per_block;
    auto const begin = static_cast<std::int64_t>(blockIdx.x) * queries_per_chunk;
    start = begin + rank;
    stride = queries_per_block;
    limit = cuda::std::min(n, begin + queries_per_chunk);
  }
  std::uint64_t removed = 0;

  for (auto i = start; i < limit; i += stride) {
    auto const key = static_cast<std::int32_t>(*(first + i));
    auto const h = hash(key);
    auto const valid = key != empty && key != erased;
    if constexpr (Erase) {
      if (valid) {
        auto const tombstone = cuda::std::bit_cast<slot_bits>(slot_value{erased, miss});
        auto const removed_first =
          erase_probe<QueryWidth>(tile, a, a_extent, h, key, empty, tombstone);
        removed += removed_first;
        if (two && !tile.any(removed_first)) {
          auto const removed_second =
            erase_probe<QueryWidth>(tile, b, b_extent, h, key, empty, tombstone);
          removed += std::uint64_t{removed_second} << 32;
        }
      }
    } else {
      auto hit = valid ? probe<QueryWidth>(tile, a, a_extent, h, key, empty) : probe_hit{};
      if (!hit && two && valid) { hit = probe<QueryWidth>(tile, b, b_extent, h, key, empty); }
      if constexpr (Contains) {
        if (tile.thread_rank() == 0) { *(output + i) = static_cast<bool>(hit); }
      } else {
        auto const value = hit ? tile.shfl(cuda::std::bit_cast<slot_value>(hit.bits).second, hit.owner)
                               : miss;
        if (tile.thread_rank() == 0) { *(output + i) = value; }
      }
    }
  }

  if constexpr (Erase) {
    // The launch admits at most UINT32_MAX queries, so the two counters sum independently.
    using reducer = cub::BlockReduce<std::uint64_t, block_size>;
    __shared__ typename reducer::TempStorage scratch;
    auto const total = reducer(scratch).Sum(removed);
    if (threadIdx.x == 0) {
      auto const low  = static_cast<std::uint32_t>(total);
      auto const high = static_cast<std::uint32_t>(total >> 32);
      if (low) { a_count->fetch_add(low, cuda::memory_order_relaxed); }
      if (two && high) { b_count->fetch_add(high, cuda::memory_order_relaxed); }
    }
  }
}

template <class KeyOut, class ValueOut, class View, class Counter>
CUCO_KERNEL __launch_bounds__(block_size) void gather(View view, std::size_t n, KeyOut keys,
                                                      ValueOut values, Counter* counter,
                                                      std::int32_t empty, std::int32_t erased)
{
  using scan = cub::BlockScan<unsigned, block_size>;
  __shared__ typename scan::TempStorage scratch;
  __shared__ std::size_t begin;
  auto const stride = static_cast<std::size_t>(gridDim.x) * gather_tile_size;
  using storage_slot = cuda::std::remove_cv_t<cuda::std::remove_pointer_t<decltype(view.get_slots())>>;
  auto* slots = reinterpret_cast<slot_bits*>(const_cast<storage_slot*>(view.get_slots()));
  for (auto base = static_cast<std::size_t>(blockIdx.x) * gather_tile_size; base < n; base += stride) {
    slot_value local[gather_items_per_thread];
    unsigned occupied[gather_items_per_thread];
    unsigned offsets[gather_items_per_thread];
    #pragma unroll
    for (int i = 0; i < gather_items_per_thread; ++i) {
      auto const index = base + threadIdx.x * gather_items_per_thread + i;
      local[i] = index < n
                   ? cuda::std::bit_cast<slot_value>(
                       slot_atomic{slots[index]}.load(cuda::memory_order_relaxed))
                   : slot_value{empty, 0};
      occupied[i] = local[i].first != empty && local[i].first != erased;
    }
    unsigned count;
    scan(scratch).ExclusiveSum(occupied, offsets, count);
    if (threadIdx.x == 0 && count != 0) {
      begin = counter->fetch_add(count, cuda::memory_order_relaxed);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < gather_items_per_thread; ++i) {
      if (occupied[i]) {
        keys[begin + offsets[i]] = local[i].first;
        values[begin + offsets[i]] = local[i].second;
      }
    }
    __syncthreads();
  }
}

template <int QueryWidth>
inline int packed_grid(std::int64_t n)
{
  auto const tiles_per_block = block_size / QueryWidth;
  auto const blocks = (n + tiles_per_block - 1) / tiles_per_block;
  return static_cast<int>(cuda::std::min<std::int64_t>(blocks, max_blocks));
}

#if !defined(__HIP_PLATFORM_NVIDIA__) && !defined(__HIP_PLATFORM_NVCC__)
struct unpack_erase_key {
  __host__ __device__ std::int32_t operator()(std::uint64_t record) const noexcept
  {
    return cuda::std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(record));
  }
};

template <class InputIt, class Hash>
CUCO_KERNEL __launch_bounds__(block_size) void pack_erase_keys(
  InputIt first, std::int64_t n, slot_extent extent, Hash hash, std::uint64_t* records)
{
  auto const stride = static_cast<std::int64_t>(gridDim.x) * block_size;
  for (auto i = static_cast<std::int64_t>(blockIdx.x) * block_size + threadIdx.x; i < n;
       i += stride) {
    auto const key = static_cast<std::int32_t>(*(first + i));
    auto const index = extent.initial(hash(key));
    records[i] = (std::uint64_t{index} << 32) | cuda::std::bit_cast<std::uint32_t>(key);
  }
}

struct erase_scratch_deleter {
  cudaStream_t stream;
  void operator()(void* ptr) const noexcept { (void)hipFreeAsync(ptr, stream); }
};

using erase_scratch = std::unique_ptr<void, erase_scratch_deleter>;

inline constexpr unsigned erase_sample_size = 2048;

template <class InputIt, class View, class Hash, class Counter>
CUCO_KERNEL __launch_bounds__(block_size) void sample_erase_working_set(
  InputIt first,
  std::int64_t n,
  View a,
  View b,
  slot_extent extent,
  Hash hash,
  std::int32_t erased,
  Counter* result)
{
  constexpr unsigned bitmap_words = 128;
  __shared__ unsigned occupied[bitmap_words];
  if (threadIdx.x < bitmap_words) { occupied[threadIdx.x] = 0; }
  __syncthreads();

  auto* const a_slots = packed_slots(a);
  auto* const b_slots = packed_slots(b);
  auto const step = static_cast<unsigned>(n / erase_sample_size);
  unsigned deleted = 0;
  for (auto i = threadIdx.x; i < erase_sample_size; i += block_size) {
    // Sample once per stratum with a varying offset to avoid aliasing periodic input.
    auto const offset = (i * 0x9e3779b9u + 0x85ebca6bu) % step;
    auto const key = static_cast<std::int32_t>(*(first + i * step + offset));
    auto const h = hash(key);
    auto const bit = h & (bitmap_words * 32 - 1);
    atomicOr(&occupied[bit / 32], 1u << (bit % 32));

    auto const index = extent.initial(h);
    auto const a_key = cuda::std::bit_cast<slot_value>(
      slot_atomic{a_slots[index]}.load(cuda::memory_order_relaxed)).first;
    auto const b_key = cuda::std::bit_cast<slot_value>(
      slot_atomic{b_slots[index]}.load(cuda::memory_order_relaxed)).first;
    deleted += static_cast<unsigned>(a_key == erased) + static_cast<unsigned>(b_key == erased);
  }
  __syncthreads();

  // At most 2,048 set bits and 4,096 deleted slots, so both counts fit in 16 bits.
  auto const set_bits = threadIdx.x < bitmap_words ? __popc(occupied[threadIdx.x]) : 0;
  using reducer = cub::BlockReduce<unsigned, block_size>;
  __shared__ typename reducer::TempStorage scratch;
  auto const total = reducer(scratch).Sum((deleted << 16) | static_cast<unsigned>(set_bits));
  if (threadIdx.x == 0) { result->store(total, cuda::memory_order_relaxed); }
}

template <class InputIt, class View, class Hash, class Counter>
erase_scratch try_erase_grouped(InputIt first,
                                std::int64_t n,
                                View a,
                                View b,
                                slot_extent extent,
                                Hash hash,
                                std::int32_t empty,
                                std::int32_t erased,
                                std::int32_t miss,
                                Counter* a_count,
                                Counter* b_count,
                                cudaStream_t stream)
{
  // Amortize staging across a large batch. Equal extents give the same initial slots
  // in both submaps, so grouping by address makes both probe streams local.
  if (n < (1 << 23) || n > INT32_MAX || extent.size < (12u << 20)) {
    return erase_scratch{nullptr, {stream}};
  }

  sample_erase_working_set<<<1, block_size, 0, stream>>>(first, n, a, b, extent, hash, erased,
                                                       a_count);
  std::size_t sample = 0;
  CUCO_CUDA_TRY(cudaMemcpyAsync(&sample, a_count, sizeof(sample), cudaMemcpyDeviceToHost, stream));
  CUCO_CUDA_TRY(cudaStreamSynchronize(stream));
  CUCO_CUDA_TRY(cudaMemsetAsync(a_count, 0, sizeof(Counter), stream));
  // Concentrated queries already reuse nearby slots. Numerous tombstones lengthen probe
  // sequences beyond the locality of the starting slots. The sample only chooses a kernel.
  auto const set_bits = sample & 0xffffu;
  auto const deleted = sample >> 16;
  if (set_bits < erase_sample_size / 4 || deleted >= erase_sample_size / 6) {
    return erase_scratch{nullptr, {stream}};
  }

  auto const group_bits = extent.size >= (1u << 25) ? 8 : (extent.size >= (1u << 24) ? 7 : 6);
  auto const end_bit = 32 + cuda::std::bit_width(extent.size - 1);
  auto const begin_bit = end_bit - group_bits;
  auto const items = static_cast<int>(n);
  std::size_t scratch_bytes = 0;
  hipcub::DoubleBuffer<std::uint64_t> records{nullptr, nullptr};
  CUCO_CUDA_TRY(hipcub::DeviceRadixSort::SortKeys(
    nullptr, scratch_bytes, records, items, begin_bit, end_bit, stream));

  constexpr std::uintptr_t alignment = 256;
  auto const records_bytes = 2 * static_cast<std::size_t>(n) * sizeof(std::uint64_t);
  void* arena = nullptr;
  auto const status = hipMallocAsync(&arena, records_bytes + scratch_bytes + alignment - 1, stream);
  if (status == hipErrorOutOfMemory || status == hipErrorNotSupported ||
      status == hipErrorInvalidValue) {
    (void)hipGetLastError();
    return erase_scratch{nullptr, {stream}};
  }
  CUCO_CUDA_TRY(status);
  erase_scratch storage{arena, {stream}};
  auto* const input = static_cast<std::uint64_t*>(arena);
  records = hipcub::DoubleBuffer<std::uint64_t>{input, input + n};
  auto const scratch_begin = reinterpret_cast<std::uintptr_t>(input + 2 * n);
  auto* const scratch =
    reinterpret_cast<void*>((scratch_begin + alignment - 1) & ~(alignment - 1));

  // Erase returns a count and is independent of key order. Keep the original key packed
  // with its initial slot so the sort can move both in a single stream of records.
  auto const grid = cuda::std::min<std::int64_t>((n + block_size - 1) / block_size, 8192);
  pack_erase_keys<<<grid, block_size, 0, stream>>>(first, n, extent, hash, input);
  CUCO_CUDA_TRY(hipGetLastError());
  CUCO_CUDA_TRY(hipcub::DeviceRadixSort::SortKeys(
    scratch, scratch_bytes, records, items, begin_bit, end_bit, stream));
  auto const keys =
    thrust::make_transform_iterator(thrust::device_pointer_cast(records.Current()), unpack_erase_key{});
  query<true, false, probe_width, true>
    <<<packed_grid<probe_width>(n), block_size, 0, stream>>>(
      keys, n, keys, a, b, extent, extent, true, hash, empty, erased, miss, a_count, b_count);
  CUCO_CUDA_TRY(hipGetLastError());
  return storage;
}
#endif

struct precomputed_hash {
  std::uint32_t value;

  __device__ std::uint32_t operator()(std::int32_t) const noexcept { return value; }
};

template <bool CheckOther, class InputIt, class TargetView, class OtherView, class Hash, class Counter>
CUCO_KERNEL __launch_bounds__(block_size) void insert(InputIt first,
                                                       std::int64_t n,
                                                       TargetView target,
                                                       OtherView other,
                                                       slot_extent other_extent,
                                                       Hash hash,
                                                       Counter* counter)
{
  auto const tile = cooperative_groups::tiled_partition<probe_width>(
    cooperative_groups::this_thread_block());
  auto const start = (static_cast<std::int64_t>(blockIdx.x) * block_size + threadIdx.x) / probe_width;
  auto const stride = static_cast<std::int64_t>(gridDim.x) * block_size / probe_width;
  std::size_t successes = 0;

  for (auto i = start; i < n; i += stride) {
    slot_value const value = *(first + i);
    auto const hashed = hash(value.first);
    if constexpr (CheckOther) {
      if (probe<probe_width>(
            tile, other, other_extent, hashed, value.first, other.get_empty_key_sentinel())) {
        continue;
      }
    }
    auto const inserted =
      target.insert(tile, value, precomputed_hash{hashed}, cuda::std::equal_to<std::int32_t>{});
    if (tile.thread_rank() == 0) { successes += inserted; }
  }

  using reduce = cub::BlockReduce<std::size_t, block_size>;
  __shared__ typename reduce::TempStorage scratch;
  auto const total = reduce(scratch).Sum(successes);
  if (threadIdx.x == 0 && total != 0) {
    counter->fetch_add(total, cuda::memory_order_relaxed);
  }
}

template <class InputIt, class TargetView, class OtherView, class Hash, class Counter>
void launch_insert(InputIt first, std::int64_t n, TargetView target, OtherView other,
                   slot_extent other_extent, bool check_other, Hash hash, Counter* counter,
                   cudaStream_t stream)
{
  auto const grid = packed_grid<probe_width>(n);
  if (check_other) {
    insert<true><<<grid, block_size, 0, stream>>>(first, n, target, other, other_extent,
                                                 hash, counter);
  } else {
    insert<false><<<grid, block_size, 0, stream>>>(first, n, target, other, other_extent,
                                                  hash, counter);
  }
}

inline constexpr int find_keys_per_tile = 2;
inline constexpr int find_keys_per_block = block_size / probe_width * find_keys_per_tile;

template <class InputIt, class OutputIt, class View, class Hash>
CUCO_KERNEL __launch_bounds__(block_size) void find_pairs(InputIt first,
                                                           std::int64_t n,
                                                           std::uint64_t chunk,
                                                           OutputIt output,
                                                           View a,
                                                           View b,
                                                           slot_extent a_extent,
                                                           slot_extent b_extent,
                                                           bool two,
                                                           Hash hash,
                                                           std::int32_t empty,
                                                           std::int32_t erased,
                                                           std::int32_t miss)
{
  auto const tile = cooperative_groups::tiled_partition<probe_width>(
    cooperative_groups::this_thread_block());
  auto const lane = tile.thread_rank();
  auto const begin = blockIdx.x * chunk;
  auto const limit = cuda::std::min(static_cast<std::uint64_t>(n), begin + chunk);
  auto const start = begin + (threadIdx.x / probe_width) * find_keys_per_tile;
  auto* a_slots = packed_slots(a);
  auto* b_slots = packed_slots(b);

  for (auto i = start; i < limit; i += find_keys_per_block) {
    auto const has_second = i + 1 < limit;
    auto const key0       = static_cast<std::int32_t>(*(first + i));
    auto const key1       = has_second ? static_cast<std::int32_t>(*(first + i + 1)) : empty;
    auto const hash0      = hash(key0);
    auto const hash1      = hash(key1);
    auto const valid0     = key0 != empty && key0 != erased;
    auto const valid1     = key1 != empty && key1 != erased;

    // Issue the initial loads together so independent probes can overlap their read latency.
    auto const initial0 =
      valid0 ? read_window(a_slots, a_extent, hash0, lane) : probe_window{};
    auto const initial1 =
      valid1 ? read_window(a_slots, a_extent, hash1, lane) : probe_window{};
    auto hit0 = valid0 ? resolve_window(tile, a_extent, initial0, key0, empty) : probe_hit{};
    auto hit1 = valid1 ? resolve_window(tile, a_extent, initial1, key1, empty) : probe_hit{};

    if (two) {
      auto const search0 = valid0 && !hit0;
      auto const search1 = valid1 && !hit1;
      auto const next0 = search0 ? read_window(b_slots, b_extent, hash0, lane) : probe_window{};
      auto const next1 = search1 ? read_window(b_slots, b_extent, hash1, lane) : probe_window{};
      if (search0) { hit0 = resolve_window(tile, b_extent, next0, key0, empty); }
      if (search1) { hit1 = resolve_window(tile, b_extent, next1, key1, empty); }
    }

    auto const value0 = hit0
                          ? tile.shfl(cuda::std::bit_cast<slot_value>(hit0.bits).second, hit0.owner)
                          : miss;
    auto const value1 = hit1
                          ? tile.shfl(cuda::std::bit_cast<slot_value>(hit1.bits).second, hit1.owner)
                          : miss;
    if (lane == 0) {
      *(output + i) = value0;
      if (has_second) { *(output + i + 1) = value1; }
    }
  }
}

template <bool Erase, bool Contains = false, class InputIt, class OutputIt,
          class View, class Hash, class Counter>
void launch_query(InputIt first, std::int64_t n, OutputIt output, View a, View b,
                  slot_extent a_extent, slot_extent b_extent, bool two, Hash hash,
                  std::int32_t empty, std::int32_t erased, std::int32_t miss,
                  Counter* a_count, Counter* b_count, cudaStream_t stream)
{
  if constexpr (!Contains) {
    constexpr auto slots_per_l2 = (8u << 20) / sizeof(slot_bits);
    auto const slots = static_cast<std::uint64_t>(a_extent.size) + (two ? b_extent.size : 0);
    if constexpr (!Erase) {
      // Overlap reads for large working sets with enough queries to amortize the
      // paired loop. Two large submaps benefit at lower query density because
      // misses in the first submap introduce another dependent load.
      auto const min_slots = (two ? 32 : 6) * slots_per_l2;
      auto const slots_per_query = two ? 6u : 4u;
      if (n >= (1 << 20) && slots >= min_slots &&
          static_cast<std::uint64_t>(n) >= slots / slots_per_query) {
        auto const pairs = n / 2 + n % 2;
        auto const grid = packed_grid<probe_width>(pairs);
        auto const keys_per_grid = static_cast<std::int64_t>(grid) * find_keys_per_block;
        auto const rounds = n / keys_per_grid + (n % keys_per_grid != 0);
        // Keep each block's requests contiguous even when the grid is capped.
        auto const chunk = static_cast<std::uint64_t>(rounds) * find_keys_per_block;
        find_pairs<<<grid, block_size, 0, stream>>>(
          first, n, chunk, output, a, b, a_extent, b_extent, two, hash, empty, erased, miss);
        return;
      }
    }
    // Within this working set, assigning each lane two reads increases the number
    // of independent queries per wave. Wider tiles sustain larger random reads.
    if (n >= (1 << 18) && slots >= slots_per_l2 && slots <= 4 * slots_per_l2) {
      query<Erase, Contains, 2><<<packed_grid<2>(n), block_size, 0, stream>>>(
        first, n, output, a, b, a_extent, b_extent, two, hash, empty, erased, miss, a_count, b_count);
      return;
    }
  }
  query<Erase, Contains, probe_width><<<packed_grid<probe_width>(n), block_size, 0, stream>>>(
    first, n, output, a, b, a_extent, b_extent, two, hash, empty, erased, miss, a_count, b_count);
}

}  // namespace cuco::detail::dynamic_gfx938
