/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuco/detail/probing_scheme/gfx938_bucket_divisor.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/atomic>
#include <cuda/std/bit>

#include <cstddef>
#include <cstdint>

namespace cuco::detail::dynamic_map_ns {

// The new table starts empty and only receives inserts. A key cannot be beyond an
// empty slot on its probe path, so a failed CAS can continue at the next slot.
template <int BlockSize, bool TryHomeFirst, class InputIt, class Slot, class Hash>
CUCO_KERNEL __launch_bounds__(BlockSize) void insert_into_fresh_table(
  InputIt first,
  cuco::detail::index_type n,
  Slot* slots,
  gfx938_bucket_divisor windows,
  Hash hash,
  std::int32_t empty_key,
  std::int32_t erased_key,
  std::int32_t empty_value)
{
  using bits_type   = std::uint64_t;
  using atomic_slot = cuda::atomic_ref<bits_type, cuda::thread_scope_device>;
  static_assert(alignof(Slot) >= atomic_slot::required_alignment);
  constexpr int slots_per_window = 4;

  auto const stride = cuco::detail::grid_stride();
  for (auto i = cuco::detail::global_thread_id(); i < n; i += stride) {
    Slot const value{*(first + i)};
    if (value.first == empty_key || value.first == erased_key) { continue; }

    auto const home    = windows.remainder(hash(value.first));
    auto const desired = cuda::std::bit_cast<bits_type>(value);
    int start_slot = 0;
    if constexpr (TryHomeFirst) {
      // Incoming assignments run before old entries migrate. Claim an empty home slot
      // directly and use the failed CAS result to recognize a duplicate.
      auto* address = slots + std::size_t{home} * slots_per_window;
      auto atom = atomic_slot{*reinterpret_cast<bits_type*>(address)};
      auto expected = cuda::std::bit_cast<bits_type>(Slot{empty_key, empty_value});
      if (atom.compare_exchange_strong(expected, desired, cuda::memory_order_relaxed) ||
          cuda::std::bit_cast<Slot>(expected).first == value.first) {
        continue;
      }
      start_slot = 1;
    }
    auto window        = home;
    bool done          = false;
    do {
#pragma unroll
      for (int slot = 0; slot < slots_per_window; ++slot) {
        if constexpr (TryHomeFirst) {
          if (slot < start_slot) { continue; }
        }
        auto* address  = slots + std::size_t{window} * slots_per_window + slot;
        auto atom      = atomic_slot{*reinterpret_cast<bits_type*>(address)};
        auto observed = atom.load(cuda::memory_order_relaxed);
        auto const key = cuda::std::bit_cast<Slot>(observed).first;
        if (key == value.first ||
            (key == empty_key &&
             (atom.compare_exchange_strong(observed, desired, cuda::memory_order_relaxed) ||
              cuda::std::bit_cast<Slot>(observed).first == value.first))) {
          done = true;
          break;
        }
      }
      if (done) { break; }
      if constexpr (TryHomeFirst) { start_slot = 0; }
      if (++window == windows.divisor) { window = 0; }
    } while (window != home);
  }
}

}  // namespace cuco::detail::dynamic_map_ns
