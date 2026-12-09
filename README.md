<!---
Modifications Copyright (c) 2024-2026 Advanced Micro Devices, Inc.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
-->

# hipCollections
Header-only library of GPU-accelerated, concurrent data structures.
This is a port of the original CUDA version at https://github.com/NVIDIA/cuCollections to HIP in order to enable support for AMD GPUs.

# Requirements
- ROCm and HIP 7.2.3 (must include `rocthrust-dev` and `hipcub`)
- CMake 3.23.1 or higher (for building the tests)
- git (for getting `libhipcxx`)
- gfx90a, gfx942, gfx950
- Tested on AMD Instinct MI210, MI250, MI300X, MI325X, and MI355X accelerators.
- Linux distribution (tested presently with Ubuntu 24.04, 22.04)

> [!NOTE]
> If `rocthrust-dev` and `hipcub` is not part of your ROCm installation, you can
install them easily in Ubuntu via apt (e.g. sudo apt-get install rocthrust-dev). 

# How to build the tests

To get started, please have a look at the build script we use for CI at `ci/gpu/build_hip.sh`.
As hipCo is a header-only library, you will usually configure your build system to include the hipCo headers.
In order to build some standalone tests, please run the following from the root directory (to build for AMD GPUs):

`mkdir build && cd build && cmake .. && cmake --build .`

## 33-case performance comparison

Build the NVBench targets for the HCU architecture in use, then run the workload
manifest. The runner writes raw NVBench results and a CSV with GPU times and throughput.

```bash
cmake -S . -B build -DBUILD_BENCHMARKS=ON -DCMAKE_HIP_ARCHITECTURES=gfx938
cmake --build build --parallel
python3 benchmarks/run_perf33.py build --output perf33-results --rounds 2
```

## Experimental single-table dynamic map

Include `<cuco/experimental/dynamic_map.cuh>` and instantiate
`cuco::experimental::dynamic_map<Key, T>` to opt into a single backing table.
Use `reserve(n)` before bulk insertion to provision for `n` live keys at up to
50% load. An automatic growth rehash moves the live entries, synchronizes the
supplied stream, and temporarily holds both the old and new allocations.
The existing `cuco::dynamic_map<Key, T>` uses multiple submaps.

# Current Limitations
- No support for Windows.
- No support for CUDA backend of HIP has been added yet.
- On BW1101 (gfx938, DTK 26.10), HyperLogLog uses shared memory for sketches that fit the
  kernel's default per-block budget. Larger sketches use global memory when extra
  shared memory is unavailable.
