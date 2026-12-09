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

# hipCollections-das

## Overview

hipCollections-das is a header-only C++ library for Hygon HCUs, based on ROCm hipCollections.
It provides concurrent hash tables and sets, hash functions, Bloom filters, Roaring bitmaps,
and HyperLogLog for bulk lookups, membership filtering, and cardinality estimation.

## Upstream Project

- The upstream repository is [ROCm/hipCollections](https://github.com/ROCm/hipCollections).
- The baseline is commit [`401e21a775bf9b4ef0bf0c8dd00b649d9dd3622f`](https://github.com/ROCm/hipCollections/commit/401e21a775bf9b4ef0bf0c8dd00b649d9dd3622f)
  on `amd-develop`.
- ROCm hipCollections is an Apache-2.0-licensed HIP port of [NVIDIA/cuCollections](https://github.com/NVIDIA/cuCollections).

## HCU Adaptation

- Supports the Hygon DTK and AICC build environment on Linux. Builds and benchmarks have been
  validated on `gfx936` and `gfx938` with the DTK 26.10 series.
- Optimizes bulk hash-table probing and growth, hashing, Bloom filter construction and membership
  queries, Roaring bitmap membership checks, and HyperLogLog updates.

## Build and Integration

Build on Linux with the DTK runtime configured. Use AICC, CMake 3.23.1 or later, Ninja, Git,
and versions of HIP, rocThrust, hipCUB, and libhipcxx that match your DTK release.
CMake may download missing dependencies during configuration.

Set `CMAKE_HIP_ARCHITECTURES` to your target architecture, `gfx936` or `gfx938`.
The library uses the `cuco` namespace. To use the installed library in a CMake project,
add the installation prefix to `CMAKE_PREFIX_PATH`, call `find_package(cuco CONFIG REQUIRED)`,
and link against `cuco::cuco`. See the [static_map example](examples/static_map/host_bulk_example.cu)
for bulk insertion and lookup.

To run the tests, configure with `BUILD_TESTS` and `CUCO_DOWNLOAD_ROARING_TESTDATA` set to `ON`.
After building, run `ctest --test-dir build --output-on-failure`.

## Current Limitations

- Linux is the supported operating system. Windows is currently unsupported.
- The supported backend is HIP on Hygon HCUs. The HIP CUDA backend is currently unsupported.
- HyperLogLog bulk updates use a global-memory fallback when the device cannot provide enough shared memory.

## License

This project is distributed under the [Apache License 2.0](LICENSE.TXT).
See [NOTICE.txt](NOTICE.txt) and the individual source files for upstream and third-party
copyright notices and license terms.
