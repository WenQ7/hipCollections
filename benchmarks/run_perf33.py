#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import subprocess


def run_case(binary, args, result):
    log = result.with_suffix(".log")
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(
            [str(binary), *args, "--json", str(result)],
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    document = json.loads(result.read_text(encoding="utf-8"))
    states = [state for bench in document["benchmarks"] for state in bench["states"] or []]
    if len(states) != 1 or states[0]["is_skipped"]:
        raise RuntimeError(f"Expected one completed benchmark state in {result}")
    summaries = {entry["tag"]: entry for entry in states[0]["summaries"]}
    gpu_time = summaries["nv/cold/time/gpu/mean"]
    seconds = float(next(entry["value"] for entry in gpu_time["data"] if entry["name"] == "value"))
    if not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError(f"Invalid GPU time in {result}")
    return seconds


def main():
    parser = argparse.ArgumentParser(description="Run hipCollections benchmarks from a workload manifest")
    parser.add_argument("build_dir", type=Path, help="CMake build directory")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to the workload manifest")
    parser.add_argument("--output", type=Path, required=True, help="Directory for NVBench JSON and CSV")
    parser.add_argument("--device", type=int, default=0, help="NVBench device index")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--case", action="append", default=[], help="Run only these case IDs")
    args = parser.parse_args()
    if args.rounds < 1 or args.device < 0:
        parser.error("--rounds must be positive and --device cannot be negative")

    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    unknown = set(args.case) - {case["id"] for case in cases}
    if unknown:
        parser.error(f"Unknown case IDs: {', '.join(sorted(unknown))}")
    cases = [case for case in cases if not args.case or case["id"] in args.case]

    binaries = args.build_dir.resolve() / "benchmarks"
    for case in cases:
        binary = binaries / case["target"]
        if not binary.is_file():
            parser.error(f"Build the benchmark target {case['target']} first")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples = {case["id"]: [] for case in cases}
    for round_index in range(args.rounds):
        for case in cases:
            case_id = case["id"]
            result = output / f"{round_index + 1}-{case_id}.json"
            seconds = run_case(
                binaries / case["target"],
                ["-d", str(args.device), *case["args"]],
                result,
            )
            samples[case_id].append(seconds)
            print(f"{case_id} round {round_index + 1}: {seconds * 1_000:.3f} ms", flush=True)

    with (output / "perf33.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "target", "rounds", "gpu_ms", "billion_items_per_second"])
        for case in cases:
            seconds = median(samples[case["id"]])
            writer.writerow([
                case["id"], case["target"], args.rounds, seconds * 1_000,
                case["items"] / seconds / 1_000_000_000,
            ])


if __name__ == "__main__":
    main()
