#!/usr/bin/env python3
"""Repeat the three-process loopback benchmark across fresh process starts."""
from __future__ import annotations

import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "repeated_2048"
MODES = ("unpadded", "padded_raw", "padded_blind")
REPEATS = 5
N_RECORDS = 50


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    aggregate_only = sys.argv[1:] == ["--aggregate-only"]
    if len(sys.argv) > 1 and not aggregate_only:
        raise SystemExit("usage: run_repeated.py [--aggregate-only]")
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    reference_samples = {}
    for repeat in range(1, REPEATS + 1):
        run_dir = OUT / f"run_{repeat:02d}"
        order = MODES[(repeat - 1) % 3:] + MODES[:(repeat - 1) % 3]
        cmd = [sys.executable, str(HERE / "run_distributed_route.py"),
               "--dataset", "both", "--budgets", "0.5",
               "--padding-budget", "0.6", "--key-bits", "2048",
               "--modes", ",".join(order), "--n-records", str(N_RECORDS),
               "--output-dir", str(run_dir)]
        if not aggregate_only:
            print(f"RUN {repeat}/{REPEATS}, order={','.join(order)}", flush=True)
            subprocess.run(cmd, check=True)
        detail = read_csv(run_dir / "request_details.csv")
        summary = read_csv(run_dir / "summary.csv")
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        if len(detail) != 2 * len(MODES) * N_RECORDS or len(summary) != 2 * len(MODES):
            raise AssertionError(f"Incomplete run {repeat}")
        for dataset in ("german", "default"):
            indices = metadata["datasets"][dataset]["sample_indices"]
            if dataset in reference_samples and indices != reference_samples[dataset]:
                raise AssertionError("Repeated runs used different test samples")
            reference_samples[dataset] = indices
            d = metadata["datasets"][dataset]["feature_count"]
            k = metadata["datasets"][dataset]["target_encrypted_slots"]
            for mode in MODES:
                rows = [row for row in detail if row["dataset"] == dataset and row["mode"] == mode]
                if len(rows) != N_RECORDS or max(float(r["abs_score_error"]) for r in rows) > 1e-10:
                    raise AssertionError(f"Incorrect score in {dataset} {mode} run {repeat}")
                if mode != "unpadded":
                    if any(int(r["route_width"]) != d + k or int(r["visible_encrypted"]) != k
                           for r in rows):
                        raise AssertionError("Padded route shape changed")
                    if len({r["route_request_bytes"] for r in rows}) != 1:
                        raise AssertionError("Padded route request length changed")
        for row in summary:
            row["repeat"] = repeat
            row["order"] = ",".join(order)
            all_rows.append(row)
        write_csv(OUT / "run_level.csv", all_rows)
        print(f"Audited {len(detail)} exact scores in run {repeat}", flush=True)

    aggregate = []
    for dataset in ("german", "default"):
        baseline = [r for r in all_rows if r["dataset"] == dataset and r["mode"] == "unpadded"]
        for mode in MODES:
            rows = [r for r in all_rows if r["dataset"] == dataset and r["mode"] == mode]
            if len(rows) != REPEATS:
                raise AssertionError("Missing independent run")
            times = [float(r["end_to_end_s_mean"]) * 1000 for r in rows]
            bytes_ = [float(r["total_wire_bytes_mean"]) / 1024 for r in rows]
            deltas = [(float(r["end_to_end_s_mean"]) - float(b["end_to_end_s_mean"])) * 1000
                      for r, b in zip(rows, baseline)]
            aggregate.append({
                "dataset": dataset, "mode": mode, "key_bits": 2048,
                "budget": 0.5, "repeats": REPEATS, "requests": REPEATS * N_RECORDS,
                "real_encrypted": rows[0]["real_encrypted"],
                "visible_encrypted": rows[0]["visible_encrypted"],
                "route_width": rows[0]["route_width"],
                "latency_ms_mean": statistics.mean(times),
                "latency_ms_run_sd": statistics.stdev(times),
                "wire_KiB_mean": statistics.mean(bytes_),
                "wire_KiB_run_sd": statistics.stdev(bytes_),
                "paired_latency_delta_ms_mean": statistics.mean(deltas),
                "paired_latency_delta_ms_run_sd": statistics.stdev(deltas),
                "weight_match_bacc_mean": (statistics.mean(float(r["weight_match_bacc"]) for r in rows)
                                           if mode != "unpadded" else ""),
                "rf_bacc_mean": (statistics.mean(float(r["rf_bacc"]) for r in rows)
                                 if mode != "unpadded" else ""),
                "max_run_p95_score_error": max(float(r["abs_score_error_p95"]) for r in rows),
            })
    write_csv(OUT / "aggregate.csv", aggregate)
    (OUT / "audit.json").write_text(json.dumps({
        "repeats": REPEATS, "n_records_per_dataset_mode": N_RECORDS,
        "total_exact_score_checks": REPEATS * 2 * len(MODES) * N_RECORDS,
        "fixed_samples": reference_samples,
        "checks": ["exact quantized score", "padded width", "padded ciphertext count",
                   "padded serialized request length", "identical held-out samples"]
    }, indent=2), encoding="utf-8")
    for row in aggregate:
        print(f"{row['dataset']} {row['mode']}: "
              f"{row['latency_ms_mean']:.1f} ± {row['latency_ms_run_sd']:.1f} ms; "
              f"{row['wire_KiB_mean']:.2f} ± {row['wire_KiB_run_sd']:.2f} KiB", flush=True)


if __name__ == "__main__":
    main()
