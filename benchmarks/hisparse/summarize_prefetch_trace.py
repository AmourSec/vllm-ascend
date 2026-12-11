# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize each TP1 torch_npu profiler task_time.csv under a trace directory.

Run: python3 benchmarks/hisparse/summarize_prefetch_trace.py TRACE_DIR
For a raw *_ascend_pt directory, export the text tables with
torch_npu.profiler.profiler.analyse(str(raw_dir), max_process_number=1, export_type="text").

task_us sums task durations. busy_us takes their union across streams.
exposed_us is time in this category without an overlapping kernel or DMA in
another category. Stream waits are passive. MODEL_EXECUTE and MODEL_WAIT_COMPLETE
wrap graph execution and are excluded. A device timeline alone cannot attribute
CPU mailbox polling, untraced driver copies or the end-to-end critical path.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

_CATEGORIES = ("sparse_copy", "plan", "mailbox", "stream_wait", "other_device_copy", "other_kernel")


def _category(name, kind):
    name, kind = name.lower(), kind.upper()
    if kind.startswith("MODEL_"):
        return None
    if "WAIT" in kind or "valuewait" in name:
        return "stream_wait"
    if any(
        tag in name
        for tag in ("mailbox", "reserve_prefetch", "save_prefetch_inputs", "select_prefetch_packet", "mapped_prefetch")
    ):
        return "mailbox"
    if not (kind.startswith(("KERNEL", "AI_", "MIX_AI")) or kind in {"AIV", "AIC"}):
        return "other_device_copy" if "MEMCPY" in kind else None
    if "sparse_copy_kernel" in name:
        return "sparse_copy"
    if "sparsekvplan" in name or "sparse_kv_plan" in name or name in {"_prepare", "_publish"}:
        return "plan"
    return "other_kernel"


def summarize(path):
    changes = defaultdict(Counter)
    task_us = Counter()
    names = defaultdict(Counter)
    device_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        needed = {"Device_id", "kernel_name", "kernel_type", "task_start(us)", "task_stop(us)"}
        if not needed.issubset(rows.fieldnames or ()):
            raise ValueError(f"Unsupported task_time.csv columns in {path}: {rows.fieldnames}")
        for row in rows:
            name, kind = row["kernel_name"], row["kernel_type"]
            category = _category(name, kind)
            if category is None:
                continue
            device_ids.add(row["Device_id"])
            start, end = (Decimal(row[key].strip()) for key in ("task_start(us)", "task_stop(us)"))
            if end < start:
                raise ValueError(f"Negative task duration in {path}: {name}")
            changes[start][category] += 1
            changes[end][category] -= 1
            task_us[category] += end - start
            names[category][name if name != "N/A" else kind] += 1
    if not changes or len(device_ids) != 1:
        raise ValueError(f"Expected a device timeline for one NPU in {path}, got {device_ids}")
    active, busy, exposed = Counter(), Counter(), Counter()
    previous = min(changes)
    for point, updates in sorted(changes.items()):
        duration = point - previous
        running = {category for category, count in active.items() if count}
        for category in running:
            busy[category] += duration
            if not running.difference((category, "stream_wait")):
                exposed[category] += duration
        active.update(updates)
        previous = point
    return {
        "source": str(path),
        "span_us": float(previous - min(changes)),
        "categories": {
            k: {
                "tasks": sum(names[k].values()),
                "task_us": float(task_us[k]),
                "busy_us": float(busy[k]),
                "exposed_us": float(exposed[k]),
                "top_names": names[k].most_common(8),
            }
            for k in _CATEGORIES
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    paths = [args.trace] if args.trace.is_file() else sorted(args.trace.rglob("task_time.csv"))
    if not paths:
        paths = sorted(args.trace.rglob("task_time_*.csv"))
    if not paths:
        parser.error("No task_time.csv found. Export the *_ascend_pt directory as text first (see --help).")
    print(json.dumps([summarize(path) for path in paths], indent=2))
