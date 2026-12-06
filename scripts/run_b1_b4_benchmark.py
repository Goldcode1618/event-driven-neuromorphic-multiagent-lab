#!/usr/bin/env python3
"""CLI runner for the unified B1-B4 benchmark harness, power metrology, and tamper suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuromorphic_cortex.benchmark_harness import run_b1_b4_benchmark  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the B1-B4 heterogeneous reflex-to-cortex benchmark and audit suite."
    )
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument(
        "--dataset",
        choices=["telemetry_20677", "tsb_ad", "smd", "swat"],
        default="telemetry_20677",
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1618)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_b1_b4_benchmark(
        mode=args.mode,
        dataset_name=args.dataset,
        dataset_path=args.dataset_path,
        seed=args.seed,
    )
    payload = json.dumps(report, indent=2)
    if args.output_json is not None:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
