#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def eval_single_run(run_dir: Path) -> Dict[str, float]:
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sp = meta.get("sparse_map", {})
    return {
        "num_maps": float(sp.get("num_maps", 0)),
        "num_keyframes": float(sp.get("num_keyframes", 0)),
        "num_mappoints": float(sp.get("num_mappoints", 0)),
        "mean_track_length": float(sp.get("mean_track_length", 0.0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate sparse map hygiene from run_meta.json.")
    parser.add_argument("--run_dir", type=Path, required=True,
                        help="Single run dir (contains run_meta.json) OR parent dir containing run_* subdirs.")
    args = parser.parse_args()

    if (args.run_dir / "run_meta.json").exists():
        run_dirs = [args.run_dir]
    else:
        run_dirs = sorted(p for p in args.run_dir.glob("run_*") if (p / "run_meta.json").exists())

    if not run_dirs:
        raise FileNotFoundError(f"No run_meta.json found under {args.run_dir}")

    results: List[Dict[str, float]] = []
    for rd in run_dirs:
        m = eval_single_run(rd)
        results.append(m)
        print(f"[{rd.name}] Maps: {int(m['num_maps'])} | KFs: {int(m['num_keyframes'])} | "
              f"MPs: {int(m['num_mappoints'])} | MeanTrackLen: {m['mean_track_length']:.2f}")

    if len(results) > 1:
        def fmt(key: str, prec: int = 1) -> str:
            vals = np.array([r[key] for r in results], dtype=np.float64)
            return f"{np.median(vals):.{prec}f} ± {np.std(vals):.{prec}f}"

        print("\n### Sparse Map Summary (Median ± Std)")
        print("| Runs | Sub-Maps | KeyFrames | MapPoints | Mean Track Length |")
        print("| :---: | :---: | :---: | :---: | :---: |")
        print(f"| {len(results)} | {fmt('num_maps', 1)} | {fmt('num_keyframes', 1)} | "
              f"{fmt('num_mappoints', 1)} | {fmt('mean_track_length', 2)} |")


if __name__ == "__main__":
    main()