#!/usr/bin/env python3

import argparse
import bisect
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# 必须先修正 sys.path，再导入同目录模块并在加载任何 open3d 之前初始化 EGL 环境
EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from vis_instances import ensure_headless_gl_env, make_vis_dirname

ensure_headless_gl_env()

import numpy as np

import eval_map_sparse
import eval_traj


def _read_file_list(path: Path) -> Dict[float, str]:
    items: Dict[float, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                items[float(parts[0])] = parts[1]
    return items


def ensure_associations(dataset_dir: Path, assoc_path: Path, max_diff: float = 0.02) -> bool:
    if assoc_path.exists():
        return True
    rgb_txt = dataset_dir / "rgb.txt"
    depth_txt = dataset_dir / "depth.txt"
    if not (rgb_txt.exists() and depth_txt.exists()):
        return False

    rgb_list = {ts: rel for ts, rel in _read_file_list(rgb_txt).items() if (dataset_dir / rel).is_file()}
    depth_list = {ts: rel for ts, rel in _read_file_list(depth_txt).items() if (dataset_dir / rel).is_file()}
    depth_ts = sorted(depth_list.keys())

    candidates = []
    for t_rgb in rgb_list:
        idx = bisect.bisect_left(depth_ts, t_rgb)
        for j in (idx - 1, idx):
            if 0 <= j < len(depth_ts):
                diff = abs(t_rgb - depth_ts[j])
                if diff < max_diff:
                    candidates.append((diff, t_rgb, depth_ts[j]))

    candidates.sort(key=lambda x: x[0])
    used_rgb, used_depth, matched = set(), set(), []
    for _, t_rgb, t_depth in candidates:
        if t_rgb not in used_rgb and t_depth not in used_depth:
            used_rgb.add(t_rgb)
            used_depth.add(t_depth)
            matched.append((t_rgb, t_depth))

    matched.sort(key=lambda x: x[0])
    with assoc_path.open("w", encoding="utf-8") as f:
        for t_rgb, t_depth in matched:
            f.write(f"{t_rgb:.6f} {rgb_list[t_rgb]} {t_depth:.6f} {depth_list[t_depth]}\n")

    print(f"[AUTO] Generated {assoc_path} ({len(matched)} pairs)")
    return True


def agg_median_std(records: List[Dict[str, Any]], key: str) -> Tuple[float, float]:
    vals = np.array([r[key] for r in records if key in r], dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.median(vals)), float(np.std(vals))


def fmt_ms(med: float, sd: float, prec: int = 4) -> str:
    if np.isnan(med):
        return "-"
    return f"{med:.{prec}f} ± {sd:.{prec}f}"


def run_slam_once(
    bin_path: Path,
    slam_cfg_path: Path,
    dataset_dir: Path,
    assoc_path: Path,
    run_dir: Path,
    save_instances: bool,
) -> None:
    cmd = [str(bin_path), str(slam_cfg_path), str(dataset_dir), str(assoc_path), str(run_dir)]
    if save_instances:
        cmd.append("--save-instances")

    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr.rstrip(), file=sys.stderr)
        raise subprocess.CalledProcessError(res.returncode, cmd, stderr=res.stderr)


def evaluate_single_run(
    run_dir: Path,
    seq: Dict[str, Any],
    dataset: str,
    name: str,
    run_idx: int,
    dataset_dir: Path,
    assoc_path: Path,
    gt_path: Path,
    evaluators: Set[str],
    rpe_delta: float,
    map3d_cfg: Dict[str, Any],
    eval_map_3d: Any,
    o3d: Any,
    gt_pcd_cache: Dict[Path, Any],
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"dataset": dataset, "sequence": name, "run": run_idx}
    traj_path = run_dir / "CameraTrajectory.txt"

    if "traj" in evaluators and traj_path.exists():
        rec.update(eval_traj.eval_single_run(run_dir, gt_path, assoc_path, rpe_delta, is_bonn=(dataset == "bonn")))

    if "sparse" in evaluators and (run_dir / "run_meta.json").exists():
        rec.update(eval_map_sparse.eval_single_run(run_dir))

    if "map3d" in evaluators and seq.get("gt_ply") and traj_path.exists():
        gt_ply = Path(seq["gt_ply"])
        if gt_ply.exists():
            if gt_ply not in gt_pcd_cache:
                gt_pcd_cache[gt_ply] = o3d.io.read_point_cloud(str(gt_ply))
            cam = seq.get("camera", {})
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                int(cam.get("width", 640)), int(cam.get("height", 480)),
                float(cam.get("fx", 542.822841)), float(cam.get("fy", 542.576870)),
                float(cam.get("cx", 315.593520)), float(cam.get("cy", 237.756098)),
            )
            rec.update(eval_map_3d.eval_single_run(
                run_dir, dataset_dir, assoc_path, gt_path, gt_pcd_cache[gt_ply], intrinsic,
                float(map3d_cfg.get("depth_scale", 5000.0)),
                float(map3d_cfg.get("depth_trunc", 4.5)),
                float(map3d_cfg.get("voxel_size", 0.02)),
                int(map3d_cfg.get("stride", 5)),
                float(map3d_cfg.get("inlier_thresh", 0.05)),
            ))

    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("processed_frames", 0) < meta.get("total_frames", 0):
            miss = meta["total_frames"] - meta["processed_frames"]
            print(f"  [WARN] {name} run_{run_idx}: skipped {miss}/{meta['total_frames']} unreadable frames!")

    return rec


def run_sequence_vis(
    dataset: str,
    name: str,
    dataset_dir: Path,
    assoc_path: Path,
    gt_path: Path,
    preset: str,
    run1_dir: Path,
    out_root: Path,
) -> None:
    traj_path = run1_dir / "CameraTrajectory.txt"
    if not traj_path.exists():
        return

    vis_out = out_root / "vis" / make_vis_dirname(dataset, name)

    # 1. 原有稠密几何融合与渲染（保持零侵入）
    subprocess.run([
        sys.executable, str(EVAL_DIR / "vis_dense_map.py"),
        "--dataset_dir", str(dataset_dir),
        "--assoc", str(assoc_path),
        "--ours_traj", str(traj_path),
        "--gt_traj", str(gt_path),
        "--preset", preset,
        "--out_dir", str(vis_out),
    ], check=True)

    # 2. 旁路实例点云与 3D 包围盒渲染（独立子进程隔离 EGL/Filament；无 CSV 时静默跳过兼容旧 baseline）
    if (run1_dir / "map_points_instances.csv").exists():
        subprocess.run([
            sys.executable, str(EVAL_DIR / "vis_instances.py"),
            "--instance_dir", str(run1_dir),
            "--vis_dir", str(vis_out),
        ], check=True)


def write_reports(
    out_root: Path,
    exp_name: str,
    all_runs: List[Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
) -> None:
    if all_runs:
        fieldnames = list(dict.fromkeys(k for r in all_runs for k in r.keys()))
        with (out_root / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_runs)

    if summary_rows:
        with (out_root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

        print(f"\n### Benchmark Summary: `{exp_name}` (Median ± Std)\n")
        print("| Sequence | Runs | ATE RMSE (m) | RPE-t (m) | RPE-r (deg) | Track (%) | Time (ms/f) | MPs / TrackLen | 3D Acc (m) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in summary_rows:
            mp_str = "-" if np.isnan(row["num_mappoints_med"]) else f"{row['num_mappoints_med']:.0f} / {row['mean_track_length_med']:.2f}"
            print(
                f"| {row['sequence']} | {row['runs']} "
                f"| {fmt_ms(row['ate_rmse_med'], row['ate_rmse_std'], 4)} "
                f"| {fmt_ms(row['rpe_trans_med'], row['rpe_trans_std'], 4)} "
                f"| {fmt_ms(row['rpe_rot_med'], row['rpe_rot_std'], 3)} "
                f"| {fmt_ms(row['tracking_rate_med'], row['tracking_rate_std'], 2)} "
                f"| {fmt_ms(row['avg_ms_med'], row['avg_ms_std'], 2)} "
                f"| {mp_str} "
                f"| {fmt_ms(row['acc_mean_m_med'], row['acc_mean_m_std'], 4)} |"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified RayGate-SLAM benchmark orchestrator.")
    parser.add_argument("--config", type=Path, default=EVAL_DIR / "benchmark_config.json",
                        help="Path to benchmark_config.json")
    parser.add_argument("--exp", type=str, default=None, help="Override experiment name")
    parser.add_argument("--bin", type=Path, default=None, help="Override run_rgbd binary path")
    parser.add_argument("--runs", type=int, default=None, help="Override runs per sequence")
    parser.add_argument("--dataset", nargs="*", default=None, help="Filter by dataset (e.g. tum bonn)")
    parser.add_argument("--seq", nargs="*", default=None, help="Filter by sequence name")
    parser.add_argument("--eval", nargs="*", choices=["traj", "sparse", "map3d"], default=None,
                        help="Override active evaluators")
    parser.add_argument("--skip-run", action="store_true",
                        help="Skip executing run_rgbd and evaluate existing outputs offline")
    parser.add_argument("--vis", action="store_true",
                        help="Run dense map and instance sidecar visualization on run_1")
    parser.add_argument("--no-instances", action="store_true",
                        help="Do not pass --save-instances to binary (for legacy baselines)")
    parser.add_argument("--save-instances", action="store_true",
                        help="Pass --save-instances to run_rgbd on every run (without triggering --vis)")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]

    exp_name = args.exp or exp_cfg["name"]
    bin_path = args.bin or Path(exp_cfg["bin"])
    out_root = Path(exp_cfg["output_root"]) / exp_name
    num_runs = args.runs if args.runs is not None else int(exp_cfg["runs"])
    evaluators = set(args.eval if args.eval is not None else exp_cfg.get("evaluators", ["traj", "sparse"]))
    rpe_delta = float(exp_cfg.get("rpe_delta_sec", 1.0))
    map3d_cfg = exp_cfg.get("map3d", {})
    enable_instance_export = (not args.no_instances) and bool(exp_cfg.get("save_instances", True))

    if not args.skip_run and not bin_path.exists():
        print(f"Error: binary not found: {bin_path}", file=sys.stderr)
        return 1

    # 懒加载 eval_map_3d（仅当启用 map3d 时才要求 open3d）
    eval_map_3d = None
    o3d = None
    gt_pcd_cache: Dict[Path, Any] = {}
    if "map3d" in evaluators:
        import eval_map_3d as _em3d
        import open3d as _o3d
        eval_map_3d, o3d = _em3d, _o3d

    sequences = [
        s for s in cfg["sequences"]
        if (not args.dataset or s.get("dataset") in args.dataset)
        and (not args.seq or s["name"] in args.seq)
    ]
    if not sequences:
        print("No sequences matched the filter.", file=sys.stderr)
        return 1

    out_root.mkdir(parents=True, exist_ok=True)
    all_runs: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for seq in sequences:
        name = seq["name"]
        dataset = seq.get("dataset", "default")
        dataset_dir = Path(seq["dataset_dir"])
        assoc_path = dataset_dir / seq.get("assoc", "associations.txt")
        gt_path = dataset_dir / seq.get("gt", "groundtruth.txt")
        slam_cfg_path = Path(seq["config"])
        seq_out_dir = out_root / dataset / name

        if not (dataset_dir.exists() and gt_path.exists() and ensure_associations(dataset_dir, assoc_path)):
            print(f"[SKIP] Missing files for {name} in {dataset_dir}")
            continue

        seq_records: List[Dict[str, Any]] = []
        for r in range(1, num_runs + 1):
            run_dir = seq_out_dir / f"run_{r}"
            run_dir.mkdir(parents=True, exist_ok=True)

            if not args.skip_run:
                print(f"[{dataset}/{name}] Run {r}/{num_runs} ...", flush=True)
                run_slam_once(
                    bin_path=bin_path,
                    slam_cfg_path=slam_cfg_path,
                    dataset_dir=dataset_dir,
                    assoc_path=assoc_path,
                    run_dir=run_dir,
                    save_instances=(enable_instance_export and (args.save_instances or (args.vis and r == 1))),
                )

            rec = evaluate_single_run(
                run_dir=run_dir,
                seq=seq,
                dataset=dataset,
                name=name,
                run_idx=r,
                dataset_dir=dataset_dir,
                assoc_path=assoc_path,
                gt_path=gt_path,
                evaluators=evaluators,
                rpe_delta=rpe_delta,
                map3d_cfg=map3d_cfg,
                eval_map_3d=eval_map_3d,
                o3d=o3d,
                gt_pcd_cache=gt_pcd_cache,
            )
            seq_records.append(rec)
            all_runs.append(rec)

            parts = []
            if "ate_rmse" in rec:
                parts.append(f"ATE: {rec['ate_rmse']:.4f} m | Track: {rec['tracking_rate']:.1f}% | {rec['avg_ms']:.2f} ms/f")
            if "num_mappoints" in rec:
                parts.append(f"MPs: {int(rec['num_mappoints'])} (Len: {rec['mean_track_length']:.2f})")
            if "acc_mean_m" in rec:
                parts.append(f"Acc3D: {rec['acc_mean_m']:.4f} m")
            print(f"  [run_{r}] " + " | ".join(parts))

        if args.vis:
            run_sequence_vis(
                dataset=dataset,
                name=name,
                dataset_dir=dataset_dir,
                assoc_path=assoc_path,
                gt_path=gt_path,
                preset=seq.get("preset", "tum_fr3"),
                run1_dir=seq_out_dir / "run_1",
                out_root=out_root,
            )

        row: Dict[str, Any] = {"dataset": dataset, "sequence": name, "runs": len(seq_records)}
        for k in ("ate_rmse", "rpe_trans", "rpe_rot", "tracking_rate", "avg_ms",
                  "num_mappoints", "mean_track_length", "acc_mean_m", "comp_mean_m"):
            med, sd = agg_median_std(seq_records, k)
            row[f"{k}_med"] = med
            row[f"{k}_std"] = sd
        summary_rows.append(row)

    write_reports(out_root, exp_name, all_runs, summary_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())