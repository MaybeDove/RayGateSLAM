#!/usr/bin/env python3

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


def load_tum_traj(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load TUM format (ts tx ty tz qx qy qz qw) -> (ts[N], xyz[N,3], quat[N,4])."""
    ts_list, xyz_list, q_list = [], [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 8:
                continue
            ts_list.append(float(parts[0]))
            xyz_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            q = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float64)
            n = float(np.linalg.norm(q))
            q_list.append(q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0]))
    if not ts_list:
        return np.empty(0), np.empty((0, 3)), np.empty((0, 4))
    return np.asarray(ts_list, dtype=np.float64), np.asarray(xyz_list, dtype=np.float64), np.asarray(q_list, dtype=np.float64)


def load_associations(assoc_path: Path) -> List[Tuple[float, str, str]]:
    rows: List[Tuple[float, str, str]] = []
    with assoc_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 4:
                rows.append((float(parts[0]), parts[1], parts[3]))
    return rows


def match_nearest(query_ts: float, target_ts: np.ndarray, max_diff: float = 0.02) -> Optional[int]:
    if target_ts.size == 0:
        return None
    idx = bisect.bisect_left(target_ts, query_ts)
    best_i, best_d = None, max_diff + 1.0
    for j in (idx - 1, idx):
        if 0 <= j < target_ts.size:
            d = abs(float(target_ts[j]) - query_ts)
            if d < best_d:
                best_d, best_i = d, j
    return best_i if best_d <= max_diff else None


def align_se3_umeyama(est_xyz: np.ndarray, gt_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu_e = est_xyz.mean(axis=0)
    mu_g = gt_xyz.mean(axis=0)
    E = est_xyz - mu_e
    G = gt_xyz - mu_g
    U, _, Vt = np.linalg.svd(E.T @ G)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_g - R @ mu_e
    aligned = (est_xyz @ R.T) + t
    errs = np.linalg.norm(aligned - gt_xyz, axis=1)
    return aligned, errs


def gt_step_motion(
    ts_a: float, ts_b: float, gt_ts: np.ndarray, gt_xyz: np.ndarray, gt_q: np.ndarray
) -> Tuple[Optional[float], Optional[float], float]:
    """Compute ground-truth delta translation (m) and rotation (deg) between two timestamps."""
    dt = ts_b - ts_a
    ia = match_nearest(ts_a, gt_ts, max_diff=0.05)
    ib = match_nearest(ts_b, gt_ts, max_diff=0.05)
    if ia is None or ib is None:
        return None, None, dt
    dtrans = float(np.linalg.norm(gt_xyz[ib] - gt_xyz[ia]))
    dot = min(1.0, max(-1.0, abs(float(np.dot(gt_q[ia], gt_q[ib])))))
    drot_deg = float(2.0 * np.degrees(np.arccos(dot)))
    return dtrans, drot_deg, dt


def inspect_rgbd_frame(dataset_dir: Path, rel_rgb: str, rel_depth: str, depth_scale: float = 5000.0) -> Dict[str, Optional[float]]:
    if cv2 is None:
        return {"valid_depth_pct": None, "med_depth_m": None, "lap_var": None, "fast_kps": None}
    rgb = cv2.imread(str(dataset_dir / rel_rgb), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(dataset_dir / rel_depth), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        return {"valid_depth_pct": -1.0, "med_depth_m": -1.0, "lap_var": -1.0, "fast_kps": -1.0}

    depth_m = depth.astype(np.float32) / depth_scale if depth.dtype != np.float32 else depth
    valid = np.isfinite(depth_m) & (depth_m > 0.1) & (depth_m < 5.0)
    valid_pct = 100.0 * float(np.mean(valid))
    med_d = float(np.median(depth_m[valid])) if np.any(valid) else 0.0
    lap_var = float(cv2.Laplacian(rgb, cv2.CV_64F).var())
    fast = cv2.FastFeatureDetector_create(threshold=20)
    kps = fast.detect(rgb, None)
    return {
        "valid_depth_pct": valid_pct,
        "med_depth_m": med_d,
        "lap_var": lap_var,
        "fast_kps": float(len(kps)),
    }


def resolve_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path, Path]:
    if args.dataset_dir and args.run_dir:
        ds = args.dataset_dir
        return ds, ds / "associations.txt", ds / "groundtruth.txt", args.run_dir

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    seq_entry = next((s for s in cfg["sequences"] if s["name"] == args.seq), None)
    if seq_entry is None:
        raise ValueError(f"Sequence '{args.seq}' not found in {args.config}")

    ds = Path(seq_entry["dataset_dir"])
    assoc = ds / seq_entry.get("assoc", "associations.txt")
    gt = ds / seq_entry.get("gt", "groundtruth.txt")
    dataset = seq_entry.get("dataset", "bonn")
    out_root = Path(cfg["experiment"]["output_root"]) / args.exp
    run_dir = args.run_dir or (out_root / dataset / args.seq / f"run_{args.run}")
    return ds, assoc, gt, run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose tracking drops and ATE spikes on bonn_static.")
    parser.add_argument("--config", type=Path, default=Path("eval/benchmark_config.json"))
    parser.add_argument("--exp", type=str, default="dyn", help="Experiment name under results/")
    parser.add_argument("--seq", type=str, default="bonn_static")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Optional direct dataset dir override")
    parser.add_argument("--run-dir", type=Path, default=None, help="Optional direct run_N dir override")
    parser.add_argument("--top-k", type=int, default=12, help="Max drop intervals to print")
    parser.add_argument("--save-preview", type=Path, default=None, help="Save contact sheet of worst drop frames")
    args = parser.parse_args()

    dataset_dir, assoc_path, gt_path, run_dir = resolve_paths(args)
    traj_path = run_dir / "CameraTrajectory.txt"
    meta_path = run_dir / "run_meta.json"

    print(f"=== Diagnostics: {args.seq} ===")
    print(f"Dataset dir : {dataset_dir}")
    print(f"Run dir     : {run_dir}\n")

    # 1. Inspect run_meta.json (checks submap splits & corrupt frame reads)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sm = meta.get("sparse_map", {})
        tm = meta.get("timing_ms", {})
        print("[1] run_meta.json")
        print(
            f"  frames={meta.get('processed_frames')}/{meta.get('total_frames')} | "
            f"num_maps={sm.get('num_maps')} | KFs={sm.get('num_keyframes')} | "
            f"MPs={sm.get('num_mappoints')} (len={sm.get('mean_track_length')}) | "
            f"ms avg/p95/p99={tm.get('avg')}/{tm.get('p95')}/{tm.get('p99')}"
        )
        if int(sm.get("num_maps", 1)) > 1:
            print("  >>> ALERT: num_maps > 1 -> Atlas split occurred (Lost > 3.0s)!")
    else:
        print("[1] run_meta.json not found (skipped)")

    assoc = load_associations(assoc_path)
    est_ts, est_xyz, _ = load_tum_traj(traj_path)
    gt_ts, gt_xyz, gt_q = load_tum_traj(gt_path)

    n_assoc = len(assoc)
    tracked_mask = np.zeros(n_assoc, dtype=bool)
    gt_covered_mask = np.zeros(n_assoc, dtype=bool)

    for i, (t_a, _, _) in enumerate(assoc):
        tracked_mask[i] = match_nearest(t_a, est_ts, max_diff=0.02) is not None
        gt_covered_mask[i] = match_nearest(t_a, gt_ts, max_diff=0.05) is not None

    n_tracked = int(tracked_mask.sum())
    n_dropped = n_assoc - n_tracked
    n_gt_cov = int(gt_covered_mask.sum())
    t0 = assoc[0][0] if assoc else 0.0

    print("\n[2] Timestamp Coverage")
    print(
        f"  assoc={n_assoc} | est_traj={est_ts.size} | gt={gt_ts.size} | "
        f"tracked_in_assoc={n_tracked}/{n_assoc} ({100.0 * n_tracked / max(1, n_assoc):.2f}%) | "
        f"dropped={n_dropped} | assoc_covered_by_gt={n_gt_cov}/{n_assoc} ({100.0 * n_gt_cov / max(1, n_assoc):.2f}%)"
    )

    # 2. Group contiguous dropped intervals
    intervals: List[Tuple[int, int]] = []
    in_gap = False
    start_i = 0
    for i, ok in enumerate(tracked_mask):
        if not ok and not in_gap:
            in_gap = True
            start_i = i
        elif ok and in_gap:
            intervals.append((start_i, i - 1))
            in_gap = False
    if in_gap:
        intervals.append((start_i, n_assoc - 1))

    intervals.sort(key=lambda ab: ab[1] - ab[0] + 1, reverse=True)
    print(f"\n[3] Dropped Frame Intervals (total={len(intervals)}, showing top {args.top_k} by length)")
    print(
        "| Rank | Frame Range | Count | Dur (s) | t_rel (s) | GT Pre-Drop (m/f, deg/f, dt) | "
        "ValidDepth% | MedZ (m) | LapVar | FAST KPs | Likely Signal |"
    )
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")

    preview_indices: List[Tuple[str, int]] = []
    for rank, (a, b) in enumerate(intervals[: args.top_k], 1):
        cnt = b - a + 1
        dur = assoc[b][0] - assoc[a][0]
        t_rel = assoc[a][0] - t0

        # Check max GT motion across the 3 frames leading into the drop
        max_dt_m, max_drot, max_step_dt = 0.0, 0.0, 0.0
        has_gt = False
        for k in range(max(1, a - 2), min(n_assoc, a + 2)):
            dm, dr, dt = gt_step_motion(assoc[k - 1][0], assoc[k][0], gt_ts, gt_xyz, gt_q)
            if dt > max_step_dt:
                max_step_dt = dt
            if dm is not None and dr is not None:
                has_gt = True
                max_dt_m = max(max_dt_m, dm)
                max_drot = max(max_drot, dr)

        mid_i = (a + b) // 2
        img_stat = inspect_rgbd_frame(dataset_dir, assoc[mid_i][1], assoc[mid_i][2])
        vd = img_stat["valid_depth_pct"]
        mz = img_stat["med_depth_m"]
        lv = img_stat["lap_var"]
        fk = img_stat["fast_kps"]

        hints: List[str] = []
        if a == 0:
            hints.append("init_delay")
        if b == n_assoc - 1:
            hints.append("tail_drop")
        if not has_gt:
            hints.append("no_GT_overlap")
        if max_step_dt > 0.15:
            hints.append(f"ts_gap({max_step_dt:.2f}s)")
        if has_gt and (max_dt_m > 0.20 or max_drot > 15.0):
            hints.append("vel_gate_hit")
        if vd is not None and vd < 40.0:
            hints.append("depth_hole/close")
        if fk is not None and fk < 150:
            hints.append("low_texture")
        if lv is not None and lv < 35.0:
            hints.append("motion_blur/wall")
        if dur > 3.0:
            hints.append("exceeds_3s_Lost")
        if not hints:
            hints.append("check_YOLO_or_FS")

        gt_str = f"{max_dt_m:.3f}m / {max_drot:.1f}deg / {max_step_dt:.2f}s" if has_gt else f"no_GT / {max_step_dt:.2f}s"
        vd_s = f"{vd:.1f}" if vd is not None else "-"
        mz_s = f"{mz:.2f}" if mz is not None else "-"
        lv_s = f"{lv:.1f}" if lv is not None else "-"
        fk_s = f"{fk:.0f}" if fk is not None else "-"

        print(
            f"| {rank} | {a}..{b} | {cnt} | {dur:.2f} | {t_rel:.1f} | {gt_str} | "
            f"{vd_s} | {mz_s} | {lv_s} | {fk_s} | {', '.join(hints)} |"
        )
        if rank <= 3:
            if a > 0:
                preview_indices.append((f"r{rank}_pre_{a-1}", a - 1))
            preview_indices.append((f"r{rank}_mid_{mid_i}", mid_i))

    # 3. Per-segment ATE error profile (locate where the 5.92 cm comes from)
    est_matched_idx, gt_matched_idx = [], []
    for i, t_e in enumerate(est_ts):
        j = match_nearest(float(t_e), gt_ts, max_diff=0.02)
        if j is not None:
            est_matched_idx.append(i)
            gt_matched_idx.append(j)

    if len(est_matched_idx) >= 10:
        e_pts = est_xyz[est_matched_idx]
        g_pts = gt_xyz[gt_matched_idx]
        e_ts = est_ts[est_matched_idx]
        _, errs = align_se3_umeyama(e_pts, g_pts)
        rmse = float(np.sqrt(np.mean(errs ** 2)))
        p50, p90, p95, mx = np.percentile(errs, [50, 90, 95, 100])
        print("\n[4] ATE Error Distribution (SE3 aligned)")
        print(
            f"  matched={len(errs)} | RMSE={rmse:.4f} m | "
            f"P50={p50:.4f} | P90={p90:.4f} | P95={p95:.4f} | Max={mx:.4f} m"
        )
        print("  Chunked RMSE (10 equal temporal bins):")
        bins = np.array_split(np.arange(len(errs)), 10)
        for bi, idxs in enumerate(bins, 1):
            b_rmse = float(np.sqrt(np.mean(errs[idxs] ** 2)))
            t_s = e_ts[idxs[0]] - t0
            t_e_bin = e_ts[idxs[-1]] - t0
            print(f"    Bin {bi:2d} (t={t_s:6.1f}..{t_e_bin:6.1f}s, n={len(idxs):4d}): RMSE={b_rmse:.4f} m | Max={errs[idxs].max():.4f} m")

    # 4. Optional visual contact sheet of top drop frames
    if args.save_preview and cv2 is not None and preview_indices:
        tiles = []
        for label, idx in preview_indices[:6]:
            im = cv2.imread(str(dataset_dir / assoc[idx][1]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            im = cv2.resize(im, (320, 240))
            cv2.putText(im, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            tiles.append(im)
        if tiles:
            while len(tiles) % 2 != 0:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[k : k + 2]) for k in range(0, len(tiles), 2)]
            grid = np.vstack(rows)
            args.save_preview.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_preview), grid)
            print(f"\n[OK] Saved drop-frame preview to {args.save_preview}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())