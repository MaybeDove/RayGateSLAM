#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


_U, _, _Vt = np.linalg.svd(np.array([
    [ 1.0157,  0.1828, -0.2389],
    [ 0.0009, -0.8431, -0.6413],
    [-0.3009,  0.6147, -0.8085],
], dtype=np.float64))
BONN_T_M_SE3 = np.eye(4, dtype=np.float64)
BONN_T_M_SE3[:3, :3] = _U @ _Vt
BONN_T_M_SE3[:3, 3] = [0.0113, -0.0098, 0.0111]

BONN_T_ROS = np.array([
    [-1.0, 0.0, 0.0, 0.0],
    [ 0.0, 0.0, 1.0, 0.0],
    [ 0.0, 1.0, 0.0, 0.0],
    [ 0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def load_tum_traj(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load TUM trajectory: timestamp tx ty tz qx qy qz qw."""
    ts, trans, quats = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            ts.append(float(parts[0]))
            trans.append([float(parts[1]), float(parts[2]), float(parts[3])])
            quats.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
    return np.asarray(ts, dtype=np.float64), np.asarray(trans, dtype=np.float64), np.asarray(quats, dtype=np.float64)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    qx, qy, qz, qw = q / max(np.linalg.norm(q), 1e-12)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def pose_to_se3(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rot(q)
    T[:3, 3] = t
    return T


def associate_timestamps(ts_est: np.ndarray, ts_gt: np.ndarray, max_diff: float = 0.02) -> List[Tuple[int, int]]:
    """Nearest-neighbor timestamp association (two-pointer, O(N + M))."""
    matches = []
    j = 0
    n_gt = len(ts_gt)
    for i, t in enumerate(ts_est):
        while j + 1 < n_gt and abs(ts_gt[j + 1] - t) <= abs(ts_gt[j] - t):
            j += 1
        if j < n_gt and abs(ts_gt[j] - t) <= max_diff:
            matches.append((i, j))
    return matches


def compute_ate_rmse(P: np.ndarray, Q: np.ndarray) -> float:
    """Rigid SE(3) Umeyama alignment (R @ P + t ~= Q) and ATE RMSE."""
    mu_p = P.mean(axis=0)
    mu_q = Q.mean(axis=0)
    P_c = P - mu_p
    Q_c = Q - mu_q

    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_q - R @ mu_p

    P_aligned = (R @ P.T).T + t
    errs = np.linalg.norm(P_aligned - Q, axis=1)
    return float(np.sqrt(np.mean(errs ** 2)))


def compute_rpe(ts: np.ndarray, est_se3: List[np.ndarray], gt_se3: List[np.ndarray],
                delta_t: float = 1.0, max_diff: float = 0.05) -> Tuple[float, float]:
    """Compute RPE translation RMSE (m) and rotation RMSE (deg) at fixed time delta."""
    trans_errs, rot_errs = [], []
    n = len(ts)
    j = 0
    for i in range(n):
        target = ts[i] + delta_t
        while j + 1 < n and abs(ts[j + 1] - target) <= abs(ts[j] - target):
            j += 1
        if j <= i or abs(ts[j] - target) > max_diff:
            continue

        d_est = np.linalg.inv(est_se3[i]) @ est_se3[j]
        d_gt = np.linalg.inv(gt_se3[i]) @ gt_se3[j]
        E = np.linalg.inv(d_gt) @ d_est

        trans_errs.append(np.linalg.norm(E[:3, 3]))
        cos_theta = np.clip((np.trace(E[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
        rot_errs.append(math.degrees(math.acos(cos_theta)))

    if not trans_errs:
        return float("nan"), float("nan")
    rpe_t = float(np.sqrt(np.mean(np.square(trans_errs))))
    rpe_r = float(np.sqrt(np.mean(np.square(rot_errs))))
    return rpe_t, rpe_r


def count_valid_lines(path: Path) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip() and not line.strip().startswith("#"))


def eval_single_run(run_dir: Path, gt_path: Path, assoc_path: Path, delta_t: float, is_bonn: bool = False) -> Dict[str, float]:
    traj_path = run_dir / "CameraTrajectory.txt"
    meta_path = run_dir / "run_meta.json"

    ts_est, t_est, q_est = load_tum_traj(traj_path)
    ts_gt, t_gt, q_gt = load_tum_traj(gt_path)

    total_frames = count_valid_lines(assoc_path)
    tracked_frames = len(ts_est)
    tracking_rate = 100.0 * tracked_frames / max(total_frames, 1)

    matches = associate_timestamps(ts_est, ts_gt)
    if len(matches) < 3:
        raise RuntimeError(f"Too few matched poses ({len(matches)}) in {traj_path}")

    idx_e = [m[0] for m in matches]
    idx_g = [m[1] for m in matches]

    ate = compute_ate_rmse(t_est[idx_e], t_gt[idx_g])
    est_se3 = [pose_to_se3(t_est[i], q_est[i]) for i in idx_e]
    gt_se3 = [pose_to_se3(t_gt[j], q_gt[j]) for j in idx_g]
    if is_bonn:
        gt_se3 = [BONN_T_ROS @ T @ BONN_T_ROS @ BONN_T_M_SE3 for T in gt_se3]
    rpe_t, rpe_r = compute_rpe(ts_est[idx_e], est_se3, gt_se3, delta_t=delta_t)

    avg_ms, p95_ms = float("nan"), float("nan")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        avg_ms = float(meta.get("timing_ms", {}).get("avg", float("nan")))
        p95_ms = float(meta.get("timing_ms", {}).get("p95", float("nan")))

    return {
        "ate_rmse": ate,
        "rpe_trans": rpe_t,
        "rpe_rot": rpe_r,
        "tracking_rate": tracking_rate,
        "avg_ms": avg_ms,
        "p95_ms": p95_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SLAM trajectory & runtime.")
    parser.add_argument("--run_dir", type=Path, required=True,
                        help="Single run dir (contains CameraTrajectory.txt) OR parent dir containing run_* subdirs.")
    parser.add_argument("--gt", type=Path, required=True, help="Path to groundtruth.txt")
    parser.add_argument("--assoc", type=Path, required=True, help="Path to associations.txt")
    parser.add_argument("--delta", type=float, default=1.0, help="RPE time delta in seconds (default: 1.0)")
    args = parser.parse_args()

    if (args.run_dir / "CameraTrajectory.txt").exists():
        run_dirs = [args.run_dir]
    else:
        run_dirs = sorted(p for p in args.run_dir.glob("run_*") if (p / "CameraTrajectory.txt").exists())

    if not run_dirs:
        raise FileNotFoundError(f"No CameraTrajectory.txt found under {args.run_dir}")

    results = []
    for rd in run_dirs:
        m = eval_single_run(rd, args.gt, args.assoc, args.delta)
        results.append(m)
        print(f"[{rd.name}] ATE: {m['ate_rmse']:.4f} m | RPE-t: {m['rpe_trans']:.4f} m | "
              f"RPE-r: {m['rpe_rot']:.3f} deg | TrackRate: {m['tracking_rate']:.2f}% | "
              f"Avg: {m['avg_ms']:.2f} ms/f (P95: {m['p95_ms']:.2f})")

    if len(results) > 1:
        def fmt(key: str, prec: int = 4) -> str:
            vals = np.array([r[key] for r in results], dtype=np.float64)
            return f"{np.nanmedian(vals):.{prec}f} ± {np.nanstd(vals):.{prec}f}"

        print("\n### Summary (Median ± Std)")
        print("| Runs | ATE RMSE (m) | RPE Trans (m) | RPE Rot (deg) | Tracking Rate (%) | Avg Time (ms/f) |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: |")
        print(f"| {len(results)} | {fmt('ate_rmse', 4)} | {fmt('rpe_trans', 4)} | "
              f"{fmt('rpe_rot', 3)} | {fmt('tracking_rate', 2)} | {fmt('avg_ms', 2)} |")


if __name__ == "__main__":
    main()