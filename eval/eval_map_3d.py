#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import open3d as o3d
except ImportError as exc:
    raise SystemExit("open3d is required for eval_map_3d.py. Install via: pip install open3d") from exc


BONN_T_M = np.array([
    [ 1.0157,  0.1828, -0.2389,  0.0113],
    [ 0.0009, -0.8431, -0.6413, -0.0098],
    [-0.3009,  0.6147, -0.8085,  0.0111],
    [ 0.0,     0.0,     0.0,     1.0000],
], dtype=np.float64)

BONN_T_ROS = np.array([
    [-1.0, 0.0, 0.0, 0.0],
    [ 0.0, 0.0, 1.0, 0.0],
    [ 0.0, 1.0, 0.0, 0.0],
    [ 0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
BONN_T_ROS_INV = np.linalg.inv(BONN_T_ROS)


def load_tum_traj(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def load_associations(dataset_dir: Path, assoc_path: Path) -> List[Tuple[float, Path, Path]]:
    samples = []
    with open(assoc_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                samples.append((float(parts[0]), dataset_dir / parts[1], dataset_dir / parts[3]))
    return samples


def quat_to_rot(q: np.ndarray) -> np.ndarray:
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


def associate_timestamps(ts_a: np.ndarray, ts_b: np.ndarray, max_diff: float = 0.02) -> List[Tuple[int, int]]:
    matches = []
    j = 0
    n_b = len(ts_b)
    for i, t in enumerate(ts_a):
        while j + 1 < n_b and abs(ts_b[j + 1] - t) <= abs(ts_b[j] - t):
            j += 1
        if j < n_b and abs(ts_b[j] - t) <= max_diff:
            matches.append((i, j))
    return matches


def umeyama_se3(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Compute rigid SE(3) T such that T @ P ~= Q."""
    mu_p = P.mean(axis=0)
    mu_q = Q.mean(axis=0)
    H = (P - mu_p).T @ (Q - mu_q)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_q - R @ mu_p

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def eval_single_run(
    run_dir: Path,
    dataset_dir: Path,
    assoc_path: Path,
    gt_traj_path: Path,
    gt_pcd: o3d.geometry.PointCloud,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    depth_scale: float,
    depth_trunc: float,
    voxel_size: float,
    stride: int,
    inlier_thresh: float,
) -> Dict[str, float]:
    traj_path = run_dir / "CameraTrajectory.txt"
    # 1. 计算 Bonn 官方变换矩阵 T_g = T_ROS^{-1} @ T_0 @ T_ROS @ T_m
    ts_est, t_est, q_est = load_tum_traj(traj_path)
    ts_gt, t_gt, q_gt = load_tum_traj(gt_traj_path)

    gt_matches = associate_timestamps(ts_est, ts_gt)
    if len(gt_matches) < 3:
        raise RuntimeError(f"Too few GT trajectory matches in {traj_path}")

    i0_est, i0_gt = gt_matches[0]
    T_est_0_inv = np.linalg.inv(pose_to_se3(t_est[i0_est], q_est[i0_est]))
    T_gt_0 = pose_to_se3(t_gt[i0_gt], q_gt[i0_gt])
    T_g = BONN_T_ROS_INV @ T_gt_0 @ BONN_T_ROS @ BONN_T_M

    # 2. 在首帧相机坐标系下用 TSDF 融合静态表面
    samples = load_associations(dataset_dir, assoc_path)
    ts_rgb = np.array([s[0] for s in samples], dtype=np.float64)
    rgb_matches = associate_timestamps(ts_est, ts_rgb)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=voxel_size * 3.0,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    integrated = 0
    for idx_k, (i_est, i_rgb) in enumerate(rgb_matches):
        if idx_k % stride != 0:
            continue
        _, rgb_path, depth_path = samples[i_rgb]
        if not rgb_path.exists() or not depth_path.exists():
            continue

        color = o3d.io.read_image(str(rgb_path))
        depth = o3d.io.read_image(str(depth_path))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth, depth_scale=depth_scale, depth_trunc=depth_trunc, convert_rgb_to_intensity=False
        )

        # 相对首帧的相机位姿
        T_wc_rel = T_est_0_inv @ pose_to_se3(t_est[i_est], q_est[i_est])
        volume.integrate(rgbd, intrinsic, np.linalg.inv(T_wc_rel))
        integrated += 1

    if integrated == 0:
        raise RuntimeError(f"No RGB-D frames integrated for {run_dir}")

    recon_pcd = volume.extract_point_cloud()
    if len(recon_pcd.points) == 0:
        raise RuntimeError(f"Empty reconstructed point cloud for {run_dir}")

    # 整体变换到 Bonn 激光真值坐标系
    recon_pcd.transform(T_g)

    # 3. 计算 Accuracy (Recon -> GT) 与 Completion (GT -> Recon)
    d_acc = np.asarray(recon_pcd.compute_point_cloud_distance(gt_pcd), dtype=np.float64)
    d_comp = np.asarray(gt_pcd.compute_point_cloud_distance(recon_pcd), dtype=np.float64)

    return {
        "acc_mean_m": float(np.mean(d_acc)),
        "acc_rmse_m": float(np.sqrt(np.mean(d_acc ** 2))),
        "acc_inlier_pct": float(100.0 * np.mean(d_acc < inlier_thresh)),
        "comp_mean_m": float(np.mean(d_comp)),
        "comp_inlier_pct": float(100.0 * np.mean(d_comp < inlier_thresh)),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate 3D static map accuracy against laser GT.")
    parser.add_argument("--run_dir", type=Path, required=True,
                        help="Single run dir OR parent dir containing run_* subdirs.")
    parser.add_argument("--dataset_dir", type=Path, required=True, help="Sequence root directory.")
    parser.add_argument("--assoc", type=Path, required=True, help="Path to associations.txt.")
    parser.add_argument("--gt_traj", type=Path, required=True, help="Path to groundtruth.txt.")
    parser.add_argument("--gt_ply", type=Path, required=True, help="Path to Bonn laser GT .ply point cloud.")

    # 默认内参为 Bonn RGB-D (Asus Xtion Pro Live)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fx", type=float, default=542.822841)
    parser.add_argument("--fy", type=float, default=542.576870)
    parser.add_argument("--cx", type=float, default=315.593520)
    parser.add_argument("--cy", type=float, default=237.756098)
    parser.add_argument("--depth_scale", type=float, default=5000.0)
    parser.add_argument("--depth_trunc", type=float, default=4.5, help="Max depth in meters.")
    parser.add_argument("--voxel_size", type=float, default=0.02, help="TSDF voxel size in meters.")
    parser.add_argument("--stride", type=int, default=5, help="Integrate every N-th tracked frame.")
    parser.add_argument("--thresh", type=float, default=0.05, help="Inlier threshold in meters (default: 5 cm).")
    args = parser.parse_args()

    if (args.run_dir / "CameraTrajectory.txt").exists():
        run_dirs = [args.run_dir]
    else:
        run_dirs = sorted(p for p in args.run_dir.glob("run_*") if (p / "CameraTrajectory.txt").exists())

    if not run_dirs:
        raise FileNotFoundError(f"No CameraTrajectory.txt found under {args.run_dir}")

    gt_pcd = o3d.io.read_point_cloud(str(args.gt_ply))
    if len(gt_pcd.points) == 0:
        raise RuntimeError(f"Failed to load GT point cloud: {args.gt_ply}")

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        args.width, args.height, args.fx, args.fy, args.cx, args.cy
    )

    results = []
    for rd in run_dirs:
        m = eval_single_run(
            rd, args.dataset_dir, args.assoc, args.gt_traj, gt_pcd,
            intrinsic, args.depth_scale, args.depth_trunc, args.voxel_size, args.stride, args.thresh
        )
        results.append(m)
        print(f"[{rd.name}] Acc Mean: {m['acc_mean_m']:.4f} m | Acc RMSE: {m['acc_rmse_m']:.4f} m | "
              f"Acc@{int(args.thresh*100)}cm: {m['acc_inlier_pct']:.2f}% | "
              f"Comp Mean: {m['comp_mean_m']:.4f} m | Comp@{int(args.thresh*100)}cm: {m['comp_inlier_pct']:.2f}%")

    if len(results) > 1:
        def fmt(key: str, prec: int = 4) -> str:
            vals = np.array([r[key] for r in results], dtype=np.float64)
            return f"{np.median(vals):.{prec}f} ± {np.std(vals):.{prec}f}"

        cm = int(args.thresh * 100)
        print("\n### 3D Map Reconstruction Summary (Median ± Std)")
        print(f"| Runs | Acc Mean (m) | Acc RMSE (m) | Acc@{cm}cm (%) | Comp Mean (m) | Comp@{cm}cm (%) |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: |")
        print(f"| {len(results)} | {fmt('acc_mean_m', 4)} | {fmt('acc_rmse_m', 4)} | "
              f"{fmt('acc_inlier_pct', 2)} | {fmt('comp_mean_m', 4)} | {fmt('comp_inlier_pct', 2)} |")


if __name__ == "__main__":
    main()