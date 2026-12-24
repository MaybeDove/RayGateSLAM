#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import open3d as o3d
except ImportError as exc:
    raise SystemExit("open3d is required. Install via: pip install open3d") from exc

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


CAMERA_PRESETS: Dict[str, Dict[str, float]] = {
    "tum_fr3": {"width": 640, "height": 480, "fx": 535.4, "fy": 539.2, "cx": 320.1, "cy": 247.6, "depth_scale": 5000.0},
    "tum_fr2": {"width": 640, "height": 480, "fx": 520.9, "fy": 521.0, "cx": 325.1, "cy": 249.7, "depth_scale": 5000.0},
    "tum_fr1": {"width": 640, "height": 480, "fx": 517.3, "fy": 516.5, "cx": 318.6, "cy": 255.3, "depth_scale": 5000.0},
    "bonn":    {"width": 640, "height": 480, "fx": 542.822841, "fy": 542.576870, "cx": 315.593520, "cy": 237.756098, "depth_scale": 5000.0},
}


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


def fuse_tsdf(
    traj_path: Path,
    samples: List[Tuple[float, Path, Path]],
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    depth_scale: float,
    depth_trunc: float,
    voxel_size: float,
    stride: int,
    gt_traj_path: Optional[Path] = None,
    mask_dir: Optional[Path] = None,
) -> o3d.geometry.PointCloud:
    ts_est, t_est, q_est = load_tum_traj(traj_path)

    T_align = np.eye(4, dtype=np.float64)
    if gt_traj_path and gt_traj_path.exists():
        ts_gt, t_gt, _ = load_tum_traj(gt_traj_path)
        gt_matches = associate_timestamps(ts_est, ts_gt)
        if len(gt_matches) >= 3:
            T_align = umeyama_se3(
                t_est[[m[0] for m in gt_matches]],
                t_gt[[m[1] for m in gt_matches]],
            )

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
        depth_np = np.asarray(o3d.io.read_image(str(depth_path))).copy()

        # 若提供了动态掩膜目录（与 RGB 同名 .png），清零动态区域深度
        if mask_dir is not None:
            mask_path = mask_dir / f"{rgb_path.stem}.png"
            if mask_path.exists():
                mask_np = np.asarray(o3d.io.read_image(str(mask_path)))
                if mask_np.shape[:2] == depth_np.shape[:2]:
                    depth_np[mask_np > 0] = 0

        depth_o3d = o3d.geometry.Image(depth_np)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth_o3d, depth_scale=depth_scale, depth_trunc=depth_trunc, convert_rgb_to_intensity=False
        )

        T_wc = T_align @ pose_to_se3(t_est[i_est], q_est[i_est])
        volume.integrate(rgbd, intrinsic, np.linalg.inv(T_wc))
        integrated += 1

    if integrated == 0:
        raise RuntimeError(f"No RGB-D frames integrated for {traj_path}")

    pcd = volume.extract_point_cloud()
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_normals()
    return pcd


def render_offscreen(
    pcd: o3d.geometry.PointCloud,
    out_png: Path,
    center: np.ndarray,
    eye: np.ndarray,
    up: np.ndarray,
    width: int = 1280,
    height: int = 960,
) -> bool:
    """Headless offscreen rendering via Open3D Filament renderer."""
    try:
        renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
        renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = 2.5
        renderer.scene.add_geometry("pcd", pcd, mat)
        renderer.setup_camera(60.0, center, eye, up)
        img = renderer.render_to_image()
        o3d.io.write_image(str(out_png), img)
        return True
    except Exception as exc:
        print(f"[Warn] Offscreen rendering skipped ({exc}). Use exported .ply in CloudCompare/MeshLab.")
        return False


def stitch_side_by_side(left_png: Path, right_png: Path, out_png: Path, left_label: str, right_label: str) -> None:
    if not HAS_PIL:
        print("[Warn] Pillow not installed; skipping side-by-side stitching.")
        return
    im_l = Image.open(left_png)
    im_r = Image.open(right_png)
    w, h = im_l.size
    header_h = 48
    canvas = Image.new("RGB", (w * 2 + 12, h + header_h), (255, 255, 255))
    canvas.paste(im_l, (0, header_h))
    canvas.paste(im_r, (w + 12, header_h))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 14), left_label, fill=(30, 30, 30), font=font)
    draw.text((w + 32, 14), right_label, fill=(30, 30, 30), font=font)
    canvas.save(out_png)
    print(f"[OK] Saved side-by-side comparison -> {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Generate dense map .ply and ghost-removal comparison PNGs.")
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--assoc", type=Path, required=True)
    parser.add_argument("--ours_traj", type=Path, required=True, help="RayGate-SLAM CameraTrajectory.txt")
    parser.add_argument("--baseline_traj", type=Path, default=None, help="Optional baseline CameraTrajectory.txt (e.g., ORB-SLAM3)")
    parser.add_argument("--gt_traj", type=Path, default=None, help="Optional groundtruth.txt for shared coordinate alignment")
    parser.add_argument("--ours_mask_dir", type=Path, default=None, help="Optional dynamic mask dir for Ours")
    parser.add_argument("--out_dir", type=Path, required=True)

    parser.add_argument("--preset", choices=list(CAMERA_PRESETS.keys()), default="tum_fr3")
    parser.add_argument("--depth_trunc", type=float, default=4.5)
    parser.add_argument("--voxel_size", type=float, default=0.015)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--baseline_label", type=str, default="Baseline (ORB-SLAM3)")
    parser.add_argument("--ours_label", type=str, default="Ours (RayGate-SLAM)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cam = CAMERA_PRESETS[args.preset]
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        int(cam["width"]), int(cam["height"]), cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    )
    samples = load_associations(args.dataset_dir, args.assoc)

    print("[1/2] Fusing Ours (RayGate-SLAM) dense map...")
    ours_pcd = fuse_tsdf(
        args.ours_traj, samples, intrinsic, cam["depth_scale"],
        args.depth_trunc, args.voxel_size, args.stride, args.gt_traj, args.ours_mask_dir
    )
    ours_ply = args.out_dir / "ours_dense.ply"
    o3d.io.write_point_cloud(str(ours_ply), ours_pcd)
    print(f"[OK] Exported {len(ours_pcd.points)} pts -> {ours_ply}")

    # 基于 Ours 点云包围盒自动计算俯视 45 度统一渲染视角
    bbox = ours_pcd.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = float(np.linalg.norm(bbox.get_extent()))
    eye = center + np.array([0.0, -0.65 * extent, 0.55 * extent])
    up = np.array([0.0, 0.0, 1.0])

    ours_png = args.out_dir / "ours_dense.png"
    ours_rendered = render_offscreen(ours_pcd, ours_png, center, eye, up)

    if args.baseline_traj is not None:
        print("[2/2] Fusing Baseline dense map...")
        base_pcd = fuse_tsdf(
            args.baseline_traj, samples, intrinsic, cam["depth_scale"],
            args.depth_trunc, args.voxel_size, args.stride, args.gt_traj, None
        )
        base_ply = args.out_dir / "baseline_dense.ply"
        o3d.io.write_point_cloud(str(base_ply), base_pcd)
        print(f"[OK] Exported {len(base_pcd.points)} pts -> {base_ply}")

        base_png = args.out_dir / "baseline_dense.png"
        base_rendered = render_offscreen(base_pcd, base_png, center, eye, up)
        if ours_rendered and base_rendered:
            stitch_side_by_side(
                base_png, ours_png, args.out_dir / "comparison_ghost_removal.png",
                args.baseline_label, args.ours_label
            )


if __name__ == "__main__":
    main()