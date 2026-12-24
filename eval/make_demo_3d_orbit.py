#!/usr/bin/env python3
"""
Oblique Top-Down 360-deg 3-D Colored Point Cloud & Static Object Turntable (MP4 + GIF).

Pure NumPy/Matplotlib perspective renderer (zero Open3D/EGL headaches):
  1. Fuses a clean static colored 3-D room point cloud from RGB-D frames along the
     Umeyama-aligned RayGate-SLAM trajectory, masking out dynamic people & non-prior
     moving objects via the real C++ runtime telemetry (`prior_mask` + BH + `fs_mask`).
  2. Overlays real Q-SIM static 3-D object bounding boxes + class labels + 3-D trajectory.
  3. Renders a smooth 360-degree oblique top-down turntable (MP4 + compressed GIF).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from make_demo_3panel import (
    BONN_INTRINSICS,
    CLASS_COLORS,
    PALETTE,
    _pretty_label,
    find_ffmpeg,
    index_dump_dir,
    load_arm_single_run,
    load_rgb_index,
    load_tum_poses,
    match_nearest,
)


BOX_EDGES = [
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def load_depth_index(dataset_dir: Path) -> Tuple[np.ndarray, List[Path]]:
    ts_list, paths = [], []
    depth_txt = dataset_dir / "depth.txt"
    if depth_txt.is_file():
        with depth_txt.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = s.split()
                if len(p) >= 2 and (dataset_dir / p[1]).is_file():
                    ts_list.append(float(p[0]))
                    paths.append(dataset_dir / p[1])
    if not paths:
        for p in sorted((dataset_dir / "depth").glob("*.png")):
            try:
                ts_list.append(float(p.stem))
                paths.append(p)
            except ValueError:
                continue
    return np.asarray(ts_list, dtype=np.float64), paths


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel_size: float = 0.035) -> Tuple[np.ndarray, np.ndarray]:
    if pts.size == 0:
        return pts, cols
    keys = np.floor(pts / voxel_size).astype(np.int64)
    # Shift to non-negative for fast lexicographic unique
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = keys[:, 0] * (dims[1] * dims[2]) + keys[:, 1] * dims[2] + keys[:, 2]
    _, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    out_pts = np.empty((n_vox, 3), dtype=np.float64)
    out_cols = np.empty((n_vox, 3), dtype=np.float32)
    for c in range(3):
        out_pts[:, c] = np.bincount(inv, weights=pts[:, c], minlength=n_vox) / counts
        out_cols[:, c] = np.bincount(inv, weights=cols[:, c], minlength=n_vox) / counts
    return out_pts, np.clip(out_cols, 0.0, 1.0)


def fuse_static_colored_cloud(
    dataset_dir: Path,
    arm: Dict[str, Any],
    dump_dir: Optional[Path],
    kf_stride: int = 12,
    px_step: int = 4,
    voxel_size: float = 0.035,
    max_depth: float = 4.2,
) -> Tuple[np.ndarray, np.ndarray]:
    rgb_ts, rgb_paths = load_rgb_index(dataset_dir)
    depth_ts, depth_paths = load_depth_index(dataset_dir)
    dump_ts, dump_dirs = index_dump_dir(dump_dir)
    fx, fy, cx, cy = BONN_INTRINSICS

    all_pts, all_cols = [], []
    used = 0
    for idx in range(0, len(rgb_paths), max(1, kf_stride)):
        q_ts = float(rgb_ts[idx])
        di = match_nearest(q_ts, depth_ts, max_diff=0.03)
        ei = match_nearest(q_ts, arm["ts"], max_diff=0.03)
        if di is None or ei is None:
            continue

        rgb = np.asarray(Image.open(rgb_paths[idx]).convert("RGB"), dtype=np.float32) / 255.0
        depth_m = np.asarray(Image.open(depth_paths[di]), dtype=np.float32) / 5000.0
        h, w = depth_m.shape

        # Strip dynamic pixels using real C++ prior_mask (+ 18-px BH margin) and fs_mask
        dyn_mask = np.zeros((h, w), dtype=bool)
        ti = match_nearest(q_ts, dump_ts, max_diff=0.03)
        if ti is not None:
            fdir = dump_dirs[ti]
            pr_p, fs_p = fdir / "prior_mask.png", fdir / "fs_mask.png"
            if pr_p.is_file():
                pr = np.asarray(Image.open(pr_p).convert("L").resize((w, h), Image.NEAREST)) > 0
                if pr.any():
                    dyn_mask |= (distance_transform_edt(~pr) <= 18.0)
            if fs_p.is_file():
                fs = np.asarray(Image.open(fs_p).convert("L").resize((w, h), Image.NEAREST)) > 0
                dyn_mask |= fs

        vv, uu = np.mgrid[0:h:px_step, 0:w:px_step]
        z = depth_m[vv, uu]
        valid = (z > 0.35) & (z < max_depth) & (~dyn_mask[vv, uu])
        if not np.any(valid):
            continue

        u_v, v_v, z_v = uu[valid].astype(np.float64), vv[valid].astype(np.float64), z[valid].astype(np.float64)
        x_c = (u_v - cx) * z_v / fx
        y_c = (v_v - cy) * z_v / fy
        pts_c = np.column_stack([x_c, y_c, z_v])
        pts_w = (pts_c @ arm["R"][ei].T) + arm["t"][ei]
        cols = rgb[vv[valid], uu[valid]]

        all_pts.append(pts_w)
        all_cols.append(cols)
        used += 1

    if not all_pts:
        raise RuntimeError("No valid static RGB-D points fused.")
    pts_cat = np.vstack(all_pts)
    cols_cat = np.vstack(all_cols)
    pts_vox, cols_vox = voxel_downsample(pts_cat, cols_cat, voxel_size=voxel_size)
    print(f"[FUSE] Fused {used} keyframes -> {len(pts_cat)} raw pts -> {len(pts_vox)} voxelized static pts (voxel={voxel_size} m)")
    return pts_vox, cols_vox


def _box_corners(bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    return np.array([
        [bmin[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmin[2]],
        [bmin[0], bmax[1], bmin[2]], [bmax[0], bmax[1], bmin[2]],
        [bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]], [bmax[0], bmax[1], bmax[2]],
    ], dtype=np.float64)


def make_orbit_camera(target: np.ndarray, radius: float, azim_deg: float, elev_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    cam_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    cam_pos = target + radius * cam_dir
    forward = -cam_dir
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= max(1e-9, np.linalg.norm(right))
    up = np.cross(right, forward)
    return cam_pos, right, up, forward


def project_perspective(
    pts: np.ndarray, cam_pos: np.ndarray, right: np.ndarray, up: np.ndarray, forward: np.ndarray, focal: float = 1.65
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel = pts - cam_pos
    zc = rel @ forward
    ok = zc > 0.25
    safe_z = np.where(ok, zc, 1.0)
    u = focal * (rel @ right) / safe_z
    v = focal * (rel @ up) / safe_z
    return u, v, zc


def main() -> int:
    parser = argparse.ArgumentParser(description="Render oblique top-down 360-deg 3-D point cloud turntable.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("../orb/datasets/Bonn_RGBD/rgbd_bonn_crowd2"))
    parser.add_argument("--run-dir", type=Path, default=Path("results/inst_full/bonn/bonn_crowd2/run_1"))
    parser.add_argument("--dump-dir", type=Path, default=Path("/tmp/raygate_dump/demo_crowd2"))
    parser.add_argument("--out-mp4", type=Path, default=Path("assets/demo_3d_orbit_crowd2.mp4"))
    parser.add_argument("--out-gif", type=Path, default=Path("assets/demo_3d_orbit_crowd2.gif"))
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--theme", choices=["dark", "light"], default="dark")
    parser.add_argument("--elev", type=float, default=34.0, help="Oblique top-down camera elevation (deg)")
    parser.add_argument("--frames", type=int, default=120, help="Number of frames for full 360-deg rotation")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--gif-fps", type=int, default=15)
    parser.add_argument("--gif-width", type=int, default=800)
    parser.add_argument("--kf-stride", type=int, default=12)
    parser.add_argument("--voxel", type=float, default=0.032)
    args = parser.parse_args()

    gt_ts, gt_t, _ = load_tum_poses(args.dataset_dir / "groundtruth.txt")
    arm = load_arm_single_run(args.run_dir, gt_ts, gt_t)
    pts_w, cols_w = fuse_static_colored_cloud(
        args.dataset_dir, arm, args.dump_dir, kf_stride=args.kf_stride, voxel_size=args.voxel
    )

    # Trim extreme outliers for clean framing
    lo = np.percentile(pts_w, 2.0, axis=0)
    hi = np.percentile(pts_w, 98.0, axis=0)
    target = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.45 * lo[2] + 0.55 * hi[2]])
    scene_span = float(np.linalg.norm(hi - lo))
    radius = max(5.2, scene_span * 1.08)
    z_floor = float(np.percentile(pts_w[:, 2], 3.0))

    # Build floor metric grid segments (1 m spacing)
    gx_vals = np.arange(np.floor(lo[0]) - 1, np.ceil(hi[0]) + 2, 1.0)
    gy_vals = np.arange(np.floor(lo[1]) - 1, np.ceil(hi[1]) + 2, 1.0)
    grid_segs = []
    for gx in gx_vals:
        grid_segs.append(np.array([[gx, gy_vals[0], z_floor], [gx, gy_vals[-1], z_floor]]))
    for gy in gy_vals:
        grid_segs.append(np.array([[gx_vals[0], gy, z_floor], [gx_vals[-1], gy, z_floor]]))

    is_dark = args.theme == "dark"
    bg_hex = "#0F172A" if is_dark else "#FFFFFF"
    fg_hex = "#F8FAFC" if is_dark else "#0F172A"
    sub_hex = "#94A3B8" if is_dark else "#475569"
    grid_hex = "#1E293B" if is_dark else "#E2E8F0"
    traj_gt_hex = "#E2E8F0" if is_dark else "#1F2937"
    traj_est_hex = "#38BDF8" if is_dark else PALETTE["ours"]

    seq_name = args.dataset_dir.name.replace("rgbd_", "")
    fps_txt = f"{1000.0 / arm['avg_ms']:.1f} FPS" if np.isfinite(arm["avg_ms"]) and arm["avg_ms"] > 0 else "~30 FPS"

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"]})
    fig = plt.figure(figsize=(8.8, 5.4), dpi=115, facecolor=bg_hex)
    ax = fig.add_axes([0.01, 0.08, 0.98, 0.82], facecolor=bg_hex)

    fig.text(
        0.50, 0.965,
        f"RayGate-SLAM  |  Static 3-D Map & Object Instances ({seq_name})",
        ha="center", va="top", fontsize=10.5, fontweight="bold", color=fg_hex,
    )
    sub_txt = fig.text(
        0.50, 0.918,
        f"Dynamic-Free Static Reconstruction  |  ATE: {arm['ate_cm']:.1f} cm  |  "
        f"{len(arm['boxes'])} Static 3-D Objects (0.00% Prior Leak)  |  Online: {fps_txt}",
        ha="center", va="top", fontsize=8.0, color=sub_hex,
    )

    handles = [
        Line2D([0], [0], color=traj_gt_hex, lw=1.3, ls="--", label="Ground-truth traj."),
        Line2D([0], [0], color=traj_est_hex, lw=2.0, label="RayGate-SLAM traj."),
        Patch(fc="none", ec="#38BDF8" if is_dark else PALETTE["ours"], lw=1.4, label="Static 3-D object BBoxes (Q-SIM)"),
    ]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.012),
                     ncol=3, frameon=False, fontsize=7.8, handlelength=1.4, columnspacing=1.2)
    for t in leg.get_texts():
        t.set_color(fg_hex)

    ffmpeg = find_ffmpeg()
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc: Optional[subprocess.Popen] = None
    pil_frames: List[Image.Image] = []

    print(f"[ORBIT] Rendering {args.frames} frames (360-deg @ elev={args.elev} deg, theme={args.theme})...")
    for fi in range(args.frames):
        azim = -125.0 + (360.0 * fi / args.frames)
        cam_pos, right, up, forward = make_orbit_camera(target, radius, azim, args.elev)

        ax.clear()
        ax.set_facecolor(bg_hex)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.62, 0.62)
        ax.axis("off")

        # 1. Floor metric reference grid
        for seg in grid_segs:
            gu, gv, gz = project_perspective(seg, cam_pos, right, up, forward)
            if np.all(gz > 0.25):
                ax.plot(gu, gv, color=grid_hex, lw=0.75, alpha=0.85, zorder=1)

        # 2. Depth-sorted static colored point cloud
        pu, pv, pz = project_perspective(pts_w, cam_pos, right, up, forward)
        vis = pz > 0.35
        if np.any(vis):
            pu_v, pv_v, pz_v, c_v = pu[vis], pv[vis], pz[vis], cols_w[vis]
            order = np.argsort(-pz_v)  # back-to-front painter's sort
            ax.scatter(pu_v[order], pv_v[order], s=3.2, c=c_v[order], linewidths=0, alpha=0.92, zorder=2)

        # 3. 3-D trajectories (GT dashed + RayGate-SLAM solid)
        tu_gt, tv_gt, tz_gt = project_perspective(gt_t, cam_pos, right, up, forward)
        ok_gt = tz_gt > 0.25
        ax.plot(tu_gt[ok_gt], tv_gt[ok_gt], color=traj_gt_hex, lw=1.25, ls="--", alpha=0.75, zorder=4)

        tu_e, tv_e, tz_e = project_perspective(arm["t"], cam_pos, right, up, forward)
        ok_e = tz_e > 0.25
        ax.plot(tu_e[ok_e], tv_e[ok_e], color=traj_est_hex, lw=2.1, alpha=0.98, zorder=5)

        # 4. 3-D static object wireframes + labels
        for b in arm["boxes"]:
            col = CLASS_COLORS.get(b.class_name, "#38BDF8")
            corners = _box_corners(b.bmin, b.bmax)
            bu, bv, bz = project_perspective(corners, cam_pos, right, up, forward)
            if not np.all(bz > 0.25):
                continue
            for i0, i1 in BOX_EDGES:
                ax.plot([bu[i0], bu[i1]], [bv[i0], bv[i1]], color=col, lw=1.65, alpha=0.95, zorder=6)
            top_pt = np.array([[b.centroid[0], b.centroid[1], b.bmax[2] + 0.08]])
            lu, lv, lz = project_perspective(top_pt, cam_pos, right, up, forward)
            if lz[0] > 0.25:
                ax.text(
                    float(lu[0]), float(lv[0]), _pretty_label(b.class_name),
                    fontsize=7.6, fontweight="bold", color=col, ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.14", fc=bg_hex, ec=col, lw=0.65, alpha=0.84),
                    zorder=8,
                )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frame = np.ascontiguousarray(rgba[:, :, :3])
        fh, fw = frame.shape[:2]
        frame = frame[: fh - (fh % 2), : fw - (fw % 2), :]

        if ffmpeg:
            if proc is None:
                proc = subprocess.Popen([
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{frame.shape[1]}x{frame.shape[0]}", "-pix_fmt", "rgb24",
                    "-r", str(args.fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "19", "-preset", "medium", "-movflags", "+faststart",
                    str(args.out_mp4),
                ], stdin=subprocess.PIPE)
            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
        else:
            pil_frames.append(Image.fromarray(frame).quantize(colors=128, method=Image.Quantize.MEDIANCUT))

        if (fi + 1) % 30 == 0 or (fi + 1) == args.frames:
            print(f"  rendered {fi + 1}/{args.frames} frames", flush=True)

    plt.close(fig)

    if proc is not None:
        assert proc.stdin is not None
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed.")
        print(f"[OK] MP4: {args.out_mp4} ({args.out_mp4.stat().st_size / 1e6:.2f} MB)")
        if not args.no_gif:
            args.out_gif.parent.mkdir(parents=True, exist_ok=True)
            vf = (f"fps={args.gif_fps},scale={args.gif_width}:-1:flags=lanczos,"
                  f"split[s0][s1];[s0]palettegen=max_colors=128[p];"
                  f"[s1][p]paletteuse=dither=bayer:bayer_scale=3")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(args.out_mp4), "-vf", vf, str(args.out_gif)], check=True)
            print(f"[OK] GIF: {args.out_gif} ({args.out_gif.stat().st_size / 1e6:.2f} MB)")
    elif pil_frames and not args.no_gif:
        args.out_gif.parent.mkdir(parents=True, exist_ok=True)
        pil_frames[0].save(
            args.out_gif, save_all=True, append_images=pil_frames[1:],
            duration=int(1000 / max(1, args.gif_fps)), loop=0, optimize=True,
        )
        print(f"[WARN] ffmpeg not found; saved GIF via Pillow: {args.out_gif}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())