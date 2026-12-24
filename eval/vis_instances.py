#!/usr/bin/env python3

from __future__ import annotations

import colorsys
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def ensure_headless_gl_env() -> None:
    """必须在首次 import open3d 之前调用，消除 WSL2 Mesa/EGL 的 XDG_RUNTIME_DIR 报错。"""
    cur = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if cur and os.path.isdir(cur) and os.access(cur, os.W_OK):
        return
    uid = os.getuid() if hasattr(os, "getuid") else 0
    runtime_dir = Path(f"/tmp/runtime-{uid}")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(runtime_dir, 0o700)
    except OSError:
        pass
    os.environ["XDG_RUNTIME_DIR"] = str(runtime_dir)


def make_vis_dirname(dataset: str, seq: str) -> str:
    """避免 bonn + bonn_balloon 拼出 bonn_bonn_balloon；保留 tum_fr1_xyz。"""
    prefix = f"{dataset}_"
    return seq if seq.startswith(prefix) else f"{prefix}{seq}"


def instance_id_to_rgb(inst_id: int) -> np.ndarray:
    """基于黄金比例共轭的确定性高对比调色板（0 = 浅灰静态背景）。"""
    if inst_id <= 0:
        return np.array([0.74, 0.74, 0.74], dtype=np.float64)
    hue = (inst_id * 0.6180339887498949) % 1.0
    sat = 0.78 if (inst_id % 2 == 0) else 0.90
    val = 0.92 if (inst_id % 3 != 0) else 0.78
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return np.array([r, g, b], dtype=np.float64)


def _load_instance_points(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts: List[List[float]] = []
    colors: List[np.ndarray] = []
    inst_ids: List[int] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                x = float(row["x"])
                y = float(row["y"])
                z = float(row["z"])
                iid = int(row.get("inst_id", "0"))
            except (KeyError, ValueError):
                continue
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                continue
            pts.append([x, y, z])
            colors.append(instance_id_to_rgb(iid))
            inst_ids.append(iid)

    if not pts:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0,), dtype=np.int32)
    return (
        np.asarray(pts, dtype=np.float64),
        np.asarray(colors, dtype=np.float64),
        np.asarray(inst_ids, dtype=np.int32),
    )


def _build_bbox_lineset(o3d, instances: List[Dict], min_pts: int):
    """将全部实例的 3D AABB 合并为单个 LineSet，减少 Filament 渲染器 draw call。"""
    box_edges = [
        (0, 1), (1, 3), (3, 2), (2, 0),
        (4, 5), (5, 7), (7, 6), (6, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    all_verts: List[List[float]] = []
    all_lines: List[List[int]] = []
    all_colors: List[List[float]] = []

    for inst in instances:
        if int(inst.get("num_pts", 0)) < min_pts:
            continue
        bmin = inst.get("bbox_min")
        bmax = inst.get("bbox_max")
        if not bmin or not bmax or len(bmin) != 3 or len(bmax) != 3:
            continue

        base = len(all_verts)
        x0, y0, z0 = map(float, bmin)
        x1, y1, z1 = map(float, bmax)
        corners = [
            [x0, y0, z0], [x1, y0, z0], [x0, y1, z0], [x1, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x0, y1, z1], [x1, y1, z1],
        ]
        all_verts.extend(corners)

        rgb = instance_id_to_rgb(int(inst.get("inst_id", 0))).tolist()
        for a, b in box_edges:
            all_lines.append([base + a, base + b])
            all_colors.append(rgb)

    if not all_lines:
        return None

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.asarray(all_verts, dtype=np.float64))
    ls.lines = o3d.utility.Vector2iVector(np.asarray(all_lines, dtype=np.int32))
    ls.colors = o3d.utility.Vector3dVector(np.asarray(all_colors, dtype=np.float64))
    return ls


def render_instance_sidecar(
    instance_dir: Path,
    vis_dir: Path,
    width: int = 1280,
    height: int = 960,
    min_box_pts: int = 12,
    point_size: float = 3.5,
) -> Dict[str, object]:
    """
    从 instance_dir 读取 map_points_instances.csv (+ 可选 instances_summary.json)，
    向 vis_dir 写出 ours_instances.ply 与离屏渲染 PNG。
    若输入不存在（例如旧版 baseline），静默跳过并返回 rendered=False。
    """
    csv_path = instance_dir / "map_points_instances.csv"
    if not csv_path.exists():
        return {"rendered": False, "reason": "no_instance_csv"}

    ensure_headless_gl_env()
    import open3d as o3d
    from open3d.visualization import rendering

    pts, colors, _ = _load_instance_points(csv_path)
    if len(pts) == 0:
        return {"rendered": False, "reason": "empty_instance_points"}

    vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. 导出独立实例着色点云（不动 ours_dense.ply）
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(pcd.colors), 0.0, 1.0))
    ply_out = vis_dir / "ours_instances.ply"
    o3d.io.write_point_cloud(str(ply_out), pcd, write_ascii=False)

    # 2. 可选读取 3D 包围盒
    bbox_lines = None
    json_path = instance_dir / "instances_summary.json"
    if json_path.exists():
        try:
            summary = json.loads(json_path.read_text(encoding="utf-8"))
            bbox_lines = _build_bbox_lineset(o3d, summary.get("instances", []), min_pts=min_box_pts)
        except Exception:
            bbox_lines = None

    # 3. EGL 无头离屏渲染（斜俯视 + 顶视两张图）
    renderer = rendering.OffscreenRenderer(width, height)
    try:
        scene = renderer.scene
        scene.set_background([1.0, 1.0, 1.0, 1.0])

        mat_pt = rendering.MaterialRecord()
        mat_pt.shader = "defaultUnlit"
        mat_pt.point_size = float(point_size)
        scene.add_geometry("instance_points", pcd, mat_pt)

        if bbox_lines is not None:
            mat_line = rendering.MaterialRecord()
            mat_line.shader = "unlitLine"
            mat_line.line_width = 2.5
            scene.add_geometry("instance_bboxes", bbox_lines, mat_line)

        bounds = pcd.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        extent = float(np.linalg.norm(bounds.get_extent()))
        dist = max(extent * 1.15, 1.5)

        # 视角 1：45 度斜俯视
        eye_iso = center + np.array([0.75 * dist, -0.75 * dist, 0.65 * dist])
        renderer.setup_camera(60.0, center, eye_iso, np.array([0.0, 0.0, 1.0]))
        img_iso = renderer.render_to_image()
        iso_path = vis_dir / "ours_instances_iso.png"
        o3d.io.write_image(str(iso_path), img_iso)

        # 视角 2：近似顶视（便于论文查看平面实例分布与轨迹对齐）
        eye_top = center + np.array([0.0, -0.05 * dist, 1.25 * dist])
        renderer.setup_camera(60.0, center, eye_top, np.array([0.0, 1.0, 0.0]))
        img_top = renderer.render_to_image()
        top_path = vis_dir / "ours_instances_top.png"
        o3d.io.write_image(str(top_path), img_top)

        return {
            "rendered": True,
            "ply": str(ply_out),
            "iso_png": str(iso_path),
            "top_png": str(top_path),
            "num_points": int(len(pts)),
            "has_bboxes": bbox_lines is not None,
        }
    finally:
        # 显式释放 Filament / EGL 上下文，避免 38 序列批量渲染时显存泄漏
        del renderer

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Render sidecar instance point cloud and 3D bounding boxes.")
    parser.add_argument("--instance_dir", type=Path, required=True)
    parser.add_argument("--vis_dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--min_box_pts", type=int, default=12)
    parser.add_argument("--point_size", type=float, default=3.5)
    args = parser.parse_args()

    res = render_instance_sidecar(
        instance_dir=args.instance_dir,
        vis_dir=args.vis_dir,
        width=args.width,
        height=args.height,
        min_box_pts=args.min_box_pts,
        point_size=args.point_size,
    )
    if res.get("rendered"):
        print(
            f"[OK] Exported {res['num_points']} instance pts -> {res['ply']} "
            f"(bboxes={'on' if res['has_bboxes'] else 'off'})"
        )
    else:
        print(f"[SKIP] Instance sidecar skipped ({res.get('reason', 'unknown')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())