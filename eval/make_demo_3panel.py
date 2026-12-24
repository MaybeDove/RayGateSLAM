#!/usr/bin/env python3
"""
3-Panel Real-Time Comparison Demo (MP4 + GIF) for RayGate-SLAM README.md.

  Panel 1 (Left)  : Real RGB stream + online C++ telemetry gates (BH + FS-CL + static kps)
  Panel 2 (Middle): Mask-Only SLAM (progressive BEV trajectory, live error, drifted 3-D boxes)
  Panel 3 (Right) : RayGate-SLAM Ours (same metric BEV viewport, tight trajectory & 3-D objects)
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt


PALETTE = {
    "ours": "#0072B2",
    "ours_light": "#56B4E9",
    "base": "#D55E00",
    "warn": "#E69F00",
    "good": "#009E73",
    "gt": "#1F2937",
}

CLASS_COLORS = {
    "chair": "#0072B2",
    "refrigerator": "#009E73",
    "laptop": "#E69F00",
    "tv": "#CC79A7",
    "monitor": "#CC79A7",
    "table": "#56B4E9",
}

BONN_INTRINSICS = (542.822841, 542.576870, 315.593520, 237.756098)


@dataclass
class Box3D:
    inst_id: int
    class_name: str
    bmin: np.ndarray
    bmax: np.ndarray
    centroid: np.ndarray
    pts: np.ndarray


def find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = q / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def load_tum_poses(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts_list, t_list, R_list = [], [], []
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) >= 8:
                ts_list.append(float(p[0]))
                t_list.append([float(p[1]), float(p[2]), float(p[3])])
                R_list.append(quat_to_rot(float(p[4]), float(p[5]), float(p[6]), float(p[7])))
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(t_list, dtype=np.float64),
        np.asarray(R_list, dtype=np.float64),
    )


def match_nearest(q: float, target: np.ndarray, max_diff: float = 0.03) -> Optional[int]:
    if target.size == 0:
        return None
    idx = bisect.bisect_left(target, q)
    best_i, best_d = None, max_diff + 1.0
    for j in (idx - 1, idx):
        if 0 <= j < target.size:
            d = abs(float(target[j]) - q)
            if d < best_d:
                best_d, best_i = d, j
    return best_i if best_d <= max_diff else None


def align_se3_umeyama(
    est_ts: np.ndarray, est_t: np.ndarray, est_R: np.ndarray,
    gt_ts: np.ndarray, gt_t: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    ei, gi = [], []
    for i, te in enumerate(est_ts):
        j = match_nearest(float(te), gt_ts, max_diff=0.02)
        if j is not None:
            ei.append(i)
            gi.append(j)
    if len(ei) < 3:
        return np.eye(3), np.zeros(3), est_t, est_R, float("nan")
    E, G = est_t[ei], gt_t[gi]
    mu_e, mu_g = E.mean(0), G.mean(0)
    U, _, Vt = np.linalg.svd((E - mu_e).T @ (G - mu_g))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_g - R @ mu_e
    t_aligned = (est_t @ R.T) + t
    R_aligned = np.einsum("ab,nbc->nac", R, est_R)
    err = t_aligned[ei] - G
    ate_rmse = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
    return R, t, t_aligned, R_aligned, ate_rmse


def _pick_key(d: Dict[str, Any], cands: Sequence[str]) -> Optional[str]:
    lmap = {k.strip().lower(): k for k in d.keys()}
    for c in cands:
        if c.lower() in lmap:
            return lmap[c.lower()]
    return None


def load_arm_single_run(run_dir: Path, gt_ts: np.ndarray, gt_t: np.ndarray) -> Dict[str, Any]:
    est_ts, est_t_raw, est_R_raw = load_tum_poses(run_dir / "CameraTrajectory.txt")
    R_a, t_a, est_t, est_R, ate_rmse = align_se3_umeyama(est_ts, est_t_raw, est_R_raw, gt_ts, gt_t)

    json_path = run_dir / "instances_summary.json"
    csv_path = run_dir / "map_points_instances.csv"
    meta: Dict[int, Dict[str, Any]] = {}
    json_ids: Optional[set] = None

    if json_path.is_file():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else (raw.get("instances") or raw.get("objects") or [])
        json_ids = set()
        for it in items:
            if not isinstance(it, dict):
                continue
            kid = _pick_key(it, ("instance_id", "inst_id", "id", "track_id"))
            if kid is None:
                continue
            iid = int(it[kid])
            if iid <= 0:
                continue
            json_ids.add(iid)
            kcname = _pick_key(it, ("class_name", "cls_name", "label_name", "label", "name"))
            kcid = _pick_key(it, ("class_id", "cls_id", "semantic_id"))
            meta[iid] = {
                "cid": int(it[kcid]) if kcid is not None else -1,
                "cname": str(it[kcname]).lower() if kcname is not None else "object",
            }

    pts_by_id: Dict[int, List[List[float]]] = defaultdict(list)
    bg_raw: List[List[float]] = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                pr = {k: k for k in reader.fieldnames}
                kx, ky, kz = _pick_key(pr, ("x", "px")), _pick_key(pr, ("y", "py")), _pick_key(pr, ("z", "pz"))
                kiid = _pick_key(pr, ("instance_id", "inst_id", "id"))
                if kx and ky and kz and kiid:
                    for row in reader:
                        try:
                            iid = int(float(row[kiid]))
                            pt = [float(row[kx]), float(row[ky]), float(row[kz])]
                        except (ValueError, TypeError):
                            continue
                        if iid <= 0 or (json_ids is not None and iid not in json_ids):
                            bg_raw.append(pt)
                        else:
                            pts_by_id[iid].append(pt)

    bg_gt = (np.asarray(bg_raw, dtype=np.float64) @ R_a.T) + t_a if bg_raw else np.empty((0, 3))
    if len(bg_gt) > 2200:
        bg_gt = bg_gt[:: max(1, len(bg_gt) // 2200)]

    boxes: List[Box3D] = []
    all_ids = sorted(json_ids) if json_ids is not None else sorted(pts_by_id.keys())
    for iid in all_ids:
        m = meta.get(iid, {})
        if m.get("cid") == 0 or m.get("cname") in {"person", "pedestrian", "human"}:
            continue
        raw_pts = pts_by_id.get(iid, [])
        if len(raw_pts) < 5:
            continue
        pts_gt = (np.asarray(raw_pts, dtype=np.float64) @ R_a.T) + t_a
        boxes.append(Box3D(
            iid, m.get("cname", "object"),
            np.percentile(pts_gt, 5.0, axis=0),
            np.percentile(pts_gt, 95.0, axis=0),
            np.median(pts_gt, axis=0),
            pts_gt,
        ))

    avg_ms = float("nan")
    meta_p = run_dir / "run_meta.json"
    if meta_p.is_file():
        avg_ms = float(json.loads(meta_p.read_text(encoding="utf-8")).get("timing_ms", {}).get("avg", float("nan")))

    return {
        "ts": est_ts, "t": est_t, "R": est_R,
        "ate_cm": ate_rmse * 100.0, "avg_ms": avg_ms,
        "boxes": boxes, "bg": bg_gt,
    }


def compute_shared_limits(gt_t: np.ndarray, full: Dict[str, Any], mask: Dict[str, Any]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    anchors = [gt_t[:, :2], full["t"][:, :2]]
    for b in full["boxes"]:
        anchors.append(np.array([[b.bmin[0], b.bmin[1]], [b.bmax[0], b.bmax[1]]]))
    arr = np.vstack(anchors)
    lo, hi = arr.min(0), arr.max(0)

    # Gently include drifted Mask-Only features within 1.5 m of clean room bounds
    c_lo, c_hi = lo - 1.5, hi + 1.5
    extras = []
    ok_t = np.all((mask["t"][:, :2] >= c_lo) & (mask["t"][:, :2] <= c_hi), axis=1)
    if np.any(ok_t):
        extras.append(mask["t"][ok_t, :2])
    for b in mask["boxes"]:
        if np.all((b.centroid[:2] >= c_lo) & (b.centroid[:2] <= c_hi)):
            extras.append(np.array([[b.bmin[0], b.bmin[1]], [b.bmax[0], b.bmax[1]]]))
    if extras:
        ex = np.vstack(extras)
        lo = np.minimum(lo, ex.min(0))
        hi = np.maximum(hi, ex.max(0))

    cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
    span = max(float(hi[0] - lo[0]), float(hi[1] - lo[1])) * 1.24
    return (cx - 0.52 * span, cx + 0.52 * span), (cy - 0.50 * span, cy + 0.52 * span)


def load_rgb_index(dataset_dir: Path) -> Tuple[np.ndarray, List[Path]]:
    ts_list, paths = [], []
    rgb_txt = dataset_dir / "rgb.txt"
    if rgb_txt.is_file():
        with rgb_txt.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = s.split()
                if len(p) >= 2 and (dataset_dir / p[1]).is_file():
                    ts_list.append(float(p[0]))
                    paths.append(dataset_dir / p[1])
    if not paths:
        for p in sorted((dataset_dir / "rgb").glob("*.png")):
            try:
                ts_list.append(float(p.stem))
                paths.append(p)
            except ValueError:
                continue
    return np.asarray(ts_list, dtype=np.float64), paths


def index_dump_dir(dump_dir: Optional[Path]) -> Tuple[np.ndarray, List[Path]]:
    if dump_dir is None or not dump_dir.is_dir():
        return np.empty(0), []
    items = []
    for meta_p in dump_dir.glob("frame_*/meta.json"):
        try:
            d = json.loads(meta_p.read_text(encoding="utf-8"))
            items.append((float(d["timestamp"]), meta_p.parent))
        except Exception:
            continue
    items.sort(key=lambda x: x[0])
    return (np.asarray([x[0] for x in items], dtype=np.float64), [x[1] for x in items]) if items else (np.empty(0), [])


def _mask_border(mask: np.ndarray, width: int = 2) -> np.ndarray:
    return mask & (~binary_erosion(mask, iterations=width)) if mask.any() else mask


def _load_kps(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.empty((0, 2), dtype=np.float64)
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = [[float(r["x"]), float(r["y"])] for r in csv.DictReader(f)]
    return np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 2), dtype=np.float64)


def composite_rgb_telemetry(rgb: np.ndarray, frame_dump: Optional[Path]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32)
    kept_kps = np.empty((0, 2), dtype=np.float64)
    fs_pts_np = np.empty((0, 2), dtype=np.float64)
    if frame_dump is None:
        return rgb, kept_kps, fs_pts_np

    def _read_mask(p: Path) -> np.ndarray:
        if not p.is_file():
            return np.zeros((h, w), dtype=bool)
        im = Image.open(p).convert("L")
        if im.size != (w, h):
            im = im.resize((w, h), Image.NEAREST)
        return np.asarray(im) > 0

    prior = _read_mask(frame_dump / "prior_mask.png")
    fs_m = _read_mask(frame_dump / "fs_mask.png")
    dist_px = distance_transform_edt(~prior) if prior.any() else np.full((h, w), 999.0, dtype=np.float32)
    bh_band = (~prior) & (dist_px <= 18.0)
    non_prior_fs = fs_m & (~prior)

    if prior.any():
        out[prior] = 0.72 * out[prior] + 0.28 * np.array([213.0, 94.0, 0.0])
    if bh_band.any():
        out[bh_band] = 0.68 * out[bh_band] + 0.32 * np.array([230.0, 159.0, 0.0])
    if non_prior_fs.any():
        out[non_prior_fs] = 0.66 * out[non_prior_fs] + 0.34 * np.array([0.0, 114.0, 178.0])

    out[_mask_border(prior | bh_band, 2)] = np.array([217.0, 119.0, 6.0])
    out[_mask_border(non_prior_fs, 2)] = np.array([0.0, 114.0, 178.0])

    kept_kps = _load_kps(frame_dump / "kps_kept.csv")
    if kept_kps.shape[0] > 220:
        kept_kps = kept_kps[:: max(1, kept_kps.shape[0] // 220)]

    cf_p = frame_dump / "fs_conflicts.csv"
    if cf_p.is_file():
        with cf_p.open("r", encoding="utf-8", newline="") as f:
            rows = [[float(r["u"]), float(r["v"])] for r in csv.DictReader(f)]
        if rows:
            pts = np.asarray(rows, dtype=np.float64)
            ui = np.clip(pts[:, 0].astype(int), 0, w - 1)
            vi = np.clip(pts[:, 1].astype(int), 0, h - 1)
            fs_pts_np = pts[non_prior_fs[vi, ui]]
            if fs_pts_np.shape[0] > 80:
                fs_pts_np = fs_pts_np[:: max(1, fs_pts_np.shape[0] // 80)]

    return np.clip(out, 0, 255).astype(np.uint8), kept_kps, fs_pts_np


def in_frustum(pts_gt: np.ndarray, t_wc: np.ndarray, R_wc: np.ndarray) -> np.ndarray:
    if pts_gt.size == 0:
        return np.zeros(0, dtype=bool)
    fx, fy, cx, cy = BONN_INTRINSICS
    pts_c = (pts_gt - t_wc) @ R_wc
    z = pts_c[:, 2]
    ok = (z > 0.30) & (z < 4.50)
    u = fx * (pts_c[:, 0] / np.where(ok, z, 1.0)) + cx
    v = fy * (pts_c[:, 1] / np.where(ok, z, 1.0)) + cy
    return ok & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)


def _pretty_label(cname: str) -> str:
    return {"chair": "Chair", "refrigerator": "Fridge", "laptop": "Laptop",
            "tv": "Monitor", "monitor": "Monitor", "table": "Table"}.get(cname.lower(), cname.capitalize())


def setup_bev_panel(
    ax: plt.Axes, arm: Dict[str, Any], gt_t: np.ndarray, mode: str,
    xlim: Tuple[float, float], ylim: Tuple[float, float], show_ylabel: bool,
) -> Dict[str, Any]:
    accent = PALETTE["base"] if mode == "mask_only" else PALETTE["ours"]
    title = "(b) Mask-Only SLAM (Live BEV)" if mode == "mask_only" else "(c) RayGate-SLAM (Ours, Live BEV)"
    ax.set_facecolor("#FFFFFF")
    ax.plot(gt_t[:, 0], gt_t[:, 1], color=PALETTE["gt"], lw=1.15, ls="--", alpha=0.60, zorder=2)

    sc_bg = ax.scatter([], [], s=2.2, c="#94A3B8", alpha=0.40, linewidths=0, zorder=1)
    line_est, = ax.plot([], [], color=accent, lw=1.8, alpha=0.95, zorder=6)
    frustum = Polygon([[0, 0], [0, 0], [0, 0]], closed=True, fc=accent, ec=accent, lw=1.0, alpha=0.28, zorder=7)
    ax.add_patch(frustum)
    cam_dot = ax.scatter([], [], s=24, c=accent, edgecolors="white", linewidths=0.7, zorder=8)

    box_artists = []
    for b in arm["boxes"]:
        col = PALETTE["base"] if mode == "mask_only" else CLASS_COLORS.get(b.class_name, PALETTE["ours"])
        w = max(0.14, float(b.bmax[0] - b.bmin[0]))
        h = max(0.14, float(b.bmax[1] - b.bmin[1]))
        rf = Rectangle((b.bmin[0], b.bmin[1]), w, h, fc=col, ec="none", alpha=0.16, visible=False, zorder=3)
        re = Rectangle((b.bmin[0], b.bmin[1]), w, h, fc="none", ec=col, lw=1.25,
                       ls="--" if mode == "mask_only" else "-", visible=False, zorder=4)
        ax.add_patch(rf); ax.add_patch(re)
        psc = ax.scatter([], [], s=3.5, c=col, alpha=0.50, linewidths=0, zorder=3)
        lbl = None
        if mode == "full":
            y_pos = float(b.bmin[1]) - 0.12 if (b.class_name == "laptop" and b.centroid[0] < -1.5) else float(b.bmax[1]) + 0.09
            va = "top" if (b.class_name == "laptop" and b.centroid[0] < -1.5) else "bottom"
            lbl = ax.text(float(b.centroid[0]), y_pos, _pretty_label(b.class_name),
                          fontsize=7.2, fontweight="bold", color=col, ha="center", va=va, visible=False, zorder=9)
        box_artists.append((rf, re, psc, lbl))

    pill = ax.text(
        0.50, 0.965, "", transform=ax.transAxes, ha="center", va="top",
        fontsize=7.3, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec=accent, lw=0.75, alpha=0.93), zorder=12,
    )

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#E2E8F0", lw=0.5)
    ax.set_xlabel("X (m)", fontsize=8.0, labelpad=2, color="#334155")
    if show_ylabel:
        ax.set_ylabel("Y (m)", fontsize=8.0, labelpad=2, color="#334155")
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(labelsize=7.2, colors="#475569")
    ax.set_title(title, fontsize=8.8, fontweight="bold", color=accent, pad=5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")

    return {
        "sc_bg": sc_bg, "line_est": line_est, "frustum": frustum, "cam_dot": cam_dot,
        "box_artists": box_artists, "pill": pill,
        "bg_seen": np.zeros(len(arm["bg"]), dtype=bool),
        "box_seen": [np.zeros(len(b.pts), dtype=bool) for b in arm["boxes"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 3-panel Mask-Only vs RayGate-SLAM live comparison demo.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("../orb/datasets/Bonn_RGBD/rgbd_bonn_crowd2"))
    parser.add_argument("--mask-dir", type=Path, default=Path("results/inst_mask_only/bonn/bonn_crowd2/run_1"))
    parser.add_argument("--full-dir", type=Path, default=Path("results/inst_full/bonn/bonn_crowd2/run_1"))
    parser.add_argument("--dump-dir", type=Path, default=Path("/tmp/raygate_dump/demo_crowd2"))
    parser.add_argument("--out-mp4", type=Path, default=Path("assets/demo_3panel_crowd2.mp4"))
    parser.add_argument("--out-gif", type=Path, default=Path("assets/demo_3panel_crowd2.gif"))
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--end", type=int, default=560)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--gif-fps", type=int, default=10)
    parser.add_argument("--gif-width", type=int, default=960)
    args = parser.parse_args()

    gt_ts, gt_t, _ = load_tum_poses(args.dataset_dir / "groundtruth.txt")
    arm_mask = load_arm_single_run(args.mask_dir, gt_ts, gt_t)
    arm_full = load_arm_single_run(args.full_dir, gt_ts, gt_t)
    rgb_ts, rgb_paths = load_rgb_index(args.dataset_dir)
    dump_ts, dump_dirs = index_dump_dir(args.dump_dir)
    xlim, ylim = compute_shared_limits(gt_t, arm_full, arm_mask)

    seq_name = args.dataset_dir.name.replace("rgbd_", "")
    fps_txt = f"{1000.0 / arm_full['avg_ms']:.1f} FPS" if np.isfinite(arm_full["avg_ms"]) and arm_full["avg_ms"] > 0 else "~30 FPS"
    print(f"[3PANEL] {seq_name} | MaskOnly ATE={arm_mask['ate_cm']:.1f} cm ({len(arm_mask['boxes'])} objs) "
          f"vs. RayGate-SLAM ATE={arm_full['ate_cm']:.1f} cm ({len(arm_full['boxes'])} objs, {fps_txt})")

    # Build figure: 12.2 x 4.25 in @ 112 DPI -> ~1366 x 476 px
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"]})
    fig = plt.figure(figsize=(12.2, 4.25), dpi=112, facecolor="#FFFFFF")
    ax_rgb = fig.add_axes([0.014, 0.17, 0.355, 0.69])
    ax_m = fig.add_axes([0.415, 0.17, 0.275, 0.69])
    ax_f = fig.add_axes([0.710, 0.17, 0.275, 0.69])

    hud = fig.text(0.50, 0.962, "", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#0F172A")

    im_rgb = ax_rgb.imshow(np.zeros((480, 640, 3), dtype=np.uint8), aspect="auto", zorder=1)
    sc_kept = ax_rgb.scatter([], [], s=7, c=PALETTE["good"], edgecolors="white", linewidths=0.3, alpha=0.88, zorder=4)
    sc_fs = ax_rgb.scatter([], [], s=12, c=PALETTE["ours"], edgecolors="white", linewidths=0.4, alpha=0.95, zorder=5)
    ax_rgb.set_xlim(0, 640); ax_rgb.set_ylim(480, 0)
    ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
    ax_rgb.set_title("(a) Live RGB-D & Online Hygiene Gates", fontsize=8.8, fontweight="bold", color="#1E293B", pad=5)
    for sp in ax_rgb.spines.values():
        sp.set_edgecolor("#CBD5E1")

    st_mask = setup_bev_panel(ax_m, arm_mask, gt_t, "mask_only", xlim, ylim, show_ylabel=True)
    st_full = setup_bev_panel(ax_f, arm_full, gt_t, "full", xlim, ylim, show_ylabel=False)

    # Split bottom legends
    handles_a = [
        Patch(fc=PALETTE["warn"], ec="#D97706", alpha=0.50, lw=0.9, label="Prior mask + BH margin"),
        Patch(fc=PALETTE["ours"], ec=PALETTE["ours"], alpha=0.40, lw=0.9, label="FS 2.5-D conflict mask"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["good"], markersize=5, label="Verified static kps"),
    ]
    fig.legend(handles=handles_a, loc="lower center", bbox_to_anchor=(0.192, 0.015),
               ncol=3, frameon=False, fontsize=7.1, handlelength=1.1, columnspacing=0.7)
    fig.add_artist(Line2D([0.390, 0.390], [0.018, 0.095], transform=fig.transFigure, color="#CBD5E1", lw=0.8))

    handles_bc = [
        Line2D([0], [0], color=PALETTE["gt"], lw=1.2, ls="--", label="Ground-truth traj."),
        Line2D([0], [0], color=PALETTE["base"], lw=1.8, label="Mask-Only traj."),
        Line2D([0], [0], color=PALETTE["ours"], lw=1.8, label="RayGate-SLAM traj."),
        Patch(fc="#94A3B8", ec="#475569", alpha=0.35, lw=0.9, label="Static 3-D object boxes"),
    ]
    fig.legend(handles=handles_bc, loc="lower center", bbox_to_anchor=(0.700, 0.015),
               ncol=4, frameon=False, fontsize=7.2, handlelength=1.3, columnspacing=1.0)

    # Pre-warm causal visibility up to start frame
    start_idx = max(0, args.start)
    end_idx = min(len(rgb_paths), args.end) if args.end > 0 else len(rgb_paths)
    for k in range(0, start_idx, max(1, args.stride)):
        q_ts = float(rgb_ts[k])
        for arm, st in ((arm_mask, st_mask), (arm_full, st_full)):
            ei = match_nearest(q_ts, arm["ts"], max_diff=0.03)
            if ei is None:
                continue
            st["bg_seen"] |= in_frustum(arm["bg"], arm["t"][ei], arm["R"][ei])
            for bi, b in enumerate(arm["boxes"]):
                st["box_seen"][bi] |= in_frustum(b.pts, arm["t"][ei], arm["R"][ei])

    frustum_local = np.array([[0.0, 0.0, 0.0], [-0.42, 0.0, 0.72], [0.42, 0.0, 0.72]], dtype=np.float64)
    ffmpeg = find_ffmpeg()
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc: Optional[subprocess.Popen] = None
    pil_frames: List[Image.Image] = []
    frame_indices = list(range(start_idx, end_idx, max(1, args.stride)))

    print(f"[RENDER] Rendering {len(frame_indices)} frames ({start_idx}..{end_idx}, stride={args.stride})...")
    for step_i, idx in enumerate(frame_indices):
        q_ts = float(rgb_ts[idx])
        rgb = np.asarray(Image.open(rgb_paths[idx]).convert("RGB"))
        di = match_nearest(q_ts, dump_ts, max_diff=0.025)
        comp_rgb, kept_kps, fs_pts_np = composite_rgb_telemetry(rgb, dump_dirs[di] if di is not None else None)
        im_rgb.set_data(comp_rgb)
        sc_kept.set_offsets(kept_kps if kept_kps.size > 0 else np.empty((0, 2)))
        sc_fs.set_offsets(fs_pts_np if fs_pts_np.size > 0 else np.empty((0, 2)))

        gi = match_nearest(q_ts, gt_ts, max_diff=0.03)
        for arm, st in ((arm_mask, st_mask), (arm_full, st_full)):
            ei = match_nearest(q_ts, arm["ts"], max_diff=0.03)
            live_err_str = "--"
            if ei is not None:
                t_cur, R_cur = arm["t"][ei], arm["R"][ei]
                st["line_est"].set_data(arm["t"][: ei + 1, 0], arm["t"][: ei + 1, 1])
                st["cam_dot"].set_offsets(np.array([[t_cur[0], t_cur[1]]]))
                f_gt = (frustum_local @ R_cur.T) + t_cur
                st["frustum"].set_xy(f_gt[:, :2])

                if gi is not None:
                    live_cm = float(np.linalg.norm(t_cur - gt_t[gi])) * 100.0
                    live_err_str = f"{live_cm:.1f} cm"

                st["bg_seen"] |= in_frustum(arm["bg"], t_cur, R_cur)
                st["sc_bg"].set_offsets(arm["bg"][st["bg_seen"], :2] if st["bg_seen"].any() else np.empty((0, 2)))

                for bi, b in enumerate(arm["boxes"]):
                    st["box_seen"][bi] |= in_frustum(b.pts, t_cur, R_cur)
                    rf, re, psc, lbl = st["box_artists"][bi]
                    if int(st["box_seen"][bi].sum()) >= 5:
                        rf.set_visible(True); re.set_visible(True)
                        if lbl is not None:
                            lbl.set_visible(True)
                        psc.set_offsets(b.pts[st["box_seen"][bi], :2])

            st["pill"].set_text(f"Live Err: {live_err_str}  |  Seq ATE: {arm['ate_cm']:.1f} cm")

        hud.set_text(f"RayGate-SLAM Real-Time Comparison  |  {seq_name}  |  Frame {idx}/{len(rgb_paths)}  |  Online: {fps_txt}")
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
                    "-crf", "20", "-preset", "medium", "-movflags", "+faststart",
                    str(args.out_mp4),
                ], stdin=subprocess.PIPE)
            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
        else:
            pil_frames.append(Image.fromarray(frame).quantize(colors=128, method=Image.Quantize.MEDIANCUT))

        if (step_i + 1) % 40 == 0 or (step_i + 1) == len(frame_indices):
            print(f"  rendered {step_i + 1}/{len(frame_indices)} frames", flush=True)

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
        print(f"[WARN] ffmpeg not found; saved GIF via Pillow: {args.out_gif} (run `pip install imageio-ffmpeg` for MP4)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())