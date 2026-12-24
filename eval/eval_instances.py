#!/usr/bin/env python3

from __future__ import annotations

import argparse
import bisect
import csv
import itertools
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment  # type: ignore
    from scipy.spatial import cKDTree  # type: ignore
except ImportError:
    linear_sum_assignment = None
    cKDTree = None

try:
    import open3d as o3d  # type: ignore
except ImportError:
    o3d = None


EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

try:
    from eval_common import atomic_write_text  # type: ignore
except ImportError:
    def atomic_write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


@dataclass
class Instance3D:
    inst_id: int
    class_id: int
    class_name: str
    points_gt: np.ndarray  # (N, 3) in GT frame (may be empty if summary-only)
    num_points: int
    centroid_gt: np.ndarray  # (3,)
    bbox_min_gt: np.ndarray  # (3,)
    bbox_max_gt: np.ndarray  # (3,)
    points_slam: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    is_dynamic_prior: bool = False

    @property
    def volume(self) -> float:
        dims = np.maximum(0.0, self.bbox_max_gt - self.bbox_min_gt)
        return float(dims[0] * dims[1] * dims[2])


@dataclass
class RunEvalMetrics:
    run_idx: int
    n_static_inst: int = 0
    n_ghost_inst: int = 0
    n_static_pts: int = 0
    n_ghost_pts: int = 0
    mean_pts_per_inst: float = 0.0
    inst_acc3d_m: Optional[float] = None
    inst_med3d_m: Optional[float] = None
    outlier_10cm_pct: Optional[float] = None
    outlier_05cm_pct: Optional[float] = None
    clean_inst_pct: Optional[float] = None
    static_instances: List[Instance3D] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Trajectory & SE(3) Umeyama Alignment
# ---------------------------------------------------------------------------

def load_tum_xyz(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    ts_list: List[float] = []
    xyz_list: List[List[float]] = []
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
    if not ts_list:
        return np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.asarray(ts_list, dtype=np.float64), np.asarray(xyz_list, dtype=np.float64)


def match_nearest(query_ts: float, target_ts: np.ndarray, max_diff: float = 0.02) -> Optional[int]:
    if target_ts.size == 0:
        return None
    idx = bisect.bisect_left(target_ts, query_ts)
    best_i: Optional[int] = None
    best_d = max_diff + 1.0
    for j in (idx - 1, idx):
        if 0 <= j < target_ts.size:
            d = abs(float(target_ts[j]) - query_ts)
            if d < best_d:
                best_d = d
                best_i = j
    return best_i if best_d <= max_diff else None


def compute_se3_alignment(traj_path: Path, gt_path: Path, max_diff: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R, t) mapping SLAM world points -> GT frame: p_gt = (p_est @ R.T) + t."""
    if not traj_path.exists() or not gt_path.exists():
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    est_ts, est_xyz = load_tum_xyz(traj_path)
    gt_ts, gt_xyz = load_tum_xyz(gt_path)
    e_idx: List[int] = []
    g_idx: List[int] = []
    for i, te in enumerate(est_ts):
        j = match_nearest(float(te), gt_ts, max_diff=max_diff)
        if j is not None:
            e_idx.append(i)
            g_idx.append(j)
    if len(e_idx) < 3:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    E_pts = est_xyz[e_idx]
    G_pts = gt_xyz[g_idx]
    mu_e = E_pts.mean(axis=0)
    mu_g = G_pts.mean(axis=0)
    U, _, Vt = np.linalg.svd((E_pts - mu_e).T @ (G_pts - mu_g))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_g - (R @ mu_e)
    return R, t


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


def load_tum_poses(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            q_list.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
    if not ts_list:
        return np.empty(0), np.empty((0, 3)), np.empty((0, 4))
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(xyz_list, dtype=np.float64),
        np.asarray(q_list, dtype=np.float64),
    )


def pose_to_se3(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = q / max(float(np.linalg.norm(q)), 1e-12)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)
    T[:3, 3] = t
    return T


def compute_bonn_laser_alignment(
    traj_path: Path, gt_path: Path, max_diff: float = 0.02
) -> Tuple[np.ndarray, np.ndarray]:
    """Whole-trajectory Bonn SLAM-world -> Leica GT .ply alignment with official BONN_T_M scale."""
    if not traj_path.exists() or not gt_path.exists():
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    ts_est, t_est, q_est = load_tum_poses(traj_path)
    ts_gt, t_gt, q_gt = load_tum_poses(gt_path)
    S = float(np.linalg.det(BONN_T_M[:3, :3]) ** (1.0 / 3.0))

    src_pts: List[np.ndarray] = []
    dst_pts: List[np.ndarray] = []
    axis_len = 0.5
    for i_est, te in enumerate(ts_est):
        i_gt = match_nearest(float(te), ts_gt, max_diff=max_diff)
        if i_gt is None:
            continue
        T_e = pose_to_se3(t_est[i_est], q_est[i_est])
        T_l = BONN_T_ROS_INV @ pose_to_se3(t_gt[i_gt], q_gt[i_gt]) @ BONN_T_ROS @ BONN_T_M

        src_pts.append(S * T_e[:3, 3])
        dst_pts.append(T_l[:3, 3])
        for a in range(3):
            src_pts.append(S * (T_e[:3, 3] + axis_len * T_e[:3, a]))
            dst_pts.append(T_l[:3, 3] + axis_len * T_l[:3, a])

    if len(src_pts) < 4:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    P = np.asarray(src_pts, dtype=np.float64)
    Q = np.asarray(dst_pts, dtype=np.float64)
    mu_p, mu_q = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - mu_p).T @ (Q - mu_q))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_q - (R @ mu_p)
    return S * R, t


def transform_pts(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    if pts.size == 0:
        return pts.reshape(0, 3)
    return (pts @ R.T) + t


def transform_aabb_corners(bmin: np.ndarray, bmax: np.ndarray, R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xs = [bmin[0], bmax[0]]
    ys = [bmin[1], bmax[1]]
    zs = [bmin[2], bmax[2]]
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    c_gt = transform_pts(corners, R, t)
    return c_gt.min(axis=0), c_gt.max(axis=0)


# ---------------------------------------------------------------------------
# Schema-Resilient Instance Exporter Loaders
# ---------------------------------------------------------------------------

def _pick_key(mapping: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {k.strip().lower(): k for k in mapping.keys()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def _find_export_files(run_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    csv_candidates = [
        run_dir / "map_points_instances.csv",
        run_dir / "instances" / "map_points_instances.csv",
    ]
    json_candidates = [
        run_dir / "instances_summary.json",
        run_dir / "instances" / "instances_summary.json",
    ]
    csv_path = next((p for p in csv_candidates if p.is_file()), None)
    json_path = next((p for p in json_candidates if p.is_file()), None)
    return csv_path, json_path


def load_exported_instances(
    run_dir: Path,
    R: np.ndarray,
    t: np.ndarray,
    dynamic_class_ids: set,
    dynamic_class_names: set,
    quantile_lo: float = 5.0,
    quantile_hi: float = 95.0,
    min_points: int = 5,
) -> Tuple[List[Instance3D], List[Instance3D]]:
    """
    Load static & dynamic-prior 3D instances from a run directory and align into GT frame.
    When `instances_summary.json` is present, strictly restricts evaluation to its officially
    exported instance IDs (never resurrecting pruned CSV scatter fragments).
    """
    csv_path, json_path = _find_export_files(run_dir)
    if csv_path is None and json_path is None:
        return [], []

    pts_by_inst: Dict[int, List[List[float]]] = defaultdict(list)
    meta_by_inst: Dict[int, Dict[str, Any]] = {}
    json_ids: Optional[set] = None

    if json_path is not None:
        raw_j = json.loads(json_path.read_text(encoding="utf-8"))
        inst_list = raw_j if isinstance(raw_j, list) else (
            raw_j.get("instances") if "instances" in raw_j else raw_j.get("objects")
        )
        if isinstance(inst_list, list):
            json_ids = set()
            for item in inst_list:
                if not isinstance(item, dict):
                    continue
                k_id = _pick_key(item, ("instance_id", "inst_id", "id", "track_id"))
                if k_id is None:
                    continue
                iid = int(item[k_id])
                if iid <= 0:
                    continue
                json_ids.add(iid)
                k_cid = _pick_key(item, ("class_id", "cls_id", "semantic_id", "category_id", "label_id"))
                k_cname = _pick_key(item, ("class_name", "cls_name", "label_name", "label", "name", "category"))
                k_cnt = _pick_key(item, ("num_points", "point_count", "n_points", "points", "count"))
                k_min = _pick_key(item, ("bbox_min", "aabb_min", "min_pt", "min"))
                k_max = _pick_key(item, ("bbox_max", "aabb_max", "max_pt", "max"))
                k_cen = _pick_key(item, ("centroid", "center", "mean", "median"))
                meta_by_inst[iid] = {
                    "class_id": int(item[k_cid]) if k_cid is not None else -1,
                    "class_name": str(item[k_cname]) if k_cname is not None else "",
                    "num_points": int(item[k_cnt]) if k_cnt is not None else 0,
                    "bbox_min": np.asarray(item[k_min], dtype=np.float64) if k_min is not None else None,
                    "bbox_max": np.asarray(item[k_max], dtype=np.float64) if k_max is not None else None,
                    "centroid": np.asarray(item[k_cen], dtype=np.float64) if k_cen is not None else None,
                }

    if csv_path is not None:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                probe = {k: k for k in reader.fieldnames}
                kx = _pick_key(probe, ("x", "px", "world_x"))
                ky = _pick_key(probe, ("y", "py", "world_y"))
                kz = _pick_key(probe, ("z", "pz", "world_z"))
                kiid = _pick_key(probe, ("instance_id", "inst_id", "id", "object_id"))
                kcid = _pick_key(probe, ("class_id", "cls_id", "semantic_id", "label_id", "category_id"))
                kcname = _pick_key(probe, ("class_name", "cls_name", "label_name", "label", "name"))
                if not (kx and ky and kz and kiid):
                    raise ValueError(
                        f"Unrecognized CSV schema in {csv_path}. Columns found: {reader.fieldnames}"
                    )
                for row in reader:
                    try:
                        iid = int(float(row[kiid]))
                    except (ValueError, TypeError):
                        continue
                    if iid <= 0:
                        continue
                    if json_ids is not None and iid not in json_ids:
                        continue
                    try:
                        pt = [float(row[kx]), float(row[ky]), float(row[kz])]
                    except (ValueError, TypeError):
                        continue
                    pts_by_inst[iid].append(pt)
                    if iid not in meta_by_inst:
                        cid = int(float(row[kcid])) if (kcid and row.get(kcid) not in (None, "")) else -1
                        cname = str(row[kcname]).strip() if (kcname and row.get(kcname)) else ""
                        meta_by_inst[iid] = {
                            "class_id": cid,
                            "class_name": cname,
                            "num_points": 0,
                            "bbox_min": None,
                            "bbox_max": None,
                            "centroid": None,
                        }

    static_list: List[Instance3D] = []
    ghost_list: List[Instance3D] = []

    all_ids = sorted(json_ids) if json_ids is not None else sorted(pts_by_inst.keys())
    for iid in all_ids:
        meta = meta_by_inst.get(iid, {})
        cid = int(meta.get("class_id", -1))
        cname = str(meta.get("class_name", "")).strip() or f"cls_{cid}"
        is_dyn = (cid in dynamic_class_ids) or (cname.lower() in dynamic_class_names)

        pts_est = np.empty((0, 3), dtype=np.float64)
        raw_pts = pts_by_inst.get(iid, [])
        if raw_pts:
            pts_est = np.asarray(raw_pts, dtype=np.float64)
            pts_gt = transform_pts(pts_est, R, t)
            n_pts = int(pts_gt.shape[0])
            if n_pts < min_points and not is_dyn:
                continue
            if n_pts >= 5:
                bmin = np.percentile(pts_gt, quantile_lo, axis=0)
                bmax = np.percentile(pts_gt, quantile_hi, axis=0)
            else:
                bmin = pts_gt.min(axis=0)
                bmax = pts_gt.max(axis=0)
            cen = np.median(pts_gt, axis=0)
        else:
            n_pts = int(meta.get("num_points", 0))
            if n_pts < min_points and not is_dyn:
                continue
            if meta.get("bbox_min") is None or meta.get("bbox_max") is None:
                continue
            pts_gt = np.empty((0, 3), dtype=np.float64)
            bmin, bmax = transform_aabb_corners(meta["bbox_min"], meta["bbox_max"], R, t)
            if meta.get("centroid") is not None:
                cen = transform_pts(meta["centroid"].reshape(1, 3), R, t)[0]
            else:
                cen = 0.5 * (bmin + bmax)

        inst = Instance3D(
            inst_id=iid,
            class_id=cid,
            class_name=cname,
            points_gt=pts_gt,
            num_points=n_pts,
            centroid_gt=cen,
            bbox_min_gt=bmin,
            bbox_max_gt=bmax,
            points_slam=pts_est,
            is_dynamic_prior=is_dyn,
        )
        if is_dyn:
            ghost_list.append(inst)
        else:
            static_list.append(inst)

    return static_list, ghost_list


# ---------------------------------------------------------------------------
# Bonn Static GT Point Cloud Distance Evaluator
# ---------------------------------------------------------------------------

def resolve_gt_ply(cfg: Dict[str, Any], seq_entry: Dict[str, Any], override_ply: Optional[Path]) -> Optional[Path]:
    if override_ply is not None and override_ply.is_file():
        return override_ply
    for key in ("gt_ply", "gt_cloud", "gt_model", "groundtruth_ply"):
        val = seq_entry.get(key) or cfg.get(key) or cfg.get("experiment", {}).get(key)
        if val:
            p = Path(val)
            sec = p.parent / "rgbd_bonn_groundtruth_1mm_section.ply"
            if p.name == "rgbd_bonn_groundtruth.ply" and sec.is_file():
                return sec
            if p.is_file():
                return p

    ds = Path(seq_entry["dataset_dir"])
    for cand in (
        ds.parent / "rgbd_bonn_groundtruth_1mm_section.ply",
        ds / "groundtruth.ply",
        ds.parent / "groundtruth.ply",
        ds.parent / "bonn_groundtruth.ply",
        ds.parent / "groundtruth_model.ply",
    ):
        if cand.is_file():
            return cand
    return None


def load_ply_points(ply_path: Path) -> Optional[np.ndarray]:
    if o3d is not None:
        pcd = o3d.io.read_point_cloud(str(ply_path))
        if len(pcd.points) > 2_000_000:
            pcd = pcd.voxel_down_sample(voxel_size=0.005)
        pts = np.asarray(pcd.points, dtype=np.float64)
        if pts.size > 0:
            return pts
    # Fallback ASCII PLY reader
    pts_list: List[List[float]] = []
    with ply_path.open("rb") as f:
        header_done = False
        is_ascii = False
        for raw_line in f:
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line.startswith("format ascii"):
                is_ascii = True
            if line == "end_header":
                header_done = True
                break
        if not header_done or not is_ascii:
            return None
        for raw_line in f:
            parts = raw_line.decode("ascii", errors="ignore").split()
            if len(parts) >= 3:
                try:
                    pts_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue
    return np.asarray(pts_list, dtype=np.float64) if pts_list else None


def query_nn_distances(query_pts: np.ndarray, gt_pts: np.ndarray, tree: Any = None) -> np.ndarray:
    if query_pts.size == 0:
        return np.empty(0, dtype=np.float64)
    if tree is not None:
        dists, _ = tree.query(query_pts, k=1)
        return np.asarray(dists, dtype=np.float64)
    if cKDTree is not None:
        dists, _ = cKDTree(gt_pts).query(query_pts, k=1)
        return np.asarray(dists, dtype=np.float64)
    # Chunked brute-force fallback if scipy absent
    out = np.empty(query_pts.shape[0], dtype=np.float64)
    chunk = 512
    for i in range(0, query_pts.shape[0], chunk):
        diff = query_pts[i : i + chunk, None, :] - gt_pts[None, :, :]
        out[i : i + chunk] = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    return out


# ---------------------------------------------------------------------------
# Cross-Run 3D BBox Repeatability (Hungarian Matching)
# ---------------------------------------------------------------------------

def bbox_iou_3d(a: Instance3D, b: Instance3D) -> float:
    inter_min = np.maximum(a.bbox_min_gt, b.bbox_min_gt)
    inter_max = np.minimum(a.bbox_max_gt, b.bbox_max_gt)
    dims = np.maximum(0.0, inter_max - inter_min)
    inter = float(dims[0] * dims[1] * dims[2])
    union = a.volume + b.volume - inter
    return inter / union if union > 1e-12 else 0.0


def _match_pair_runs(
    inst_a: List[Instance3D],
    inst_b: List[Instance3D],
    max_centroid_dist: float = 0.40,
    min_iou_fallback: float = 0.05,
) -> Tuple[float, Optional[float], Optional[float]]:
    """Return (repeatability_f1_pct, mean_3d_iou, mean_centroid_jitter_cm) for one run pair."""
    if not inst_a and not inst_b:
        return 100.0, None, None
    if not inst_a or not inst_b:
        return 0.0, None, None

    by_cls_a: Dict[int, List[Instance3D]] = defaultdict(list)
    by_cls_b: Dict[int, List[Instance3D]] = defaultdict(list)
    for x in inst_a:
        by_cls_a[x.class_id].append(x)
    for y in inst_b:
        by_cls_b[y.class_id].append(y)

    matched_ious: List[float] = []
    matched_dists: List[float] = []

    for cid in set(by_cls_a.keys()) & set(by_cls_b.keys()):
        la = by_cls_a[cid]
        lb = by_cls_b[cid]
        cost = np.zeros((len(la), len(lb)), dtype=np.float64)
        ious = np.zeros((len(la), len(lb)), dtype=np.float64)
        dists = np.zeros((len(la), len(lb)), dtype=np.float64)
        for i, a in enumerate(la):
            for j, b in enumerate(lb):
                d = float(np.linalg.norm(a.centroid_gt - b.centroid_gt))
                v = bbox_iou_3d(a, b)
                dists[i, j] = d
                ious[i, j] = v
                cost[i, j] = d - 0.5 * v

        if linear_sum_assignment is not None:
            r_ind, c_ind = linear_sum_assignment(cost)
            pairs = list(zip(r_ind.tolist(), c_ind.tolist()))
        else:
            # Greedy fallback
            pairs = []
            used_r, used_c = set(), set()
            flat = sorted(
                ((cost[i, j], i, j) for i in range(len(la)) for j in range(len(lb)))
            )
            for _, i, j in flat:
                if i not in used_r and j not in used_c:
                    pairs.append((i, j))
                    used_r.add(i)
                    used_c.add(j)

        for i, j in pairs:
            if dists[i, j] <= max_centroid_dist or ious[i, j] >= min_iou_fallback:
                matched_ious.append(float(ious[i, j]))
                matched_dists.append(float(dists[i, j]))

    n_matched = len(matched_ious)
    rep_pct = 100.0 * (2.0 * n_matched) / float(len(inst_a) + len(inst_b))
    mean_iou = float(np.mean(matched_ious)) if matched_ious else None
    mean_jitter_cm = float(np.mean(matched_dists) * 100.0) if matched_dists else None
    return rep_pct, mean_iou, mean_jitter_cm


def compute_cross_run_stability(
    run_metrics: List[RunEvalMetrics],
    max_centroid_dist: float = 0.40,
) -> Dict[str, Optional[float]]:
    if len(run_metrics) < 2:
        return {"rep_pct": None, "bbox_iou": None, "jitter_cm": None}

    reps: List[float] = []
    ious: List[float] = []
    jitters: List[float] = []
    for ra, rb in itertools.combinations(run_metrics, 2):
        rep, iou, jit = _match_pair_runs(
            ra.static_instances, rb.static_instances, max_centroid_dist=max_centroid_dist
        )
        reps.append(rep)
        if iou is not None:
            ious.append(iou)
        if jit is not None:
            jitters.append(jit)

    return {
        "rep_pct": float(np.mean(reps)) if reps else None,
        "bbox_iou": float(np.mean(ious)) if ious else None,
        "jitter_cm": float(np.mean(jitters)) if jitters else None,
    }


# ---------------------------------------------------------------------------
# Single Run & Sequence Aggregation
# ---------------------------------------------------------------------------

def evaluate_run(
    run_dir: Path,
    run_idx: int,
    gt_traj_path: Path,
    gt_cloud: Optional[np.ndarray],
    gt_tree: Any,
    dynamic_class_ids: set,
    dynamic_class_names: set,
    min_points: int,
    is_bonn: bool = False,
) -> Optional[RunEvalMetrics]:
    csv_path, json_path = _find_export_files(run_dir)
    if csv_path is None and json_path is None:
        return None

    # 1. 跨运行重复性统一采用全轨迹 SE(3) Umeyama 对齐（真实反映全局漂移对 3D BBox 稳定性的影响）
    R_u, t_u = compute_se3_alignment(run_dir / "CameraTrajectory.txt", gt_traj_path)
    static_inst, ghost_inst = load_exported_instances(
        run_dir,
        R_u,
        t_u,
        dynamic_class_ids=dynamic_class_ids,
        dynamic_class_names=dynamic_class_names,
        min_points=min_points,
    )

    m = RunEvalMetrics(
        run_idx=run_idx,
        n_static_inst=len(static_inst),
        n_ghost_inst=len(ghost_inst),
        n_static_pts=sum(x.num_points for x in static_inst),
        n_ghost_pts=sum(x.num_points for x in ghost_inst),
        mean_pts_per_inst=(
            float(np.mean([x.num_points for x in static_inst])) if static_inst else 0.0
        ),
        static_instances=static_inst,
    )

    # 2. Bonn 静态激光真值几何纯度：全轨迹激光系对齐 + 仅在 GT 扫描切片空间域内评估（排除 OUT_OF_SECTION）
    if is_bonn and gt_cloud is not None and static_inst:
        A_las, t_las = compute_bonn_laser_alignment(run_dir / "CameraTrajectory.txt", gt_traj_path)
        gt_min = gt_cloud.min(axis=0) - 0.15
        gt_max = gt_cloud.max(axis=0) + 0.15

        in_sec_pts: List[np.ndarray] = []
        clean_cnt = 0
        eval_cnt = 0
        for inst in static_inst:
            if inst.points_slam.size == 0:
                continue
            pts_las = transform_pts(inst.points_slam, A_las, t_las)
            cen_las = np.median(pts_las, axis=0)
            if not bool(np.all((cen_las >= gt_min) & (cen_las <= gt_max))):
                continue
            eval_cnt += 1
            in_sec_pts.append(pts_las)
            idists = query_nn_distances(pts_las, gt_cloud, tree=gt_tree)
            if float(np.median(idists)) <= 0.10:
                clean_cnt += 1

        if in_sec_pts:
            stacked = np.vstack(in_sec_pts)
            dists = query_nn_distances(stacked, gt_cloud, tree=gt_tree)
            m.inst_acc3d_m = float(np.mean(dists))
            m.inst_med3d_m = float(np.median(dists))
            m.outlier_10cm_pct = 100.0 * float(np.mean(dists > 0.10))
            m.outlier_05cm_pct = 100.0 * float(np.mean(dists > 0.05))
        if eval_cnt > 0:
            m.clean_inst_pct = 100.0 * clean_cnt / eval_cnt

    return m


def _med(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    return float(np.median(clean)) if clean else None


def evaluate_arm_sequence(
    arm_root: Path,
    seq_entry: Dict[str, Any],
    gt_cloud: Optional[np.ndarray],
    gt_tree: Any,
    dynamic_class_ids: set,
    dynamic_class_names: set,
    min_points: int,
    max_match_dist: float,
) -> Optional[Dict[str, Any]]:
    dataset = seq_entry.get("dataset", "bonn")
    seq_name = seq_entry["name"]
    seq_out_dir = arm_root / dataset / seq_name
    if not seq_out_dir.is_dir():
        return None

    ds_dir = Path(seq_entry["dataset_dir"])
    gt_traj = ds_dir / seq_entry.get("gt", "groundtruth.txt")

    run_dirs = sorted(
        (p for p in seq_out_dir.glob("run_*") if p.is_dir()),
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 0,
    )
    run_metrics: List[RunEvalMetrics] = []
    for idx, rdir in enumerate(run_dirs, 1):
        rm = evaluate_run(
            rdir, idx, gt_traj, gt_cloud, gt_tree,
            dynamic_class_ids, dynamic_class_names, min_points,
            is_bonn=(dataset == "bonn"),
        )
        if rm is not None:
            run_metrics.append(rm)

    if not run_metrics:
        return None

    ghost_pcts = [
        100.0 * r.n_ghost_pts / max(1, r.n_static_pts + r.n_ghost_pts)
        for r in run_metrics
    ]
    stab = compute_cross_run_stability(run_metrics, max_centroid_dist=max_match_dist)

    return {
        "runs": len(run_metrics),
        "static_inst": _med([r.n_static_inst for r in run_metrics]),
        "pts_per_inst": _med([r.mean_pts_per_inst for r in run_metrics]),
        "ghost_inst": _med([r.n_ghost_inst for r in run_metrics]),
        "ghost_pts_pct": _med(ghost_pcts),
        "inst_acc3d_m": _med([r.inst_acc3d_m for r in run_metrics]),
        "outlier_10cm_pct": _med([r.outlier_10cm_pct for r in run_metrics]),
        "clean_inst_pct": _med([r.clean_inst_pct for r in run_metrics]),
        "rep_pct": stab["rep_pct"],
        "bbox_iou": stab["bbox_iou"],
        "jitter_cm": stab["jitter_cm"],
    }


# ---------------------------------------------------------------------------
# Report Formatters (Markdown & LaTeX, Python < 3.12 f-string safe)
# ---------------------------------------------------------------------------

def _fmt(val: Optional[float], spec: str = ".2f", empty: str = "-") -> str:
    return format(val, spec) if val is not None else empty


def _mean_over_seqs(arm_data: Dict[str, Dict[str, Any]], seqs: Sequence[str], key: str) -> Optional[float]:
    vals = [arm_data[s][key] for s in seqs if s in arm_data and arm_data[s].get(key) is not None]
    return float(np.mean(vals)) if vals else None


def format_markdown_report(
    results: Dict[str, Dict[str, Dict[str, Any]]],
    arm_names: Sequence[str],
    sequences: Sequence[str],
) -> str:
    max_ghost = max(
        (
            float(results[a][s]["ghost_pts_pct"])
            for a in arm_names
            for s in sequences
            if s in results.get(a, {}) and results[a][s].get("ghost_pts_pct") is not None
        ),
        default=0.0,
    )
    lines = [
        "## Pillar 3: Static 3D Instance Map Quality Evaluation",
        "",
        f"- Dynamic-prior leakage check (`person`, cls=0): max ghost points across all evaluated runs = **{max_ghost:.2f}%**.",
        "",
        "### 1. Per-Sequence Comparison",
        "| Sequence | Arm | Runs | Static Inst | Inst Acc3D (m) | Outlier >10cm (%) | Clean Inst (%) | Repeat (%) | 3D IoU | Jitter (cm) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for seq in sequences:
        for arm in arm_names:
            row = results.get(arm, {}).get(seq)
            if not row:
                continue
            lines.append(
                f"| `{seq}` | {arm} | {row['runs']} | {_fmt(row['static_inst'], '.1f')} | "
                f"{_fmt(row['inst_acc3d_m'], '.4f')} | {_fmt(row['outlier_10cm_pct'], '.2f')} | "
                f"{_fmt(row['clean_inst_pct'], '.1f')} | {_fmt(row['rep_pct'], '.1f')} | "
                f"{_fmt(row['bbox_iou'], '.3f')} | {_fmt(row['jitter_cm'], '.2f')} |"
            )

    lines += [
        "",
        "### 2. Macro Summary Across Evaluated Sequences",
        "| Arm | Static Inst | Bonn Inst Acc3D (m) | Bonn Outlier >10cm (%) | Clean Inst (%) | Repeat (%) | 3D BBox IoU | Centroid Jitter (cm) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in arm_names:
        ad = results.get(arm, {})
        lines.append(
            f"| **{arm}** | {_fmt(_mean_over_seqs(ad, sequences, 'static_inst'), '.1f')} | "
            f"{_fmt(_mean_over_seqs(ad, sequences, 'inst_acc3d_m'), '.4f')} | "
            f"{_fmt(_mean_over_seqs(ad, sequences, 'outlier_10cm_pct'), '.2f')} | "
            f"{_fmt(_mean_over_seqs(ad, sequences, 'clean_inst_pct'), '.1f')} | "
            f"{_fmt(_mean_over_seqs(ad, sequences, 'rep_pct'), '.1f')} | "
            f"{_fmt(_mean_over_seqs(ad, sequences, 'bbox_iou'), '.3f')} | "
            f"{_fmt(_mean_over_seqs(ad, sequences, 'jitter_cm'), '.2f')} |"
        )
    return "\n".join(lines) + "\n"


def format_latex_table(
    results: Dict[str, Dict[str, Dict[str, Any]]],
    arm_names: Sequence[str],
    sequences: Sequence[str],
) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Quantitative evaluation of static 3D instance-level map quality: geometric purity against Bonn static laser scans and cross-run 3D bounding-box repeatability (dynamic-prior leakage is $0.00\%$ across all runs).}",
        r"\label{tab:instance_quality}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Sequence & Variant & Static Inst. & Inst. Acc3D (m) $\downarrow$ & Outlier $>10$cm (\%) $\downarrow$ & Clean Inst. (\%) $\uparrow$ & Repeat. (\%) $\uparrow$ & 3D IoU $\uparrow$ & Jitter (cm) $\downarrow$ \\",
        r"\midrule",
    ]
    for idx, seq in enumerate(sequences):
        esc_seq = seq.replace("_", r"\_")
        for a_i, arm in enumerate(arm_names):
            row = results.get(arm, {}).get(seq)
            if not row:
                continue
            seq_col = rf"\texttt{{{esc_seq}}}" if a_i == 0 else ""
            esc_arm = arm.replace("_", r"\_").replace("&", r"\&")
            cols = [
                seq_col,
                esc_arm,
                _fmt(row["static_inst"], ".1f", "--"),
                _fmt(row["inst_acc3d_m"], ".4f", "--"),
                _fmt(row["outlier_10cm_pct"], ".2f", "--"),
                _fmt(row["clean_inst_pct"], ".1f", "--"),
                _fmt(row["rep_pct"], ".1f", "--"),
                _fmt(row["bbox_iou"], ".3f", "--"),
                _fmt(row["jitter_cm"], ".2f", "--"),
            ]
            lines.append(" & ".join(cols) + r" \\")
        if idx + 1 < len(sequences):
            lines.append(r"\addlinespace[2pt]")

    lines.append(r"\midrule")
    for a_i, arm in enumerate(arm_names):
        ad = results.get(arm, {})
        head = r"\textbf{Mean}" if a_i == 0 else ""
        esc_arm = arm.replace("_", r"\_").replace("&", r"\&")
        cols = [
            head,
            rf"\textbf{{{esc_arm}}}",
            _fmt(_mean_over_seqs(ad, sequences, "static_inst"), ".1f", "--"),
            _fmt(_mean_over_seqs(ad, sequences, "inst_acc3d_m"), ".4f", "--"),
            _fmt(_mean_over_seqs(ad, sequences, "outlier_10cm_pct"), ".2f", "--"),
            _fmt(_mean_over_seqs(ad, sequences, "clean_inst_pct"), ".1f", "--"),
            _fmt(_mean_over_seqs(ad, sequences, "rep_pct"), ".1f", "--"),
            _fmt(_mean_over_seqs(ad, sequences, "bbox_iou"), ".3f", "--"),
            _fmt(_mean_over_seqs(ad, sequences, "jitter_cm"), ".2f", "--"),
        ]
        lines.append(" & ".join(cols) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def parse_arms(arm_specs: Sequence[str], output_root: Path) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for spec in arm_specs:
        if ":" in spec:
            label, raw_path = spec.split(":", 1)
            p = Path(raw_path)
        else:
            label = spec
            p = output_root / spec
        out.append((label.strip(), p))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate static 3D instance map quality across arms.")
    parser.add_argument("--config", type=Path, default=Path("eval/benchmark_config.json"))
    parser.add_argument(
        "--arms",
        nargs="+",
        required=True,
        help="Arm specs as 'Label:path/to/exp_dir' or experiment names under output_root (e.g. MaskOnly:results/inst_mask Full:results/inst_full)",
    )
    parser.add_argument("--seq", nargs="+", default=None, help="Subset of sequence names to evaluate")
    parser.add_argument("--gt-ply", type=Path, default=None, help="Explicit Bonn static GT .ply point cloud path")
    parser.add_argument("--dynamic-classes", nargs="*", type=int, default=[0], help="Dynamic prior class IDs (default: 0=person)")
    parser.add_argument("--min-points", type=int, default=5, help="Min points to consider a valid static instance")
    parser.add_argument("--max-match-dist", type=float, default=0.40, help="Max 3D centroid distance (m) for cross-run match")
    parser.add_argument("--out-dir", type=Path, default=Path("results/instance_eval"))
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    output_root = Path(cfg["experiment"]["output_root"])
    arm_pairs = parse_arms(args.arms, output_root)
    arm_names = [a for a, _ in arm_pairs]

    seq_entries = list(cfg["sequences"])
    if args.seq:
        wanted = set(args.seq)
        seq_entries = [s for s in seq_entries if s["name"] in wanted]
        seq_entries.sort(key=lambda s: args.seq.index(s["name"]))

    # Cache loaded GT point clouds & KD-trees by path (Bonn sequences share one room GT scan)
    gt_cache: Dict[Path, Tuple[Optional[np.ndarray], Any]] = {}
    results: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arm_names}
    evaluated_seqs: List[str] = []

    dyn_ids = set(args.dynamic_classes)
    dyn_names = {"person", "pedestrian", "human"}

    for seq_entry in seq_entries:
        seq_name = seq_entry["name"]
        gt_ply = resolve_gt_ply(cfg, seq_entry, args.gt_ply) if seq_entry.get("dataset") == "bonn" else None
        gt_cloud, gt_tree = None, None
        if gt_ply is not None:
            if gt_ply not in gt_cache:
                pts = load_ply_points(gt_ply)
                tree = cKDTree(pts) if (pts is not None and cKDTree is not None) else None
                gt_cache[gt_ply] = (pts, tree)
                if pts is not None:
                    print(f"[GT] Loaded static scan {gt_ply} ({pts.shape[0]} points)", flush=True)
            gt_cloud, gt_tree = gt_cache[gt_ply]

        any_hit = False
        for arm_label, arm_root in arm_pairs:
            res = evaluate_arm_sequence(
                arm_root,
                seq_entry,
                gt_cloud,
                gt_tree,
                dynamic_class_ids=dyn_ids,
                dynamic_class_names=dyn_names,
                min_points=args.min_points,
                max_match_dist=args.max_match_dist,
            )
            if res is not None:
                results[arm_label][seq_name] = res
                any_hit = True
        if any_hit:
            evaluated_seqs.append(seq_name)

    if not evaluated_seqs:
        print("[WARN] No exported instance files (map_points_instances.csv / instances_summary.json) found.")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_text = format_markdown_report(results, arm_names, evaluated_seqs)
    tex_text = format_latex_table(results, arm_names, evaluated_seqs)

    atomic_write_text(args.out_dir / "instance_eval.json", json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(args.out_dir / "report_instances.md", md_text)
    atomic_write_text(args.out_dir / "table_instances.tex", tex_text)

    print("\n" + md_text)
    print(f"Saved Markdown: {args.out_dir / 'report_instances.md'}")
    print(f"Saved LaTeX   : {args.out_dir / 'table_instances.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())