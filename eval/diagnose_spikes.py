#!/usr/bin/env python3
import argparse
import numpy as np


def load_tum(path):
    data = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            data.append([float(x) for x in parts[:8]])
    arr = np.asarray(data, dtype=np.float64)
    return arr[np.argsort(arr[:, 0])]


def quat_to_rot(q):
    qx, qy, qz, qw = q
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def pose_to_mat(row):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rot(row[4:8])
    T[:3, 3] = row[1:4]
    return T


def associate(est, gt, max_diff=0.02):
    gt_ts = gt[:, 0]
    matches = []
    for i, row in enumerate(est):
        ts = row[0]
        idx = np.searchsorted(gt_ts, ts)
        best_j, best_d = -1, max_diff
        for j in (idx - 1, idx):
            if 0 <= j < len(gt_ts):
                d = abs(gt_ts[j] - ts)
                if d < best_d:
                    best_d = d
                    best_j = j
        if best_j >= 0:
            matches.append((i, best_j))
    return matches


def align_se3(P_est, P_gt):
    # Umeyama / Kabsch 6-DoF: P_gt ≈ R @ P_est + t
    mu_e = P_est.mean(axis=0)
    mu_g = P_gt.mean(axis=0)
    W = (P_gt - mu_g).T @ (P_est - mu_e)
    U, _, Vt = np.linalg.svd(W)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    t = mu_g - R @ mu_e
    return R, t


def rot_angle_deg(R):
    val = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(val)))


def main():
    parser = argparse.ArgumentParser(description="Locate ATE/RPE error spikes in TUM trajectory.")
    parser.add_argument("--est", required=True, help="Path to CameraTrajectory.txt")
    parser.add_argument("--gt", required=True, help="Path to groundtruth.txt")
    parser.add_argument("--top", type=int, default=10, help="Number of top spikes to print")
    parser.add_argument("--max-diff", type=float, default=0.02, help="Max timestamp diff (s)")
    args = parser.parse_args()

    est = load_tum(args.est)
    gt = load_tum(args.gt)
    matches = associate(est, gt, args.max_diff)
    if len(matches) < 3:
        print(f"[ERR] Too few matched poses: {len(matches)}")
        return

    est_m = np.array([est[i] for i, _ in matches])
    gt_m = np.array([gt[j] for _, j in matches])
    est_idx = np.array([i for i, _ in matches])

    # 1. Per-frame ATE (6-DoF SE(3) aligned)
    R, t = align_se3(est_m[:, 1:4], gt_m[:, 1:4])
    est_aligned = (est_m[:, 1:4] @ R.T) + t
    ate_errs = np.linalg.norm(est_aligned - gt_m[:, 1:4], axis=1)
    ate_rmse = float(np.sqrt(np.mean(ate_errs ** 2)))

    # 2. Per-frame RPE (consecutive matched frames)
    T_est = [pose_to_mat(r) for r in est_m]
    T_gt = [pose_to_mat(r) for r in gt_m]

    rpe_records = []
    for k in range(1, len(matches)):
        dt = est_m[k, 0] - est_m[k - 1, 0]
        d_est = np.linalg.inv(T_est[k - 1]) @ T_est[k]
        d_gt = np.linalg.inv(T_gt[k - 1]) @ T_gt[k]
        err_mat = np.linalg.inv(d_gt) @ d_est
        rpe_t = float(np.linalg.norm(err_mat[:3, 3]))
        rpe_r = rot_angle_deg(err_mat[:3, :3])
        rpe_records.append((k, int(est_idx[k]), est_m[k, 0], dt, rpe_t, rpe_r, ate_errs[k]))

    rpe_t_all = np.array([r[4] for r in rpe_records])
    rpe_r_all = np.array([r[5] for r in rpe_records])
    print(f"Matched: {len(matches)}/{len(est)} frames")
    print(f"ATE RMSE:   {ate_rmse:.4f} m | Max: {ate_errs.max():.4f} m")
    print(f"RPE-t RMSE: {np.sqrt(np.mean(rpe_t_all**2)):.4f} m | Max: {rpe_t_all.max():.4f} m")
    print(f"RPE-r RMSE: {np.sqrt(np.mean(rpe_r_all**2)):.3f} deg | Max: {rpe_r_all.max():.3f} deg")

    print(f"\n=== Top-{args.top} RPE-t Spikes (Frame-to-Frame Jumps) ===")
    print(f"{'Rank':>4} {'Frame':>6} {'Timestamp':>17} {'dt(s)':>7} {'RPE-t(m)':>9} {'RPE-r(deg)':>10} {'ATE(m)':>8}")
    for rank, rec in enumerate(sorted(rpe_records, key=lambda x: x[4], reverse=True)[:args.top], 1):
        _, fidx, ts, dt, rt, rr, ate = rec
        print(f"{rank:4d} {fidx:6d} {ts:17.6f} {dt:7.3f} {rt:9.4f} {rr:10.3f} {ate:8.4f}")

    print(f"\n=== Top-{args.top} ATE Spikes (Global Drift Peaks) ===")
    print(f"{'Rank':>4} {'Frame':>6} {'Timestamp':>17} {'ATE(m)':>8}")
    top_ate_idx = np.argsort(ate_errs)[::-1][:args.top]
    for rank, k in enumerate(top_ate_idx, 1):
        print(f"{rank:4d} {int(est_idx[k]):6d} {est_m[k, 0]:17.6f} {ate_errs[k]:8.4f}")


if __name__ == "__main__":
    main()