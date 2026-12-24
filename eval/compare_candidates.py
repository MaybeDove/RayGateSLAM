#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from sweep_params import BenchmarkRunner, discover_default_configs  # noqa: E402

# 默认 8 序列名；若与 eval/run_benchmark.py 中的注册键名有出入，请通过 --seq 显式覆盖
DEFAULT_8_SEQS = [
    "bonn_static",
    "bonn_crowd2",
    "bonn_removing_obstructing_box",
    "bonn_moving_nonobstructing_box2",
    "bonn_placing_nonobstructing_box",
    "fr3_walking_rpy",
    "fr3_walking_xyz",
    "fr3_long_office_household",
]

CANDIDATE_ARMS: List[Tuple[str, Dict[str, Any]]] = [
    (
        "Base_p0",
        {
            "PoseOpt.AnnealingSteps": 8,
            "PoseOpt.ZetaPoint": 0.70,
            "PoseOpt.RayAlignedOmega": 0,
            "PoseOpt.GncEarlyStop": 0,
            "Hygiene.BirthGateJumpM": 0.15,
            "Hygiene.BirthGateAdaptiveJump": 0,
            "Hygiene.DistFieldAlpha": 0.50,
            "Hygiene.FreeSpaceConservative3x3": 0,
            "Hygiene.FreeSpaceLocalCluster": 0,
            "LoopClosing.DcsScaleRotation": 0,
        },
    ),
    ("Base_curr", {}),
    (
        "Cand-A",
        {
            "Hygiene.BirthGateJumpM": 0.10,
            "Hygiene.DistFieldAlpha": 0.40,
            "LoopClosing.DcsRotScaleM": 1.5,
            "PoseOpt.GncEarlyStop": 1,
        },
    ),
    (
        "Cand-B",
        {
            "Hygiene.BirthGateJumpM": 0.10,
            "Hygiene.DistFieldAlpha": 0.40,
            "LoopClosing.DcsRotScaleM": 1.5,
            "PoseOpt.GncEarlyStop": 0,
        },
    ),
    (
        "Cand-C",
        {
            "Hygiene.BirthGateJumpM": 0.08,
            "Hygiene.DistFieldAlpha": 0.40,
            "LoopClosing.DcsRotScaleM": 2.0,
            "PoseOpt.GncEarlyStop": 0,
        },
    ),
    (
        "Cand-D",
        {
            "Hygiene.BirthGateJumpM": 0.10,
            "Hygiene.DistFieldAlpha": 0.40,
            "LoopClosing.DcsRotScaleM": 1.5,
            "PoseOpt.GncEarlyStop": 0,
            "Hygiene.FreeSpaceLocalCluster": 0,
        },
    ),
]


def fmt_mm(delta_m: float) -> str:
    if math.isnan(delta_m):
        return "FAIL"
    return f"{delta_m * 1000.0:+.1f}"


def evaluate_arm_status(
    rec: Dict[str, Any],
    ref: Dict[str, Any],
    sequences: List[str],
    static_tol_m: float,
    track_tol_pp: float,
) -> Tuple[str, float, int, int]:
    if not rec["ok"] or not ref["ok"]:
        return "RUN_FAIL", math.nan, 0, 0

    deltas = [rec["metrics"][s]["ate_m"] - ref["metrics"][s]["ate_m"] for s in sequences]
    worst_delta = max(deltas)
    wins = sum(1 for d in deltas if d < -5e-4)    # 改善超 0.5 mm
    losses = sum(1 for d in deltas if d > 5e-4)   # 退化超 0.5 mm

    flags: List[str] = []
    if "bonn_static" in rec["metrics"] and "bonn_static" in ref["metrics"]:
        d_stat = rec["metrics"]["bonn_static"]["ate_m"] - ref["metrics"]["bonn_static"]["ate_m"]
        if d_stat > static_tol_m:
            flags.append(f"b_stat+{d_stat * 1000:.1f}mm")

    for s in sequences:
        trk_drop = ref["metrics"][s]["track_pct"] - rec["metrics"][s]["track_pct"]
        if trk_drop > track_tol_pp:
            flags.append(f"{s}:trk-{trk_drop:.1f}pp")

    verdict = "PASS" if not flags else ",".join(flags)
    return verdict, worst_delta, wins, losses


def render_decision_tables(
    out_dir: Path,
    sequences: List[str],
    results: Dict[str, Dict[str, Any]],
    arm_names: List[str],
    ref_name: str,
    static_tol_m: float,
    track_tol_pp: float,
) -> None:
    ref = results[ref_name]
    p0 = results.get("Base_p0")

    lines: List[str] = [
        "# 8-Sequence Final Candidate Decision Report",
        "",
        f"- Reference arm (`Δ` baseline): `{ref_name}`",
        f"- Git HEAD: `{ref['git_head']}`",
        f"- Sequences ({len(sequences)}): `{', '.join(sequences)}`",
        f"- Guardrails vs `{ref_name}`: `bonn_static Δ <= +{static_tol_m * 1000:.1f} mm`, `Track drop <= {track_tol_pp:.1f} pp`",
        "",
        "## 1. Overall Ranking",
        "",
        "| Arm | Guardrail | Mean ATE (m) | Δ vs Base_curr (mm) | Δ vs Base_p0 (mm) | Worst Seq Δ (mm) | Win/Loss | Min Track (%) | Mean ms/f |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name in arm_names:
        rec = results[name]
        verdict, worst_d, wins, losses = evaluate_arm_status(
            rec, ref, sequences, static_tol_m, track_tol_pp
        )
        d_curr = rec["mean_ate_m"] - ref["mean_ate_m"] if rec["ok"] and ref["ok"] else math.nan
        d_p0 = (
            rec["mean_ate_m"] - p0["mean_ate_m"]
            if (p0 and rec["ok"] and p0["ok"])
            else math.nan
        )
        lines.append(
            f"| {name} | {verdict} | "
            f"{rec['mean_ate_m']:.4f} | {fmt_mm(d_curr)} | "
            f"{fmt_mm(d_p0) if p0 else '-'} | {fmt_mm(worst_d)} | "
            f"{wins}W / {losses}L | {rec['min_track_pct']:.1f} | {rec['mean_time_ms']:.2f} |"
            if rec["ok"]
            else f"| {name} | RUN_FAIL | FAIL | FAIL | FAIL | FAIL | - | - | - |"
        )

    lines.extend(
        [
            "",
            f"## 2. Per-Sequence ATE (m) & ΔATE vs `{ref_name}` (mm)",
            "",
            "| Sequence | " + " | ".join(arm_names) + " |",
            "| :--- | " + " | ".join([":---:"] * len(arm_names)) + " |",
        ]
    )

    csv_rows: List[Dict[str, Any]] = []
    for seq in sequences:
        ref_ate = ref["metrics"][seq]["ate_m"] if (ref["ok"] and seq in ref["metrics"]) else math.nan
        row_cells = [seq]
        csv_row: Dict[str, Any] = {"sequence": seq}

        for name in arm_names:
            rec = results[name]
            if not rec["ok"] or seq not in rec["metrics"]:
                row_cells.append("FAIL")
                csv_row[f"{name}_ate_m"] = math.nan
                csv_row[f"{name}_delta_mm"] = math.nan
                continue

            ate = rec["metrics"][seq]["ate_m"]
            trk = rec["metrics"][seq]["track_pct"]
            delta_mm = (ate - ref_ate) * 1000.0 if not math.isnan(ref_ate) else math.nan
            if name == ref_name:
                row_cells.append(f"{ate:.4f} ({trk:.1f}%)")
            else:
                row_cells.append(f"{ate:.4f} ({delta_mm:+.1f} mm)")

            csv_row[f"{name}_ate_m"] = ate
            csv_row[f"{name}_delta_mm"] = delta_mm
            csv_row[f"{name}_track_pct"] = trk

        lines.append("| " + " | ".join(row_cells) + " |")
        csv_rows.append(csv_row)

    # 追加 Mean 行便于直接扫视
    mean_cells = ["**Mean**"]
    for name in arm_names:
        rec = results[name]
        if not rec["ok"]:
            mean_cells.append("FAIL")
        elif name == ref_name:
            mean_cells.append(f"**{rec['mean_ate_m']:.4f}**")
        else:
            d_mm = (rec["mean_ate_m"] - ref["mean_ate_m"]) * 1000.0
            mean_cells.append(f"**{rec['mean_ate_m']:.4f} ({d_mm:+.1f} mm)**")
    lines.append("| " + " | ".join(mean_cells) + " |")

    md_text = "\n".join(lines) + "\n"
    md_path = out_dir / "decision_8seq.md"
    csv_path = out_dir / "decision_8seq.csv"
    md_path.write_text(md_text, encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + md_text)
    print(f"Saved Markdown: {md_path}")
    print(f"Saved CSV:      {csv_path}")


def main() -> None:
    repo_root = EVAL_DIR.parent
    parser = argparse.ArgumentParser(description="8 序列同步模式下一次性对比基线与 Cand-A/B/C/D")
    parser.add_argument("--seq", nargs="+", default=DEFAULT_8_SEQS, help="完整 8 序列名称列表")
    parser.add_argument("--runs", type=int, default=1, help="每序列重复次数（全同步模式用 1）")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[name for name, _ in CANDIDATE_ARMS],
        choices=[name for name, _ in CANDIDATE_ARMS],
        help="选择要运行的臂（默认全部 6 组）",
    )
    parser.add_argument("--configs", nargs="+", type=Path, default=discover_default_configs(repo_root))
    parser.add_argument("--out-dir", type=Path, default=repo_root / "results" / "compare_candidates")
    parser.add_argument("--no-sync", action="store_true", help="关闭强制同步（用于后续异步 5 轮复核）")
    parser.add_argument("--static-tol-mm", type=float, default=3.0)
    parser.add_argument("--track-tol-pp", type=float, default=2.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runner = BenchmarkRunner(
        repo_root=repo_root,
        benchmark_script=repo_root / "eval" / "run_benchmark.py",
        config_paths=args.configs,
        sequences=args.seq,
        runs=args.runs,
        sync=not args.no_sync,
        out_dir=args.out_dir,
        force=args.force,
    )

    arm_map = dict(CANDIDATE_ARMS)
    results: Dict[str, Dict[str, Any]] = {}
    for name in args.arms:
        results[name] = runner.evaluate(name, arm_map[name])

    ref_name = "Base_curr" if "Base_curr" in results else args.arms[0]
    render_decision_tables(
        out_dir=args.out_dir,
        sequences=args.seq,
        results=results,
        arm_names=args.arms,
        ref_name=ref_name,
        static_tol_m=args.static_tol_mm / 1000.0,
        track_tol_pp=args.track_tol_pp,
    )


if __name__ == "__main__":
    main()