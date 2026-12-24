#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    compute_config_signatures,
    compute_fingerprint,
    discover_base_yamls,
    get_dirty_configs,
    get_git_head,
    install_sigterm_handler,
    parse_benchmark_table,
    patched_configs,
)

REPO_ROOT = EVAL_DIR.parent
CONFIG_DIR = REPO_ROOT / "configs"
BENCHMARK_SCRIPT = EVAL_DIR / "run_benchmark.py"

BASE_YAML_NAMES = [
    "bonn_rgbd.yaml",
    "tum_rgbd_fr1.yaml",
    "tum_rgbd_fr2.yaml",
    "tum_rgbd_fr3.yaml",
]

DEFAULT_SEQUENCES = [
    "fr3_long_office_household",
    "bonn_static",
    "fr3_walking_xyz",
    "fr3_walking_rpy",
    "bonn_crowd2",
    "bonn_kidnapping_box",
    "bonn_moving_nonobstructing_box2",
    "bonn_removing_obstructing_box",
]

SHORT_NAMES = {
    "fr3_long_office_household": "fr3_off",
    "bonn_static": "b_stat",
    "fr3_walking_xyz": "w_xyz",
    "fr3_walking_rpy": "w_rpy",
    "bonn_crowd2": "crowd2",
    "bonn_kidnapping_box": "kidnap",
    "bonn_moving_nonobstructing_box2": "nonobs2",
    "bonn_removing_obstructing_box": "rem_obs",
    "bonn_placing_nonobstructing_box": "place_no",
}

# 4 个宏观原子模块：(短名, 论文名称, 开启覆写, 关闭覆写)
MODULE_ORDER = ["GNC", "BH", "FS", "DCS"]
MODULE_SPECS: Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any]]] = {
    "GNC": (
        "Welsch-GNC & AnisoGN",
        {"PoseOpt.Solver": "robust_gnc"},
        {"PoseOpt.Solver": "g2o"},
    ),
    "BH": (
        "Boundary Hygiene (Dilate+DF+BG)",
        {
            "Hygiene.MaskDilationRadius": 3,
            "Hygiene.DistFieldMargin": 1,
            "Hygiene.BirthGate": 1,
        },
        {
            "Hygiene.MaskDilationRadius": 0,
            "Hygiene.DistFieldMargin": 0,
            "Hygiene.BirthGate": 0,
        },
    ),
    "FS": (
        "Free-Space Gate",
        {"Hygiene.FreeSpaceGate": 1},
        {"Hygiene.FreeSpaceGate": 0},
    ),
    "DCS": (
        "Persistent DCS Loop",
        {"LoopClosing.PersistentLoops": 1, "LoopClosing.UseDCS": 1},
        {"LoopClosing.PersistentLoops": 0, "LoopClosing.UseDCS": 0},
    ),
}

# 4 个留存细粒度子机制（在冻结参数 Full 上逐项 LOO；建议在 Phase 2 剪枝前归档）
SUB_REFINEMENT_SPECS: List[Tuple[str, str, Dict[str, Any]]] = [
    ("SUB_wo_RayAlignedOmega", "Full w/o Ray-Ω (RayAlignedOmega)", {"PoseOpt.RayAlignedOmega": 0}),
    ("SUB_wo_FS_Cons3x3", "Full w/o FS-C3 (Conservative3x3)", {"Hygiene.FreeSpaceConservative3x3": 0}),
    ("SUB_wo_FS_Cluster", "Full w/o FS-CL (LocalCluster)", {"Hygiene.FreeSpaceLocalCluster": 0}),
    ("SUB_wo_DCS_RotScale", "Full w/o DCS-RS (RotScale)", {"LoopClosing.DcsScaleRotation": 0}),
]

FULL_FACTORIAL_VID = "S1_G1_B1_F1_D1"
FULL_SUB_VID = "SUB_FULL"


@dataclass(frozen=True)
class AblationVariant:
    vid: str
    group: str  # "factorial" | "sub"
    label: str
    overrides: Dict[str, Any]
    sem: Optional[int] = None
    flags: Optional[Dict[str, int]] = None


def canonical_id(sem: int, flags: Dict[str, int]) -> str:
    return f"S{sem}_G{flags['GNC']}_B{flags['BH']}_F{flags['FS']}_D{flags['DCS']}"


def parse_canonical_id(cid: str) -> Optional[Tuple[int, Dict[str, int]]]:
    m = re.match(r"^S(\d)_G(\d)_B(\d)_F(\d)_D(\d)$", cid)
    if not m:
        return None
    vals = [int(x) for x in m.groups()]
    return vals[0], {"GNC": vals[1], "BH": vals[2], "FS": vals[3], "DCS": vals[4]}


def factorial_label(sem: int, flags: Dict[str, int]) -> str:
    if sem == 0 and all(v == 0 for v in flags.values()):
        return "Base (g2o, No Sem)"
    if sem == 1 and all(v == 0 for v in flags.values()):
        return "Mask Only (g2o)"
    if sem == 1 and all(v == 1 for v in flags.values()):
        return "Full (All 4 Modules)"
    on = [k for k in MODULE_ORDER if flags[k] == 1]
    off = [k for k in MODULE_ORDER if flags[k] == 0]
    if sem == 1 and len(off) == 1:
        return f"Full w/o {off[0]}"
    prefix = "Sem+" if sem == 1 else "NoSem+"
    return prefix + ("+".join(on) if on else "None")


def build_factorial_variant(sem: int, flags: Dict[str, int], sync: bool) -> AblationVariant:
    overrides: Dict[str, Any] = {"Semantic.Enabled": sem}
    for mod in MODULE_ORDER:
        _, on_cfg, off_cfg = MODULE_SPECS[mod]
        overrides.update(on_cfg if flags[mod] else off_cfg)
    if sync:
        overrides["Mapping.Synchronous"] = 1
    return AblationVariant(
        vid=canonical_id(sem, flags),
        group="factorial",
        label=factorial_label(sem, flags),
        overrides=overrides,
        sem=sem,
        flags=dict(flags),
    )


def generate_plan(mode: str, sync: bool) -> List[AblationVariant]:
    plan: List[AblationVariant] = []
    seen = set()

    def add_factorial(sem: int, gnc: int, bh: int, fs: int, dcs: int) -> None:
        fl = {"GNC": gnc, "BH": bh, "FS": fs, "DCS": dcs}
        v = build_factorial_variant(sem, fl, sync)
        if v.vid not in seen:
            seen.add(v.vid)
            plan.append(v)

    if mode == "loo":
        add_factorial(0, 0, 0, 0, 0)
        add_factorial(1, 0, 0, 0, 0)
        add_factorial(1, 1, 1, 1, 1)
        for mod in MODULE_ORDER:
            fl = {k: 1 for k in MODULE_ORDER}
            fl[mod] = 0
            add_factorial(1, fl["GNC"], fl["BH"], fl["FS"], fl["DCS"])
    elif mode == "grid":
        add_factorial(0, 0, 0, 0, 0)
        for bits in itertools.product([0, 1], repeat=4):
            add_factorial(1, *bits)
    elif mode == "sub":
        base_full: Dict[str, Any] = {
            "Semantic.Enabled": 1,
            "PoseOpt.RayAlignedOmega": 1,
            "Hygiene.FreeSpaceConservative3x3": 1,
            "Hygiene.FreeSpaceLocalCluster": 1,
            "LoopClosing.DcsScaleRotation": 1,
        }
        if sync:
            base_full["Mapping.Synchronous"] = 1
        plan.append(AblationVariant(FULL_SUB_VID, "sub", "Full (RayGate-SLAM)", dict(base_full)))
        for vid, lbl, delta in SUB_REFINEMENT_SPECS:
            ov = dict(base_full)
            ov.update(delta)
            plan.append(AblationVariant(vid, "sub", lbl, ov))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return plan


class AblationCache:
    """Fingerprint-isolated JSON cache preventing cross-commit/cross-YAML contamination."""

    def __init__(self, out_dir: Path, meta: Dict[str, Any]):
        self.meta = meta
        self.fingerprint = compute_fingerprint(meta)
        mode_tag = "sync" if meta["sync"] else "async"
        self.path = out_dir / f"ablation_{mode_tag}_{self.fingerprint}.json"
        self.runs: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}

        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if raw.get("meta") == meta and isinstance(raw.get("runs"), dict):
                self.runs = raw["runs"]

    def has(self, vid: str, sequences: List[str]) -> bool:
        entry = self.runs.get(vid)
        if not entry:
            return False
        return all(s in entry and entry[s].get("ate") is not None for s in sequences)

    def put(self, vid: str, parsed: Dict[str, Dict[str, Optional[float]]]) -> None:
        self.runs[vid] = parsed
        atomic_write_json(self.path, {"fingerprint": self.fingerprint, "meta": self.meta, "runs": self.runs})


def execute_variant(
    variant: AblationVariant,
    base_yamls: List[Path],
    sequences: List[str],
    runs: int,
    evaluators: List[str],
    out_dir: Path,
    fingerprint: str,
    dry_run: bool,
) -> Dict[str, Dict[str, Optional[float]]]:
    archive_dir = out_dir / "configs" / fingerprint / variant.vid

    with patched_configs(base_yamls, variant.overrides, archive_dir=archive_dir, dry_run=dry_run):
        if dry_run:
            print(f"[DRY-RUN] {variant.vid} ({variant.label}) -> {archive_dir}")
            return {}

        cmd = [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--exp",
            f"abl_{fingerprint}_{variant.vid}",
            "--seq",
            *sequences,
            "--runs",
            str(runs),
            "--eval",
            *evaluators,
        ]
        print(f"\n=== Running {variant.vid} | {variant.label} ===")
        print("CMD:", " ".join(cmd))

        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        captured: List[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            captured.append(line)
        proc.wait()

        full_log = "".join(captured)
        log_path = out_dir / "logs" / fingerprint / f"{variant.vid}.log"
        atomic_write_text(log_path, full_log)

        if proc.returncode != 0:
            raise RuntimeError(f"Variant {variant.vid} failed (rc={proc.returncode}); see {log_path}")

        parsed = parse_benchmark_table(full_log)
        missing = [s for s in sequences if s not in parsed or parsed[s].get("ate") is None]
        if missing:
            raise RuntimeError(f"Incomplete summary for {variant.vid}, missing={missing}; see {log_path}")
        return parsed


def agg_metric(
    all_data: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    vid: str,
    sequences: List[str],
    key: str,
    op: str = "mean",
    allow_partial: bool = False,
) -> Optional[float]:
    entry = all_data.get(vid)
    if not entry:
        return None
    vals = [
        float(entry[s][key])
        for s in sequences
        if s in entry and entry[s].get(key) is not None
    ]
    if not vals:
        return None
    if not allow_partial and len(vals) != len(sequences):
        return None
    if op == "min":
        return min(vals)
    return sum(vals) / len(vals)


def analyze_interactions(
    all_data: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    sequences: List[str],
) -> Tuple[Dict[str, Tuple[float, int]], Dict[Tuple[str, str], Tuple[float, int]]]:
    """
    Main Effect E(A) = avg(ATE_{A=0} - ATE_{A=1})  [>0 means A reduces ATE]
    Pairwise Synergy S(A,B) = avg(ATE_10 + ATE_01 - ATE_00 - ATE_11)
      [>0 means 1+1>2 synergy; <0 means 1+1<1 redundancy]
    Only considers valid factorial canonical IDs.
    """
    ates: Dict[str, float] = {}
    parsed_ids: Dict[str, Tuple[int, Dict[str, int]]] = {}
    for vid in all_data:
        parsed = parse_canonical_id(vid)
        if parsed is None:
            continue
        m = agg_metric(all_data, vid, sequences, "ate")
        if m is not None:
            ates[vid] = m
            parsed_ids[vid] = parsed

    main_effects: Dict[str, Tuple[float, int]] = {}
    for mod in MODULE_ORDER:
        diffs: List[float] = []
        for cid, y_on in ates.items():
            sem, fl = parsed_ids[cid]
            if sem != 1 or fl[mod] != 1:
                continue
            cid_off = canonical_id(1, dict(fl, **{mod: 0}))
            if cid_off in ates:
                diffs.append(ates[cid_off] - y_on)
        if diffs:
            main_effects[mod] = (sum(diffs) / len(diffs), len(diffs))

    synergies: Dict[Tuple[str, str], Tuple[float, int]] = {}
    for m1, m2 in itertools.combinations(MODULE_ORDER, 2):
        vals: List[float] = []
        for cid, y11 in ates.items():
            sem, fl = parsed_ids[cid]
            if sem != 1 or fl[m1] != 1 or fl[m2] != 1:
                continue
            c10 = canonical_id(1, dict(fl, **{m2: 0}))
            c01 = canonical_id(1, dict(fl, **{m1: 0}))
            c00 = canonical_id(1, dict(fl, **{m1: 0, m2: 0}))
            if c10 in ates and c01 in ates and c00 in ates:
                vals.append(ates[c10] + ates[c01] - ates[c00] - y11)
        if vals:
            synergies[(m1, m2)] = (sum(vals) / len(vals), len(vals))

    return main_effects, synergies


def format_report_md(
    all_data: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    plan: List[AblationVariant],
    sequences: List[str],
    mode: str,
    meta: Dict[str, Any],
    fingerprint: str,
    track_tol_pp: float = 2.0,
) -> str:
    ref_vid = FULL_SUB_VID if mode == "sub" else FULL_FACTORIAL_VID
    ref_ate = agg_metric(all_data, ref_vid, sequences, "ate")
    ref_min_trk = agg_metric(all_data, ref_vid, sequences, "track", op="min")

    lines = [
        f"## Ablation Report (`mode={mode}`, `sync={meta['sync']}`, `runs={meta['runs']}`)",
        "",
        f"- Git HEAD: `{meta['git_head']}` | Fingerprint: `{fingerprint}`",
        f"- Evaluators: `{', '.join(meta['evaluators'])}` | Sequences ({len(sequences)}): `{', '.join(sequences)}`",
        "",
        "### 1. Per-Sequence ATE RMSE (m) & Health Metrics",
    ]

    extra_cols = ["Mean ATE", "ΔFull (mm)", "Track Mean/Min (%)", "Bonn 3D Acc", "ms/f"]
    header = ["ID", "Config"] + [SHORT_NAMES.get(s, s) for s in sequences] + extra_cols
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| :--- | :--- | " + " | ".join([":---:"] * (len(sequences) + len(extra_cols))) + " |")

    present_vids = [v.vid for v in plan if v.vid in all_data]
    best_per_seq: Dict[str, float] = {}
    for seq in sequences:
        vals = [
            float(all_data[vid][seq]["ate"])
            for vid in present_vids
            if seq in all_data[vid] and all_data[vid][seq].get("ate") is not None
        ]
        if vals:
            best_per_seq[seq] = min(vals)

    for v in plan:
        if v.vid not in all_data:
            continue
        row = [f"`{v.vid}`", v.label]
        for seq in sequences:
            ate = all_data[v.vid].get(seq, {}).get("ate")
            if ate is not None:
                cell = f"{ate:.4f}"
                if seq in best_per_seq and abs(ate - best_per_seq[seq]) < 1e-6:
                    cell = f"**{cell}**"
                row.append(cell)
            else:
                row.append("-")

        m_ate = agg_metric(all_data, v.vid, sequences, "ate")
        m_trk = agg_metric(all_data, v.vid, sequences, "track")
        min_trk = agg_metric(all_data, v.vid, sequences, "track", op="min")
        m_acc = agg_metric(all_data, v.vid, sequences, "acc3d", allow_partial=True)
        m_ms = agg_metric(all_data, v.vid, sequences, "time_ms")

        delta_str = f"{(m_ate - ref_ate) * 1000:+.1f}" if (m_ate is not None and ref_ate is not None) else "-"
        if m_trk is not None and min_trk is not None:
            warn = " [!]" if (ref_min_trk is not None and (ref_min_trk - min_trk) > track_tol_pp) else ""
            trk_str = f"{m_trk:.1f} / {min_trk:.1f}{warn}"
        else:
            trk_str = "-"

        row.append(f"**{m_ate:.4f}**" if m_ate is not None else "-")
        row.append(delta_str)
        row.append(trk_str)
        row.append(f"{m_acc:.4f}" if m_acc is not None else "-")
        row.append(f"{m_ms:.1f}" if m_ms is not None else "-")
        lines.append("| " + " | ".join(row) + " |")

    if mode == "sub":
        ref_acc = agg_metric(all_data, ref_vid, sequences, "acc3d", allow_partial=True)
        ref_ms = agg_metric(all_data, ref_vid, sequences, "time_ms")
        lines += ["", "### 2. Sub-Module Net Impact (Removing Mechanism vs. Full; Positive ΔATE = Mechanism Helps)"]
        lines.append("| ID | Removed Refinement | ΔMean ATE (mm) | ΔBonn 3D Acc (mm) | ΔMin Track (pp) | ΔTime (ms/f) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for v in plan:
            if v.vid == FULL_SUB_VID or v.vid not in all_data:
                continue
            m_ate = agg_metric(all_data, v.vid, sequences, "ate")
            m_acc = agg_metric(all_data, v.vid, sequences, "acc3d", allow_partial=True)
            min_trk = agg_metric(all_data, v.vid, sequences, "track", op="min")
            m_ms = agg_metric(all_data, v.vid, sequences, "time_ms")
            d_ate = f"{(m_ate - ref_ate) * 1000:+.2f}" if (m_ate is not None and ref_ate is not None) else "-"
            d_acc = f"{(m_acc - ref_acc) * 1000:+.2f}" if (m_acc is not None and ref_acc is not None) else "-"
            d_trk = f"{(min_trk - ref_min_trk):+.2f}" if (min_trk is not None and ref_min_trk is not None) else "-"
            d_ms = f"{(m_ms - ref_ms):+.2f}" if (m_ms is not None and ref_ms is not None) else "-"
            lines.append(f"| `{v.vid}` | {v.label} | **{d_ate}** | {d_acc} | {d_trk} | {d_ms} |")
        return "\n".join(lines) + "\n"

    # Factorial 排行榜（仅纳入当前指纹缓存中的 factorial 条目）
    ranked = []
    for vid in all_data:
        parsed = parse_canonical_id(vid)
        if parsed is None:
            continue
        m_ate = agg_metric(all_data, vid, sequences, "ate")
        if m_ate is None:
            continue
        sem, fl = parsed
        ranked.append((
            m_ate,
            agg_metric(all_data, vid, sequences, "track"),
            agg_metric(all_data, vid, sequences, "acc3d", allow_partial=True),
            agg_metric(all_data, vid, sequences, "time_ms"),
            vid,
            factorial_label(sem, fl),
        ))
    ranked.sort(key=lambda x: x[0])

    lines += ["", "### 2. Top Factorial Combinations Ranked by Mean ATE"]
    lines.append("| Rank | ID | Configuration | Mean ATE (m) | vs. Full (mm) | Mean Track (%) | Bonn 3D Acc | Mean ms/f |")
    lines.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for idx, (m_ate, m_trk, m_acc, m_ms, vid, lbl) in enumerate(ranked[:10], 1):
        d_full = f"{(m_ate - ref_ate) * 1000:+.1f}" if ref_ate is not None else "-"
        trk_s = f"{m_trk:.1f}" if m_trk is not None else "-"
        acc_s = f"{m_acc:.4f}" if m_acc is not None else "-"
        ms_s = f"{m_ms:.1f}" if m_ms is not None else "-"
        lines.append(f"| {idx} | `{vid}` | {lbl} | **{m_ate:.4f}** | {d_full} | {trk_s} | {acc_s} | {ms_s} |")

    main_eff, synergies = analyze_interactions(all_data, sequences)
    if main_eff:
        lines += ["", "### 3. Module Main Effects (Positive = Reduces ATE)"]
        lines.append("| Module | Description | Avg ΔATE (mm) | Matched Pairs |")
        lines.append("| :--- | :--- | :---: | :---: |")
        for mod, (eff, cnt) in sorted(main_eff.items(), key=lambda x: -x[1][0]):
            lines.append(f"| **{mod}** | {MODULE_SPECS[mod][0]} | **{eff * 1000:+.2f} mm** | {cnt} |")

    if synergies:
        lines += ["", "### 4. Pairwise Interaction / Synergy (`S > 0`: 1+1>2 Synergy; `S < 0`: 1+1<1 Redundancy)"]
        lines.append("| Pair | Synergy S (mm) | Interpretation | 2x2 Quads |")
        lines.append("| :--- | :---: | :--- | :---: |")
        for (m1, m2), (syn, cnt) in sorted(synergies.items(), key=lambda x: -abs(x[1][0])):
            tag = "Synergy (1+1>2)" if syn > 0.001 else ("Redundant (1+1<1)" if syn < -0.001 else "Additive (~0)")
            lines.append(f"| **{m1} × {m2}** | **{syn * 1000:+.2f} mm** | {tag} | {cnt} |")

    return "\n".join(lines) + "\n"


def format_latex(
    all_data: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    plan: List[AblationVariant],
    sequences: List[str],
    mode: str,
) -> str:
    present_vids = [v.vid for v in plan if v.vid in all_data]
    best_per_seq: Dict[str, float] = {}
    for seq in sequences:
        vals = [
            float(all_data[vid][seq]["ate"])
            for vid in present_vids
            if seq in all_data[vid] and all_data[vid][seq].get("ate") is not None
        ]
        if vals:
            best_per_seq[seq] = min(vals)

    has_acc3d = any(agg_metric(all_data, vid, sequences, "acc3d", allow_partial=True) is not None for vid in present_vids)
    tail_cols = ["Mean", "Track (\\%)"] + (["3D Acc"] if has_acc3d else []) + ["ms/f"]
    col_spec = "l" + "c" * (len(sequences) + len(tail_cols))
    head_cols = ["Variant"] + [
        "\\texttt{" + SHORT_NAMES.get(s, s).replace("_", r"\_") + "}"
        for s in sequences
    ] + tail_cols

    caption = (
        "Sub-module refinement ablation on representative TUM and Bonn RGB-D sequences."
        if mode == "sub"
        else "4-module ablation study on representative TUM and Bonn RGB-D sequences (median ATE RMSE in meters)."
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption} Best per sequence in \textbf{{bold}}.}}",
        rf"\label{{tab:ablation_{mode}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(head_cols) + r" \\",
        r"\midrule",
    ]

    for v in plan:
        if v.vid not in all_data:
            continue
        if v.vid == FULL_FACTORIAL_VID:
            lines.append(r"\midrule")
        lbl = v.label.replace("&", r"\&").replace("_", r"\_")
        row = [lbl]
        for seq in sequences:
            ate = all_data[v.vid].get(seq, {}).get("ate")
            if ate is not None:
                s_val = f"{ate:.4f}"
                if seq in best_per_seq and abs(ate - best_per_seq[seq]) < 1e-6:
                    s_val = rf"\textbf{{{s_val}}}"
                row.append(s_val)
            else:
                row.append("--")

        m_ate = agg_metric(all_data, v.vid, sequences, "ate")
        m_trk = agg_metric(all_data, v.vid, sequences, "track")
        m_acc = agg_metric(all_data, v.vid, sequences, "acc3d", allow_partial=True)
        m_ms = agg_metric(all_data, v.vid, sequences, "time_ms")

        row.append(f"{m_ate:.4f}" if m_ate is not None else "--")
        row.append(f"{m_trk:.1f}" if m_trk is not None else "--")
        if has_acc3d:
            row.append(f"{m_acc:.4f}" if m_acc is not None else "--")
        row.append(f"{m_ms:.1f}" if m_ms is not None else "--")
        lines.append(" & ".join(row) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    install_sigterm_handler()

    parser = argparse.ArgumentParser(description="Fingerprint-safe ablation runner for RayGate-SLAM.")
    parser.add_argument(
        "--mode",
        choices=["loo", "grid", "sub"],
        default="loo",
        help="loo (7 macro) | grid (17 factorial) | sub (5 Ray-Ω/FS-C3/FS-CL/DCS-RS refinements)",
    )
    parser.add_argument("--seq", nargs="+", default=DEFAULT_SEQUENCES)
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Runs per sequence (defaults to 1 when --sync is set, otherwise 5)",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Force Mapping.Synchronous=1 for deterministic ablation",
    )
    parser.add_argument(
        "--eval",
        nargs="+",
        choices=["traj", "sparse", "map3d"],
        default=["traj", "sparse", "map3d"],
        help="Evaluators forwarded to run_benchmark.py (default: traj sparse map3d)",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "ablation_v4")
    parser.add_argument(
        "--allow-dirty-configs",
        action="store_true",
        help="Allow running even if configs/*.yaml has uncommitted git modifications",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run variants even if cached")
    args = parser.parse_args()

    runs = args.runs if args.runs is not None else (1 if args.sync else 5)
    base_yamls = discover_base_yamls(CONFIG_DIR, BASE_YAML_NAMES)

    if not args.dry_run and not args.allow_dirty_configs:
        dirty = get_dirty_configs(REPO_ROOT, base_yamls)
        if dirty:
            print(
                f"[ABORT] Uncommitted changes in base YAMLs: {dirty}\n"
                "        Commit/freeze configs first, or pass --allow-dirty-configs to override.",
                file=sys.stderr,
            )
            return 2

    meta: Dict[str, Any] = {
        "git_head": get_git_head(REPO_ROOT),
        "config_sigs": compute_config_signatures(base_yamls),
        "sequences": list(args.seq),
        "runs": runs,
        "sync": bool(args.sync),
        "evaluators": sorted(set(args.eval)),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = AblationCache(args.out_dir, meta)
    plan = generate_plan(args.mode, args.sync)
    print(
        f"Mode={args.mode} | Sync={args.sync} | Runs={runs} | "
        f"Planned={len(plan)} | Fingerprint={cache.fingerprint} | Cache={cache.path}"
    )

    for v in plan:
        if not args.dry_run and not args.force and cache.has(v.vid, args.seq):
            print(f"[SKIP] {v.vid} ({v.label}) already cached for fingerprint {cache.fingerprint}")
            continue
        parsed = execute_variant(
            variant=v,
            base_yamls=base_yamls,
            sequences=args.seq,
            runs=runs,
            evaluators=args.eval,
            out_dir=args.out_dir,
            fingerprint=cache.fingerprint,
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            cache.put(v.vid, parsed)

    if not args.dry_run:
        md_text = format_report_md(cache.runs, plan, args.seq, args.mode, meta, cache.fingerprint)
        tex_text = format_latex(cache.runs, plan, args.seq, args.mode)
        md_path = args.out_dir / f"report_{args.mode}_{cache.fingerprint}.md"
        tex_path = args.out_dir / f"table_{args.mode}_{cache.fingerprint}.tex"
        atomic_write_text(md_path, md_text)
        atomic_write_text(tex_path, tex_text)
        print("\n" + md_text)
        print(f"Saved Markdown: {md_path}")
        print(f"Saved LaTeX:    {tex_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())