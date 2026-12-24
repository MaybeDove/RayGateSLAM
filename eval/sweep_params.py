#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Tier 1 最小正交 4 序列（静态回环护栏 + 高密行人 + 广角旋转 + 非先验遮挡）
TIER1_SEQS = [
    "bonn_static",
    "bonn_crowd2",
    "fr3_walking_rpy",
    "bonn_removing_obstructing_box",
]

# 机制开关单变量 LOO（围绕当前 YAML 做反转对照）
SWITCH_SPECS: List[Tuple[str, List[Any]]] = [
    ("PoseOpt.RayAlignedOmega", [0, 1]),
    ("PoseOpt.GncEarlyStop", [0, 1]),
    ("Hygiene.FreeSpaceConservative3x3", [0, 1]),
    ("Hygiene.FreeSpaceLocalCluster", [0, 1]),
    ("LoopClosing.DcsScaleRotation", [0, 1]),
]

# 1D 物理宽平台锚点（按模块正交分组，兼顾你当前 YAML 的取值）
RANGE_SPECS: List[Tuple[str, List[Any]]] = [
    ("PoseOpt.ZetaPoint", [0.40, 0.55, 0.70, 0.80]),
    ("PoseOpt.AnnealingSteps", [8, 12, 15]),
    ("Hygiene.BirthGateJumpM", [0.06, 0.08, 0.10, 0.12]),
    ("Hygiene.DistFieldAlpha", [0.40, 0.50, 0.65]),
    ("Hygiene.FreeSpacePhysicalRadiusM", [0.025, 0.035, 0.050]),
    ("Hygiene.FreeSpaceClusterRadiusPx", [30, 45, 65]),
    ("Hygiene.FreeSpaceClusterMinNeighbors", [2, 3, 5]),
    ("LoopClosing.DcsRotScaleM", [1.5, 2.0, 2.5, 3.0]),
]


def format_yaml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return f'"{value}"'


def patch_yaml_text(text: str, overrides: Dict[str, Any]) -> str:
    """按行替换 OpenCV YAML 键值，保留 %YAML:1.0 头、缩进和行尾注释。"""
    updated = text
    for key, value in overrides.items():
        val_str = format_yaml_value(value)
        pattern = re.compile(
            rf"^(\s*{re.escape(key)}\s*:\s*)([^#\r\n]*?)(\s*(?:#.*)?)$",
            re.MULTILINE,
        )
        if pattern.search(updated):
            updated = pattern.sub(
                lambda m, vs=val_str: f"{m.group(1)}{vs}{m.group(3)}",
                updated,
                count=1,
            )
        else:
            sep = "" if updated.endswith("\n") else "\n"
            updated = f"{updated}{sep}{key}: {val_str}\n"
    return updated


def read_yaml_key(text: str, key: str) -> Optional[str]:
    pattern = re.compile(
        rf"^\s*{re.escape(key)}\s*:\s*([^#\r\n]*?)\s*(?:#.*)?$",
        re.MULTILINE,
    )
    m = pattern.search(text)
    return m.group(1).strip() if m else None


@contextmanager
def patched_configs(config_paths: List[Path], overrides: Dict[str, Any]):
    """原子级修改多个 YAML，无论正常结束还是异常/Ctrl+C 都还原原内容。"""
    originals: Dict[Path, str] = {}
    for path in config_paths:
        originals[path] = path.read_text(encoding="utf-8")
    try:
        for path, orig in originals.items():
            path.write_text(patch_yaml_text(orig, overrides), encoding="utf-8")
        yield
    finally:
        for path, orig in originals.items():
            path.write_text(orig, encoding="utf-8")


def get_git_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def parse_pm(cell: str) -> Tuple[float, float]:
    """解析 '0.0544 ± 0.0000' 单元格为 (median, std)。"""
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cell)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]), 0.0
    return math.nan, math.nan


def parse_benchmark_stdout(stdout: str, sequences: List[str]) -> Dict[str, Dict[str, float]]:
    """解析 eval/run_benchmark.py 输出的 Markdown 汇总表。"""
    seq_set = set(sequences)
    parsed: Dict[str, Dict[str, float]] = {}

    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 8:
            continue
        seq = cells[0]
        if seq not in seq_set:
            continue

        ate_med, ate_std = parse_pm(cells[2])
        rpe_t_med, rpe_t_std = parse_pm(cells[3])
        rpe_r_med, rpe_r_std = parse_pm(cells[4])
        track_med, track_std = parse_pm(cells[5])
        time_med, time_std = parse_pm(cells[6])
        mps_pair = parse_pm(cells[7])  # "866 / 7.36"

        parsed[seq] = {
            "ate_m": ate_med,
            "ate_std_m": ate_std,
            "rpe_t_m": rpe_t_med,
            "rpe_r_deg": rpe_r_med,
            "track_pct": track_med,
            "time_ms": time_med,
            "mps": mps_pair[0],
            "track_len": mps_pair[1],
        }
    return parsed


def make_cache_key(
    git_head: str,
    config_sigs: Dict[str, str],
    overrides: Dict[str, Any],
    sequences: List[str],
    runs: int,
    sync: bool,
    tag: str = "",
) -> str:
    payload = {
        "git_head": git_head,
        "config_sigs": config_sigs,
        "overrides": {k: format_yaml_value(v) for k, v in sorted(overrides.items())},
        "sequences": sequences,
        "runs": runs,
        "sync": sync,
        "tag": tag,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class SweepCache:
    def __init__(self, path: Path):
        self.path = path
        self.data: Dict[str, Any] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self.data.get(key)

    def set(self, key: str, record: Dict[str, Any]) -> None:
        self.data[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)


class BenchmarkRunner:
    def __init__(
        self,
        repo_root: Path,
        benchmark_script: Path,
        config_paths: List[Path],
        sequences: List[str],
        runs: int,
        sync: bool,
        out_dir: Path,
        force: bool = False,
        extra_args: Optional[List[str]] = None,
    ):
        self.repo_root = repo_root
        self.benchmark_script = benchmark_script
        self.config_paths = config_paths
        self.sequences = sequences
        self.runs = runs
        self.sync = sync
        self.out_dir = out_dir
        self.force = force
        self.extra_args = extra_args or []
        self.git_head = get_git_head(repo_root)
        self.cache = SweepCache(out_dir / "cache.json")
        self.logs_dir = out_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # 对基础配置文件内容求哈希，确保你修改了基础 YAML 后旧缓存不会误命中
        self.config_sigs = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()[:12]
            for p in self.config_paths
        }

    def evaluate(
        self,
        label: str,
        overrides: Dict[str, Any],
        cache_tag: str = "",
    ) -> Dict[str, Any]:
        effective_overrides = dict(overrides)
        if self.sync:
            effective_overrides["Mapping.Synchronous"] = 1

        cache_key = make_cache_key(
            self.git_head,
            self.config_sigs,
            effective_overrides,
            self.sequences,
            self.runs,
            self.sync,
            tag=cache_tag,
        )

        if not self.force:
            cached = self.cache.get(cache_key)
            if cached is not None and cached.get("ok"):
                print(f"[CACHE HIT] {label} -> mean ATE={cached['mean_ate_m']:.4f} m")
                return cached

        cmd = [
            sys.executable,
            str(self.benchmark_script),
            "--seq",
            *self.sequences,
            "--runs",
            str(self.runs),
            *self.extra_args,
        ]
        print(f"\n[RUN] {label} | overrides={effective_overrides}")
        print(f"      cmd: {' '.join(cmd)}")

        with patched_configs(self.config_paths, effective_overrides):
            proc = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        log_path = self.logs_dir / f"{safe_name}_{cache_key}.log"
        log_path.write_text(proc.stdout, encoding="utf-8")

        metrics = parse_benchmark_stdout(proc.stdout, self.sequences)
        missing = [s for s in self.sequences if s not in metrics or math.isnan(metrics[s]["ate_m"])]
        ok = (proc.returncode == 0) and (len(missing) == 0)

        mean_ate = (
            sum(metrics[s]["ate_m"] for s in self.sequences) / len(self.sequences)
            if ok
            else math.nan
        )
        mean_ms = (
            sum(metrics[s]["time_ms"] for s in self.sequences) / len(self.sequences)
            if ok
            else math.nan
        )
        min_track = (
            min(metrics[s]["track_pct"] for s in self.sequences)
            if ok
            else math.nan
        )

        record = {
            "label": label,
            "cache_key": cache_key,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "git_head": self.git_head,
            "overrides": effective_overrides,
            "returncode": proc.returncode,
            "ok": ok,
            "missing_seqs": missing,
            "mean_ate_m": mean_ate,
            "mean_time_ms": mean_ms,
            "min_track_pct": min_track,
            "metrics": metrics,
            "log_path": str(log_path),
        }

        if ok:
            self.cache.set(cache_key, record)
            print(
                f"[DONE] {label} -> mean ATE={mean_ate:.4f} m | "
                f"mean time={mean_ms:.2f} ms/f | min Track={min_track:.1f}%"
            )
        else:
            print(
                f"[FAIL] {label} (rc={proc.returncode}, missing={missing}) "
                f"-> see {log_path}"
            )
        return record


def check_guardrails(
    rec: Dict[str, Any],
    base: Dict[str, Any],
    static_tol_m: float,
    track_tol_pp: float,
) -> Tuple[bool, str]:
    if not rec.get("ok"):
        return False, "RUN_FAIL"

    reasons: List[str] = []
    if "bonn_static" in rec["metrics"] and "bonn_static" in base["metrics"]:
        diff_static = rec["metrics"]["bonn_static"]["ate_m"] - base["metrics"]["bonn_static"]["ate_m"]
        if diff_static > static_tol_m:
            reasons.append(f"b_stat+{diff_static * 1000:.1f}mm")

    for seq, m in rec["metrics"].items():
        if seq in base["metrics"]:
            drop = base["metrics"][seq]["track_pct"] - m["track_pct"]
            if drop > track_tol_pp:
                reasons.append(f"{seq}:trk-{drop:.1f}pp")

    if reasons:
        return False, ",".join(reasons)
    return True, "PASS"


def write_summary(
    out_dir: Path,
    stage: str,
    sequences: List[str],
    base: Dict[str, Any],
    records: List[Dict[str, Any]],
    static_tol_m: float,
    track_tol_pp: float,
) -> None:
    md_path = out_dir / f"summary_{stage}.md"
    csv_path = out_dir / f"summary_{stage}.csv"

    header = [
        "Label",
        "Guardrail",
        "Mean ATE (m)",
        "ΔMean (mm)",
        "Time (ms/f)",
        *[f"{s} (m)" for s in sequences],
    ]
    lines = [
        f"# Sweep Summary (`{stage}`)",
        "",
        f"- Git HEAD: `{base['git_head']}`",
        f"- Sequences: `{', '.join(sequences)}`",
        f"- Guardrails: `bonn_static Δ <= +{static_tol_m * 1000:.1f} mm`, `Track drop <= {track_tol_pp:.1f} pp`",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join([":---", ":---:", ":---:", ":---:", ":---:"] + [":---:"] * len(sequences)) + " |",
    ]

    csv_rows: List[Dict[str, Any]] = []
    base_mean = base["mean_ate_m"]

    for rec in records:
        passed, reason = check_guardrails(rec, base, static_tol_m, track_tol_pp)
        delta_mm = (rec["mean_ate_m"] - base_mean) * 1000.0 if rec["ok"] and base["ok"] else math.nan
        seq_cells = [
            f"{rec['metrics'][s]['ate_m']:.4f}" if s in rec["metrics"] else "FAIL"
            for s in sequences
        ]
        row_md = [
            rec["label"],
            reason,
            f"{rec['mean_ate_m']:.4f}" if rec["ok"] else "FAIL",
            f"{delta_mm:+.2f}" if not math.isnan(delta_mm) else "FAIL",
            f"{rec['mean_time_ms']:.2f}" if rec["ok"] else "FAIL",
            *seq_cells,
        ]
        lines.append("| " + " | ".join(row_md) + " |")

        csv_row: Dict[str, Any] = {
            "label": rec["label"],
            "guardrail_pass": passed,
            "guardrail_note": reason,
            "mean_ate_m": rec["mean_ate_m"],
            "delta_mean_mm": delta_mm,
            "mean_time_ms": rec["mean_time_ms"],
            "overrides": json.dumps(rec["overrides"], sort_keys=True),
            "log_path": rec["log_path"],
        }
        for s in sequences:
            m = rec["metrics"].get(s, {})
            csv_row[f"{s}_ate_m"] = m.get("ate_m", math.nan)
            csv_row[f"{s}_track_pct"] = m.get("track_pct", math.nan)
            csv_row[f"{s}_time_ms"] = m.get("time_ms", math.nan)
            csv_row[f"{s}_mps"] = m.get("mps", math.nan)
            csv_row[f"{s}_track_len"] = m.get("track_len", math.nan)
        csv_rows.append(csv_row)

    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")

    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print("\n" + md_text)
    print(f"Saved Markdown: {md_path}")
    print(f"Saved CSV:      {csv_path}")


def discover_default_configs(repo_root: Path) -> List[Path]:
    cfg_dir = repo_root / "configs"
    if not cfg_dir.exists():
        return []
    candidates = sorted(cfg_dir.glob("*.yaml"))
    # 优先挑包含 bonn 或 tum 的配置；若找不到则返回全部 yaml
    matched = [p for p in candidates if any(k in p.stem.lower() for k in ("bonn", "tum"))]
    return matched if matched else candidates


def run_stage_det(runner: BenchmarkRunner) -> None:
    """确定性自检：同一配置在当前模式下连跑 2 遍，检验每条序列零抖动。"""
    r1 = runner.evaluate("det_run_1", {}, cache_tag="det_1")
    r2 = runner.evaluate("det_run_2", {}, cache_tag="det_2")

    print("\n=== Determinism Self-Check (Run 1 vs Run 2) ===")
    all_exact = True
    for s in runner.sequences:
        if s not in r1["metrics"] or s not in r2["metrics"]:
            print(f"  {s:32s}: MISSING")
            all_exact = False
            continue
        m1, m2 = r1["metrics"][s], r2["metrics"][s]
        d_ate = abs(m1["ate_m"] - m2["ate_m"])
        d_mps = abs(m1["mps"] - m2["mps"])
        status = "EXACT" if (d_ate == 0.0 and d_mps == 0.0) else "DRIFT"
        if status != "EXACT":
            all_exact = False
        print(
            f"  {s:32s}: ATE {m1['ate_m']:.4f} vs {m2['ate_m']:.4f} (Δ={d_ate*1000:.2f} mm) | "
            f"MPs {m1['mps']:.0f} vs {m2['mps']:.0f} -> {status}"
        )

    if not all_exact:
        print(
            "\n[WARN] 同配置两次运行出现漂移。若尚未同步 LoopClosing 或固定 RANSAC 种子，"
            "建议先修确定性再做细粒度扫参，或改用 --runs 5 取中位数。"
        )


def run_stage_switches(
    runner: BenchmarkRunner, static_tol_m: float, track_tol_pp: float
) -> None:
    base = runner.evaluate("baseline", {})
    records = [base]
    for key, values in SWITCH_SPECS:
        for val in values:
            label = f"{key}={val}"
            records.append(runner.evaluate(label, {key: val}))
    write_summary(runner.out_dir, "switches", runner.sequences, base, records, static_tol_m, track_tol_pp)


def run_stage_ranges(
    runner: BenchmarkRunner,
    static_tol_m: float,
    track_tol_pp: float,
    only_keys: Optional[List[str]] = None,
) -> None:
    base = runner.evaluate("baseline", {})
    records = [base]
    for key, values in RANGE_SPECS:
        if only_keys and key not in only_keys:
            continue
        for val in values:
            label = f"{key}={val}"
            records.append(runner.evaluate(label, {key: val}))
    write_summary(runner.out_dir, "ranges", runner.sequences, base, records, static_tol_m, track_tol_pp)


def run_stage_coord(
    runner: BenchmarkRunner,
    static_tol_m: float,
    track_tol_pp: float,
    rounds: int,
    only_keys: Optional[List[str]] = None,
) -> None:
    """坐标下降自动寻优：逐个参数按护栏选优并滚动锁定，避免笛卡尔积爆炸。"""
    base = runner.evaluate("baseline", {})
    records = [base]

    best_overrides: Dict[str, Any] = {}
    best_rec = base

    specs = [s for s in RANGE_SPECS if not only_keys or s[0] in only_keys]
    for rd in range(1, rounds + 1):
        improved_in_round = False
        print(f"\n================ Coordinate Descent Round {rd}/{rounds} ================")
        for key, values in specs:
            cand_best_rec = best_rec
            cand_best_val: Any = None

            for val in values:
                trial_overrides = dict(best_overrides)
                trial_overrides[key] = val
                label = f"r{rd}:{key}={val}"
                rec = runner.evaluate(label, trial_overrides)
                records.append(rec)

                passed, _ = check_guardrails(rec, base, static_tol_m, track_tol_pp)
                if passed and rec["mean_ate_m"] + 1e-4 < cand_best_rec["mean_ate_m"]:
                    cand_best_rec = rec
                    cand_best_val = val

            if cand_best_val is not None:
                best_overrides[key] = cand_best_val
                best_rec = cand_best_rec
                improved_in_round = True
                print(
                    f"  [ACCEPT] {key} -> {cand_best_val} | "
                    f"new best mean ATE={best_rec['mean_ate_m']:.4f} m"
                )

        if not improved_in_round:
            print(f"[STOP] Round {rd} 无进一步改善，坐标下降提前收敛。")
            break

    best_path = runner.out_dir / "best_coord_overrides.json"
    best_path.write_text(
        json.dumps(
            {
                "best_mean_ate_m": best_rec["mean_ate_m"],
                "baseline_mean_ate_m": base["mean_ate_m"],
                "delta_mm": (best_rec["mean_ate_m"] - base["mean_ate_m"]) * 1000.0,
                "overrides": best_overrides,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nBest coordinate overrides saved to: {best_path}")
    write_summary(runner.out_dir, "coord", runner.sequences, base, records, static_tol_m, track_tol_pp)


def main() -> None:
    # 确保 SIGINT/SIGTERM 触发 Python 异常，从而执行 patched_configs 的 finally 还原
    def _handle_term(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_term)

    repo_root = Path(__file__).resolve().parent.parent
    default_configs = discover_default_configs(repo_root)

    parser = argparse.ArgumentParser(description="RayGate-SLAM 精简 4 序列自动调参脚本")
    parser.add_argument(
        "--stage",
        choices=["det", "switches", "ranges", "coord"],
        default="ranges",
        help="det=确定性自检 | switches=开关单变量 | ranges=1D 宽平台扫描 | coord=坐标下降自动寻优",
    )
    parser.add_argument("--seq", nargs="+", default=TIER1_SEQS, help="待测序列列表（默认 Tier 1 四序列）")
    parser.add_argument("--runs", type=int, default=1, help="每序列重复次数（同步模式用 1，异步复核建议 5）")
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=default_configs,
        help="需要同步覆写算法参数的 YAML 路径列表（默认自动扫描 configs/*bonn*/*tum*.yaml）",
    )
    parser.add_argument(
        "--benchmark-script",
        type=Path,
        default=repo_root / "eval" / "run_benchmark.py",
        help="基准评测脚本路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results" / "sweep_params",
        help="缓存、日志与汇总表输出目录",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="不强制覆写 Mapping.Synchronous=1（仅在配合 --runs 5 做异步稳健性复核时使用）",
    )
    parser.add_argument("--keys", nargs="+", default=None, help="仅扫描指定的 YAML 参数键")
    parser.add_argument("--coord-rounds", type=int, default=2, help="coord 模式最大坐标下降轮数")
    parser.add_argument("--static-tol-mm", type=float, default=3.0, help="bonn_static 允许的最大恶化容差 (mm)")
    parser.add_argument("--track-tol-pp", type=float, default=2.0, help="单序列 Track% 允许的最大降幅 (pp)")
    parser.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    args = parser.parse_args()

    if not args.configs:
        sys.exit("未找到配置文件，请通过 --configs 显式传入 Bonn / TUM YAML 路径。")
    for p in args.configs:
        if not p.exists():
            sys.exit(f"配置文件不存在: {p}")
    if not args.benchmark_script.exists():
        sys.exit(f"评测脚本不存在: {args.benchmark_script}")

    sync = not args.no_sync
    if not sync and args.runs < 3:
        print("[WARN] 当前为异步模式且 runs 小于 3，结果可能混入线程调度噪声。")

    print(f"Target configs: {[str(p) for p in args.configs]}")
    runner = BenchmarkRunner(
        repo_root=repo_root,
        benchmark_script=args.benchmark_script,
        config_paths=args.configs,
        sequences=args.seq,
        runs=args.runs,
        sync=sync,
        out_dir=args.out_dir,
        force=args.force,
    )

    static_tol_m = args.static_tol_mm / 1000.0
    if args.stage == "det":
        run_stage_det(runner)
    elif args.stage == "switches":
        run_stage_switches(runner, static_tol_m, args.track_tol_pp)
    elif args.stage == "ranges":
        run_stage_ranges(runner, static_tol_m, args.track_tol_pp, only_keys=args.keys)
    elif args.stage == "coord":
        run_stage_coord(
            runner,
            static_tol_m,
            args.track_tol_pp,
            rounds=args.coord_rounds,
            only_keys=args.keys,
        )


if __name__ == "__main__":
    main()