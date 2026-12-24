#!/usr/bin/env python3

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import re
import signal
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def install_sigterm_handler() -> None:
    """Convert SIGTERM to KeyboardInterrupt so context-manager finally blocks run."""
    def _handle_term(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_term)


def format_yaml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    s = str(value)
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s
    return f'"{s}"'


def patch_opencv_yaml(text: str, overrides: Dict[str, Any]) -> str:
    """Line-level patcher that preserves %YAML:1.0 headers, indentation, and inline comments."""
    lines = text.splitlines()
    found = set()
    patched_lines: List[str] = []

    for line in lines:
        matched = False
        for key, val in overrides.items():
            m = re.match(rf"^(\s*{re.escape(key)}\s*:\s*)([^#]*?)(\s*#.*)?$", line)
            if m:
                comment = m.group(3) or ""
                patched_lines.append(f"{m.group(1)}{format_yaml_value(val)}{comment}")
                found.add(key)
                matched = True
                break
        if not matched:
            patched_lines.append(line)

    missing = [k for k in overrides if k not in found]
    if missing:
        patched_lines.append("")
        patched_lines.append("# [Auto-appended by eval_common.py]")
        for k in missing:
            patched_lines.append(f"{k}: {format_yaml_value(overrides[k])}")

    return "\n".join(patched_lines) + "\n"


@contextmanager
def patched_configs(
    config_paths: Sequence[Path],
    overrides: Dict[str, Any],
    archive_dir: Optional[Path] = None,
    dry_run: bool = False,
):
    """
    In-memory snapshot + atomic restore of target YAML files.
    Avoids clobbering disk backups when a prior process was killed mid-run.
    """
    originals: Dict[Path, bytes] = {}
    for p in config_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing base YAML: {p}")
        originals[p] = p.read_bytes()

    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)

    try:
        for p, raw in originals.items():
            patched = patch_opencv_yaml(raw.decode("utf-8"), overrides)
            if archive_dir is not None:
                (archive_dir / p.name).write_text(patched, encoding="utf-8")
            if not dry_run:
                p.write_text(patched, encoding="utf-8")
        yield
    finally:
        if not dry_run:
            for p, raw in originals.items():
                p.write_bytes(raw)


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


def get_dirty_configs(repo_root: Path, config_paths: Sequence[Path]) -> List[str]:
    """Return relative paths of modified tracked YAML files (empty if clean or non-git)."""
    try:
        rel_paths = [str(p.resolve().relative_to(repo_root.resolve())) for p in config_paths]
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--", *rel_paths],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return [line[3:].strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def compute_config_signatures(config_paths: Sequence[Path]) -> Dict[str, str]:
    sigs: Dict[str, str] = {}
    for p in sorted(config_paths, key=lambda x: x.name):
        sigs[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return sigs


def compute_fingerprint(meta: Dict[str, Any]) -> str:
    raw = json.dumps(meta, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def parse_val_std(cell: str) -> Tuple[Optional[float], Optional[float]]:
    cell = cell.strip()
    if cell in ("-", "", "nan", "N/A"):
        return None, None
    m = re.match(r"([-+]?\d*\.?\d+)\s*(?:±|\+/-)\s*([-+]?\d*\.?\d+)", cell)
    if m:
        return float(m.group(1)), float(m.group(2))
    try:
        return float(cell), 0.0
    except ValueError:
        return None, None


def parse_pair(cell: str) -> Tuple[Optional[float], Optional[float]]:
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cell)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]), None
    return None, None


def parse_benchmark_table(stdout: str) -> Dict[str, Dict[str, Optional[float]]]:
    """Parse the 9-column Markdown summary emitted by eval/run_benchmark.py."""
    results: Dict[str, Dict[str, Optional[float]]] = {}
    in_table = False

    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("| Sequence |"):
            in_table = True
            continue
        if not in_table:
            continue
        if s.startswith("| :---") or s.startswith("|---"):
            continue
        if not s.startswith("|"):
            if results:
                break
            continue

        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 9:
            continue

        seq = cols[0]
        ate, ate_std = parse_val_std(cols[2])
        rpe_t, rpe_t_std = parse_val_std(cols[3])
        rpe_r, rpe_r_std = parse_val_std(cols[4])
        track, track_std = parse_val_std(cols[5])
        ms, ms_std = parse_val_std(cols[6])
        mps, track_len = parse_pair(cols[7])
        acc3d, acc3d_std = parse_val_std(cols[8])

        results[seq] = {
            "ate": ate,
            "ate_std": ate_std,
            "rpe_t": rpe_t,
            "rpe_t_std": rpe_t_std,
            "rpe_r": rpe_r,
            "rpe_r_std": rpe_r_std,
            "track": track,
            "track_std": track_std,
            "time_ms": ms,
            "time_ms_std": ms_std,
            "mps": mps,
            "track_len": track_len,
            "acc3d": acc3d,
            "acc3d_std": acc3d_std,
        }
    return results


def discover_base_yamls(config_dir: Path, names: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for name in names:
        p = config_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Missing base YAML: {p}")
        paths.append(p)
    return paths