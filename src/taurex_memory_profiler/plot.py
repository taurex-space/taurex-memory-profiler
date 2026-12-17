#!/usr/bin/env python3
"""Unified TauREx memory profiler — plot and compare memory profiles.

Reads every memory-log format used in this project, so the old and the
new tools can be retired:

  * unified      memory_<job>_<node>.csv  +  node_memory_<job>_<node>.csv
                 (written by taurex_memory_profiler.monitor, Pss and RSS)
  * colleague's  memory_monitor.sh logs (the old shell sampler: rss only,
                 ISO timestamps)
  * legacy       mem_<config>.csv single-file Pss/RSS profiles

Run it without arguments to plot the latest job found in ./memory_logs.
Everything is auto-detected from the CSV headers.

Examples
--------
# latest job in ./memory_logs: overview + total
taurex-mem-plot

# a specific job, with the per-node and top-process breakdowns
taurex-mem-plot --job 1234567 --per-node --top 10

# one legacy CSV
taurex-mem-plot mem_64.csv

# compare runs (the legacy command line keeps working)
taurex-mem-plot mem_64.csv --compare mem_64_bad.csv \
    --label-a "OOM branch" --label-b "original taurex3" --title "2 nodes 64 tasks"

# compare two runs by name, straight out of the log directory
# (the memory profiles are overlaid and the results of the runs are drawn on the
# same axes, one curve per run)
taurex-mem-plot --compare mem_64_good mem_64_bad

# the labels of all the compared runs, in the order the runs are given
taurex-mem-plot --compare mem_64_good mem_64_bad \
    --labels "OOM branch" "original taurex3"

# several unified log directories, labelled
taurex-mem-plot good=logs_good --compare bad=logs_bad --compare2 f32=logs_f32

# two jobs that live in the same log directory, picked by job id
taurex-mem-plot mem_64_good=memory_logs#12345 \
    --compare mem_64_bad=memory_logs#12346
"""

from __future__ import annotations

import argparse
import json
from fnmatch import fnmatch
import re
import shlex
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless — works over SSH
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .runs import (NODE_RE, PROC_RE, duplicates, last_write, prune_duplicates,
                   read_meta, safe)

KB_PER_GB = 1024.0 ** 2
DEFAULT_LIMIT_GB = 224.0
DEFAULT_PROJECT_RANKS = 128

# Palette (kept identical to the previous plotter for consistent figures)
BLUE, ORANGE, AQUA, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#cde2fb"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
OOM_RED = "#d62728"
# High-contrast order of the dark Paired colours: blue, red, green, orange,
# purple, brown, so adjacent curves do not repeat a similar hue.
CYCLE = ("#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a", "#b15928")

# Column names used by the different generations of CSVs
RENAME = {
    "hostname": "node",
    "comm": "command",
    "name": "command",
    "shared_kb": "rss_shmem_kb",
    "vmsize_kb": "vsz_kb",
}
NUMERIC_COLS = (
    "pid", "ppid", "threads", "elapsed_s",
    "mem_used_percent", "load1", "load5", "load15",
)


# ----------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------

@dataclass
class Run:
    label: str
    source: str
    mem: str = "pss_kb"           # memory column selected for this run
    proc: pd.DataFrame | None = None   # one row per process per sample
    node: pd.DataFrame | None = None   # one row per node per sample
    meta: dict = field(default_factory=dict)
    t0: pd.Timestamp | None = None
    killed: bool = False
    timing: dict = field(default_factory=dict)   # wall clock / runtime / py-spy
    sacct: dict | None = None                    # peak memory from an sacct dump


def mem_label(col: str) -> str:
    return "Pss" if col.startswith("pss") else "RSS"


def gb(run: Run, values):
    """Convert memory values of `run` from their CSV unit to GB."""
    factor = 1024.0 if run.mem.endswith("_mb") else KB_PER_GB
    return np.asarray(values, dtype=float) / factor


# ----------------------------------------------------------------------
# Reading and normalising
# ----------------------------------------------------------------------

def parse_time(series: pd.Series) -> pd.Series:
    """Timestamps may be epoch seconds (legacy) or ISO strings (new)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="s")
    s = series.astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = pd.to_datetime(s, errors="coerce")
    if t.isna().all():
        t = pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="s")
    return t


def normalize(df: pd.DataFrame, node: str | None = None) -> pd.DataFrame:
    """Bring the different generations of CSVs onto a common column naming."""
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    if node is not None and "node" not in df.columns:
        df = df.assign(node=node)
    if "node" not in df.columns:
        df = df.assign(node="node")
    for col in df.columns:
        if col.endswith(("_kb", "_mb")) or col in NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def is_node_frame(df: pd.DataFrame) -> bool:
    cols = df.columns
    return ("mem_total_kb" in cols or "mem_used_kb" in cols) and not is_proc_frame(df)


def is_proc_frame(df: pd.DataFrame) -> bool:
    cols = df.columns
    return any(c in cols for c in ("rss_kb", "rss_mb", "pss_kb", "pss_mb"))


def pick_mem_col(df: pd.DataFrame, want_rss: bool) -> str:
    order = ["rss_kb", "rss_mb"] if want_rss else ["pss_kb", "pss_mb", "rss_kb", "rss_mb"]
    for col in order:
        if col in df.columns:
            return col
    raise SystemExit("No rss/pss column found in the process log.")


def load_csv(path: Path, node: str | None = None):
    """Return (proc_frame | None, node_frame | None) for one CSV."""
    df = pd.read_csv(path)
    if df.empty or "timestamp" not in df.columns:
        return None, None
    df = normalize(df, node=node)
    df["_t"] = parse_time(df["timestamp"])
    df = df[df["_t"].notna()]
    if df.empty:
        return None, None
    if is_node_frame(df):
        return None, df
    if is_proc_frame(df):
        return df, None
    return None, None


# ----------------------------------------------------------------------
# Discovery: build Run objects from files or directories
# ----------------------------------------------------------------------


def _log_root(path: Path) -> Path:
    return path / "memory_logs" if (path / "memory_logs").is_dir() else path


def discover_dir(path: Path, job: str | None = None,
                 select: str | None = None) -> list[Run]:
    """Build the Run objects of a log directory.

    Without `job`/`select` only the most recently modified job is used. `select`
    is an fnmatch pattern matched against the run labels (from
    ``run_<jobid>.meta``), which is how a whole grid is picked up at once.
    """
    base = _log_root(path)
    node_files: dict[str, dict[str, Path]] = {}
    proc_files: dict[str, dict[str, Path]] = {}
    for f in sorted(base.glob("node_memory_*.csv")):
        m = NODE_RE.match(f.name)
        if m:
            node_files.setdefault(m["job"], {})[m["node"]] = f
    for f in sorted(base.glob("memory_*.csv")):
        m = PROC_RE.match(f.name)
        if m:
            proc_files.setdefault(m["job"], {})[m["node"]] = f

    jobs = set(node_files) | set(proc_files)
    if not jobs:
        return []

    def _mtime(j):
        files = list(node_files.get(j, {}).values()) + list(proc_files.get(j, {}).values())
        return max(f.stat().st_mtime for f in files)

    # job id -> label, so the selection can match either one
    labels = {j: read_meta(base, j).get("label", j) for j in jobs}

    if select is not None and job is None:
        chosen = sorted((j for j in jobs
                         if fnmatch(labels[j], select) or fnmatch(j, select)),
                        key=_mtime)
        if not chosen:
            available = ", ".join(sorted(labels.values()))
            sys.exit(f"No run in {base} matches '{select}' (available: {available})")
    elif job:
        if job not in jobs:
            sys.exit(f"No logs for job '{job}' in {base} (found: {', '.join(sorted(jobs))})")
        chosen = [job]
    else:
        chosen = [max(jobs, key=_mtime)]

    runs = []
    for j in chosen:
        frames = []
        for node, f in sorted(proc_files.get(j, {}).items()):
            df, _ = load_csv(f, node=node)
            if df is not None:
                frames.append(df)
        proc = pd.concat(frames, ignore_index=True) if frames else None

        frames = []
        for node, f in sorted(node_files.get(j, {}).items()):
            _, df = load_csv(f, node=node)
            if df is not None:
                frames.append(df)
        node_df = pd.concat(frames, ignore_index=True) if frames else None

        meta = read_meta(base, j)
        runs.append(Run(label=meta.get("label", j), source=str(base), proc=proc, node=node_df, meta=meta))
    return runs


def discover_file(path: Path, label: str | None = None) -> list[Run]:
    run_label = label or path.stem
    if looks_like_sacct(path):
        stats = parse_sacct(path)
        if stats is None:
            sys.exit(f"{path}: looks like an sacct dump but has no MaxRSS/Elapsed values")
        return [Run(label=run_label, source=str(path), mem="rss_kb", sacct=stats)]
    proc, node_df = load_csv(path)
    if proc is None and node_df is None:
        sys.exit(f"{path}: not a memory log (no rss/pss or node memory columns)")
    return [Run(label=run_label, source=str(path), proc=proc, node=node_df)]


def build_runs(spec_path: Path, job: str | None, select: str | None = None) -> list[Run]:
    if spec_path.is_dir():
        return discover_dir(spec_path, job=job, select=select)
    return discover_file(spec_path)


# ----------------------------------------------------------------------
# Finalising a run: pick the memory column, filter, align time
# ----------------------------------------------------------------------

def finalize(run: Run, want_rss: bool, command: str | None):
    if run.proc is not None:
        if command is not None:
            available = sorted(run.proc["command"].dropna().unique())
            if command not in available:
                sys.exit(f"Process '{command}' not in {run.source}. Available: {', '.join(available)}")
            run.proc = run.proc[run.proc["command"] == command].copy()
            if run.proc.empty:
                sys.exit(f"Process '{command}' has no samples in {run.source}")
        run.mem = pick_mem_col(run.proc, want_rss)
        if run.mem.startswith("rss") and not want_rss:
            print(f"NOTE: {run.label}: no Pss column, plotting RSS instead")
        if run.proc[run.mem].max() <= 0:
            fallback = pick_mem_col(run.proc, want_rss=not run.mem.startswith("rss"))
            print(f"NOTE: {run.label}: '{run.mem}' is all zero, plotting '{fallback}' instead")
            run.mem = fallback

    times = []
    if run.proc is not None:
        times.append(run.proc["_t"].min())
    if run.node is not None:
        times.append(run.node["_t"].min())
    run.t0 = min(times) if times else None


def minutes_since(run: Run, times):
    """Minutes between `times` (Series or DatetimeIndex) and the run start."""
    return (pd.DatetimeIndex(times) - run.t0).total_seconds() / 60.0


def time_units(run: Run):
    """Return (unit label, divisor) for the time axis."""
    end = 0.0
    if run.proc is not None:
        end = max(end, (run.proc["_t"].max() - run.t0).total_seconds())
    if run.node is not None:
        end = max(end, (run.node["_t"].max() - run.t0).total_seconds())
    if end < 300:
        return "s", 1.0
    if end < 3 * 3600:
        return "min", 60.0
    return "h", 3600.0


# ----------------------------------------------------------------------
# Aggregations
# ----------------------------------------------------------------------

def per_node_time_sum(run: Run) -> pd.DataFrame:
    """Memory summed over the ranks of each node: index = time, columns = nodes."""
    df = run.proc
    table = df.groupby(["node", "_t"], observed=True)[run.mem].sum().unstack("node")
    return table.sort_index()


def total_series(run: Run) -> pd.Series:
    """Total memory over time (all ranks of all nodes)."""
    table = per_node_time_sum(run).ffill().bfill()
    return table.sum(axis=1)


def rank_stats(run: Run) -> pd.DataFrame:
    """Per node and sample: min / mean / max / count over the ranks."""
    return run.proc.groupby(["node", "_t"], observed=True)[run.mem].agg(["min", "mean", "max", "count"])


def run_total(run: Run):
    """Total memory over time in GB: (values, minutes, kind)."""
    if run.proc is not None:
        series = total_series(run)
        return gb(run, series), minutes_since(run, series.index), "ranks"
    if run.node is not None:
        series = run.node.groupby("_t", observed=True)["mem_used_kb"].sum().sort_index()
        return np.asarray(series, dtype=float) / KB_PER_GB, minutes_since(run, series.index), "node"
    return None, None, "sacct" if run.sacct else None


def has_series(run: Run) -> bool:
    return run.proc is not None or run.node is not None


def run_peak_gb(run: Run) -> float | None:
    """Peak memory of a run in GB, from the samples or from an sacct dump."""
    if run.proc is not None:
        return float(np.max(gb(run, total_series(run))))
    if run.node is not None:
        return float(run.node["mem_used_kb"].max() / KB_PER_GB)
    if run.sacct:
        peak = run.sacct.get("peak_rss_kb")
        return peak / KB_PER_GB if peak else None
    return None


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 120:
        return f"{seconds:.1f} s"
    return f"{seconds / 60.0:.1f} min"


# ----------------------------------------------------------------------
# OOM detection
# ----------------------------------------------------------------------

OOM_KEYWORDS = ("oom_kill", "oom-kill", "oom_reaper", "out of memory", "out-of-memory")

# SIGKILL, which is what the OOM killer sends. Slurm's own "oom_kill events"
# line is not always written, but the run logs its exit code either way
# (137 = 128 + 9, and subprocess reports a signalled child as -9).
OOM_EXIT_RE = re.compile(r"exit code:\s*(?:137|-9)\b")


def candidate_logs(run: Run) -> list[Path]:
    """Slurm/job logs that belong to a run, newest last.

    When the run is a log directory (``memory_logs``) the batch script's own
    output sits one level up, so the parent is searched as well.
    """
    source = Path(run.source)
    is_dir = source.is_dir()
    root = source if is_dir else source.parent

    files: list[Path] = []
    for hint in (run.meta.get("log"), run.meta.get("err")):
        if hint:
            hinted = Path(hint)
            if hinted.is_file():
                files.append(hinted)

    roots = [root, root / "slurm_logs"]
    if is_dir:
        roots.append(root.parent)

    needles = {str(run.meta.get("jobid", "")), run.label, run.label.replace("mem_", "")}
    needles = {n for n in needles if n}
    for base in roots:
        if not base.is_dir():
            continue
        for pattern in ("*.out", "*.err", "*.log"):
            for f in base.glob(pattern):
                if not needles or any(n in f.name for n in needles):
                    files.append(f)
    return sorted(set(files), key=lambda p: p.stat().st_mtime)


def detect_oom(run: Run) -> bool:
    """Look at the Slurm .out logs next to the run for an OOM kill."""
    for out in reversed(candidate_logs(run)):
        try:
            text = out.read_text(errors="ignore").lower()
        except OSError:
            continue
        if any(k in text for k in OOM_KEYWORDS) or OOM_EXIT_RE.search(text):
            return True
    return False


# ----------------------------------------------------------------------
# Timing and CPU samples from the job logs (optional, best effort)
# ----------------------------------------------------------------------

_SPY_RE = re.compile(r"Samples:\s*(?P<samples>[0-9]+)\s*Errors:")
_TIMING_RES = {
    "job_start": re.compile(r"Job Started:?\s*(?P<v>[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9:.]+(?:\s*[+-][0-9:]+)?)"),
    "job_end": re.compile(r"Job Finished:?\s*(?P<v>[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9:.]+(?:\s*[+-][0-9:]+)?)"),
    "program_start": re.compile(r"PROGRAM START AT\s*(?P<v>[0-9-]+ [0-9:.]+)"),
    "program_end": re.compile(r"PROGRAM END AT\s*(?P<v>[0-9-]+ [0-9:.]+)"),
    "retrieval_s": re.compile(r"Total Retrieval finish in\s*(?P<v>[0-9.eE+-]+)\s*seconds"),
    "sampling_s": re.compile(r"Sampling time\s*(?P<v>[0-9.eE+-]+)\s*s\b"),
}


def _parse_stamp(text: str) -> datetime | None:
    """Parse a log timestamp, always returning a naive local wall clock.

    `date -Is` prints an offset (``...+02:00``) while TauREx's PROGRAM START
    lines are local and naive; dropping the offset keeps them comparable.
    """
    text = text.strip()
    for candidate in (text, text.replace(" ", "T", 1)):
        try:
            parsed = datetime.fromisoformat(candidate)
            return parsed.replace(tzinfo=None)
        except ValueError:
            continue
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def read_timing(run: Run) -> dict:
    """Wall clock, TauREx runtime and py-spy samples, when the logs have them.

    The fields are searched newest log first, and each field is taken from the
    first log that contains it, so a run's numbers stay consistent.
    """
    logs = candidate_logs(run)
    if not logs:
        return {}

    found: dict = {}
    for log in reversed(logs):
        try:
            text = log.read_text(errors="ignore")
        except OSError:
            continue
        for key, pattern in _TIMING_RES.items():
            if key in found:
                continue
            match = pattern.search(text)
            if match:
                found[key] = match.group("v")
        if "spy_samples" not in found:
            match = _SPY_RE.search(text)
            if match:
                found["spy_samples"] = int(match.group("samples"))
        if len(found) >= len(_TIMING_RES) + 1:
            break

    timing: dict = {}
    for key in ("job_start", "job_end", "program_start", "program_end"):
        if key in found:
            timing[key] = _parse_stamp(found[key])
    for key in ("retrieval_s", "sampling_s"):
        if key in found:
            timing[key] = float(found[key])
    if "spy_samples" in found:
        timing["spy_samples"] = found["spy_samples"]

    start = timing.get("job_start")
    end = timing.get("job_end") or timing.get("program_end")
    if start and end:
        timing["wall_s"] = (end - start).total_seconds()
    prog_start, prog_end = timing.get("program_start"), timing.get("program_end")
    if prog_start and prog_end:
        timing["taurex_s"] = (prog_end - prog_start).total_seconds()
    if start and prog_start:
        timing["startup_s"] = (prog_start - start).total_seconds()
    return timing


# ----------------------------------------------------------------------
# sacct fallback: peak memory without a monitor
# ----------------------------------------------------------------------

SACCT_FIELDS = {"MaxRSS": "peak_rss_kb", "AveRSS": "average_rss_kb",
                "MaxVMSize": "max_vmsize_kb"}


def parse_sacct_size(text: str) -> float | None:
    """SLURM size string ('1234K', '1.5G', '1234') -> KiB.

    A bare number is KiB: that is the unit sacct reports RSS in.
    """
    text = (text or "").strip()
    if not text or text == ".":
        return None
    match = re.match(r"^([0-9.]+)\s*([KMGTkmgt]?)B?$", text)
    if match is None:
        return None
    factors = {"": 1.0, "K": 1.0, "M": 1024.0, "G": 1024.0 ** 2, "T": 1024.0 ** 3}
    return float(match.group(1)) * factors[match.group(2).upper()]


def looks_like_sacct(path: Path) -> bool:
    if "sacct" in path.name.lower():
        return True
    try:
        with path.open(errors="ignore") as handle:
            head = handle.read(4096)
    except OSError:
        return False
    return "MaxRSS" in head and ("JobID" in head or "MaxVMSize" in head)


def parse_sacct(path: Path, job_id: str | None = None) -> dict | None:
    """Read `sacct -j ID -P --format=JobID,Elapsed,MaxRSS,MaxVMSize,AveRSS`."""
    lines = [line for line in path.read_text(errors="ignore").splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    separator = "|" if "|" in lines[0] else None
    header = [name.strip() for name in (lines[0].split(separator) if separator
                                        else lines[0].split())]
    rows = []
    for line in lines[1:]:
        if set(line.strip()) <= set("-|"):
            continue
        values = [v.strip() for v in (line.split(separator) if separator else line.split())]
        if len(values) < len(header):
            continue
        rows.append(dict(zip(header, values)))

    stats: dict = {"source": str(path)}
    for row in rows:
        if job_id and row.get("JobID", "").split(".")[0] != job_id:
            continue
        for name, key in SACCT_FIELDS.items():
            value = parse_sacct_size(row.get(name, ""))
            if value is not None:
                stats[key] = max(stats.get(key, 0.0), value)
        if "Elapsed" in row and row["Elapsed"] not in (".", ""):
            stats.setdefault("elapsed_s", _parse_elapsed(row["Elapsed"]))
    if not any(k in stats for k in SACCT_FIELDS.values()):
        return None
    return stats


def _parse_elapsed(text: str) -> float | None:
    """'HH:MM:SS' or 'D-HH:MM:SS' -> seconds."""
    days = 0.0
    if "-" in text:
        day_part, _, text = text.partition("-")
        days = float(day_part)
    fields = [float(x) for x in text.split(":")] if text else []
    while len(fields) < 3:
        fields.insert(0, 0.0)
    return days * 86400.0 + fields[0] * 3600.0 + fields[1] * 60.0 + fields[2]


# ----------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------

def style(ax, title: str, xlabel: str | None = None, ylabel: str | None = None):
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def reference_line(ax, y, text, color, dashes):
    ax.axhline(y, color=color, lw=1.2, ls=(0, dashes))
    ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                textcoords="offset points", ha="right", fontsize=8.5, color=color)


def save_fig(fig, base: Path):
    fig.savefig(f"{base}.png", dpi=150)
    plt.close(fig)
    print(f"Saved {base}.png")


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def plot_overview(run: Run, base: Path, limit_gb: float, project_ranks: int,
                  title: str | None = None):
    """Node memory and per-rank memory, one column per node (colleague's layout)."""
    nodes = set()
    if run.node is not None:
        nodes |= set(run.node["node"].unique())
    if run.proc is not None:
        nodes |= set(run.proc["node"].unique())
    nodes = sorted(nodes)
    ncols = len(nodes)
    rows = []
    if run.node is not None:
        rows.append("node")
    if run.proc is not None:
        rows.append("ranks")
    if not rows:
        return

    unit, div = time_units(run)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(6.5 * ncols, 4.0 * len(rows)),
                             sharex=True, sharey="row", squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")

    top_node, top_rank = limit_gb, 0.0

    for j, node in enumerate(nodes):
        # --- node panel -------------------------------------------------
        if "node" in rows:
            ax = axes[rows.index("node"), j]
            sub = run.node[run.node["node"] == node]
            if sub.empty:
                style(ax, f"{node} — no node samples")
            else:
                t = minutes_since(run, sub["_t"]) / div
                used = sub["mem_used_kb"].to_numpy(dtype=float) / KB_PER_GB
                physical = sub["mem_total_kb"].iloc[0] / KB_PER_GB
                top_node = max(top_node, physical, used.max())
                ax.plot(t, used, color=BLUE, lw=2)
                if "cgroup_mem_kb" in sub.columns and sub["cgroup_mem_kb"].notna().any():
                    cg = sub["cgroup_mem_kb"].to_numpy(dtype=float) / KB_PER_GB
                    ax.plot(t, cg, color=AQUA, lw=1.4, ls=":", label="Slurm cgroup")
                reference_line(ax, physical, f"physical memory: {physical:.0f} GB", MUTED, (1, 3))
                reference_line(ax, limit_gb, f"allocated by Slurm (--mem): {limit_gb:.0f} GB", INK2, (6, 3))
                if run.killed:
                    ax.scatter(t[-1], used[-1], marker="X", s=120, color=OOM_RED, zorder=5)
                if "cgroup_mem_kb" in sub.columns and sub["cgroup_mem_kb"].notna().any():
                    ax.legend(fontsize=8, frameon=False, loc="upper left", labelcolor=INK2)
                style(ax, f"{node} — memory used on the node",
                      ylabel="GB" if j == 0 else None)

        # --- per-rank panel ---------------------------------------------
        if "ranks" in rows:
            ax = axes[rows.index("ranks"), j]
            sub = run.proc[run.proc["node"] == node]
            if sub.empty:
                style(ax, "Memory used per rank (no samples)")
            else:
                try:
                    stats = rank_stats(run).xs(node, level="node")
                except KeyError:
                    stats = None
                if stats is None or stats.empty:
                    style(ax, "Memory used per rank (no samples)")
                else:
                    t = minutes_since(run, stats.index) / div
                    mean = gb(run, stats["mean"])
                    lo = gb(run, stats["min"])
                    hi = gb(run, stats["max"])
                    ax.fill_between(t, lo, hi, color=BAND, lw=0)
                    ax.plot(t, hi, color=ORANGE, lw=2, ls="--", label="largest rank")
                    ax.plot(t, mean, color=BLUE, lw=2, label="average")
                    ax.plot(t, lo, color=AQUA, lw=2, ls="-.", label="smallest rank")
                    ax.legend(fontsize=9, frameon=False, loc="upper left", ncol=3, labelcolor=INK2)
                    top_rank = max(top_rank, hi.max())
                    style(ax, f"Memory used per rank  ({int(stats['count'].max())} '{run.proc['command'].iloc[0]}' processes)",
                          ylabel="GB per rank" if j == 0 else None)

        axes[len(rows) - 1, j].set_xlabel(f"time since start [{unit}]", color=INK2, fontsize=10)

    if "node" in rows:
        axes[rows.index("node"), 0].set_ylim(0, top_node * 1.15)
    if "ranks" in rows:
        axes[rows.index("ranks"), 0].set_ylim(0, (top_rank * 1.3) if top_rank > 0 else 1)
    axes[0, 0].set_xlim(left=0)

    # the run label stays on the figure even when --title gives a custom title
    caption = f"{title} — {run.label}" if title else f"Memory — {run.label}"
    fig.suptitle(caption, x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, base)


def plot_series(run: Run, base: Path, per_node: bool = False):
    """Memory over time: the total of the run, or one line per node."""
    if per_node and run.proc is None:
        print("Skipping per-node plot: no per-process log")
        return
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#fcfcfb")
    if per_node:
        table = per_node_time_sum(run).ffill().bfill()
        for node in table.columns:
            ax.plot(minutes_since(run, table.index), gb(run, table[node]),
                    linewidth=1.2, label=node)
        ax.legend(fontsize=9, ncol=2, frameon=False, labelcolor=INK2)
        title = f"Memory usage per node — {run.label}"
        ylabel = f"{mem_label(run.mem)} (GB)"
    else:
        values, minutes, kind = run_total(run)
        if values is None:
            plt.close(fig)
            return
        ax.plot(minutes, values, linewidth=1.6, color=BLUE)
        if run.killed:
            ax.scatter(minutes[-1], values[-1], marker="X", s=140, color=OOM_RED,
                       zorder=5, label="OOM KILLED")
            ax.legend(frameon=False, labelcolor=INK2)
        what = "all ranks" if kind == "ranks" else "whole node (no per-process log)"
        title = f"Total memory usage over time — {run.label}  ({what})"
        ylabel = f"Total {mem_label(run.mem)} (GB)"
    style(ax, title, xlabel="Time (minutes)", ylabel=ylabel)
    fig.tight_layout()
    save_fig(fig, base)


def plot_top(run: Run, n: int, base: Path):
    """Top-N processes by peak memory."""
    if run.proc is None:
        print("Skipping top-N plot: no per-process log")
        return
    df = run.proc
    label = df["pid"].astype(str) + "_" + df["command"].astype(str)
    df = df.assign(_label=label)
    top_labels = df.groupby("_label", observed=True)[run.mem].max().nlargest(n).index
    sub = df[df["_label"].isin(top_labels)]
    table = sub.groupby(["_t", "_label"], observed=True)[run.mem].max().unstack("_label").sort_index()
    minutes = minutes_since(run, table.index)

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#fcfcfb")
    for col in table.columns:
        ax.plot(minutes, gb(run, table[col]), linewidth=0.9, label=col)
    style(ax, f"Top {n} processes by peak {mem_label(run.mem)} — {run.label}",
          xlabel="Time (minutes)", ylabel=f"{mem_label(run.mem)} (GB)")
    ax.legend(fontsize=7, ncol=3, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    save_fig(fig, base)


def plot_compare(runs: list[Run], base: Path, title: str | None = None,
                 colour_map=None):
    """Overlay the total memory of several runs.

    A run without samples (for example one read from an sacct dump) is drawn as
    its measured peak, so it still appears in the comparison.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#fcfcfb")
    summary = []

    for index, run in enumerate(runs):
        color = (colour_map.get(run.label, CYCLE[index % len(CYCLE)])
                 if colour_map else CYCLE[index % len(CYCLE)])
        values, minutes, kind = run_total(run)
        peak = None if values is None else float(np.max(values))
        if peak is None:
            # no samples: the measured peak is all there is to draw
            peak = run_peak_gb(run)
            if peak is None:
                continue
            ax.axhline(peak, color=color, ls=":", lw=1.6)
            ax.annotate(f"{run.label} peak (sacct): {peak:.2f} GB", (0.01, peak),
                        xycoords=("axes fraction", "data"), xytext=(4, 4),
                        textcoords="offset points", fontsize=9, color=color)
        else:
            ax.plot(minutes, values, linewidth=1.4, color=color, label=run.label)
            if run.killed:
                ax.scatter(minutes[-1], values[-1], marker="X", s=140, color=OOM_RED, zorder=5)
        summary.append((run, peak, kind))

    ax.set_xlabel("Time (minutes)", color=INK2, fontsize=10)
    ax.set_ylabel("Total memory (GB)", color=INK2, fontsize=10)
    if any(r.killed for r in runs):
        ax.scatter([], [], marker="X", s=140, color=OOM_RED, label="✕ = OOM KILLED")
    # --title is added to the names of the runs, it does not replace them
    caption = "Memory comparison: " + ", ".join(r.label for r in runs)
    style(ax, f"{title} — {caption}" if title else caption)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, labelcolor=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    save_fig(fig, base)

    print("\n--- Comparison summary (peak of the total) ---")
    peaks = {}
    for run, peak, kind in summary:
        peaks[run.label] = peak
        print(f"{run.label:>24s}  peak: {peak:8.2f} GB"
              f"  ({kind}{', OOM killed' if run.killed else ''})")
    if len(summary) >= 2:
        first = summary[0][0].label
        for run, peak, _kind in summary[1:]:
            diff = peak - peaks[first]
            if peaks[first] > 0:
                print(f"{'Δ ' + run.label + ' - ' + first:>24s}  {diff:+8.2f} GB"
                      f"  ({diff / peaks[first] * 100:+.1f}%)")


def run_output(run: Run, input_dir: Path | None = None) -> Path | None:
    """The file after ``-o``/``--output`` in the command recorded for the run."""
    parts = shlex.split(run.meta.get("command", ""))
    name = None
    for index, part in enumerate(parts):
        if part in ("-o", "--output") and index + 1 < len(parts):
            name = parts[index + 1]
        elif part.startswith("--output="):
            name = part.split("=", 1)[1]
    if not name:
        return None
    want = Path(name).expanduser()
    base = Path(run.source).expanduser()
    base = base if base.is_dir() else base.parent
    # the output is looked up next to the logs, one directory up and in input_dir
    roots = [base, base.parent, Path.cwd()]
    if input_dir is not None:
        roots.insert(0, Path(input_dir).expanduser())
    for root in roots:
        if (root / want).is_file():
            return root / want
    return None


# A retrieval is read with the same figures `taurex-plot` draws, but the plotter
# writes one figure per output and cannot overlay them; the arrays are read from
# the outputs instead and every run is one curve on the same axes.
MODEL_AXES = {
    "TransmissionModel": r"$(R_p/R_*)^2$",
    "EmissionModel": r"$F_p/F_*$",
    "DirectImageModel": r"$F_p$",
}
LINE_STYLES = ("-", "--", "-.", ":")
# the dark half of the Paired colormap, which is what `taurex-plot` colours with
PAIRED = plt.get_cmap("Paired")
RUN_COLOURS = tuple(PAIRED(index) for index in (1, 5, 3, 7, 9, 11))
# the order `taurex-plot` lists them in, the largest contributor first
SOURCE_ORDER = ("Absorption", "Rayleigh", "CIA", "Mie")


def _texts(dataset) -> list[str]:
    """The strings of a dataset of bytes or str, in a flat list."""
    return [value.decode() if isinstance(value, bytes) else str(value)
            for value in np.asarray(dataset[()]).reshape(-1)]


def read_result(path: Path) -> dict | None:
    """The arrays one finished retrieval is compared on, or None if it has none.

    A ``--light`` run writes ``ModelParameters`` and nothing else, so it has no
    ``Output`` group: there is no retrieval to draw and the caller says so.
    """
    import h5py

    with h5py.File(path, "r") as handle:
        if "Output" not in handle:
            return None
        solution = handle["Output/Solutions/solution0"]
        profiles, spectra = solution["Profiles"], solution["Spectra"]
        chemistry = handle["ModelParameters/Chemistry"]
        optimizer = handle["Optimizer"] if "Optimizer" in handle else {}

        result = {
            "model": _texts(handle["ModelParameters/model_type"])[0],
            "wlgrid": spectra["binned_wlgrid"][()],
            "spectrum": spectra["binned_spectrum"][()],
            "spectrum_std": (spectra["binned_std"][()]
                             if "binned_std" in spectra else None),
            # each source is the spectrum with that source alone, so they add up
            # to nothing: they are drawn one line each, never summed
            "sources": {name: source["binned_spectrum"][()]
                        for name, source in spectra["Contributions"].items()
                        if "binned_spectrum" in source},
            "pressure": profiles["pressure_profile"][()] / 1e5,
            "temperature": profiles["temp_profile"][()],
            "temperature_std": profiles["temp_profile_std"][()],
            "gases": dict(zip(_texts(chemistry["active_gases"]),
                              profiles["active_mix_profile"][()])),
            "gases_std": (dict(zip(_texts(chemistry["active_gases"]),
                                   profiles["active_mix_profile_std"][()]))
                          if "active_mix_profile_std" in profiles else {}),
            "names": (_texts(optimizer["fit_parameter_names"])
                      if "fit_parameter_names" in optimizer else []),
            "latex": (_texts(optimizer["fit_parameter_latex"])
                      if "fit_parameter_latex" in optimizer else []),
        }
        if "Observed" in handle:
            result["observed"] = {key: handle["Observed"][key][()]
                                  for key in ("wlgrid", "spectrum", "errorbars")}
        # the posterior the retrieval sampled, one row per draw
        if "tracedata" in solution and "weights" in solution:
            result["tracedata"] = solution["tracedata"][()]
            result["weights"] = solution["weights"][()]
    return result


def run_input(run: Run, input_dir: Path | None = None) -> Path | None:
    """The input parfile after ``-i``/``--input`` in the command of the run."""
    parts = shlex.split(run.meta.get("command", ""))
    name = None
    for index, part in enumerate(parts):
        if part in ("-i", "--input") and index + 1 < len(parts):
            name = parts[index + 1]
        elif part.startswith("--input="):
            name = part.split("=", 1)[1]
    if not name:
        return None
    want = Path(name).expanduser()
    base = Path(run.source).expanduser()
    base = base if base.is_dir() else base.parent
    roots = [base, base.parent, Path.cwd()]
    if input_dir is not None:
        roots.insert(0, Path(input_dir).expanduser())
    for root in roots:
        if (root / want).is_file():
            return root / want
    return None


def _runs(results: dict[str, dict], colour_map=None):
    """The run labels and the colour of each, in the order the runs are given."""
    labels = list(results)
    colours = []
    for index, label in enumerate(labels):
        if colour_map and label in colour_map:
            colours.append(colour_map[label])
        else:
            colours.append(RUN_COLOURS[index % len(RUN_COLOURS)])
    return labels, colours


def _run_title(fig, what: str, labels, size: float = 13.0) -> None:
    """Name the runs on the figure itself, so a saved PNG says what it compares.

    The legends of these figures already carry the labels next to the colours;
    the title repeats them, so the labels are on every figure and not only in
    the names of the files.
    """
    fig.suptitle(f"{what} — {', '.join(labels)}", fontsize=size, color=INK)


def _run_legend(ax, labels, colours, **kwargs):
    """One entry per run, in the colour of its curve."""
    handles = [Line2D([], [], color=colour, label=label)
               for colour, label in zip(colours, labels)]
    ax.legend(handles=handles, prop={"size": 11}, **kwargs)


def _species_handles(names, colours):
    """One entry per species or opacity source, in its colour."""
    return [Line2D([], [], color=colour, label=name)
            for colour, name in zip(colours, names)]


def _run_style_handles(labels):
    """One entry per run, drawn in the line style of its curves."""
    return [Line2D([], [], color="0.35", ls=LINE_STYLES[index % len(LINE_STYLES)],
                   label=label) for index, label in enumerate(labels)]


def _style_legend(ax, labels, **kwargs):
    """The runs, told apart by line style, in a small legend of their own.

    It is added as an extra artist, so the legend of the colours (drawn after
    this one) does not replace it: `ax.legend` keeps only the last legend.
    """
    ax.add_artist(ax.legend(handles=_run_style_handles(labels), prop={"size": 9},
                            frameon=True, facecolor="white", edgecolor="none",
                            framealpha=0.9, **kwargs))


def _observed(ax, observed):
    """The measured spectrum, drawn the way `taurex-plot` draws it."""
    ax.errorbar(observed["wlgrid"], observed["spectrum"], observed["errorbars"],
                lw=1, color="black", alpha=0.4, ls="none", zorder=0, label="Observed")
    ax.scatter(observed["wlgrid"], observed["spectrum"], marker="d", s=10, zorder=1,
               edgecolors="grey", c="black")


def _wavelength_axis(ax, wlgrid):
    """The x axis of a spectrum: the observed range, logarithmic when wide."""
    ax.set_xlim(wlgrid.min() - 0.05 * wlgrid.min(), wlgrid.max() + 0.05 * wlgrid.max())
    if wlgrid.max() - wlgrid.min() > 5:
        ax.set_xscale("log")
    ax.set_xlabel(r"Wavelength ($\mu$m)")


def plot_spectrum(results: dict[str, dict], base: Path, colour_map=None):
    """The observation once, and the model spectrum of every run on top of it."""
    first = next(iter(results.values()))
    labels, colours = _runs(results, colour_map)
    fig, ax = plt.subplots(figsize=(10.6, 7.0))

    if first.get("observed"):
        _observed(ax, first["observed"])
    for label, colour in zip(labels, colours):
        model = results[label]
        width = model["wlgrid"]
        good = model["spectrum"] > 0
        ax.plot(width[good], model["spectrum"][good], color=colour, label=label)
        # the fitted spectrum carries its own error, as in `taurex-plot`: one and
        # two sigma, drawn behind the curve
        if model.get("spectrum_std") is not None:
            error = model["spectrum_std"]
            ax.fill_between(width[good], model["spectrum"][good] - error[good],
                            model["spectrum"][good] + error[good], alpha=0.2,
                            zorder=-2, color=colour, edgecolor="none")
            ax.fill_between(width[good], model["spectrum"][good] - 2 * error[good],
                            model["spectrum"][good] + 2 * error[good], alpha=0.1,
                            zorder=-3, color=colour, edgecolor="none")

    _wavelength_axis(ax, first["wlgrid"])
    ax.set_ylabel(MODEL_AXES.get(first["model"], ""))
    ax.legend(loc="best", ncol=2, frameon=False, prop={"size": 11})
    _run_title(fig, "Spectrum", labels)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, base)


def plot_contributions(results: dict[str, dict], base: Path):
    """Every opacity source once per run: colour is the source, style the run."""
    first = next(iter(results.values()))
    labels, _ = _runs(results)
    fig, ax = plt.subplots(figsize=(10.6, 7.0))
    sources = sorted(dict.fromkeys(name for label in labels
                                   for name in results[label]["sources"]),
                     key=lambda name: (SOURCE_ORDER.index(name)
                                       if name in SOURCE_ORDER else len(SOURCE_ORDER),
                                       name))
    colours = [CYCLE[index % len(CYCLE)] for index in range(len(sources))]
    for run_index, label in enumerate(labels):
        model = results[label]
        for index, name in enumerate(sources):
            source = model["sources"].get(name)
            if source is None:
                continue
            good = source > 0
            ax.plot(model["wlgrid"][good], source[good], color=colours[index],
                    ls=LINE_STYLES[run_index % len(LINE_STYLES)])

    _wavelength_axis(ax, first["wlgrid"])
    ax.set_ylabel(MODEL_AXES.get(first["model"], ""))
    _style_legend(ax, labels, loc="upper right")
    # `taurex-plot` keeps this legend below the axes, where it does not cover
    # the curves; the axes are shrunk to make room for it
    ax.legend(handles=_species_handles(sources, colours),
              loc="upper center", bbox_to_anchor=(0.5, -0.08), fancybox=True,
              shadow=True, ncol=len(sources), prop={"size": 11})
    _run_title(fig, "Opacity contributions", labels)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    save_fig(fig, base)


def plot_tp_profile(results: dict[str, dict], base: Path, colour_map=None):
    """Temperature against pressure, one line and one ±1σ band per run."""
    labels, colours = _runs(results, colour_map)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for label, colour in zip(labels, colours):
        model = results[label]
        pressure = model["pressure"]
        ax.plot(model["temperature"], pressure, color=colour, label=label)
        # `taurex-plot` fills the ±1σ band at 0.5 for one run; the same opacity
        # spread over the runs that are compared
        ax.fill_betweenx(pressure, model["temperature"] - model["temperature_std"],
                         model["temperature"] + model["temperature_std"],
                         color=colour, alpha=0.5 / len(labels), edgecolor="none")
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Pressure (bar)")
    legend = ax.legend(loc="upper left", prop={"size": 11})
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("white")
    legend.get_frame().set_alpha(0.8)
    _run_title(fig, "Temperature–pressure profile", labels, size=9.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_fig(fig, base)


def plot_mixratios(results: dict[str, dict], base: Path):
    """Every active gas once per run: colour is the gas, style the run."""
    first = next(iter(results.values()))
    labels, _ = _runs(results)
    fig, ax = plt.subplots(figsize=(7, 7 / 1.618))
    gases = list(first["gases"])
    colours = [CYCLE[index % len(CYCLE)] for index in range(len(gases))]
    for run_index, label in enumerate(labels):
        model = results[label]
        pressure = model["pressure"]
        for index, gas in enumerate(gases):
            profile = model["gases"].get(gas)
            if profile is None:
                continue
            good = profile > 0
            ax.plot(profile[good], pressure[good], color=colours[index],
                    ls=LINE_STYLES[run_index % len(LINE_STYLES)])
            spread = model.get("gases_std", {}).get(gas)
            if spread is not None:
                ax.fill_betweenx(pressure[good], profile[good] - spread[good],
                                 profile[good] + spread[good], color=colours[index],
                                 alpha=0.1, edgecolor="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xlim(1e-12, 3)
    ax.set_xlabel("Mixing ratio")
    ax.set_ylabel("Pressure (bar)")
    # the gases sit outside the axes (their names are short), the runs inside,
    # because their labels are long; no tight_layout, the legend is an axes child
    # and would squeeze the axes to make room for itself
    _style_legend(ax, labels, loc="lower left")
    ax.legend(handles=_species_handles(gases, colours), loc="center left",
              bbox_to_anchor=(1.02, 0.5), ncol=1, frameon=False, prop={"size": 11})
    _run_title(fig, "Mixing ratios", labels, size=10.0)
    fig.subplots_adjust(left=0.12, right=0.72, top=0.92, bottom=0.16)
    save_fig(fig, base)


def _weighted_range(samples, weights, limits=(0.001, 0.999)):
    """The range that holds the posterior, so the bins are not wasted on its tails.

    A converged retrieval is far narrower than the widest sample it drew; binning
    from the minimum to the maximum would put the whole posterior in one bin.
    """
    order = np.argsort(samples)
    ordered, mass = samples[order], weights[order]
    cumulative = np.cumsum(mass) / np.sum(mass)
    low, high = np.interp(limits, cumulative, ordered)
    if not high > low:                      # all the weight on one value
        low, high = ordered.min(), ordered.max()
    if not high > low:
        low, high = low - 0.5, high + 0.5
    return float(low), float(high)


def _weighted_quantile(samples, quantiles, weights=None):
    """Quantiles of weighted samples, as ``corner.quantile`` computes them."""
    values = np.asarray(samples, dtype=float)
    quantiles = np.atleast_1d(quantiles)
    if np.any((quantiles < 0.0) | (quantiles > 1.0)):
        raise ValueError("quantiles must be between 0 and 1")
    if weights is None:
        return np.percentile(values, 100.0 * quantiles)
    mass = np.asarray(weights, dtype=float)
    if mass.shape != values.shape:
        raise ValueError("weights must match the number of samples")
    order = np.argsort(values)
    ordered, mass = values[order], mass[order]
    total = mass.sum()
    if not total > 0:
        return np.percentile(values, 100.0 * quantiles)
    cumulative = np.cumsum(mass) / total
    return np.interp(quantiles,
                     np.concatenate(([0.0], cumulative)),
                     np.concatenate(([ordered[0]], ordered)))


def _smooth_1d(values, sigma):
    """Gaussian smoothing with a small numpy kernel (no scipy needed).

    The ends are padded by repeating the edge bins, so a posterior peak that
    piles up against a boundary is not suppressed by zero padding.
    """
    if sigma is None or sigma <= 0:
        return np.asarray(values, dtype=float)
    values = np.asarray(values, dtype=float)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="same")
    return smoothed[radius:radius + values.size]


def _smooth_2d(histogram, sigma):
    """Separable Gaussian smoothing of a 2-D histogram."""
    if sigma is None or sigma <= 0:
        return histogram
    along_y = np.apply_along_axis(lambda column: _smooth_1d(column, sigma), 0, histogram)
    return np.apply_along_axis(lambda row: _smooth_1d(row, sigma), 1, along_y)


# the sigma contour levels of `taurex.plot.corner`
CORNER_LEVELS = 1.0 - np.exp(-0.5 * np.arange(0.5, 2.1, 0.5) ** 2)


def _resolve_parameter(name: str, names) -> str:
    """The fitted parameter called `name`, also accepting a unique substring."""
    if name in names:
        return name
    exact = [candidate for candidate in names if candidate.lower() == name.lower()]
    if exact:
        return exact[0]
    partial = [candidate for candidate in names if name.lower() in candidate.lower()]
    if len(partial) == 1:
        return partial[0]
    raise ValueError(f"unknown fitted parameter '{name}'; available: {', '.join(names)}")


def _corner_2d(ax, x, y, x_range, y_range, weights, color, bins, sigma,
               fill=True, fill_alpha=None):
    """One lower-triangle corner panel: histogram, contours and density fill."""
    histogram, x_edges, y_edges = np.histogram2d(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), bins=bins,
        range=[x_range, y_range], weights=weights)
    histogram = _smooth_2d(histogram, sigma)
    flat = np.sort(histogram.ravel())[::-1]
    if not flat[0] > 0:
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        return
    cumulative = np.cumsum(flat) / flat.sum()
    levels = np.empty(len(CORNER_LEVELS))
    for index, level in enumerate(CORNER_LEVELS):
        below = flat[cumulative <= level]
        levels[index] = below[-1] if below.size else flat[0]
    levels.sort()
    same = np.diff(levels) == 0
    while np.any(same):
        levels[np.where(same)[0][0]] *= 1.0 - 1e-4
        levels.sort()
        same = np.diff(levels) == 0

    x_centres = 0.5 * (x_edges[1:] + x_edges[:-1])
    y_centres = 0.5 * (y_edges[1:] + y_edges[:-1])
    height, width = histogram.shape
    padded = histogram.min() + np.zeros((height + 4, width + 4))
    padded[2:-2, 2:-2] = histogram
    padded[2:-2, 1] = histogram[:, 0]
    padded[2:-2, -2] = histogram[:, -1]
    padded[1, 2:-2] = histogram[0]
    padded[-2, 2:-2] = histogram[-1]
    padded[1, 1] = histogram[0, 0]
    padded[1, -2] = histogram[0, -1]
    padded[-2, 1] = histogram[-1, 0]
    padded[-2, -2] = histogram[-1, -1]
    x_steps = np.diff(x_centres[:2])
    y_steps = np.diff(y_centres[:2])
    x_padded = np.concatenate([x_centres[0] + np.array([-2, -1]) * x_steps,
                               x_centres,
                               x_centres[-1] + np.array([1, 2]) * x_steps])
    y_padded = np.concatenate([y_centres[0] + np.array([-2, -1]) * y_steps,
                               y_centres,
                               y_centres[-1] + np.array([1, 2]) * y_steps])
    if fill:
        base = to_rgba(color)
        if fill_alpha is None:
            alphas = np.linspace(0.0, 0.55, len(levels) + 1)
        else:
            alphas = np.concatenate(([0.0], np.full(len(levels), fill_alpha)))
        fills = [(base[0], base[1], base[2], alpha) for alpha in alphas]
        ax.contourf(x_padded, y_padded, padded.T,
                    [0.0, *levels, histogram.max() * (1.0 + 1e-4)],
                    colors=fills, antialiased=False)
    ax.contour(x_padded, y_padded, padded.T, levels, colors=[color], linewidths=1.0)
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)


def plot_corner(results: dict[str, dict], base: Path, params=None,
                bins: int = 60, sigma: float = 1.5, colour_map=None):
    """Triangular corner plot of the fitted parameters, as taurex-plot draws it.

    The diagonal shows the weighted 1-D posterior of each parameter with the
    16/50/84 percentiles; the lower triangle shows the weighted 2-D posterior.
    Several runs are overlaid in their comparison colours, and a single run uses
    the same filled-contour style of `taurex-plot`.
    """
    with_samples = {label: model for label, model in results.items()
                    if "tracedata" in model and model.get("names")}
    if not with_samples:
        print("  no corner plotted: the outputs carry no tracedata")
        return
    first = next(iter(with_samples.values()))
    all_names = first["names"]
    if params:
        chosen = [_resolve_parameter(name, all_names) for name in params]
    else:
        chosen = list(all_names)
    runs = []
    for label, model in with_samples.items():
        if not all(name in model["names"] for name in chosen):
            print(f"  {label}: skipping corner plot, it lacks some fitted parameters")
            continue
        columns = [model["names"].index(name) for name in chosen]
        runs.append((label, model["tracedata"][:, columns], model["weights"]))
    if not runs:
        print("  no corner plotted: no run has all the requested parameters")
        return
    latex = first.get("latex") or []
    if len(latex) == len(all_names):
        labels = [latex[all_names.index(name)] for name in chosen]
    else:
        labels = chosen
    ranges = []
    for index in range(len(chosen)):
        values = np.concatenate([samples[:, index] for _lbl, samples, _w in runs])
        mass = np.concatenate([weights for _lbl, _samples, weights in runs])
        low, high = _weighted_range(values, mass, limits=(0.001, 0.999))
        pad = 0.05 * (high - low)
        ranges.append((low - pad, high + pad))

    count = len(chosen)
    factor = 2.0
    side = 0.5 * factor
    top = 0.2 * factor
    gap = 0.05
    plot_size = factor * count + factor * (count - 1) * gap
    size = side + plot_size + top
    fig, axes = plt.subplots(count, count, figsize=(size, size), squeeze=False)
    top_fraction = (side + plot_size) / size - 0.015
    fig.subplots_adjust(left=side / size, bottom=side / size,
                        right=(side + plot_size) / size,
                        top=top_fraction, wspace=gap, hspace=gap)
    overlay = len(runs) > 1
    colours = []
    for index, (label, _samples, _weights) in enumerate(runs):
        if colour_map and label in colour_map:
            colours.append(colour_map[label])
        else:
            colours.append(RUN_COLOURS[index % len(RUN_COLOURS)])
    for row in range(count):
        for column in range(count):
            ax = axes[row][column]
            if column > row:
                ax.axis("off")
                continue
            if row == column:
                for (label, samples, weights), colour in zip(runs, colours):
                    ax.hist(samples[:, row], bins=bins, range=ranges[row],
                            weights=weights, density=True, histtype="step",
                            color=colour, lw=1.4)
                    q16, q50, q84 = _weighted_quantile(
                        samples[:, row], [0.16, 0.5, 0.84], weights=weights)
                    for quantile in (q16, q50, q84):
                        ax.axvline(quantile, ls="dashed", color=colour,
                                   lw=0.8, alpha=0.8)
                if not overlay:
                    q16, q50, q84 = _weighted_quantile(
                        runs[0][1][:, row], [0.16, 0.5, 0.84], weights=runs[0][2])
                    low_err, high_err = q50 - q16, q84 - q50
                    title = (f"{labels[row]} = "
                             rf"${{{q50:.2f}}}_{{-{low_err:.2f}}}^{{+{high_err:.2f}}}$")
                    ax.set_title(title, fontsize=11)
            else:
                for (label, samples, weights), colour in zip(runs, colours):
                    _corner_2d(ax, samples[:, column], samples[:, row],
                               ranges[column], ranges[row], weights, colour,
                               bins, sigma, fill=True,
                               fill_alpha=0.18 if overlay else None)
            ax.set_xlim(ranges[column])
            ax.set_ylim(ranges[row])
            if row == column:
                ymin, ymax = ax.get_ylim()
                ax.set_ylim(-0.1 * ymax, 1.1 * ymax)
                ax.set_yticks([])
            if row != count - 1:
                ax.set_xticklabels([])
            else:
                ax.tick_params(axis="x", labelrotation=45, labelsize=8)
                ax.set_xlabel(labels[column], fontsize=16, labelpad=8)
            if column != 0:
                ax.set_yticklabels([])
            else:
                ax.tick_params(axis="y", labelrotation=45, labelsize=8)
                ax.set_ylabel(labels[row], fontsize=16, labelpad=8)
            if row != column:
                ax.locator_params(nbins=4)
    if overlay:
        handles = [Line2D([], [], color=colour, label=label)
                   for (label, _samples, _w), colour in zip(runs, colours)]
        fig.legend(handles=handles, loc="upper right",
                   bbox_to_anchor=(0.98, 0.98), prop={"size": 14}, frameon=False)
    _run_title(fig, "Corner plot", [label for label, _s, _w in runs], size=15.0)
    save_fig(fig, base)


def _find_peak_regions(samples, weights, peaks, bins=80, sigma=2.0):
    """Find up to `peaks` separated peaks and the region belonging to each.

    Peaks are the largest local maxima of the smoothed, weighted 1-D posterior
    that are separated by at least 10% of its range. Adjacent peaks are split
    at the minimum density between them, so every sample belongs to at most one
    peak and the outer peaks run to the ends of the distribution.
    """
    values = np.asarray(samples, dtype=float)
    mass = np.asarray(weights, dtype=float)
    peaks = int(peaks)
    if peaks < 1:
        raise ValueError("peaks must be at least 1")
    low, high = _weighted_range(values, mass, limits=(0.001, 0.999))
    if not high > low:
        low, high = float(values.min()), float(values.max())
    if not high > low:
        return [float(np.average(values, weights=mass))], [], [np.arange(len(values))]
    density, edges = np.histogram(values, bins=bins, range=(low, high),
                                  weights=mass, density=True)
    density = _smooth_1d(density, sigma)
    centres = 0.5 * (edges[1:] + edges[:-1])
    maxima = []
    for index in range(len(density)):
        previous = density[index - 1] if index > 0 else -np.inf
        following = density[index + 1] if index + 1 < len(density) else -np.inf
        if density[index] > previous and density[index] >= following:
            maxima.append((density[index], centres[index]))
    maxima.sort(reverse=True)
    span = high - low
    chosen = []
    for height, centre in maxima:
        if all(abs(centre - other) > 0.1 * span for _h, other in chosen):
            chosen.append((height, centre))
        if len(chosen) == peaks:
            break
    if not chosen:
        median = float(_weighted_quantile(values, [0.5], weights=mass)[0])
        return [median], [], [np.arange(len(values))]
    chosen.sort(key=lambda item: item[1])
    positions = [float(centre) for _height, centre in chosen]
    boundaries = []
    for left, right in zip(positions[:-1], positions[1:]):
        mask = (centres >= left) & (centres <= right)
        between = np.where(mask)[0]
        if between.size:
            boundaries.append(float(centres[between[np.argmin(density[between])]]))
        else:
            boundaries.append(0.5 * (left + right))
    region_edges = [-np.inf] + boundaries + [np.inf]
    regions = []
    for start, stop in zip(region_edges[:-1], region_edges[1:]):
        regions.append(np.where((values >= start) & (values < stop))[0])
    return positions, boundaries, regions


def _draw_weighted_samples(indices, weights, count, rng):
    """Draw up to `count` weighted samples from `indices` without replacement."""
    if len(indices) == 0:
        return np.array([], dtype=int)
    probabilities = np.asarray(weights[indices], dtype=float)
    keep = probabilities > 0
    indices = np.asarray(indices)[keep]
    probabilities = probabilities[keep]
    if len(indices) == 0:
        return np.array([], dtype=int)
    size = min(int(count), len(indices))
    if size == len(indices):
        return rng.permutation(indices)
    return rng.choice(indices, size=size, replace=False,
                      p=probabilities / probabilities.sum())


def _prepare_mode_samples(results: dict[str, dict], param: str, count: int,
                          peaks: int, seed: int, bins: int):
    """Select equal numbers of posterior samples from the peaks of `param`."""
    with_samples = {label: model for label, model in results.items()
                    if "tracedata" in model and model.get("names")}
    if not with_samples:
        print("  no mode samples plotted: the outputs carry no tracedata")
        return None
    first = next(iter(with_samples.values()))
    try:
        param_name = _resolve_parameter(param, first["names"])
    except ValueError as error:
        print(f"  no mode samples plotted: {error}")
        return None
    peaks = int(peaks)
    if peaks < 1:
        raise ValueError("peaks must be at least 1")
    models = []
    for label, model in with_samples.items():
        if param_name not in model["names"]:
            print(f"  {label}: skipping mode samples, no '{param_name}'")
            continue
        models.append((label, model, model["names"].index(param_name)))
    if not models:
        return None
    print(f"  mode samples: {param_name}, {peaks} peak(s), "
          f"up to {count} samples per peak and run")
    rng = np.random.default_rng(seed)
    groups = {}
    analyses = {}
    for label, model, column in models:
        samples = model["tracedata"][:, column]
        weights = model["weights"]
        positions, boundaries, regions = _find_peak_regions(
            samples, weights, peaks, bins=bins)
        analyses[label] = (positions, boundaries, regions)
        if len(positions) < peaks:
            print(f"    {label}: warning: found {len(positions)} of {peaks} "
                  f"requested peaks")
        peak_text = ", ".join(f"{position:.3g}" for position in positions)
        boundary_text = (", ".join(f"{boundary:.3g}" for boundary in boundaries)
                         if boundaries else "none")
        mass_text = ", ".join(f"{weights[region].sum():.3f}" for region in regions)
        print(f"    {label}: peaks [{peak_text}], boundaries [{boundary_text}], "
              f"masses [{mass_text}]")
        selected = [_draw_weighted_samples(region, weights, count, rng)
                    for region in regions]
        selected += [np.array([], dtype=int) for _ in range(peaks - len(selected))]
        groups[label] = selected
    return first, param_name, models, groups, analyses


def plot_mode_samples(results: dict[str, dict], base: Path, param: str,
                      count: int = 50, peaks: int = 2, seed=0, bins: int = 80,
                      colour_map=None):
    """Plot equal samples from the peaks of `param` for every run.

    This is the parameter-vector view of the selected samples; the
    `--mode-samples` option draws the full model spectra instead.
    """
    prepared = _prepare_mode_samples(results, param, count, peaks, seed, bins)
    if prepared is None:
        return
    first, param_name, models, groups, analyses = prepared
    names = first["names"]
    latex = first.get("latex") or []
    columns = 4
    rows = int(np.ceil(len(names) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 3.2 * rows),
                             squeeze=False)
    labels = [label for label, _model, _column in models]
    colours = [colour_map.get(label, RUN_COLOURS[index % len(RUN_COLOURS)])
               if colour_map else RUN_COLOURS[index % len(RUN_COLOURS)]
               for index, label in enumerate(labels)]
    for index, name in enumerate(names):
        ax = axes[index // columns][index % columns]
        for run_index, (label, model, _column) in enumerate(models):
            if name not in model["names"]:
                continue
            value_column = model["names"].index(name)
            values = model["tracedata"][:, value_column]
            base_x = peaks * run_index
            for peak_index in range(peaks):
                chosen = groups[label][peak_index]
                if len(chosen) == 0:
                    continue
                y = values[chosen]
                jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(y))
                ax.scatter(base_x + peak_index + jitter, y, s=12, alpha=0.65,
                           color=colours[run_index], edgecolors="none")
            if name == param_name:
                positions, boundaries, _regions = analyses[label]
                for boundary in boundaries:
                    ax.plot([base_x - 0.35, base_x + peaks - 0.65],
                            [boundary, boundary], color=colours[run_index],
                            ls="--", lw=0.9, alpha=0.7)
        ax.set_title(latex[index] if index < len(latex) else name, fontsize=11)
        ax.set_xticks(range(peaks * len(models)))
        tick_labels = []
        for label in labels:
            tick_labels += [f"{label}\npeak {peak + 1}" for peak in range(peaks)]
        if index // columns == rows - 1:
            ax.set_xticklabels(tick_labels, fontsize=7)
        else:
            ax.set_xticklabels([])
        if index % columns == 0:
            ax.set_ylabel("value", fontsize=10)
        for run_index in range(1, len(models)):
            ax.axvline(peaks * run_index - 0.5, color=GRID, lw=0.8)

    free = [axes[index // columns][index % columns]
            for index in range(len(names), rows * columns)]
    for ax in free:
        ax.axis("off")
    handles = [Line2D([], [], color=colour, marker="o", ls="none", label=label)
               for label, colour in zip(labels, colours)]
    if free:
        target = free[0]
        target.axis("on")
        target.set_xticks([])
        target.set_yticks([])
        target.legend(handles=handles, loc="center left", frameon=False,
                      prop={"size": 11})
    else:
        fig.legend(handles=handles, loc="upper right", frameon=False, prop={"size": 11})
    _run_title(fig, f"Posterior samples by {param_name} peak", labels)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, base)


def _without_broken_mpi() -> None:
    """Make an unusable mpi4py look absent to TauREx.

    In a login shell mpi4py may be installed while its shared library is not
    on LD_LIBRARY_PATH.  ``import mpi4py`` then raises RuntimeError, but
    TauREx only catches ImportError and can leave a singleton half-initialised.
    Masking the module makes TauREx's optional-MPI branches treat it as
    unavailable, which is what this single-process analysis wants.
    """
    import sys

    try:
        from mpi4py import MPI  # noqa: F401
    except Exception:
        # mpi4py can import its top-level package while its compiled MPI
        # extension fails to load libmpi only when MPI itself is requested.
        sys.modules["mpi4py"] = None
        sys.modules["mpi4py.MPI"] = None


def _parfile_global(parfile: Path | None) -> dict[str, str]:
    """Read the `[Global]` key-value pairs of a TauREx parfile."""
    if parfile is None or not Path(parfile).is_file():
        return {}
    values = {}
    in_global = False
    for raw in Path(parfile).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_global = line[1:-1].strip().lower() == "global"
            continue
        if in_global and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _resolve_sample_inputs(parfile: Path | None, xsec_path=None, cia_path=None):
    """The cross-section and CIA directories for a run's model."""
    globals_ = _parfile_global(parfile)
    if parfile is not None:
        base = Path(parfile).expanduser().parent
    else:
        base = Path.cwd()

    def resolve(override, key):
        if override is not None:
            path = Path(override).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
        else:
            raw = globals_.get(key)
            if not raw:
                return None
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = base / path
        return path.resolve()

    return resolve(xsec_path, "xsec_path"), resolve(cia_path, "cia_path")


def _output_observation(output: Path):
    """The observation and its binner, rebuilt from the Output/Observed group."""
    _without_broken_mpi()
    import h5py
    from taurex.data.spectrum import ArraySpectrum
    from taurex.util import wnwidth_to_wlwidth

    with h5py.File(output, "r") as handle:
        if "Observed" not in handle:
            return None, None
        observed = handle["Observed"]
        if not all(key in observed for key in ("wlgrid", "spectrum", "errorbars")):
            return None, None
        wlgrid = observed["wlgrid"][()]
        spectrum = observed["spectrum"][()]
        errorbars = observed["errorbars"][()]
        data = np.column_stack([wlgrid, spectrum, errorbars])
        if "binwidths" in observed:
            binwidths = observed["binwidths"][()]
            if binwidths.shape == wlgrid.shape:
                data = np.column_stack(
                    [data, wnwidth_to_wlwidth(10000.0 / wlgrid, binwidths)])
    observation = ArraySpectrum(data)
    return observation, observation.create_binner()


def _sample_spectra(output: Path, fit_names, rows, xsec_path: Path, cia_path: Path,
                    observation, binner):
    """Compute the binned model spectrum of each parameter row with TauREx."""
    _without_broken_mpi()
    from taurex.cache import CIACache
    from taurex.cache import OpacityCache
    from taurex.util.hdf5 import taurex_hdf5_to_model

    OpacityCache().set_opacity_path(str(xsec_path))
    CIACache().set_cia_path(str(cia_path))
    model = taurex_hdf5_to_model(output)
    model.collect_fitting_parameters()
    model.build()
    fit_params = model.fittingParameters
    wngrid = observation.wavenumberGrid
    spectra = []
    for row in rows:
        for fit_name, value in zip(fit_names, row):
            if fit_name.startswith("log_"):
                base = fit_name[4:]
                physical = 10.0 ** float(value)
            else:
                base = fit_name
                physical = float(value)
            if base not in fit_params:
                raise KeyError(f"model has no fitting parameter '{base}'")
            fit_params[base][3](physical)
        result = model.model(wngrid=wngrid)
        spectra.append(np.asarray(binner.bindown(result[0], result[1])[1],
                                  dtype=float))
    return np.asarray(spectra)


def _sample_cache_path(cache_dir, label, param_name, peaks, count):
    """The .npz file holding cached sample spectra for one run and parameter."""
    name = f"sample_spectra_{safe(label)}_{safe(param_name)}_p{peaks}_n{count}.npz"
    return Path(cache_dir) / name


def _sample_cache_key(output, label, param_name, peaks, count, seed, bins,
                      xsec, cia):
    """Metadata that must match before a cached sample-spectra file is reused."""
    output = Path(output)
    try:
        stat = output.stat()
        size, mtime_ns = stat.st_size, stat.st_mtime_ns
    except OSError:
        size, mtime_ns = None, None
    return {
        "version": 1,
        "label": str(label),
        "param": str(param_name),
        "peaks": int(peaks),
        "count": int(count),
        "seed": int(seed),
        "bins": int(bins),
        "output": str(output.resolve()),
        "output_size": size,
        "output_mtime_ns": mtime_ns,
        "xsec_path": str(Path(xsec).resolve()),
        "cia_path": str(Path(cia).resolve()),
    }


def _load_sample_cache(path, expected, groups_label, peaks, n_wavelength):
    """Load cached per-peak sample spectra if the metadata and shapes match."""
    if path is None or not Path(path).is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"].item()))
            if meta != expected:
                return None
            spectra = []
            for index in range(peaks):
                key = f"peak_{index}"
                if key not in data:
                    return None
                array = np.asarray(data[key], dtype=float)
                if array.shape != (len(groups_label[index]), n_wavelength):
                    return None
                spectra.append(array)
            return spectra
    except Exception:
        return None


def _save_sample_cache(path, metadata, peak_spectra):
    """Store sample spectra atomically so a partial file is never reused."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": json.dumps(metadata)}
        for index, spectra in enumerate(peak_spectra):
            payload[f"peak_{index}"] = np.asarray(spectra, dtype=float)
        temp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temp, **payload)
        temp.replace(path)
    except OSError as error:
        print(f"    warning: could not store sample-spectra cache {path}: {error}")


def _peak_colours(colour, count):
    """Lightness variants of a run colour, one per peak of that run."""
    base = to_rgba(colour)[:3]
    shades = (0.0, 0.45, 0.25, 0.60, 0.15, 0.70)
    return [
        tuple(channel + (1.0 - channel) * shades[index % len(shades)]
              for channel in base)
        for index in range(count)
    ]


def plot_mode_spectra(results: dict[str, dict], outputs: dict[str, Path], base: Path,
                      param: str, count: int = 50, peaks: int = 2,
                      parfiles: dict[str, Path | None] | None = None,
                      xsec_path=None, cia_path=None, seed: int = 0,
                      bins: int = 80, colour_map=None, cache_dir=None):
    """Plot full model spectra of equal samples from the peaks of `param`."""
    _without_broken_mpi()
    prepared = _prepare_mode_samples(results, param, count, peaks, seed, bins)
    if prepared is None:
        return
    first, param_name, models, groups, analyses = prepared
    if colour_map:
        run_colours = {
            label: colour_map.get(label, RUN_COLOURS[index % len(RUN_COLOURS)])
            for index, (label, _model, _column) in enumerate(models)}
    else:
        run_colours = {
            label: RUN_COLOURS[index % len(RUN_COLOURS)]
            for index, (label, _model, _column) in enumerate(models)}
    panels = []
    for label, model, column in models:
        output = (outputs or {}).get(label)
        if output is None:
            print(f"  no sample spectra for {label}: its output file is unknown")
            continue
        output = Path(output).expanduser()
        parfile = (parfiles or {}).get(label)
        xsec, cia = _resolve_sample_inputs(parfile, xsec_path, cia_path)
        if xsec is None or cia is None:
            print(f"  no sample spectra for {label}: no xsec_path/cia_path in the "
                  "parfile; pass --xsec-path and --cia-path")
            continue
        if not xsec.is_dir():
            print(f"  no sample spectra for {label}: xsec_path {xsec} is not a directory")
            continue
        if not cia.is_dir():
            print(f"  no sample spectra for {label}: cia_path {cia} is not a directory")
            continue
        try:
            from taurex.util.hdf5 import taurex_hdf5_to_model  # noqa: F401
        except ImportError:
            print("  no sample spectra plotted: tauREx is not importable")
            return
        try:
            observation, binner = _output_observation(output)
            if observation is None:
                print(f"  no sample spectra for {label}: output has no Observed group")
                continue
            n_wavelength = observation.wavelengthGrid.size
            cache_path = None
            cache_key = None
            cached = None
            if cache_dir is not None:
                cache_path = _sample_cache_path(cache_dir, label, param_name,
                                                peaks, count)
                cache_key = _sample_cache_key(
                    output, label, param_name, peaks, count, seed, bins,
                    xsec, cia)
                cached = _load_sample_cache(cache_path, cache_key, groups[label],
                                            peaks, n_wavelength)
            if cached is not None:
                peak_spectra = cached
                print(f"    {label}: using cached sample spectra ({cache_path})")
            else:
                peak_spectra = []
                for peak_index in range(peaks):
                    chosen = groups[label][peak_index]
                    if len(chosen) == 0:
                        peak_spectra.append(np.empty((0, n_wavelength)))
                        continue
                    rows = model["tracedata"][chosen]
                    print(f"    {label}: computing {len(rows)} spectra "
                          f"for peak {peak_index + 1}")
                    peak_spectra.append(
                        _sample_spectra(output, model["names"], rows, xsec, cia,
                                        observation, binner))
                if cache_path is not None and cache_key is not None:
                    _save_sample_cache(cache_path, cache_key, peak_spectra)
                    print(f"    {label}: stored sample spectra in {cache_path}")
        except Exception as error:  # noqa: BLE001 - report which run/peaks failed
            print(f"  no sample spectra for {label}: {error}")
            continue
        panels.append({
            "label": label,
            "observation": observation,
            "peak_spectra": peak_spectra,
            "analysis": analyses[label],
            "samples": model["tracedata"][:, column],
            "weights": model["weights"],
            "colour": run_colours[label],
        })
    if not panels:
        print("  no sample spectra plotted")
        return

    panel_count = len(panels)
    labels = [panel["label"] for panel in panels]
    fig, axes = plt.subplots(
        2, panel_count, figsize=(5.6 * panel_count, 7.2), squeeze=False,
        gridspec_kw={"height_ratios": [4.6, 2.6]})
    for column, panel in enumerate(panels):
        ax = axes[0][column]
        label = panel["label"]
        colour = panel["colour"]
        observation = panel["observation"]
        wlgrid = observation.wavelengthGrid
        _observed(ax, {"wlgrid": wlgrid, "spectrum": observation.spectrum,
                       "errorbars": observation.errorBar})
        peak_colours = _peak_colours(colour, peaks)
        for peak_index in range(peaks):
            spectra = panel["peak_spectra"][peak_index]
            peak_colour = peak_colours[peak_index]
            line_style = LINE_STYLES[peak_index % len(LINE_STYLES)]
            if len(spectra):
                mean = np.mean(spectra, axis=0)
                good = mean > 0
                ax.plot(wlgrid[good], mean[good], color=peak_colour,
                        ls=line_style, lw=2.0,
                        label=f"peak {peak_index + 1} (n={len(spectra)})")
            else:
                ax.plot([], [], color=peak_colour, ls=line_style, lw=2.0,
                        label=f"peak {peak_index + 1} (n=0)")
        _wavelength_axis(ax, wlgrid)
        ax.set_ylabel(MODEL_AXES.get(first["model"], ""))
        ax.set_title(f"{label} — {param_name} peaks", fontsize=11, color=colour)
        ax.legend(loc="best", frameon=False, prop={"size": 8})
    limits = [axes[0][column].get_ylim() for column in range(panel_count)]
    low_y = min(limit[0] for limit in limits)
    high_y = max(limit[1] for limit in limits)
    for column in range(panel_count):
        axes[0][column].set_ylim(low_y, high_y)

    bottom_axes = axes[1]
    for column, panel in enumerate(panels):
        ax = bottom_axes[column]
        label = panel["label"]
        colour = panel["colour"]
        samples = panel["samples"]
        weights = panel["weights"]
        low, high = _weighted_range(samples, weights, limits=(0.001, 0.999))
        pad = 0.05 * (high - low)
        low, high = low - pad, high + pad
        density, edges = np.histogram(samples, bins=100, range=(low, high),
                                      weights=weights, density=True)
        density = _smooth_1d(density, 2.0)
        centres = 0.5 * (edges[1:] + edges[:-1])
        ax.fill_between(centres, 0.0, density, color=colour, alpha=0.12, lw=0)
        ax.plot(centres, density, color=colour, lw=1.5)
        positions, boundaries, _regions = panel["analysis"]
        peak_colours = _peak_colours(colour, peaks)
        region_edges = [-np.inf] + list(boundaries) + [np.inf]
        for index, position in enumerate(positions):
            peak_colour = peak_colours[index]
            line_style = LINE_STYLES[index % len(LINE_STYLES)]
            left = max(region_edges[index], low)
            right = min(region_edges[index + 1], high)
            if right > left:
                ax.axvspan(left, right, color=peak_colour, alpha=0.16, lw=0)
            ax.axvline(position, color=peak_colour, ls=line_style, lw=1.2,
                       alpha=0.95)
            ax.annotate(f"peak {index + 1}\n{position:.2g}",
                        (position, density.max() * (0.85 - 0.18 * (index % 2))),
                        ha="center", va="bottom", fontsize=8, color=peak_colour)
        for boundary in boundaries:
            ax.axvline(boundary, color=colour, ls=":", lw=0.8, alpha=0.6)
        ax.set_xlim(low, high)
        ax.set_xlabel(param_name)
        if column == 0:
            ax.set_ylabel("density")
        ax.set_yticks([])
        ax.set_title(f"{label} — {param_name} peaks",
                     fontsize=11, color=colour)
    _run_title(fig, f"{param_name} sample spectra", labels)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, base)


def plot_posteriors(results: dict[str, dict], base: Path, colour_map=None):
    """The sampled posterior of every fitted parameter, one step per run."""
    with_samples = {label: model for label, model in results.items()
                    if "tracedata" in model}
    if not with_samples:
        print("  no posterior plotted: the outputs carry no tracedata")
        return
    first = next(iter(with_samples.values()))
    labels, colours = _runs(with_samples, colour_map)
    names, latex = first["names"], first["latex"] or first["names"]
    columns = 4
    rows = int(np.ceil(len(names) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 2.9 * rows),
                             squeeze=False)
    for index, name in enumerate(names):
        ax = axes[index // columns][index % columns]
        histograms = []
        for label, colour in zip(labels, colours):
            model = with_samples[label]
            if name not in model["names"]:
                continue
            column = model["names"].index(name)
            samples = model["tracedata"][:, column]
            histograms.append((model["weights"], samples,
                               _weighted_range(samples, model["weights"]), colour))
        low = min(span[0] for _w, _s, span, _c in histograms)
        high = max(span[1] for _w, _s, span, _c in histograms)
        for weights, samples, _span, colour in histograms:
            ax.hist(samples, bins=40, range=(low, high), weights=weights,
                    density=True, histtype="step", color=colour)
        ax.set_title(latex[index] if index < len(latex) else name)
        ax.set_xlabel(name)
        ax.set_ylabel("density")

    free = [axes[index // columns][index % columns]
            for index in range(len(names), rows * columns)]
    for ax in free:
        ax.axis("off")
    # the run legend goes into the empty panel, so it covers no posterior
    target = free[0] if free else axes[0][0]
    if free:
        target.axis("on")
        target.set_xticks([])
        target.set_yticks([])
    _run_legend(target, labels, colours, loc="center left", frameon=False)
    _run_title(fig, "Posteriors", labels)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, base)


def finished_output(run: Run, output: Path, input_dir: Path | None = None) -> Path | None:
    """A finished output with the same name, when `output` is a ``--light`` one.

    A ``--light`` run writes only ``ModelParameters``, and the finished chain of
    the same retrieval keeps the same file name (``submit_postprocess.sh`` writes
    ``tmp_postprocess/output_<TAG>.hdf5`` for the ``-o
    output_<TAG>.hdf5`` of the run). Looking for that file next to the logs and
    in ``tmp_postprocess/`` is what makes the results figures appear for a run
    that was monitored while it was only sampling.
    """
    name = output.name
    base = Path(run.source).expanduser()
    base = base if base.is_dir() else base.parent
    candidates = [base, base.parent, base.parent / "tmp_postprocess",
                  Path.cwd(), Path.cwd() / "tmp_postprocess"]
    if input_dir is not None:
        input_dir = Path(input_dir).expanduser()
        candidates = [input_dir, input_dir / "tmp_postprocess"] + candidates
    for root in candidates:
        candidate = root / name
        if candidate.is_file() and candidate.resolve() != output.resolve():
            return candidate
    return None


def compare_results(runs: list[Run], out_root: Path,
                    explicit: dict[str | None, Path] | None = None,
                    corner: bool = False, corner_params=None,
                    mode_samples: bool = False, sample_param=None,
                    sample_count: int = 50, sample_peaks: int | None = 2,
                    xsec_path=None, cia_path=None, colour_map=None,
                    input_dir=None, sample_cache_dir=None):
    """Read every run's results and write one comparison figure per quantity."""
    explicit = explicit or {}
    results: dict[str, dict] = {}
    outputs: dict[str, Path] = {}
    parfiles: dict[str, Path | None] = {}
    for run in runs:
        output = (explicit.get(run.label) or explicit.get(None)
                  or run_output(run, input_dir))
        if output is None:
            print(f"  no results comparison for {run.label}: the -o of its command "
                  "is not next to the logs (pass the output with --output)")
            continue
        result = read_result(output)
        if result is None:
            # the -o of a --light run has no results; the finished chain of the
            # same retrieval has the same name, and that is what the figures
            # are drawn from
            other = finished_output(run, output, input_dir)
            if other is not None:
                result = read_result(other)
                if result is not None:
                    print(f"  {run.label}: {output.name} is --light, "
                          f"drawing {other}")
        if result is None:
            print(f"  no results for {run.label}: {output.name} has no 'Output' group, "
                  "which a --light run does not write (re-run it without --light, or "
                  "point at the finished output with --output)")
            continue
        results[run.label] = result
        outputs[run.label] = Path(output)
        parfiles[run.label] = run_input(run, input_dir)
    if len(results) < 2 and not (corner or mode_samples):
        print("  no results figures: fewer than two runs have a finished output")
        return
    stem = "_vs_".join(safe(label) for label in results)
    run_colours = {}
    for index, label in enumerate(results):
        if colour_map and label in colour_map:
            run_colours[label] = colour_map[label]
        else:
            run_colours[label] = RUN_COLOURS[index % len(RUN_COLOURS)]
    if len(results) >= 2:
        plot_spectrum(results, out_root / f"compare_spectra_{stem}",
                      colour_map=run_colours)
        plot_contributions(results, out_root / f"compare_contributions_{stem}")
        plot_tp_profile(results, out_root / f"compare_tp_profiles_{stem}",
                        colour_map=run_colours)
        plot_mixratios(results, out_root / f"compare_mixratios_{stem}")
        plot_posteriors(results, out_root / f"compare_posteriors_{stem}",
                        colour_map=run_colours)
    if corner:
        for label, result in results.items():
            plot_corner({label: result}, out_root / f"corner_{safe(label)}",
                        params=corner_params, colour_map=run_colours)
        if len(results) > 1:
            plot_corner(results, out_root / f"compare_corner_{stem}",
                        params=corner_params, colour_map=run_colours)
    if mode_samples:
        if not sample_param:
            raise ValueError("--mode-samples requires --sample-param")
        if sample_peaks is None:
            raise ValueError("--mode-samples requires --sample-peaks")
        sample_params = ([sample_param] if isinstance(sample_param, str)
                         else list(sample_param))
        cache_dir = (Path(sample_cache_dir).expanduser() if sample_cache_dir
                     else out_root / "sample_spectra_cache")
        for param_name in sample_params:
            plot_mode_spectra(
                results, outputs,
                out_root / f"compare_samples_{safe(param_name)}_{stem}",
                param=param_name, count=sample_count,
                peaks=sample_peaks, parfiles=parfiles,
                xsec_path=xsec_path, cia_path=cia_path,
                colour_map=run_colours, cache_dir=cache_dir)


def print_summary(run: Run, limit_gb: float, project_ranks: int):
    print(f"\n=== {run.label} ({run.source}) ===")
    if run.proc is not None:
        series = total_series(run)
        peak_total = float(gb(run, series).max())
        print(f"  peak total {mem_label(run.mem)}: {peak_total:.2f} GB over {len(series)} samples")
    if run.node is not None:
        print("  peak memory on the node:")
        for node, sub in run.node.groupby("node", observed=True):
            used = sub["mem_used_kb"].max() / KB_PER_GB
            physical = sub["mem_total_kb"].iloc[0] / KB_PER_GB
            extra = ""
            if "cgroup_mem_kb" in sub.columns and sub["cgroup_mem_kb"].notna().any():
                extra = f", cgroup {sub['cgroup_mem_kb'].max() / KB_PER_GB:.1f} GB"
            print(f"    {node}: {used:.1f} GB  (physical {physical:.0f} GB, "
                  f"Slurm --mem {limit_gb:.0f} GB{extra})")
    if run.proc is not None:
        print(f"  per rank ({mem_label(run.mem)}):")
        for node, sub in run.proc.groupby("node", observed=True):
            stats = sub.groupby("_t", observed=True)[run.mem].agg(["min", "mean", "max", "count"])
            print(f"    {node}: average {stats['mean'].max() / KB_PER_GB:.2f} GB, "
                  f"smallest {stats['min'].min() / KB_PER_GB:.2f} GB, "
                  f"largest {stats['max'].max() / KB_PER_GB:.2f} GB  "
                  f"({int(stats['count'].max())} ranks at the peak of the average)")
            if run.node is not None:
                node_peak = run.node[run.node["node"] == node]["mem_used_kb"].max() / KB_PER_GB
                scaled = node_peak * project_ranks / max(int(stats["count"].max()), 1)
                print(f"      with {project_ranks} ranks/node, if node memory scales with the rank count: "
                      f"~{scaled:.0f} GB")
    if run.sacct:
        peak = run.sacct.get("peak_rss_kb")
        average = run.sacct.get("average_rss_kb")
        vm = run.sacct.get("max_vmsize_kb")
        text = f"  sacct: peak RSS {peak / KB_PER_GB:.2f} GB" if peak else "  sacct: no peak RSS"
        if average:
            text += f", average RSS {average / KB_PER_GB:.2f} GB"
        if vm:
            text += f", peak VmSize {vm / KB_PER_GB:.2f} GB"
        if run.sacct.get("elapsed_s"):
            text += f", elapsed {format_duration(run.sacct['elapsed_s'])}"
        print(text)
    print_timing(run)
    if has_series(run):
        samples = (run.proc if run.proc is not None else run.node)["_t"].nunique()
        print(f"  samples: {samples}  |  OOM killed: {'yes' if run.killed else 'no'}")
    else:
        print(f"  OOM killed: {'yes' if run.killed else 'no'}")


def print_timing(run: Run):
    timing = run.timing
    rows = [("wall clock (job start to end)", timing.get("wall_s")),
            ("TauREx total", timing.get("taurex_s")),
            ("optimizer.fit()", timing.get("retrieval_s")),
            ("  MultiNest sampling", timing.get("sampling_s")),
            ("  startup (modules + venv)", timing.get("startup_s"))]
    rows = [(name, value) for name, value in rows if value is not None]
    if not rows and timing.get("spy_samples") is None:
        return
    print("  timing:")
    for name, value in rows:
        print(f"    {name}: {format_duration(value)}")
    if timing.get("spy_samples") is not None:
        print(f"    py-spy CPU samples: {timing['spy_samples']}")


def plot_peaks(runs: list[Run], base: Path, title: str | None = None,
               colour_map=None):
    """Bar chart of the peak memory, for runs that have no time series."""
    labels, values, colors = [], [], []
    for index, run in enumerate(runs):
        peak = run_peak_gb(run)
        if peak is None:
            continue
        labels.append(run.label)
        values.append(peak)
        colors.append(colour_map.get(run.label, CYCLE[index % len(CYCLE)])
                      if colour_map else CYCLE[index % len(CYCLE)])
    if not labels:
        return

    fig, ax = plt.subplots(figsize=(max(5.0, 1.8 * len(labels)), 5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.bar(labels, values, color=colors, width=0.62)
    for index, value in enumerate(values):
        ax.text(index, value, f" {value:.2f} GB", ha="center", va="bottom", fontsize=10,
                color=INK)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    style(ax, title or "Peak memory per run (sacct)", ylabel="Peak RSS (GB)")
    fig.tight_layout()
    save_fig(fig, base)


# ----------------------------------------------------------------------
# Markdown report
# ----------------------------------------------------------------------

def write_report(runs: list[Run], path: Path, limit_gb: float, project_ranks: int):
    """Small shareable report: memory peaks plus the timing side by side."""
    lines = ["# TauREx memory report", ""]
    lines.append("* baseline: `{}`".format(runs[0].label))
    for run in runs:
        lines.append(f"* `{run.label}`: {run.source}"
                     + (f" (job {run.meta['jobid']})" if run.meta.get("jobid") else ""))
    lines += ["", "## Memory", ""]

    table = ["| measurement | " + " | ".join(r.label for r in runs) + " |",
             "|---" * (len(runs) + 1) + "|"]
    peaks = [run_peak_gb(run) for run in runs]
    table.append("| peak total (GB) | "
                 + " | ".join("n/a" if p is None else f"{p:.2f}" for p in peaks) + " |")
    node_peaks = []
    for run in runs:
        if run.node is not None:
            node_peaks.append(run.node["mem_used_kb"].max() / KB_PER_GB)
        else:
            node_peaks.append(None)
    table.append("| peak on one node (GB) | "
                 + " | ".join("n/a" if p is None else f"{p:.1f}" for p in node_peaks) + " |")
    table.append("| Slurm --mem per node (GB) | "
                 + " | ".join(f"{limit_gb:.0f}" for _ in runs) + " |")
    lines += table

    if len(runs) > 1 and peaks[0]:
        lines += ["", "Relative to the baseline:"]
        for run, peak in zip(runs[1:], peaks[1:]):
            if peak is None:
                lines.append(f"* `{run.label}`: no memory measurement")
            else:
                change = (peak - peaks[0]) / peaks[0] * 100.0
                lines.append(f"* `{run.label}`: {change:+.1f}% peak memory "
                             f"({peak:.2f} GB vs {peaks[0]:.2f} GB)")

    timing_rows = (("wall clock (job start to end)", "wall_s"),
                   ("TauREx total", "taurex_s"),
                   ("optimizer.fit()", "retrieval_s"),
                   ("MultiNest sampling", "sampling_s"))
    if any(run.timing.get("spy_samples") is not None or run.timing.get("wall_s") is not None
           for run in runs):
        lines += ["", "## Timing", "",
                  "| measurement | " + " | ".join(r.label for r in runs) + " |",
                  "|---" * (len(runs) + 1) + "|"]
        for name, key in timing_rows:
            lines.append(f"| {name} | "
                         + " | ".join(format_duration(run.timing.get(key)) for run in runs) + " |")
        if any(run.timing.get("spy_samples") is not None for run in runs):
            lines.append("| py-spy CPU samples | "
                         + " | ".join(str(run.timing.get("spy_samples", "n/a"))
                                      for run in runs) + " |")

    lines += ["", "## Per node", "",
              "| run | node | peak used (GB) | physical (GB) | --mem (GB) |",
              "|---|---|---|---|---|"]
    for run in runs:
        if run.node is None:
            continue
        for node, sub in run.node.groupby("node", observed=True):
            lines.append(f"| {run.label} | {node} | "
                         f"{sub['mem_used_kb'].max() / KB_PER_GB:.1f} | "
                         f"{sub['mem_total_kb'].iloc[0] / KB_PER_GB:.0f} | {limit_gb:.0f} |")
    lines += ["", f"Projected to {project_ranks} ranks/node, memory is assumed to scale "
                  "with the rank count; check the per-rank numbers before trusting it.", ""]

    path.write_text("\n".join(lines) + "\n")
    print(f"Saved report to {path}")


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", metavar="RUN",
                        help="a run to plot: a run name (label), a log file, a log "
                             "directory or LABEL=path[#jobid]")
    parser.add_argument("--compare", action="append", nargs="+", default=None, metavar="RUN",
                        help="run to overlay, given the same way as RUN; several may "
                             "follow at once and the option may be repeated; each run "
                             "is plotted on its own first")
    parser.add_argument("--compare2", default=None, metavar="RUN",
                        help="third run to overlay (legacy alias)")
    parser.add_argument("--logdir", default="memory_logs",
                        help="directory holding the runs, scanned when a run is given "
                             "as a name and when no run is given [memory_logs]")
    parser.add_argument("--job", default=None,
                        help="Slurm job id inside the log directory (default: latest found)")
    parser.add_argument("--select", default=None, metavar="GLOB",
                        help="plot every run in the directory whose label matches "
                             "(e.g. 'mem_64_*'), instead of a single job")
    parser.add_argument("--label", default=None, help="label of the run")
    parser.add_argument("--labels", action="append", nargs="+", default=None, metavar="LABEL",
                        help="labels of the compared runs, in the order the runs are given; "
                             "the option may be repeated and runs without a label keep their "
                             "default name")
    parser.add_argument("--label-a", default=None, help="label of the first run (legacy)")
    parser.add_argument("--label-b", default=None, help="label of the second run (legacy)")
    parser.add_argument("--label-c", default=None, help="label of the third run (legacy)")
    parser.add_argument("--input-dir", "--in-dir", dest="input_dir", default=None,
                        metavar="DIR",
                        help="directory to search for each run's output HDF5 and "
                             "parfile, in addition to next to the logs and cwd")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", default=None,
                        help="where to write the figures and the default sample cache")
    parser.add_argument("--sample-cache-dir", default=None, metavar="DIR",
                        help="directory for cached sample spectra, read when present "
                             "and written when generated "
                             "[<output-dir>/sample_spectra_cache]")
    parser.add_argument("--rss", action="store_true",
                        help="plot RSS instead of Pss (double-counts shared memory)")
    parser.add_argument("--limit-gb", type=float, default=DEFAULT_LIMIT_GB,
                        help=f"memory allocated by Slurm per node, --mem [{DEFAULT_LIMIT_GB:.0f}]")
    parser.add_argument("--command", default=None,
                        help="only use processes with this name for the per-rank statistics")
    parser.add_argument("--project-ranks", type=int, default=DEFAULT_PROJECT_RANKS,
                        help=f"ranks/node for the extrapolation [{DEFAULT_PROJECT_RANKS}]")
    parser.add_argument("--per-node", action="store_true", help="also draw one line per node")
    parser.add_argument("--top", type=int, default=0, help="also draw the top-N processes by peak memory")
    parser.add_argument("--per-run", action="store_true",
                        help="with several runs, also draw the per-run overview and total "
                             "figures (already implied by --compare)")
    parser.add_argument("--no-overview", action="store_true", help="skip the overview figure")
    parser.add_argument("--no-total", action="store_true", help="skip the total figure")
    parser.add_argument("--title", default=None, help="custom title for the comparison figure")
    parser.add_argument("--output", action="append", default=None,
                        metavar="[LABEL=]FILE",
                        help="the HDF5 output of a compared run, when it is not the "
                             "-o recorded in run_<jobid>.meta (LABEL= for one run, "
                             "a plain FILE for every run)")
    parser.add_argument("--no-results", "--no-retrieval-plots", action="store_true",
                        help="do not draw the results of the compared runs")
    parser.add_argument("--corner", action="store_true",
                        help="also draw a triangular corner plot of the fitted parameters "
                             "(one per run and one overlay)")
    parser.add_argument("--corner-params", nargs="+", default=None, metavar="NAME",
                        help="fitted parameters to show in the corner plot [all]")
    parser.add_argument("--mode-samples", action="store_true",
                        help="also draw posterior samples from the peaks of "
                             "--sample-param, grouped by run")
    parser.add_argument("--sample-param", action="extend", nargs="+", default=None,
                        metavar="NAME",
                        help="fitted parameter(s) whose peaks split the samples; "
                             "one or more names may be given "
                             "(required with --mode-samples)")
    parser.add_argument("--sample-count", type=int, default=50, metavar="N",
                        help="number of samples to draw per peak and run [50]")
    parser.add_argument("--sample-peaks", type=int, default=None, metavar="N",
                        help="number of peaks of --sample-param to define; the same "
                             "number of samples is drawn from each "
                             "(required with --mode-samples)")
    parser.add_argument("--xsec-path", default=None, metavar="DIR",
                        help="cross-section directory for --mode-samples "
                             "[xsec_path of each run's parfile]")
    parser.add_argument("--cia-path", default=None, metavar="DIR",
                        help="CIA directory for --mode-samples "
                             "[cia_path of each run's parfile]")
    parser.add_argument("--report", default=None, metavar="PATH",
                        help="also write a short markdown report of peaks and timings")
    parser.add_argument("--killed", dest="killed", action="store_true", default=None,
                        help="mark the runs as OOM-killed")
    parser.add_argument("--not-killed", dest="killed", action="store_false",
                        help="do not mark any run as OOM-killed")
    parser.add_argument("--killed-a", action="store_true", help="mark the first run as OOM-killed")
    parser.add_argument("--killed-b", action="store_true", help="mark the second run as OOM-killed")
    parser.add_argument("--killed-c", action="store_true", help="mark the third run as OOM-killed")
    parser.add_argument("--delete-old", dest="old_runs", action="store_const", const="delete",
                        help="when several runs share a name, delete the older ones "
                             "[default]")
    parser.add_argument("--keep-old", dest="old_runs", action="store_const", const="keep",
                        help="keep every run that shares a name, instead of deleting "
                             "the older ones")
    parser.set_defaults(old_runs="delete")
    args = parser.parse_args(argv)
    if args.mode_samples:
        if not args.sample_param:
            parser.error("--mode-samples requires --sample-param")
        if args.sample_peaks is None:
            parser.error("--mode-samples requires --sample-peaks")
        if args.sample_peaks < 1:
            parser.error("--sample-peaks must be at least 1")
    return args


def split_spec(spec: str):
    """Parse '[LABEL=]PATH[#JOBID]'."""
    label, sep, path = spec.partition("=")
    if not (sep and path and "/" not in label and "\\" not in label):
        label, path = None, spec
    job = None
    if "#" in path:
        path, _, job = path.rpartition("#")
        job = job or None
    return label, Path(path).expanduser(), job


def is_run_name(path: Path) -> bool:
    """True for a bare name such as 'mem_64_good', i.e. a run label."""
    return path.parent == Path(".") and path.name not in ("", ".", "..")


def collect_specs(args):
    raw = [(None, s) for s in args.runs]
    # --job names a run of the log directory; it is a run of the comparison even
    # when only --compare runs are listed next to it
    if not raw and args.job is not None:
        raw.append((None, str(Path(args.logdir).expanduser())))
    if args.compare:
        raw += [(None, s) for group in args.compare for s in group]
    if args.compare2:
        raw.append((None, args.compare2))

    # one label per run on the command line, in the order the runs are given
    wanted = [lbl for group in (args.labels or []) for lbl in group]
    if len(wanted) > len(raw) and raw:
        sys.exit(f"ERROR: {len(wanted)} labels for {len(raw)} runs")

    if not raw:
        # No explicit run: use the log directory, either picking one job
        # (--job / latest) or every run whose label matches --select.
        if len(wanted) > 1:
            sys.exit(f"ERROR: {len(wanted)} labels for one run")
        chosen = wanted[0] if wanted else args.label
        return [(chosen, Path(args.logdir).expanduser(), args.job)], args.job

    labels = [args.label_a, args.label_b, args.label_c]
    specs = []
    for i, (label, spec) in enumerate(raw):
        spec_label, path, job = split_spec(spec)
        if spec_label:
            chosen = spec_label
        elif i < len(wanted):
            chosen = wanted[i]
        elif i < len(labels) and labels[i]:
            chosen = labels[i]
        else:
            chosen = label
        specs.append((chosen, path, job))
    # A single run may use the global --job as a shortcut.
    if len(specs) == 1 and specs[0][2] is None:
        specs[0] = (specs[0][0], specs[0][1], args.job)
    return specs, args.job


def prune_duplicate_runs(runs: list[Run], policy: str | None) -> list[Run]:
    """Drop the runs a newer run with the same name has replaced.

    Two runs that share a name also share the figure names, so only the run
    written last is plotted; the older ones are deleted first, unless `policy`
    is ``keep``. A run renamed on the command line with ``LABEL=`` writes under
    another name, so it does not collide with the runs of the name in its meta
    and is left alone. The other runs of that name are looked for in the whole
    log directory and not only among the runs being plotted: picking one job,
    with ``--job`` or by taking the newest of the directory, must still find the
    runs it shares its name with. The name is the one in ``run_<jobid>.meta``,
    not the label the command line gave the run for the comparison figure.
    """
    # (log directory, run name) -> {plotted job id: index in `runs`}
    groups: dict[tuple[Path, str], dict[str, int]] = {}
    for index, run in enumerate(runs):
        base = Path(run.source)
        jobid = run.meta.get("jobid")
        if not base.is_dir() or not jobid:
            continue
        name = run.meta.get("label") or run.label
        groups.setdefault((base, name), {})[jobid] = index

    dropped: set[int] = set()
    for (base, name), plotted in groups.items():
        if len(duplicates(base, name)) < 2:
            continue
        # The figures are named after the label, so the runs of this name only
        # collide when a label is used twice, or is the name itself.
        labels = [runs[index].label for index in plotted.values()]
        if len(set(labels)) == len(labels) and name not in labels:
            continue
        keep = max(plotted, key=lambda jobid: last_write(base, jobid))
        deleted = set(prune_duplicates(base, name, keep=keep, policy=policy))
        dropped |= {index for jobid, index in plotted.items() if jobid in deleted}
    return [run for index, run in enumerate(runs) if index not in dropped]


def apply_label(surviving: list[Run], label: str | None, where) -> None:
    """Give the label of one command-line spec to the run it left.

    A spec still expands to several runs after the pruning only through
    --select, which is a whole grid of runs; one label cannot name those, so it
    is an error rather than a figure where every curve carries the same name.
    """
    if not label or not surviving:
        return
    if len(surviving) > 1:
        sys.exit(f"ERROR: the label '{label}' would name {len(surviving)} runs of {where}; "
                 "give each run its own LABEL=PATH#JOBID")
    surviving[0].label = label


def main(argv=None):
    args = parse_args(argv)
    specs, job = collect_specs(args)

    runs: list[Run] = []
    # (label, where, runs) of every spec, so the labels are applied to the runs
    # that survive the pruning of the older namesakes below.
    groups: list[tuple[str | None, Path, list[Run]]] = []
    logdir = Path(args.logdir).expanduser()
    for label, path, spec_job in specs:
        if path.exists():
            # --select applies to the directory the run spec points at, and it
            # wins over --job: a pattern selects several runs, one job is one.
            select = args.select if path.is_dir() else None
            wanted_job = spec_job if spec_job is not None else (None if select else job)
            built = build_runs(path, wanted_job, select=select)
            if not built:
                sys.exit(f"ERROR: no memory logs found in {path}")
        elif is_run_name(path):
            # A bare name is a run label inside --logdir, so runs are compared
            # by name without needing their job ids.
            built = build_runs(logdir, spec_job, select=str(path))
            if not built:
                sys.exit(f"ERROR: no run named '{path}' in {logdir}")
        else:
            sys.exit(f"ERROR: {path} not found")
        groups.append((label, path, built))
        runs += built

    if not runs:
        sys.exit("ERROR: nothing to plot")

    # A spec of one run takes its label before the pruning: the older runs of
    # the name are pruned against the names that will be written, so a renamed
    # run has to carry its label already. A spec of several runs (--select of a
    # whole grid) keeps the run names until the pruning has said which collide.
    for label, _path, built in groups:
        if label and len(built) == 1:
            built[0].label = label

    runs = prune_duplicate_runs(runs, args.old_runs)

    # The label names the run that is left, so it is given after the runs of
    # the same name have been pruned: a name that finds three jobs whose logs
    # are old versions of one run still labels a single curve.
    kept = {id(run) for run in runs}
    for label, path, built in groups:
        apply_label([run for run in built if id(run) in kept], label, path)

    for run in runs:
        finalize(run, args.rss, args.command)
        run.timing = read_timing(run)
        run.killed = args.killed if args.killed is not None else detect_oom(run)

    for index, flag in enumerate((args.killed_a, args.killed_b, args.killed_c)):
        if flag and index < len(runs):
            runs[index].killed = True

    if args.output_dir:
        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
    else:
        # Figures go next to the logs when they all come from one place, and to
        # the current directory when the runs are spread over several.
        roots = set()
        for run in runs:
            source = Path(run.source)
            roots.add(source if source.is_dir() else source.parent)
        out_root = roots.pop() if len(roots) == 1 else Path.cwd()

    for run in runs:
        print_summary(run, args.limit_gb, args.project_ranks)

    # One colour per run label, shared by every comparison figure in this call.
    colour_map = {run.label: RUN_COLOURS[index % len(RUN_COLOURS)]
                  for index, run in enumerate(runs)}

    # The results are compared the way a retrieval is read: the TauREx plotter
    # draws each output and the pages are put side by side.
    explicit = {}
    for spec in args.output or []:
        spec_label, spec_path, _ = split_spec(spec)
        explicit[spec_label] = spec_path.expanduser().resolve()
    input_dir = Path(args.input_dir).expanduser() if args.input_dir else None
    sample_cache_dir = (Path(args.sample_cache_dir).expanduser()
                        if args.sample_cache_dir else None)
    if not args.no_results and (len(runs) > 1 or args.corner or args.mode_samples):
        compare_results(runs, out_root, explicit, corner=args.corner,
                        corner_params=args.corner_params,
                        mode_samples=args.mode_samples,
                        sample_param=args.sample_param,
                        sample_count=args.sample_count,
                        sample_peaks=args.sample_peaks,
                        xsec_path=args.xsec_path, cia_path=args.cia_path,
                        colour_map=colour_map, input_dir=input_dir,
                        sample_cache_dir=sample_cache_dir)

    # --compare also draws each run on its own, so the runs are readable one by
    # one before they are overlaid.
    make_single = len(runs) == 1 or args.per_run or bool(args.compare or args.compare2)
    for run in runs:
        stem = out_root / f"memory_{safe(run.label)}"
        if make_single and not args.no_overview:
            plot_overview(run, stem, args.limit_gb, args.project_ranks, title=args.title)
        if make_single and not args.no_total:
            plot_series(run, stem.with_name(stem.name + "_total"))
        if args.per_node:
            plot_series(run, stem.with_name(stem.name + "_per_node"), per_node=True)
        if args.top > 0:
            plot_top(run, args.top, stem.with_name(stem.name + f"_top{args.top}"))

    if len(runs) > 1:
        base = out_root / ("compare_" + "_vs_".join(safe(r.label) for r in runs))
        plot_compare(runs, base, title=args.title, colour_map=colour_map)
    elif not has_series(runs[0]):
        plot_peaks(runs, out_root / f"memory_{safe(runs[0].label)}_peak",
                   colour_map=colour_map)

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(runs, report_path, args.limit_gb, args.project_ranks)


if __name__ == "__main__":
    main()
