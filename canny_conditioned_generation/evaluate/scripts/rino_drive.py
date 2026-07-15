#!/usr/bin/env python3
"""Work-queue driver for the RINO parallel inference run (login node).

Splits the [0, N) sample space into small fixed CHUNKS and keeps the cluster
busy with them, respecting the per-QOS concurrency caps:

  * preempt partition (preempt_qos): up to 24 GPUs concurrent
  * general partition (normal qos):  up to 8 GPUs concurrent

It is fully restart-safe: all state is reconstructed from Slurm every loop, so
killing and re-running the driver simply resumes. A chunk is considered DONE
when a `rc<id>` job has reached COMPLETED (sacct); IN-FLIGHT when a `rc<id>` job
is queued/running (squeue). Slurm auto-requeues preempted chunks (the sbatch
sets --requeue), so the driver only resubmits chunks that vanished without
completing. --skip-existing makes any accidental double-submit a cheap no-op.

When every chunk is COMPLETED, the driver submits the finalize job and exits.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import date, timedelta

USER = os.environ.get("USER", "user")
PROJECT_DIR = "/path/to/projects/rino"

# ---- config (env-overridable) ----
N = int(os.environ.get("TOTAL_SAMPLES", "5000"))
CHUNK = int(os.environ.get("CHUNK", "15"))
RUN_PREFIX = os.environ.get("RUN_PREFIX", "canny_full_g4_s30")
TASK = os.environ.get("TASK", "canny")
# Per-run chunk job-name prefix. MUST be unique per run: the driver decides a
# chunk is DONE by finding a "<JOB_TAG><id>" job COMPLETED in sacct, so reusing a
# tag from a finished run would make every chunk look already-done. Main canny
# run used "rc"; give each new baseline run its own tag (e.g. "ca").
JOB_TAG = os.environ.get("JOB_TAG", "rc")
# Baseline mode passed to rino_edge_eval.py (none | caption_only | vlm_text | ...).
BASELINE = os.environ.get("BASELINE", "none")
# Optional jsonl of {uid, desc} VLM canny descriptions (required for vlm_text).
EDGE_DESC_FILE = os.environ.get("EDGE_DESC_FILE", "")
NUM_GROUPS = os.environ.get("NUM_GROUPS", "4")
NUM_STEPS = os.environ.get("NUM_STEPS", "30")
TRUE_CFG = os.environ.get("TRUE_CFG", "4.0")
DATASET_KEY = os.environ.get("DATASET_KEY", "MultiGen-20M_canny_eval")
DATASET_SPLIT = os.environ.get("DATASET_SPLIT", "validation")

# Keep this many chunk jobs in flight per partition (running + a small pending
# buffer to absorb poll latency). Stays well under submit limits (100 / 50).
PREEMPT_TARGET = int(os.environ.get("PREEMPT_TARGET", "40"))
GENERAL_TARGET = int(os.environ.get("GENERAL_TARGET", "16"))
POLL_SECONDS = int(os.environ.get("POLL_SECONDS", "180"))
# A chunk that has died (preemption/failure) at least this many times is routed
# to the stable general partition so it is guaranteed to complete instead of
# thrashing on the contested preempt partition.
ESCALATE_FAILS = int(os.environ.get("ESCALATE_FAILS", "2"))

NCHUNKS = math.ceil(N / CHUNK)
ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING",
                 "RESV_DEL_HOLD", "REQUEUED", "RESIZING", "SUSPENDED"}
FAIL_PREFIXES = ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                 "OUT_OF", "PREEMPTED", "DEADLINE", "BOOT_FAIL")


def chunk_range(cid: int):
    start = cid * CHUNK
    return start, min(CHUNK, N - start)


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] cmd failed {' '.join(cmd)}: {exc}", flush=True)
        return ""


def parse_cid(name: str):
    if name.startswith(JOB_TAG) and name[len(JOB_TAG):].isdigit():
        return int(name[len(JOB_TAG):])
    return None


def inflight_by_partition() -> dict[int, str]:
    """chunk id -> partition, for rc<id> jobs currently active in squeue."""
    out = run(["squeue", "-u", USER, "-h", "-o", "%j|%T|%P"])
    res: dict[int, str] = {}
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        name, state, partition = parts[0], parts[1], parts[2]
        cid = parse_cid(name)
        if cid is not None and state in ACTIVE_STATES:
            res[cid] = partition
    return res


def _sacct_lines() -> list[list[str]]:
    # Span the whole run (not just "today"): the run can cross midnight, and
    # `sacct -S today` would drop earlier-day completions, causing the driver to
    # re-run already-finished chunks. Look back a few days to be safe.
    start = (date.today() - timedelta(days=int(os.environ.get("SACCT_LOOKBACK_DAYS", "3")))).isoformat()
    out = run(["sacct", "-n", "-X", "-S", start, "-o", "JobName%-20,State%-20"])
    rows = []
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 2 and parse_cid(fields[0]) is not None:
            rows.append(fields)
    return rows


def completed_chunks(rows: list[list[str]]) -> set[int]:
    return {parse_cid(f[0]) for f in rows if f[1] == "COMPLETED"}  # type: ignore[misc]


def fail_counts(rows: list[list[str]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for f in rows:
        cid = parse_cid(f[0])
        if cid is not None and f[1].startswith(FAIL_PREFIXES):
            counts[cid] = counts.get(cid, 0) + 1
    return counts


def submit_chunk(cid: int, partition: str, qos: str) -> None:
    cstart, ccount = chunk_range(cid)
    env = os.environ.copy()
    env.update({
        "SHARD_START": str(cstart), "SHARD_COUNT": str(ccount), "CHUNK_ID": str(cid),
        "RUN_PREFIX": RUN_PREFIX, "TASK": TASK, "NUM_GROUPS": NUM_GROUPS,
        "NUM_STEPS": NUM_STEPS, "TRUE_CFG": TRUE_CFG, "BASELINE": BASELINE,
        "EDGE_DESC_FILE": EDGE_DESC_FILE, "RINO_OFFLINE": "1",
    })
    cmd = [
        "sbatch", "--parsable",
        "--partition", partition, "--qos", qos,
        "--job-name", f"{JOB_TAG}{cid}",
        "--export", ("ALL,SHARD_START,SHARD_COUNT,CHUNK_ID,RUN_PREFIX,TASK,"
                     "NUM_GROUPS,NUM_STEPS,TRUE_CFG,BASELINE,EDGE_DESC_FILE,RINO_OFFLINE"),
        f"{PROJECT_DIR}/scripts/rino_chunk.sbatch",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    if r.returncode != 0:
        print(f"[warn] submit chunk {cid} -> {partition} failed: {r.stderr.strip()}", flush=True)


def submit_finalize() -> None:
    cmd = [
        "sbatch", "--parsable",
        "--partition", "cpu", "--qos", "cpu_qos",
        "--export", (f"ALL,NUM_SHARDS={NCHUNKS},NUM_GROUPS={NUM_GROUPS},"
                     f"NUM_STEPS={NUM_STEPS},RUN_PREFIX={RUN_PREFIX},"
                     f"DATASET_KEY={DATASET_KEY},DATASET_SPLIT={DATASET_SPLIT}"),
        f"{PROJECT_DIR}/scripts/rino_finalize.sbatch",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    print(f"[finalize] submitted: {r.stdout.strip()} {r.stderr.strip()}", flush=True)


def main() -> None:
    print(f"driver start: N={N} chunk={CHUNK} nchunks={NCHUNKS} prefix={RUN_PREFIX} "
          f"targets preempt={PREEMPT_TARGET} general={GENERAL_TARGET}", flush=True)
    all_chunks = list(range(NCHUNKS))
    while True:
        inflight = inflight_by_partition()
        rows = _sacct_lines()
        done = completed_chunks(rows)
        fails = fail_counts(rows)
        n_pre = sum(1 for p in inflight.values() if p == "preempt")
        n_gen = sum(1 for p in inflight.values() if p != "preempt")
        remaining = [c for c in all_chunks if c not in done and c not in inflight]

        # Chunks that have died >= ESCALATE_FAILS times are rescued on the stable
        # general partition; everything else prefers preempt.
        escalated = [c for c in remaining if fails.get(c, 0) >= ESCALATE_FAILS]
        fresh = [c for c in remaining if fails.get(c, 0) < ESCALATE_FAILS]

        pct = 100.0 * len(done) / NCHUNKS
        print(f"[{time.strftime('%H:%M:%S')}] done={len(done)}/{NCHUNKS} ({pct:.1f}%) "
              f"inflight={len(inflight)} (preempt={n_pre} general={n_gen}) "
              f"remaining={len(remaining)} escalated={len(escalated)}", flush=True)

        if not remaining and not inflight:
            print("All chunks COMPLETED. Submitting finalize.", flush=True)
            submit_finalize()
            break

        # General slots: rescue escalated chunks first, then take fresh.
        gen_cap = max(0, GENERAL_TARGET - n_gen)
        gen_pool = escalated + fresh
        assigned = set()
        for c in gen_pool[:gen_cap]:
            submit_chunk(c, "general", "normal"); assigned.add(c)
        # Preempt slots: fresh chunks (plus any escalated that didn't fit general).
        pre_cap = max(0, PREEMPT_TARGET - n_pre)
        pre_pool = [c for c in (fresh + escalated) if c not in assigned]
        for c in pre_pool[:pre_cap]:
            submit_chunk(c, "preempt", "preempt_qos")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
