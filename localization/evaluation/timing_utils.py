"""Per-query latency measurement for the localization evaluation.

:class:`Profiler` is threaded through the production code (coarse estimator, refiners) and records
GPU sections with CUDA events and CPU sections (RANSAC) with ``time.time()``. The evaluation loops
reset it per query and write the per-query times to ``timing.json`` with :func:`write_timing_entry`.
"""
import json
import os
import time
from contextlib import contextmanager
from collections import defaultdict

import numpy as np
import torch

__all__ = ["Profiler", "NULL_PROFILER", "TIMING_FILENAME", "summarize_times", "write_timing_entry"]

TIMING_FILENAME = "timing.json"


class Profiler:
    """Accumulates per-tag timing split into GPU and CPU parts.

    GPU sections are timed with ``torch.cuda.Event`` (device execution time);
    CPU sections (e.g. poselib RANSAC) are timed with ``time.time()``. Timings
    for the same tag accumulate, so a component measured across several calls
    (e.g. the iterative 2D-2D stage) sums naturally.

    When ``enabled`` is False every context manager is a pass-through with no
    events recorded, so instrumented production code runs unaffected.
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._gpu_events: dict[str, list] = defaultdict(list)
        self._cpu_time: dict[str, float] = defaultdict(float)

    def reset(self) -> None:
        """Clear all accumulated timings (call once per query image)."""
        self._gpu_events = defaultdict(list)
        self._cpu_time = defaultdict(float)

    @contextmanager
    def gpu(self, tag: str):
        """Time a GPU section with CUDA events under ``tag``."""
        if not self.enabled:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._gpu_events[tag].append((start, end))

    @contextmanager
    def cpu(self, tag: str):
        """Time a CPU section with ``time.time()`` under ``tag``."""
        if not self.enabled:
            yield
            return
        t0 = time.time()
        try:
            yield
        finally:
            self._cpu_time[tag] += time.time() - t0

    def gpu_seconds(self, tag: str) -> float:
        """Summed GPU time (seconds) for ``tag``. Synchronize before calling."""
        total_ms = sum(s.elapsed_time(e) for s, e in self._gpu_events[tag])
        return total_ms / 1000.0

    def cpu_seconds(self, tag: str) -> float:
        """Summed CPU time (seconds) for ``tag``."""
        return self._cpu_time[tag]

    def total_seconds(self, tag: str) -> float:
        """GPU + CPU time (seconds) for ``tag``. Synchronize before calling."""
        return self.gpu_seconds(tag) + self.cpu_seconds(tag)


# Shared disabled profiler used as the default for instrumented functions so
# that non-timing callers pay no overhead and change no behaviour.
NULL_PROFILER = Profiler(enabled=False)


def summarize_times(values: list[float]) -> dict:
    """Mean / median / std of per-query timings.

    Args:
        values: Per-query times in seconds.

    Returns:
        ``{"mean", "median", "std"}`` in seconds (all 0.0 for an empty list).
    """
    if len(values) == 0:
        return {"mean": 0.0, "median": 0.0, "std": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "median": float(np.median(arr)), "std": float(arr.std())}


def write_timing_entry(output_dir: str, key: str, entry: dict) -> str:
    """Store one evaluation's timings under ``key`` in ``output_dir/timing.json``.

    ``timing.json`` sits next to the evaluation datapacks it describes, and ``key`` is the
    datapack prefix of that evaluation (e.g. ``coarse_loc``, ``pose_refinement_mast3r``), so
    the timings of every ``<key>*_eval.json`` in the directory are found under ``timing.json[key]``.
    Entries of other keys (other stages / refiners) already in the file are kept.

    Args:
        output_dir: Directory holding the evaluation datapacks.
        key: Datapack prefix of the evaluation.
        entry: JSON-serialisable timing record.

    Returns:
        Path of the written ``timing.json``.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, TIMING_FILENAME)
    timings = {}
    if os.path.exists(path):
        with open(path, "r") as f:
            timings = json.load(f)
    timings[key] = entry
    with open(path, "w") as f:
        json.dump(timings, f, indent=4)
    return path
