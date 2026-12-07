"""Native CUPTI Hardware Event System (HES) collector and attribution module.

Compiles and loads ``csrc/cupti_hes.cpp`` via ``ctypes`` so HES can be armed
after ``cuInit(0)`` and *before* PyTorch initializes a CUDA context. During an
active capture window, ``ModelRunner.forward`` wraps each forward pass in
``cupti_hes_step_range(step_name)``, pushing a monotonic external correlation
ID via ``cuptiActivityPushExternalCorrelationId``. CUPTI records hardware
kernel timestamps (HES) and pairs both Eager kernels and CUDA Graph replays
back to their submitting forward step without starting Kineto / Torch Profiler.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

AMBIGUOUS_STEP_ID = (1 << 64) - 1
_HES_CAPTURE_ACTIVE = False


class _CStatus(ctypes.Structure):
    _fields_ = [
        ("armed", ctypes.c_uint32),
        ("active", ctypes.c_uint32),
        ("hes_enabled", ctypes.c_uint32),
        ("header_version", ctypes.c_uint32),
        ("library_version", ctypes.c_uint32),
        ("last_cupti_status", ctypes.c_int32),
        ("last_cuda_status", ctypes.c_int32),
        ("mode", ctypes.c_char * 32),
        ("cupti_library_path", ctypes.c_char * 512),
        ("detail", ctypes.c_char * 256),
    ]


class _CKernelRecord(ctypes.Structure):
    _fields_ = [
        ("start_ns", ctypes.c_uint64),
        ("end_ns", ctypes.c_uint64),
        ("step_id", ctypes.c_uint64),
        ("graph_node_id", ctypes.c_uint64),
        ("device_id", ctypes.c_uint32),
        ("context_id", ctypes.c_uint32),
        ("stream_id", ctypes.c_uint32),
        ("correlation_id", ctypes.c_uint32),
        ("graph_id", ctypes.c_uint32),
        ("name_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _CSnapshotMeta(ctypes.Structure):
    _fields_ = [
        ("window_start_ns", ctypes.c_uint64),
        ("window_end_ns", ctypes.c_uint64),
        ("dropped_records", ctypes.c_uint64),
        ("truncated_records", ctypes.c_uint64),
        ("state_errors", ctypes.c_uint64),
        ("parse_errors", ctypes.c_uint64),
        ("buffer_errors", ctypes.c_uint64),
        ("total_kernel_records", ctypes.c_uint64),
        ("num_records", ctypes.c_uint64),
        ("num_names", ctypes.c_uint64),
        ("hes_enabled", ctypes.c_uint32),
        ("header_version", ctypes.c_uint32),
        ("library_version", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("mode", ctypes.c_char * 32),
        ("cupti_library_path", ctypes.c_char * 512),
        ("detail", ctypes.c_char * 256),
    ]


@dataclass(frozen=True)
class CuptiHesStatus:
    armed: bool
    active: bool
    hes_enabled: bool
    mode: str
    header_version: int
    library_version: int
    cupti_library_path: str
    detail: str
    last_cupti_status: int = 0
    last_cuda_status: int = 0


@dataclass(frozen=True)
class CuptiKernelRecord:
    name: str
    device_id: int
    context_id: int
    stream_id: int
    correlation_id: int
    start_ns: int
    end_ns: int
    step_id: int = 0
    graph_id: int = 0
    graph_node_id: int = 0
    valid_timestamp: bool = True


@dataclass(frozen=True)
class CuptiHesSnapshot:
    window_start_ns: int
    window_end_ns: int
    hes_enabled: bool
    mode: str
    header_version: int
    library_version: int
    cupti_library_path: str
    detail: str
    dropped_records: int
    truncated_records: int
    state_errors: int
    parse_errors: int
    buffer_errors: int
    total_kernel_records: int
    records: Tuple[CuptiKernelRecord, ...]
    step_names: Dict[int, str] = field(default_factory=dict)
    sync_error: Optional[str] = None


def merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent intervals into sorted disjoint ranges."""
    merged: List[Tuple[int, int]] = []
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, stop))
        elif stop > merged[-1][1]:
            merged[-1] = (merged[-1][0], stop)
    return merged


def interval_union_ns(intervals: Iterable[Tuple[int, int]]) -> int:
    """Length of an interval union in nanoseconds across overlapping streams."""
    return sum(stop - start for start, stop in merge_intervals(intervals))


def _decode_cstr(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace").rstrip("\x00")


def _status_from_c(st: _CStatus) -> CuptiHesStatus:
    return CuptiHesStatus(
        armed=bool(st.armed),
        active=bool(st.active),
        hes_enabled=bool(st.hes_enabled),
        mode=_decode_cstr(st.mode),
        header_version=int(st.header_version),
        library_version=int(st.library_version),
        cupti_library_path=_decode_cstr(st.cupti_library_path),
        detail=_decode_cstr(st.detail),
        last_cupti_status=int(st.last_cupti_status),
        last_cuda_status=int(st.last_cuda_status),
    )


def _find_loaded_cupti_in_proc_maps() -> Optional[str]:
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return None
    try:
        for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "libcupti.so" in line:
                parts = line.split()
                if parts and parts[-1].startswith("/") and Path(parts[-1]).exists():
                    return parts[-1]
    except OSError:
        return None
    return None


def find_cupti_paths(cuda_home: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Locate CUPTI header, libcupti shared library, and CUDA driver stub dir."""
    root = cuda_home or os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not root:
        nvcc = shutil.which("nvcc")
        root = str(Path(nvcc).parent.parent) if nvcc else "/usr/local/cuda"
    cuda_root = Path(root)

    include_candidates: List[Path] = [
        cuda_root / "extras" / "CUPTI" / "include",
        cuda_root / "include",
        cuda_root / "targets" / "x86_64-linux" / "include",
        cuda_root / "targets" / "sbsa-linux" / "include",
    ]
    lib_candidates: List[Path] = [
        cuda_root / "extras" / "CUPTI" / "lib64",
        cuda_root / "targets" / "x86_64-linux" / "lib",
        cuda_root / "targets" / "sbsa-linux" / "lib",
        cuda_root / "lib64",
    ]
    stub_candidates: List[Path] = [
        cuda_root / "lib64" / "stubs",
        cuda_root / "targets" / "x86_64-linux" / "lib" / "stubs",
        cuda_root / "targets" / "sbsa-linux" / "lib" / "stubs",
    ]

    # Probe pip-installed NVIDIA CUDA / CUPTI wheels (CUDA 13 uses nvidia.cu13,
    # CUDA 12 uses nvidia.cuda_cupti).
    try:
        import importlib.util

        for pkg_name in ("nvidia.cu13", "nvidia.cuda_cupti"):
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.submodule_search_locations:
                pkg_root = Path(next(iter(spec.submodule_search_locations)))
                include_candidates.insert(0, pkg_root / "include")
                lib_candidates.insert(0, pkg_root / "lib")
    except Exception:
        pass

    # If libcupti.so is already mapped in this process (e.g. via torch),
    # prioritize it and its sibling include directory so header and library
    # versions match.
    loaded_cupti = _find_loaded_cupti_in_proc_maps()
    if loaded_cupti:
        loaded_path = Path(loaded_cupti)
        lib_candidates.insert(0, loaded_path.parent)
        sibling_inc = loaded_path.parent.parent / "include"
        if sibling_inc.is_dir():
            include_candidates.insert(0, sibling_inc)

    cupti_lib_dir: Optional[str] = None
    cupti_so: Optional[str] = None
    if loaded_cupti and Path(loaded_cupti).exists():
        cupti_so = loaded_cupti
        cupti_lib_dir = str(Path(loaded_cupti).parent)
    else:
        for cand in lib_candidates:
            if not cand.is_dir():
                continue
            for soname in ("libcupti.so.13", "libcupti.so.12", "libcupti.so"):
                candidate_so = cand / soname
                if candidate_so.exists():
                    cupti_lib_dir = str(cand)
                    cupti_so = str(candidate_so)
                    break
            if cupti_so:
                break

    # Prefer headers adjacent to the selected libcupti.so before other candidates.
    if cupti_so:
        so_root = Path(cupti_so).resolve().parent.parent
        for rel in ("include", "extras/CUPTI/include"):
            adj = so_root / rel
            if adj.is_dir():
                include_candidates.insert(0, adj)

    cupti_include: Optional[str] = None
    for cand in include_candidates:
        if (cand / "cupti.h").is_file():
            cupti_include = str(cand)
            break

    cuda_include: Optional[str] = None
    for cand in [
        *include_candidates,
        cuda_root / "include",
        cuda_root / "targets" / "x86_64-linux" / "include",
        cuda_root / "targets" / "sbsa-linux" / "include",
    ]:
        if (cand / "cuda.h").is_file():
            cuda_include = str(cand)
            break

    cuda_stubs: Optional[str] = None
    for cand in stub_candidates:
        if (cand / "libcuda.so").exists():
            cuda_stubs = str(cand)
            break

    return {
        "cuda_root": str(cuda_root),
        "cuda_include": cuda_include,
        "cupti_include": cupti_include,
        "cupti_lib_dir": cupti_lib_dir,
        "cupti_so": cupti_so,
        "cuda_stubs": cuda_stubs,
    }


def _default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "sglang" / "cupti_hes"


def build_cupti_hes_library(
    *,
    cuda_home: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    force_rebuild: bool = False,
) -> Tuple[Path, Dict[str, Optional[str]]]:
    """Compile ``csrc/cupti_hes.cpp`` into a cached shared library."""
    src_path = Path(__file__).resolve().parent / "csrc" / "cupti_hes.cpp"
    if not src_path.is_file():
        raise FileNotFoundError(f"CUPTI HES C++ source missing: {src_path}")

    paths = find_cupti_paths(cuda_home=cuda_home)
    if not paths["cupti_include"] or not paths["cuda_include"] or not paths["cupti_so"]:
        raise RuntimeError(
            "CUPTI build prerequisites missing "
            f"(cupti.h, cuda.h, or libcupti.so): {paths}"
        )

    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if not cxx:
        raise RuntimeError("No C++ compiler found (CXX / c++ / g++)")

    inc_dir = Path(paths["cupti_include"])
    hasher = hashlib.sha256()
    hasher.update(src_path.read_bytes())
    for hdr_name in ("cupti.h", "cupti_version.h", "cupti_activity.h"):
        hdr_path = inc_dir / hdr_name
        if hdr_path.is_file():
            hasher.update(hdr_name.encode())
            hasher.update(hdr_path.read_bytes())
    so_real = Path(paths["cupti_so"]).resolve()
    so_stat = so_real.stat() if so_real.exists() else None
    so_sig = f"{so_real}|{so_stat.st_size if so_stat else 0}"
    hasher.update(
        f"{platform.machine()}|{cxx}|{paths['cupti_include']}|{so_sig}".encode()
    )
    digest = hasher.hexdigest()[:16]

    out_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"libcupti_hes_{digest}.so"

    if so_path.is_file() and not force_rebuild:
        return so_path, paths

    cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        f"-I{paths['cupti_include']}",
    ]
    if paths["cuda_include"] != paths["cupti_include"]:
        cmd.append(f"-I{paths['cuda_include']}")
    cmd.append(str(src_path))

    # Link directly against the discovered libcupti shared object (or -L/-lcupti)
    # and the CUDA driver stub; never put the stub directory into RPATH.
    cupti_so_path = Path(paths["cupti_so"])
    if paths["cupti_lib_dir"]:
        cmd.append(f"-L{paths['cupti_lib_dir']}")
    if paths["cuda_stubs"]:
        cmd.append(f"-L{paths['cuda_stubs']}")
    if cupti_so_path.name == "libcupti.so":
        cmd.append("-lcupti")
    else:
        cmd.append(f"-l:{cupti_so_path.name}")
    cmd.extend(["-lcuda", "-ldl", "-pthread"])

    fd, tmp_name = tempfile.mkstemp(prefix=".libcupti_hes_", suffix=".so", dir=out_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd.extend(["-o", str(tmp_path)])
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120, check=False
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Failed to compile CUPTI HES library ({' '.join(cmd)}):\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
        tmp_path.replace(so_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return so_path, paths


class _NativeCuptiHesBackend:
    """Thin ctypes wrapper around ``libcupti_hes_*.so``."""

    def __init__(self, so_path: Path, cupti_so: Optional[str] = None) -> None:
        # Reuse an already-mapped libcupti (e.g. from torch) if present,
        # otherwise pre-load libcupti with RTLD_GLOBAL so subsequent torch
        # imports share the same CUPTI instance.
        loaded_cupti = _find_loaded_cupti_in_proc_maps()
        if loaded_cupti is None and cupti_so and Path(cupti_so).exists():
            ctypes.CDLL(cupti_so, mode=ctypes.RTLD_GLOBAL)

        lib = ctypes.CDLL(str(so_path))
        lib.sglang_cupti_hes_status.argtypes = [ctypes.POINTER(_CStatus)]
        lib.sglang_cupti_hes_status.restype = ctypes.c_int

        lib.sglang_cupti_hes_arm.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_CStatus),
        ]
        lib.sglang_cupti_hes_arm.restype = ctypes.c_int

        lib.sglang_cupti_hes_start.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.sglang_cupti_hes_start.restype = ctypes.c_int

        lib.sglang_cupti_hes_push_step.argtypes = [ctypes.c_uint64]
        lib.sglang_cupti_hes_push_step.restype = ctypes.c_int

        lib.sglang_cupti_hes_pop_step.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.sglang_cupti_hes_pop_step.restype = ctypes.c_int

        lib.sglang_cupti_hes_stop.argtypes = [ctypes.POINTER(_CSnapshotMeta)]
        lib.sglang_cupti_hes_stop.restype = ctypes.c_int

        lib.sglang_cupti_hes_snapshot_records.argtypes = [
            ctypes.POINTER(ctypes.c_uint64)
        ]
        lib.sglang_cupti_hes_snapshot_records.restype = ctypes.POINTER(_CKernelRecord)

        lib.sglang_cupti_hes_snapshot_names.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.sglang_cupti_hes_snapshot_names.restype = ctypes.POINTER(ctypes.c_char_p)

        lib.sglang_cupti_hes_shutdown.argtypes = []
        lib.sglang_cupti_hes_shutdown.restype = ctypes.c_int
        self._lib = lib

    def status(self) -> CuptiHesStatus:
        st = _CStatus()
        self._lib.sglang_cupti_hes_status(ctypes.byref(st))
        return _status_from_c(st)

    def arm(self, *, request_hes: bool, allow_fallback: bool) -> CuptiHesStatus:
        st = _CStatus()
        rc = self._lib.sglang_cupti_hes_arm(
            int(request_hes), int(allow_fallback), ctypes.byref(st)
        )
        status = _status_from_c(st)
        if rc != 0:
            raise RuntimeError(
                f"CUPTI HES arm failed (rc={rc}, mode={status.mode}): {status.detail}"
            )
        return status

    def start(self, *, max_records: int, buffer_size_bytes: int) -> None:
        rc = self._lib.sglang_cupti_hes_start(max_records, buffer_size_bytes)
        if rc != 0:
            st = self.status()
            raise RuntimeError(f"CUPTI HES start failed (rc={rc}): {st.detail}")

    def push_step(self, step_id: int) -> int:
        return int(self._lib.sglang_cupti_hes_push_step(step_id))

    def pop_step(self) -> Tuple[int, int]:
        popped = ctypes.c_uint64(0)
        rc = int(self._lib.sglang_cupti_hes_pop_step(ctypes.byref(popped)))
        return rc, int(popped.value)

    def stop(self, step_names: Dict[int, str]) -> CuptiHesSnapshot:
        meta = _CSnapshotMeta()
        rc = self._lib.sglang_cupti_hes_stop(ctypes.byref(meta))
        detail = _decode_cstr(meta.detail)
        if rc != 0:
            raise RuntimeError(f"CUPTI HES stop failed (rc={rc}): {detail}")

        n_names = ctypes.c_uint64(0)
        names_ptr = self._lib.sglang_cupti_hes_snapshot_names(ctypes.byref(n_names))
        names: List[str] = []
        for i in range(int(n_names.value)):
            raw = names_ptr[i]
            names.append(raw.decode("utf-8", errors="replace") if raw else "")

        n_recs = ctypes.c_uint64(0)
        recs_ptr = self._lib.sglang_cupti_hes_snapshot_records(ctypes.byref(n_recs))
        records: List[CuptiKernelRecord] = []
        for i in range(int(n_recs.value)):
            r = recs_ptr[i]
            name = names[r.name_id] if r.name_id < len(names) else ""
            records.append(
                CuptiKernelRecord(
                    name=name,
                    device_id=int(r.device_id),
                    context_id=int(r.context_id),
                    stream_id=int(r.stream_id),
                    correlation_id=int(r.correlation_id),
                    start_ns=int(r.start_ns),
                    end_ns=int(r.end_ns),
                    step_id=int(r.step_id),
                    graph_id=int(r.graph_id),
                    graph_node_id=int(r.graph_node_id),
                    valid_timestamp=bool(r.flags & 1),
                )
            )

        return CuptiHesSnapshot(
            window_start_ns=int(meta.window_start_ns),
            window_end_ns=int(meta.window_end_ns),
            hes_enabled=bool(meta.hes_enabled),
            mode=_decode_cstr(meta.mode),
            header_version=int(meta.header_version),
            library_version=int(meta.library_version),
            cupti_library_path=_decode_cstr(meta.cupti_library_path),
            detail=detail,
            dropped_records=int(meta.dropped_records),
            truncated_records=int(meta.truncated_records),
            state_errors=int(meta.state_errors),
            parse_errors=int(meta.parse_errors),
            buffer_errors=int(meta.buffer_errors),
            total_kernel_records=int(meta.total_kernel_records),
            records=tuple(records),
            step_names=dict(step_names),
        )

    def shutdown(self) -> None:
        self._lib.sglang_cupti_hes_shutdown()


def summarize_hes_snapshot(snapshot: CuptiHesSnapshot) -> dict:
    """Summarize per-device GPU kernel busy union and per-step attribution."""
    valid_records = [
        r for r in snapshot.records if r.valid_timestamp and r.end_ns > r.start_ns
    ]
    invalid_records = len(snapshot.records) - len(valid_records)

    if snapshot.window_end_ns > snapshot.window_start_ns:
        win_start = snapshot.window_start_ns
        win_end = snapshot.window_end_ns
        window_source = "cupti_capture"
    elif valid_records:
        win_start = min(r.start_ns for r in valid_records)
        win_end = max(r.end_ns for r in valid_records)
        window_source = "observed_kernel_envelope"
    else:
        win_start = win_end = 0
        window_source = "unavailable"
    window_ns = max(0, win_end - win_start)

    by_device: Dict[int, List[CuptiKernelRecord]] = defaultdict(list)
    for r in valid_records:
        by_device[r.device_id].append(r)

    devices = []
    for dev, recs in sorted(by_device.items()):
        clipped = [
            (max(r.start_ns, win_start), min(r.end_ns, win_end))
            for r in recs
            if r.start_ns < win_end and r.end_ns > win_start
        ]
        busy = interval_union_ns(clipped)
        graph_count = sum(1 for r in recs if r.graph_id != 0)
        devices.append(
            {
                "device": dev,
                "kernel_records": len(recs),
                "eager_kernel_records": len(recs) - graph_count,
                "graph_kernel_records": graph_count,
                "kernels_started_in_window": sum(
                    1 for r in recs if win_start <= r.start_ns < win_end
                ),
                "kernel_busy_union_ns": busy,
                "kernel_time_sum_in_window_ns": sum(b - a for a, b in clipped),
                "uncovered_ns": max(0, window_ns - busy),
                "dropped_records": snapshot.dropped_records,
            }
        )

    matched = 0
    unmatched = 0
    ambiguous = 0
    grouped: Dict[Tuple[int, int], List[CuptiKernelRecord]] = defaultdict(list)
    for r in valid_records:
        if r.step_id == AMBIGUOUS_STEP_ID:
            ambiguous += 1
        elif r.step_id > 0:
            matched += 1
            grouped[(r.step_id, r.device_id)].append(r)
        else:
            unmatched += 1

    steps = []
    matched_step_ids = set()
    for (step_id, dev), recs in sorted(
        grouped.items(),
        key=lambda kv: (
            max(r.end_ns for r in kv[1]),
            kv[0][0],
            kv[0][1],
        ),
    ):
        matched_step_ids.add(step_id)
        per_kernel: Dict[str, List[int]] = defaultdict(list)
        for r in recs:
            per_kernel[r.name].append(r.end_ns - r.start_ns)
        top_kernels = sorted(
            (
                {
                    "name": kname,
                    "count": len(durs),
                    "total_ns": sum(durs),
                }
                for kname, durs in per_kernel.items()
            ),
            key=lambda item: (-item["total_ns"], item["name"]),
        )[:5]
        graph_count = sum(1 for r in recs if r.graph_id != 0)
        steps.append(
            {
                "step_id": step_id,
                "name": snapshot.step_names.get(step_id, f"step-{step_id}"),
                "device": dev,
                "kernel_count": len(recs),
                "eager_kernel_count": len(recs) - graph_count,
                "graph_kernel_count": graph_count,
                "device_start_ns": min(r.start_ns for r in recs),
                "device_end_ns": max(r.end_ns for r in recs),
                "kernel_busy_union_ns": interval_union_ns(
                    (r.start_ns, r.end_ns) for r in recs
                ),
                "kernel_time_sum_ns": sum(r.end_ns - r.start_ns for r in recs),
                "top_kernels": top_kernels,
            }
        )

    annotated_steps = len(snapshot.step_names)
    steps_without_kernels = sum(
        1 for sid in snapshot.step_names if sid not in matched_step_ids
    )

    return {
        "schema_version": 1,
        "collector": "cupti_hes",
        "timestamp_mode": snapshot.mode,
        "hes_enabled": snapshot.hes_enabled,
        "clock_domain": "cupti_timestamp_ns",
        "collection_mode": "window",
        "window_source": window_source,
        "window_start_ns": win_start,
        "window_end_ns": win_end,
        "window_ns": window_ns,
        "busy_scope": "union_of_observed_kernel_intervals",
        "uncovered_scope": "capture_time_without_observed_kernels",
        "cupti_header_version": snapshot.header_version,
        "cupti_library_version": snapshot.library_version,
        "cupti_library_path": snapshot.cupti_library_path,
        "detail": snapshot.detail,
        "total_kernel_records": snapshot.total_kernel_records,
        "retained_kernel_records": len(snapshot.records),
        "invalid_timestamp_records": invalid_records,
        "dropped_records": snapshot.dropped_records,
        "truncated_records": snapshot.truncated_records,
        "state_errors": snapshot.state_errors,
        "parse_errors": snapshot.parse_errors,
        "buffer_errors": snapshot.buffer_errors,
        "sync_error": snapshot.sync_error,
        "incomplete": bool(
            snapshot.dropped_records
            or snapshot.truncated_records
            or snapshot.state_errors
            or snapshot.parse_errors
            or snapshot.buffer_errors
            or snapshot.sync_error
        ),
        "matched_kernels": matched,
        "unmatched_kernels": unmatched,
        "ambiguous_kernels": ambiguous,
        "annotated_steps": annotated_steps,
        "steps_without_matched_kernels": steps_without_kernels,
        "devices": devices,
        "steps": steps,
    }


def render_hes_step_trace(
    snapshot: CuptiHesSnapshot,
    *,
    max_bytes: int = 8 * 1024 * 1024,
    max_steps: int = 64,
) -> bytes:
    """Render bounded Perfetto-compatible Chrome trace JSON for attributed steps."""
    if not 1 <= max_steps <= 64 or max_bytes <= 0:
        raise ValueError("max_steps must be 1..64 and max_bytes must be positive")

    valid_records = [
        r for r in snapshot.records if r.valid_timestamp and r.end_ns > r.start_ns
    ]
    invalid_records = len(snapshot.records) - len(valid_records)

    by_step_device: Dict[Tuple[int, int], List[CuptiKernelRecord]] = defaultdict(list)
    matched = unmatched = ambiguous = 0
    for r in valid_records:
        if r.step_id == AMBIGUOUS_STEP_ID:
            ambiguous += 1
        elif r.step_id > 0:
            matched += 1
            by_step_device[(r.step_id, r.device_id)].append(r)
        else:
            unmatched += 1

    by_step: Dict[int, List[Tuple[int, List[CuptiKernelRecord]]]] = defaultdict(list)
    for (step_id, dev), recs in sorted(by_step_device.items()):
        by_step[step_id].append((dev, recs))

    step_ids = sorted(
        by_step,
        key=lambda sid: (
            max(r.end_ns for _, recs in by_step[sid] for r in recs),
            sid,
        ),
    )
    count_evicted = max(0, len(step_ids) - max_steps)
    step_ids = step_ids[-max_steps:]
    origin = min(
        (r.start_ns for sid in step_ids for _, recs in by_step[sid] for r in recs),
        default=snapshot.window_start_ns,
    )

    def events_for(sid: int):
        step_name = snapshot.step_names.get(sid, f"step-{sid}")
        for dev, recs in by_step[sid]:
            dev_start = min(r.start_ns for r in recs)
            dev_end = max(r.end_ns for r in recs)
            busy = interval_union_ns((r.start_ns, r.end_ns) for r in recs)
            graph_count = sum(1 for r in recs if r.graph_id != 0)
            yield {
                "ph": "X",
                "cat": "step",
                "name": step_name,
                "pid": dev,
                "tid": f"step-{sid}",
                "ts": (dev_start - origin) / 1000.0,
                "dur": (dev_end - dev_start) / 1000.0,
                "args": {
                    "step_id": sid,
                    "scope": "observed_kernel_envelope",
                    "kernel_busy_union_ns": busy,
                    "kernel_count": len(recs),
                    "graph_kernel_count": graph_count,
                },
            }
            for r in recs:
                yield {
                    "ph": "X",
                    "cat": "kernel",
                    "name": r.name,
                    "pid": dev,
                    "tid": r.stream_id,
                    "ts": (r.start_ns - origin) / 1000.0,
                    "dur": (r.end_ns - r.start_ns) / 1000.0,
                    "args": {
                        "step_id": sid,
                        "correlation": r.correlation_id,
                        "graph_id": r.graph_id,
                        "graph_node_id": r.graph_node_id,
                    },
                }

    def encode(value) -> bytes:
        return json.dumps(
            value, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")

    def trailer(retained: int) -> bytes:
        metadata = {
            "collector": "cupti_hes",
            "timestamp_mode": snapshot.mode,
            "hes_enabled": snapshot.hes_enabled,
            "clock_domain": "cupti_timestamp_ns",
            "time_origin_ns": origin,
            "collection_mode": "window",
            "attribution": "cupti_external_correlation_custom0",
            "matched_kernels": matched,
            "unmatched_kernels": unmatched,
            "ambiguous_kernels": ambiguous,
            "invalid_timestamp_records": invalid_records,
            "dropped_records": snapshot.dropped_records,
            "truncated_records": snapshot.truncated_records,
            "annotated_steps": len(snapshot.step_names),
            "retained_steps": retained,
            "evicted_for_count": count_evicted,
            "evicted_for_bytes": len(step_ids) - retained,
        }
        return b'],"metadata":' + encode(metadata) + b"}"

    prefix = b'{"displayTimeUnit":"ms","traceEvents":['
    groups: List[bytearray] = []
    size = len(prefix)
    for sid in reversed(step_ids):
        tail = trailer(len(groups) + 1)
        group = bytearray()
        for event in events_for(sid):
            encoded = encode(event)
            if (
                size
                + len(group)
                + bool(group)
                + len(encoded)
                + bool(groups)
                + len(tail)
                > max_bytes
            ):
                break
            if group:
                group.extend(b",")
            group.extend(encoded)
        else:
            size += len(group) + bool(groups)
            groups.append(group)
            continue
        break

    tail = trailer(len(groups))
    if size + len(tail) > max_bytes:
        raise ValueError("max_bytes cannot hold CUPTI HES step trace metadata")
    return prefix + b",".join(reversed(groups)) + tail


class CuptiHesCollector:
    """Process-local controller for the native CUPTI HES activity collector."""

    def __init__(self, backend=None) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._active = False
        self._next_step_id = 0
        self._step_names: Dict[int, str] = {}
        self._status: Optional[CuptiHesStatus] = None

    def _ensure_backend(self, cuda_home: Optional[str] = None):
        if self._backend is None:
            so_path, paths = build_cupti_hes_library(cuda_home=cuda_home)
            self._backend = _NativeCuptiHesBackend(so_path, cupti_so=paths["cupti_so"])
        return self._backend

    @property
    def active(self) -> bool:
        return self._active

    def status(self) -> Optional[CuptiHesStatus]:
        if self._backend is None:
            return self._status
        self._status = self._backend.status()
        return self._status

    def arm(
        self,
        *,
        request_hes: bool = True,
        allow_fallback: bool = False,
        cuda_home: Optional[str] = None,
    ) -> CuptiHesStatus:
        with self._lock:
            backend = self._ensure_backend(cuda_home=cuda_home)
            self._status = backend.arm(
                request_hes=request_hes, allow_fallback=allow_fallback
            )
            return self._status

    def start(
        self,
        *,
        max_records: int = 200000,
        buffer_size_bytes: int = 1024 * 1024,
        request_hes: bool = True,
        allow_fallback: bool = False,
    ) -> CuptiHesStatus:
        global _HES_CAPTURE_ACTIVE
        with self._lock:
            if self._active:
                raise RuntimeError("CUPTI HES capture is already active")
            backend = self._ensure_backend()
            st = backend.status()
            if not st.armed:
                st = backend.arm(request_hes=request_hes, allow_fallback=allow_fallback)
            if request_hes and not allow_fallback and not st.hes_enabled:
                raise RuntimeError(
                    "CUPTI HES strict mode requested, but collector is armed in "
                    f"mode={st.mode!r}: {st.detail}"
                )
            self._status = st
            backend.start(max_records=max_records, buffer_size_bytes=buffer_size_bytes)
            # Keep _next_step_id monotonic across capture windows so a delayed
            # push from a previous window can never collide with a new window's ID.
            self._step_names = {}
            self._active = True
            _HES_CAPTURE_ACTIVE = True
            return self._status

    @contextlib.contextmanager
    def step_scope(self, step_name: str):
        if not self._active or self._backend is None:
            yield
            return
        with self._lock:
            if not self._active or self._backend is None:
                yield
                return
            self._next_step_id += 1
            step_id = self._next_step_id
            self._step_names[step_id] = step_name
            pushed = self._backend.push_step(step_id) == 0
        try:
            yield step_id
        finally:
            if pushed:
                self._backend.pop_step()

    def stop(self, *, sync_cuda: bool = True) -> CuptiHesSnapshot:
        global _HES_CAPTURE_ACTIVE
        with self._lock:
            if not self._active or self._backend is None:
                raise RuntimeError("CUPTI HES capture is not active")
            self._active = False
            _HES_CAPTURE_ACTIVE = False
            sync_error: Optional[str] = None
            if sync_cuda:
                try:
                    import torch

                    if torch.cuda.is_available() and torch.cuda.is_initialized():
                        torch.cuda.synchronize()
                except Exception as exc:
                    sync_error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "torch.cuda.synchronize failed before CUPTI HES flush: %s",
                        sync_error,
                    )
            snapshot = self._backend.stop(self._step_names)
            if sync_error is not None:
                snapshot = replace(snapshot, sync_error=sync_error)
            self._status = self._backend.status()
            return snapshot

    def export_snapshot(
        self,
        snapshot: CuptiHesSnapshot,
        output_dir: str | Path,
        stem: str,
        *,
        max_bytes: int = 8 * 1024 * 1024,
        max_steps: int = 64,
    ) -> Tuple[Path, Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / f"{stem}.hes-summary.json"
        steps_path = out_dir / f"{stem}.hes.steps.json"

        summary = summarize_hes_snapshot(snapshot)
        tmp_summary = summary_path.with_name(summary_path.name + ".tmp")
        tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_summary.replace(summary_path)

        steps_bytes = render_hes_step_trace(
            snapshot, max_bytes=max_bytes, max_steps=max_steps
        )
        tmp_steps = steps_path.with_name(steps_path.name + ".tmp")
        tmp_steps.write_bytes(steps_bytes)
        tmp_steps.replace(steps_path)
        return summary_path, steps_path

    def shutdown(self) -> None:
        global _HES_CAPTURE_ACTIVE
        with self._lock:
            self._active = False
            _HES_CAPTURE_ACTIVE = False
            if self._backend is not None:
                self._backend.shutdown()


_GLOBAL_COLLECTOR: Optional[CuptiHesCollector] = None
_GLOBAL_LOCK = threading.Lock()


def get_cupti_hes_collector() -> CuptiHesCollector:
    global _GLOBAL_COLLECTOR
    if _GLOBAL_COLLECTOR is None:
        with _GLOBAL_LOCK:
            if _GLOBAL_COLLECTOR is None:
                _GLOBAL_COLLECTOR = CuptiHesCollector()
                atexit.register(_GLOBAL_COLLECTOR.shutdown)
    return _GLOBAL_COLLECTOR


def arm_cupti_hes_early() -> Optional[CuptiHesStatus]:
    """Arm CUPTI HES before CUDA context initialization in a worker process."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_CUPTI_HES.get():
        return None
    allow_fallback = envs.SGLANG_CUPTI_HES_FALLBACK_SOFTWARE.get()
    collector = get_cupti_hes_collector()
    status = collector.arm(request_hes=True, allow_fallback=allow_fallback)
    logger.info(
        "CUPTI HES armed: mode=%s hes_enabled=%s header=%s "
        "library=%s path=%s detail=%s",
        status.mode,
        status.hes_enabled,
        status.header_version,
        status.library_version,
        status.cupti_library_path,
        status.detail,
    )
    return status


def is_cupti_hes_armed() -> bool:
    """Return True if the process-global CUPTI HES collector currently holds CUPTI."""
    if _GLOBAL_COLLECTOR is None:
        return False
    st = _GLOBAL_COLLECTOR.status()
    return bool(st is not None and st.armed)


def validate_cupti_hes_activities(
    activities: Iterable[str],
    *,
    merge_profiles: bool = False,
    out_of_tree_activity: Optional[str] = None,
    check_armed_conflict: bool = True,
) -> Optional[str]:
    """Validate CUPTI_HES activity constraints; return error message or None."""
    acts = set(activities)
    torch_gpu_acts = {"GPU", "MLU", "XPU"}
    if out_of_tree_activity:
        torch_gpu_acts.add(out_of_tree_activity)
    torch_all_acts = torch_gpu_acts | {"CPU"}

    if "CUPTI_HES" in acts:
        if acts & torch_all_acts:
            return (
                "Cannot combine CUPTI_HES with Torch profiler CPU/GPU activities "
                "in the same capture (CUPTI allows one subscriber per process)."
            )
        if merge_profiles:
            return (
                "merge_profiles=True is not supported with CUPTI_HES "
                "(HES exports per-rank .hes-summary.json and .hes.steps.json)."
            )
        return None

    if check_armed_conflict and (acts & torch_gpu_acts) and is_cupti_hes_armed():
        return (
            "Cannot run Torch GPU profiler while CUPTI HES is armed in this "
            "worker process (CUPTI allows one subscriber per process; unset "
            "SGLANG_CUPTI_HES to use Torch GPU profiler)."
        )
    return None


def cupti_hes_step_range(step_name: str):
    """Zero-overhead fast path when CUPTI HES capture is inactive."""
    if not _HES_CAPTURE_ACTIVE:
        return contextlib.nullcontext()
    return get_cupti_hes_collector().step_scope(step_name)
