"""Unit tests for CUPTI HES collector, aggregation, and SGLang profiler hooks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.observability import cupti_hes, profile_utils
from sglang.srt.observability.cupti_hes import (
    AMBIGUOUS_STEP_ID,
    CuptiHesCollector,
    CuptiHesSnapshot,
    CuptiHesStatus,
    CuptiKernelRecord,
    render_hes_step_trace,
    summarize_hes_snapshot,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCuptiBackend:
    """In-memory fake native CUPTI HES backend for CPU unit tests."""

    def __init__(
        self,
        *,
        hes_supported: bool = True,
        context_exists: bool = False,
        fail_stop: bool = False,
    ) -> None:
        self.hes_supported = hes_supported
        self.context_exists = context_exists
        self.fail_stop = fail_stop
        self.armed = False
        self.active = False
        self.hes_enabled = False
        self.mode = "unarmed"
        self.detail = ""
        self.pushed_steps = []
        self.popped_steps = []
        self.next_records = []
        self.window_start_ns = 1000
        self.window_end_ns = 10000
        self.dropped_records = 0
        self.truncated_records = 0
        self.shutdown_called = False

    def status(self) -> CuptiHesStatus:
        return CuptiHesStatus(
            armed=self.armed,
            active=self.active,
            hes_enabled=self.hes_enabled,
            mode=self.mode,
            header_version=130001,
            library_version=130001,
            cupti_library_path="/usr/local/cuda/lib64/libcupti.so.13",
            detail=self.detail,
        )

    def arm(self, *, request_hes: bool, allow_fallback: bool) -> CuptiHesStatus:
        if request_hes and self.context_exists:
            if not allow_fallback:
                raise RuntimeError("CUDA context already exists before HES arming")
            self.hes_enabled = False
            self.mode = "ordinary"
            self.detail = "fallback_ordinary: cuda context already exists"
        elif request_hes and not self.hes_supported:
            if not allow_fallback:
                raise RuntimeError("cuptiActivityEnableHWTrace failed")
            self.hes_enabled = False
            self.mode = "ordinary"
            self.detail = "fallback_ordinary: unsupported"
        elif request_hes:
            self.hes_enabled = True
            self.mode = "hes"
            self.detail = "ok"
        else:
            self.hes_enabled = False
            self.mode = "ordinary"
            self.detail = "hes_not_requested"
        self.armed = True
        return self.status()

    def start(self, *, max_records: int, buffer_size_bytes: int) -> None:
        self.active = True
        self.pushed_steps = []
        self.popped_steps = []

    def push_step(self, step_id: int) -> int:
        self.pushed_steps.append(step_id)
        return 0

    def pop_step(self):
        sid = self.pushed_steps[-1] if self.pushed_steps else 0
        self.popped_steps.append(sid)
        return 0, sid

    def stop(self, step_names):
        self.active = False
        if self.fail_stop:
            raise RuntimeError("simulated cupti stop failure")
        return CuptiHesSnapshot(
            window_start_ns=self.window_start_ns,
            window_end_ns=self.window_end_ns,
            hes_enabled=self.hes_enabled,
            mode=self.mode,
            header_version=130001,
            library_version=130001,
            cupti_library_path="/usr/local/cuda/lib64/libcupti.so.13",
            detail=self.detail,
            dropped_records=self.dropped_records,
            truncated_records=self.truncated_records,
            state_errors=0,
            parse_errors=0,
            buffer_errors=0,
            total_kernel_records=len(self.next_records) + self.truncated_records,
            records=tuple(self.next_records),
            step_names=dict(step_names),
        )

    def shutdown(self) -> None:
        self.active = False
        self.armed = False
        self.shutdown_called = True


class TestCuptiHesAggregation(unittest.TestCase):
    def test_multi_stream_union_graph_breakdown_and_step_attribution(self):
        snapshot = CuptiHesSnapshot(
            window_start_ns=1000,
            window_end_ns=10000,
            hes_enabled=True,
            mode="hes",
            header_version=130001,
            library_version=130001,
            cupti_library_path="/usr/local/cuda/lib64/libcupti.so.13",
            detail="ok",
            dropped_records=0,
            truncated_records=2,
            state_errors=0,
            parse_errors=0,
            buffer_errors=0,
            total_kernel_records=9,
            records=(
                # Step 1 (Eager) on dev 0: overlapping streams [500, 3000], [2000, 4000]
                CuptiKernelRecord("gemm_eager", 0, 1, 7, 10, 500, 3000, step_id=1),
                CuptiKernelRecord("norm_eager", 0, 1, 8, 11, 2000, 4000, step_id=1),
                # Step 2 (CUDA Graph replay) on dev 0: [5000, 8000]
                CuptiKernelRecord(
                    "graph_attn",
                    0,
                    1,
                    7,
                    12,
                    5000,
                    8000,
                    step_id=2,
                    graph_id=42,
                    graph_node_id=99,
                ),
                # Unmatched kernel on dev 0: [8500, 12000] (clipped to 10000)
                CuptiKernelRecord("aux_copy", 0, 1, 7, 13, 8500, 12000, step_id=0),
                # Ambiguous correlation on dev 0: [4200, 4400]
                CuptiKernelRecord(
                    "ambig_k", 0, 1, 7, 14, 4200, 4400, step_id=AMBIGUOUS_STEP_ID
                ),
                # Invalid timestamp kernel (excluded from timing, counted explicitly)
                CuptiKernelRecord(
                    "bad_ts", 0, 1, 7, 15, 0, 0, step_id=1, valid_timestamp=False
                ),
                # Separate device 1 kernel attributed to step 2
                CuptiKernelRecord(
                    "dev1_k", 1, 2, 7, 16, 5500, 7500, step_id=2, graph_id=43
                ),
            ),
            step_names={
                1: "step[EXTEND bs=1 toks=16]",
                2: "step[DECODE bs=4]",
                3: "step[DECODE bs=1]",
            },
        )
        summary = summarize_hes_snapshot(snapshot)
        self.assertTrue(summary["hes_enabled"])
        self.assertEqual(summary["timestamp_mode"], "hes")
        self.assertEqual(summary["window_source"], "cupti_capture")
        self.assertEqual(summary["window_ns"], 9000)
        self.assertEqual(summary["invalid_timestamp_records"], 1)
        self.assertEqual(summary["dropped_records"], 0)
        self.assertEqual(summary["truncated_records"], 2)
        self.assertEqual(summary["matched_kernels"], 4)
        self.assertEqual(summary["unmatched_kernels"], 1)
        self.assertEqual(summary["ambiguous_kernels"], 1)
        self.assertEqual(summary["annotated_steps"], 3)
        self.assertEqual(summary["steps_without_matched_kernels"], 1)

        dev0, dev1 = summary["devices"]
        # dev0 clipped intervals:
        # [1000, 3000], [2000, 4000], [4200, 4400], [5000, 8000], [8500, 10000]
        # union = 3000 + 200 + 3000 + 1500 = 7700
        self.assertEqual(dev0["kernel_records"], 5)
        self.assertEqual(dev0["graph_kernel_records"], 1)
        self.assertEqual(dev0["eager_kernel_records"], 4)
        self.assertEqual(dev0["kernels_started_in_window"], 4)
        self.assertEqual(dev0["kernel_busy_union_ns"], 7700)
        self.assertEqual(dev0["kernel_time_sum_in_window_ns"], 8700)
        self.assertEqual(dev0["uncovered_ns"], 1300)
        self.assertEqual(dev1["kernel_busy_union_ns"], 2000)
        self.assertEqual(dev1["graph_kernel_records"], 1)

        by_step_dev = {(s["step_id"], s["device"]): s for s in summary["steps"]}
        self.assertEqual(by_step_dev[(1, 0)]["kernel_busy_union_ns"], 3500)
        self.assertEqual(by_step_dev[(2, 0)]["graph_kernel_count"], 1)
        self.assertEqual(by_step_dev[(2, 1)]["graph_kernel_count"], 1)

    def test_render_step_trace_enforces_exact_utf8_byte_budget_and_keeps_all_devices(
        self,
    ):
        recs = []
        names = {}
        for sid in range(1, 5):
            names[sid] = f"step[DECODE bs={sid}]"
            kname = "算子" * (200 if sid == 4 else 1)
            recs.append(
                CuptiKernelRecord(
                    kname, 0, 1, 7, sid * 10, sid * 1000, sid * 1000 + 500, step_id=sid
                )
            )
            recs.append(
                CuptiKernelRecord(
                    kname,
                    1,
                    2,
                    7,
                    sid * 10 + 1,
                    sid * 1000 + 100,
                    sid * 1000 + 600,
                    step_id=sid,
                    graph_id=7,
                )
            )
        snap = CuptiHesSnapshot(
            window_start_ns=1000,
            window_end_ns=6000,
            hes_enabled=True,
            mode="hes",
            header_version=130001,
            library_version=130001,
            cupti_library_path="/lib/libcupti.so.13",
            detail="ok",
            dropped_records=0,
            truncated_records=0,
            state_errors=0,
            parse_errors=0,
            buffer_errors=0,
            total_kernel_records=len(recs),
            records=tuple(recs),
            step_names=names,
        )
        full = render_hes_step_trace(snap, max_bytes=32000, max_steps=64)
        self.assertEqual(full, render_hes_step_trace(snap, max_bytes=len(full)))
        clipped = json.loads(render_hes_step_trace(snap, max_bytes=len(full) - 1))
        self.assertEqual(clipped["metadata"]["retained_steps"], 3)
        self.assertEqual(clipped["metadata"]["evicted_for_bytes"], 1)
        # Every retained step keeps both device 0 and device 1.
        for sid in (2, 3, 4):
            devs = {
                e["pid"]
                for e in clipped["traceEvents"]
                if e["cat"] == "kernel" and e["args"]["step_id"] == sid
            }
            self.assertEqual(devs, {0, 1})

        with self.assertRaises(ValueError):
            render_hes_step_trace(snap, max_bytes=16)


class TestCuptiHesCollectorAndProfilerHooks(unittest.TestCase):
    def test_strict_hes_vs_fallback_and_multi_cycle_capture(self):
        strict_backend = _FakeCuptiBackend(hes_supported=False)
        strict_collector = CuptiHesCollector(backend=strict_backend)
        with self.assertRaises(RuntimeError):
            strict_collector.arm(request_hes=True, allow_fallback=False)

        fallback_backend = _FakeCuptiBackend(context_exists=True)
        fallback_collector = CuptiHesCollector(backend=fallback_backend)
        st = fallback_collector.arm(request_hes=True, allow_fallback=True)
        self.assertTrue(st.armed)
        self.assertFalse(st.hes_enabled)
        self.assertEqual(st.mode, "ordinary")

        # Two consecutive start -> step_scope -> stop cycles on a healthy HES backend.
        hes_backend = _FakeCuptiBackend(hes_supported=True)
        collector = CuptiHesCollector(backend=hes_backend)
        collector.arm(request_hes=True, allow_fallback=False)
        for cycle in (1, 2):
            hes_backend.next_records = [
                CuptiKernelRecord(
                    f"kernel_cycle_{cycle}",
                    0,
                    1,
                    7,
                    cycle,
                    2000,
                    3000,
                    step_id=cycle,
                    graph_id=1 if cycle == 2 else 0,
                )
            ]
            collector.start()
            with collector.step_scope(f"step[DECODE bs={cycle}]") as sid:
                self.assertEqual(sid, cycle)
            snap = collector.stop(sync_cuda=False)
            self.assertTrue(snap.hes_enabled)
            self.assertEqual(hes_backend.pushed_steps, [cycle])
            self.assertEqual(hes_backend.popped_steps, [cycle])
            summary = summarize_hes_snapshot(snap)
            self.assertEqual(summary["matched_kernels"], 1)
            self.assertEqual(summary["steps"][0]["name"], f"step[DECODE bs={cycle}]")
        collector.shutdown()
        self.assertTrue(hes_backend.shutdown_called)

    def test_v1_and_v2_profiler_hooks_export_and_reject_kineto_combo(self):
        ranks = SimpleNamespace(tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1)
        for legacy in (True, False):
            with self.subTest(legacy=legacy), TemporaryDirectory() as tmp:
                backend = _FakeCuptiBackend(hes_supported=True)
                backend.next_records = [
                    CuptiKernelRecord(
                        "decode_kernel",
                        0,
                        1,
                        7,
                        101,
                        2000,
                        5000,
                        step_id=1,
                        graph_id=9,
                    )
                ]
                collector = CuptiHesCollector(backend=backend)
                collector.arm(request_hes=True, allow_fallback=False)

                if legacy:
                    manager = SchedulerProfilerManager.__new__(SchedulerProfilerManager)
                    manager.profile_in_progress = False
                    manager.torch_profiler = None
                    manager.rpd_profiler = None
                    manager.cupti_hes_collector = None
                    manager.torch_profiler_output_dir = Path(tmp)
                    manager.torch_profiler_with_stack = False
                    manager.torch_profiler_record_shapes = False
                    manager.profile_prefix = ""
                    manager.profile_id = "hes-v1"
                    manager.profiler_activities = ["CUPTI_HES"]
                    manager.dp_tp_cpu_group = None
                    manager.merge_profiles = False
                    manager.detailed_annotations = False
                    module = "sglang.srt.managers.scheduler_components.profiler_manager"

                    with (
                        patch.object(
                            cupti_hes, "get_cupti_hes_collector", return_value=collector
                        ),
                        patch(module + ".get_parallel", return_value=ranks),
                        patch(module + ".torch.distributed.barrier") as barrier,
                        patch.object(
                            collector,
                            "stop",
                            side_effect=lambda c=collector: CuptiHesCollector.stop(
                                c, sync_cuda=False
                            ),
                        ),
                    ):
                        # Mutual exclusion with GPU Torch profiler.
                        manager.profiler_activities = ["CUPTI_HES", "GPU"]
                        bad_out = manager._start_profile()
                        self.assertFalse(bad_out.success)
                        self.assertIn("CUPTI_HES", bad_out.message)

                        manager.profiler_activities = ["CUPTI_HES"]
                        ok_out = manager._start_profile()
                        self.assertTrue(ok_out.success)
                        with collector.step_scope("step[DECODE bs=2]"):
                            pass
                        stop_out = manager._stop_profile()
                        self.assertTrue(stop_out.success)
                        barrier.assert_called_once_with(None)
                else:
                    with self.assertRaises(ValueError):
                        profile_utils._ProfilerBase.create(
                            activities=["CUPTI_HES", "GPU"],
                            with_stack=False,
                            record_shapes=False,
                            output_dir=tmp,
                            output_prefix="",
                            output_suffix="",
                            profile_id="bad",
                            cpu_group=None,
                            first_rank_in_node=True,
                        )
                    prof = profile_utils._ProfilerBase.create(
                        activities=["CUPTI_HES"],
                        with_stack=False,
                        record_shapes=False,
                        output_dir=tmp,
                        output_prefix="",
                        output_suffix="",
                        profile_id="hes-v2",
                        cpu_group=None,
                        first_rank_in_node=True,
                    )
                    with (
                        patch.object(
                            cupti_hes, "get_cupti_hes_collector", return_value=collector
                        ),
                        patch(
                            "sglang.srt.observability.profile_utils.get_parallel",
                            return_value=ranks,
                        ),
                        patch(
                            "sglang.srt.observability.profile_utils.torch.distributed.barrier"
                        ) as barrier,
                        patch.object(
                            collector,
                            "stop",
                            side_effect=lambda c=collector: CuptiHesCollector.stop(
                                c, sync_cuda=False
                            ),
                        ),
                    ):
                        prof.start()
                        with collector.step_scope("step[DECODE bs=2]"):
                            pass
                        prof.stop()
                        barrier.assert_called_once_with(None)

                summary_files = list(Path(tmp).glob("*.hes-summary.json"))
                steps_files = list(Path(tmp).glob("*.hes.steps.json"))
                self.assertEqual(len(summary_files), 1)
                self.assertEqual(len(steps_files), 1)
                summary = json.loads(summary_files[0].read_text())
                self.assertEqual(summary["devices"][0]["kernel_busy_union_ns"], 3000)
                self.assertEqual(summary["devices"][0]["graph_kernel_records"], 1)
                steps_doc = json.loads(steps_files[0].read_bytes())
                self.assertEqual(steps_doc["metadata"]["matched_kernels"], 1)

    def test_v2_stop_reaches_barrier_even_when_cupti_stop_fails(self):
        ranks = SimpleNamespace(tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1)
        backend = _FakeCuptiBackend(hes_supported=True, fail_stop=True)
        collector = CuptiHesCollector(backend=backend)
        collector.arm(request_hes=True, allow_fallback=False)
        with TemporaryDirectory() as tmp:
            prof = profile_utils._ProfilerCuptiHes(
                output_dir=tmp,
                output_prefix="",
                output_suffix="",
                profile_id="fail-safe",
                cpu_group=None,
                first_rank_in_node=True,
            )
            with (
                patch.object(
                    cupti_hes, "get_cupti_hes_collector", return_value=collector
                ),
                patch(
                    "sglang.srt.observability.profile_utils.get_parallel",
                    return_value=ranks,
                ),
                patch(
                    "sglang.srt.observability.profile_utils.torch.distributed.barrier"
                ) as barrier,
                envs.SGLANG_CUPTI_HES_FALLBACK_SOFTWARE.override(False),
            ):
                prof.start()
                prof.stop()
            barrier.assert_called_once_with(None)

    def test_duplicate_start_strict_mode_and_concurrent_pop(self):
        # 1. Ordinary-mode arm must reject strict start(allow_fallback=False).
        ord_backend = _FakeCuptiBackend(hes_supported=False)
        ord_collector = CuptiHesCollector(backend=ord_backend)
        ord_collector.arm(request_hes=True, allow_fallback=True)
        with self.assertRaises(RuntimeError):
            ord_collector.start(request_hes=True, allow_fallback=False)

        # 2. Duplicate start must not clear active step names or step IDs.
        backend = _FakeCuptiBackend(hes_supported=True)
        collector = CuptiHesCollector(backend=backend)
        collector.arm(request_hes=True, allow_fallback=False)
        collector.start(request_hes=True, allow_fallback=False)
        with collector.step_scope("step[PREFILL bs=1]") as sid1:
            self.assertEqual(sid1, 1)
            with self.assertRaises(RuntimeError):
                collector.start(request_hes=True, allow_fallback=False)
        # Step name must still be preserved after rejected duplicate start.
        snap = collector.stop(sync_cuda=False)
        self.assertEqual(snap.step_names, {1: "step[PREFILL bs=1]"})

        # 3. Concurrent stop inside step_scope still pops monotonic external ID.
        collector.start(request_hes=True, allow_fallback=False)
        with collector.step_scope("step[DECODE bs=2]") as sid2:
            self.assertEqual(sid2, 2)
            collector.stop(sync_cuda=False)
        self.assertEqual(backend.pushed_steps, [2])
        self.assertEqual(backend.popped_steps, [2])

    def test_sync_cuda_error_marks_snapshot_incomplete(self):
        backend = _FakeCuptiBackend(hes_supported=True)
        collector = CuptiHesCollector(backend=backend)
        collector.arm(request_hes=True, allow_fallback=False)
        collector.start(request_hes=True, allow_fallback=False)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.synchronize", side_effect=RuntimeError("cuda sync boom")),
        ):
            snap = collector.stop(sync_cuda=True)
        self.assertIn("cuda sync boom", snap.sync_error or "")
        summary = summarize_hes_snapshot(snap)
        self.assertTrue(summary["incomplete"])
        self.assertIn("cuda sync boom", summary["sync_error"])

    def test_v1_stop_failure_reports_false_and_armed_hes_blocks_gpu_kineto(self):
        ranks = SimpleNamespace(tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1)
        backend = _FakeCuptiBackend(hes_supported=True, fail_stop=True)
        collector = CuptiHesCollector(backend=backend)
        collector.arm(request_hes=True, allow_fallback=False)

        with TemporaryDirectory() as tmp:
            manager = SchedulerProfilerManager.__new__(SchedulerProfilerManager)
            manager.profile_in_progress = False
            manager.torch_profiler = None
            manager.cupti_hes_collector = None
            manager.rpd_profiler = None
            manager.rpd_profile_path = None
            manager.torch_profiler_output_dir = Path(tmp)
            manager.torch_profiler_with_stack = False
            manager.torch_profiler_record_shapes = False
            manager.profile_prefix = ""
            manager.profile_id = "hes-err"
            manager.profiler_activities = ["CUPTI_HES"]
            manager.dp_tp_cpu_group = None
            manager.merge_profiles = False
            manager.detailed_annotations = False
            module = "sglang.srt.managers.scheduler_components.profiler_manager"

            with (
                patch.object(cupti_hes, "_GLOBAL_COLLECTOR", collector),
                patch.object(
                    cupti_hes, "get_cupti_hes_collector", return_value=collector
                ),
                patch(module + ".get_parallel", return_value=ranks),
                patch(module + ".torch.distributed.barrier") as barrier,
                envs.SGLANG_PROFILE_V2.override(False),
            ):
                # Armed HES blocks ordinary Torch GPU profiler and merge_profiles=True.
                gpu_res = manager._init_profile(
                    tmp, None, None, ["CPU", "GPU"], False, False, False, "gpu-conflict"
                )
                self.assertFalse(gpu_res.success)
                self.assertIn("CUPTI HES", gpu_res.message)

                merge_res = manager._init_profile(
                    tmp,
                    None,
                    None,
                    ["CUPTI_HES"],
                    False,
                    False,
                    False,
                    "hes-merge",
                    merge_profiles=True,
                )
                self.assertFalse(merge_res.success)
                self.assertIn("merge_profiles", merge_res.message)

                # Stop failure still hits barrier AND returns success=False.
                self.assertTrue(manager._start_profile().success)
                stop_res = manager._stop_profile()
                self.assertFalse(stop_res.success)
                self.assertIn("stop/export failed", stop_res.message)
                barrier.assert_called_once_with(None)

                # CUDA graph capture Kineto profiler is also blocked when HES is armed.
                from sglang.srt.model_executor.runner_backend.capture_profile import (
                    CaptureProfileOptions,
                    create_cuda_capture_profile,
                )

                with self.assertRaises(RuntimeError):
                    create_cuda_capture_profile(
                        CaptureProfileOptions("decode", False, lambda: None)
                    )

    def test_v2_configure_validation_stage_trigger_count_and_mkdir_barrier(self):
        ranks = SimpleNamespace(tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1)
        device = SimpleNamespace(gpu_id=0, base_gpu_id=0)
        with patch(
            "sglang.srt.observability.profile_utils.get_device", return_value=device
        ):
            pm = profile_utils.ProfileManager(cpu_group=None)

        # Invalid V2 requests return ProfileReqOutput(success=False) cleanly.
        res_combo = pm.configure(
            output_dir="/tmp",
            start_step=None,
            num_steps=1,
            activities=["CUPTI_HES", "GPU"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=True,
            profile_id="bad-combo",
            merge_profiles=False,
            profile_prefix="",
        )
        self.assertFalse(res_combo.success)
        res_manual = pm.configure(
            output_dir="/tmp",
            start_step=None,
            num_steps=1,
            activities=["CUPTI_HES"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=False,
            profile_id="no-stage",
            merge_profiles=False,
            profile_prefix="",
        )
        self.assertFalse(res_manual.success)

        # Stage trigger with num_steps=1 starts before step 1 and stops before step 2.
        events = []
        trig = profile_utils._StageBasedTrigger(
            on_start=lambda stage: events.append(("start", stage)),
            on_stop=lambda: events.append(("stop",)),
        )
        trig.configure(num_steps=1, interesting_stages=["decode"])
        trig.step("decode")
        trig.step("decode")
        trig.step("decode")
        self.assertEqual(events, [("start", "decode"), ("stop",)])

        # V2 stop still hits barrier even when output_dir mkdir fails.
        backend = _FakeCuptiBackend(hes_supported=True)
        collector = CuptiHesCollector(backend=backend)
        collector.arm(request_hes=True, allow_fallback=False)
        prof = profile_utils._ProfilerCuptiHes(
            output_dir="/tmp/unused",
            output_prefix="",
            output_suffix="",
            profile_id="mkdir-fail",
            cpu_group=None,
            first_rank_in_node=True,
        )
        with (
            patch.object(cupti_hes, "get_cupti_hes_collector", return_value=collector),
            patch(
                "sglang.srt.observability.profile_utils.get_parallel",
                return_value=ranks,
            ),
            patch(
                "sglang.srt.observability.profile_utils.torch.distributed.barrier"
            ) as barrier,
            patch.object(Path, "mkdir", side_effect=OSError("disk full")),
        ):
            prof.start()
            prof.stop()
        # Collector MUST be stopped even when mkdir fails so later cycles work.
        self.assertFalse(collector.active)
        barrier.assert_called_once_with(None)

    def test_v1_v2_edge_guards_rollback_and_dp_multi_reply(self):
        import asyncio

        ranks = SimpleNamespace(tp_rank=0, num_dp_ranks=1, pp_size=1, moe_ep_size=1)
        device = SimpleNamespace(gpu_id=0, base_gpu_id=0)

        # 1. CUPTI_HES + XPU is rejected.
        self.assertIsNotNone(
            cupti_hes.validate_cupti_hes_activities(["CUPTI_HES", "XPU"])
        )

        # 2. profile_by_stage=True with num_steps=None is rejected in V1 & V2.
        manager = SchedulerProfilerManager.__new__(SchedulerProfilerManager)
        manager.profile_in_progress = False
        manager.cupti_hes_collector = None
        manager.torch_profiler = None
        manager.rpd_profiler = None
        manager.rpd_profile_path = None
        manager.dp_tp_cpu_group = None
        manager.merge_profiles = False
        manager.detailed_annotations = False
        with envs.SGLANG_PROFILE_V2.override(False):
            v1_no_steps = manager._init_profile(
                "/tmp", None, None, ["CUPTI_HES"], False, False, True, "no-steps"
            )
            self.assertFalse(v1_no_steps.success)

        with patch(
            "sglang.srt.observability.profile_utils.get_device", return_value=device
        ):
            pm = profile_utils.ProfileManager(cpu_group=None)
        v2_no_steps = pm.configure(
            output_dir="/tmp",
            start_step=None,
            num_steps=None,
            activities=["CUPTI_HES"],
            with_stack=False,
            record_shapes=False,
            profile_by_stage=True,
            profile_id="no-steps-v2",
            merge_profiles=False,
            profile_prefix="",
        )
        self.assertFalse(v2_no_steps.success)

        # 3. V1 stop when mkdir fails STILL stops collector and hits barrier.
        backend = _FakeCuptiBackend(hes_supported=True)
        collector = CuptiHesCollector(backend=backend)
        collector.arm(request_hes=True, allow_fallback=False)
        manager.torch_profiler_output_dir = Path("/tmp/unused-v1")
        manager.torch_profiler_with_stack = False
        manager.torch_profiler_record_shapes = False
        manager.profile_prefix = ""
        manager.profile_id = "v1-mkdir-fail"
        manager.profiler_activities = ["CUPTI_HES"]
        module = "sglang.srt.managers.scheduler_components.profiler_manager"
        with (
            patch.object(cupti_hes, "get_cupti_hes_collector", return_value=collector),
            patch(module + ".get_parallel", return_value=ranks),
            patch(module + ".torch.distributed.barrier") as barrier,
            patch.object(Path, "mkdir", side_effect=OSError("read-only fs")),
            envs.SGLANG_PROFILE_V2.override(False),
        ):
            self.assertTrue(manager._start_profile().success)
            res = manager._stop_profile()
            self.assertFalse(res.success)
            self.assertFalse(collector.active)
            barrier.assert_called_once_with(None)

        # 4. V2 _ProfilerList rolls back CUPTI_HES if a sibling profiler fails start.
        hes_prof = profile_utils._ProfilerCuptiHes(
            output_dir="/tmp",
            output_prefix="",
            output_suffix="",
            profile_id="rollback",
            cpu_group=None,
            first_rank_in_node=True,
        )

        class _FailingInner(profile_utils._ProfilerBase):
            def start(self):
                raise RuntimeError("mem start failed")

            def stop(self):
                pass

        plist = profile_utils._ProfilerList([hes_prof, _FailingInner()])
        with (
            patch.object(cupti_hes, "get_cupti_hes_collector", return_value=collector),
            patch(
                "sglang.srt.observability.profile_utils.get_parallel",
                return_value=ranks,
            ),
        ):
            with self.assertRaises(RuntimeError):
                plist.start()
        self.assertFalse(collector.active)

        # 5. V2 manual_stop failure must NOT clear detailed annotations.
        manager._profile_manager = pm
        with (
            envs.SGLANG_PROFILE_V2.override(True),
            patch.object(manager, "_apply_detailed_annotations") as apply_ann,
        ):
            res_manual = manager._stop_profile()
            self.assertFalse(res_manual.success)
            apply_ann.assert_not_called()

        # 6. TokenizerControlMixin._execute_profile checks ALL DP replies.
        from sglang.srt.managers.io_struct import ProfileReq, ProfileReqOutput
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        async def _fake_comm(_req):
            return [
                ProfileReqOutput(success=True, message="Succeeded"),
                ProfileReqOutput(success=False, message="DP1 HES failed"),
            ]

        fake_tm = SimpleNamespace(profile_communicator=_fake_comm)
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(TokenizerControlMixin._execute_profile(fake_tm, ProfileReq()))
        self.assertIn("DP1 HES failed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
