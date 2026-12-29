#!/usr/bin/env python3
"""Light CPU/simulated unit tests for perf/phase5/gpu_pcg/.

NO Vulkan GPU execution and NO heavy campaign are run here.  Covers:
- case caps (ny in {8, 16} only),
- strict host + cgroup v2 ancestor memory preflight (swap excluded),
- llvmpipe / wrong GPU / missing shaderFloat64 / undersized GPU limits refusal,
- SPIR-V shader validation,
- gather vs scatter PKx operator equivalence,
- independent CPU f64 reference PCG and verification on ny=8 and ny=16,
- hybrid PCG (simulated operator) transfer accounting & comparison vs CPU ref,
- PCG restart and non-convergence refusal,
- RLIMIT_AS, timeout, HeavyLock exclusivity, and no-nested-lock guard,
- end-to-end guarded harness in --simulated mode on ny=8.
"""

from __future__ import annotations

import ctypes
import fcntl
import inspect
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
for _path in (HERE, PHASE5 / "parallel", PHASE5 / "gpu"):
    _s = str(_path)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import bench_gpu_pcg  # noqa: E402
import gpu_pcg_preflight as preflight  # noqa: E402
import parallel_common as common  # noqa: E402
import reference_cpu  # noqa: E402
import vulkan_fp64  # noqa: E402
import vulkan_pcg  # noqa: E402


def _make_cgroup_tree(root, rel_path, levels):
    root = Path(root)
    (root / "cgroup.controllers").write_text("memory cpu\n", encoding="utf-8")
    parts = [p for p in rel_path.split("/") if p]
    nodes = [root]
    cur = root
    for part in parts:
        cur = cur / part
        cur.mkdir(parents=True, exist_ok=True)
        nodes.append(cur)
    # levels[0] is leaf, levels[-1] is mount root
    for idx, spec in enumerate(levels):
        target = nodes[len(nodes) - 1 - idx]
        for fname, content in spec.items():
            (target / fname).write_text(str(content) + "\n", encoding="utf-8")
    return root


def _valid_gpu_limits():
    """Exact schema exported by vulkan_fp64.VulkanOperator.initialize limits."""
    return {
        "maxStorageBufferRange": 1 << 30,
        "maxComputeSharedMemorySize": 65536,
        "maxComputeWorkGroupInvocations": 1024,
        "maxComputeWorkGroupSize": [1024, 1024, 1024],
        "maxComputeWorkGroupCount": [65535, 65535, 65535],
        "maxPushConstantsSize": 128,
        "maxPerStageDescriptorStorageBuffers": 16,
        "maxDescriptorSetStorageBuffers": 16,
        "minStorageBufferOffsetAlignment": 32,
        "minMemoryMapAlignment": 64,
        "timestampComputeAndGraphics": True,
        "timestampPeriod": 10.0,
        "queue_timestamp_valid_bits": 64,
        "required_checks": {"maxMemoryAllocationCount": True},
    }


class TestCaseCapsAndPreflight(unittest.TestCase):
    def test_allowed_nys_only_8_and_16(self):
        self.assertEqual(preflight.ALLOWED_NYS, (8, 16))
        c8 = preflight.check_case_allowed(8)
        self.assertEqual(c8["dofs"], 306)
        self.assertEqual(c8["free_dofs"], 303)
        c16 = preflight.check_case_allowed(16)
        self.assertEqual(c16["dofs"], 1122)
        self.assertEqual(c16["free_dofs"], 1119)
        for bad in (0, -8, 2, 4, 6, 7, 10, 12, 32, 64, 128, 1024, True, "8"):
            with self.assertRaises(preflight.PreflightError):
                preflight.check_case_allowed(bad)

    def test_memory_preflight_host_and_cgroup_ancestors(self):
        meminfo = "MemTotal:       32000000 kB\nMemAvailable:   16000000 kB\n"
        proc_cg = "0::/user.slice/session.scope\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_cgroup_tree(
                tmp,
                "/user.slice/session.scope",
                [
                    {
                        "memory.max": "max",
                        "memory.high": str(8 * 1024 ** 3),
                        "memory.current": str(1 * 1024 ** 3),
                        "memory.swap.current": str(4 * 1024 ** 3),
                        "memory.swap.max": str(8 * 1024 ** 3),
                    },
                    {
                        "memory.max": str(6 * 1024 ** 3),
                        "memory.high": "max",
                        "memory.current": str(2 * 1024 ** 3),
                    },
                ],
            )
            info = preflight.preflight_memory(
                16, meminfo_text=meminfo, proc_cgroup_text=proc_cg, cgroup_root=root
            )
            self.assertTrue(info["swap_excluded"])
            self.assertTrue(info["margin_ok"])
            # Ancestor level 1 has 4 GiB headroom < leaf 7 GiB and host ~15.26 GiB
            self.assertEqual(info["effective_available_bytes"], 4 * 1024 ** 3)
            self.assertEqual(info["cgroup"]["limiting_constraint"]["level"], 1)
            self.assertEqual(info["cgroup"]["limiting_constraint"]["field"], "memory.max")

    def test_memory_preflight_refuses_low_ancestor_headroom_ignoring_swap(self):
        meminfo = "MemTotal:       32000000 kB\nMemAvailable:   16000000 kB\n"
        proc_cg = "0::/user.slice/session.scope\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_cgroup_tree(
                tmp,
                "/user.slice/session.scope",
                [
                    {
                        "memory.max": "max",
                        "memory.high": "max",
                        "memory.current": str(100 * 1024 ** 2),
                        "memory.swap.max": str(100 * 1024 ** 3),
                    },
                    {
                        "memory.max": str(2 * 1024 ** 3),
                        "memory.high": str(1200 * 1024 ** 2),
                        "memory.current": str(900 * 1024 ** 2),
                    },
                ],
            )
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    8, meminfo_text=meminfo, proc_cgroup_text=proc_cg, cgroup_root=root
                )

    def test_memory_preflight_refuses_missing_cgroup_files(self):
        meminfo = "MemTotal:       32000000 kB\nMemAvailable:   16000000 kB\n"
        proc_cg = "0::/user.slice\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_cgroup_tree(
                tmp, "/user.slice", [{"memory.max": "max", "memory.current": "0"}]
            )
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    8, meminfo_text=meminfo, proc_cgroup_text=proc_cg, cgroup_root=root
                )


class TestGpuDeviceAndLimits(unittest.TestCase):
    def test_refuses_llvmpipe_and_wrong_devices(self):
        llvmpipe = {
            "name": "llvmpipe (LLVM 22.1.2, 256 bits)",
            "vendor_id": 0x10005,
            "device_id": 0,
            "shader_float64": True,
        }
        with self.assertRaises(preflight.GPUUnavailable) as ctx:
            preflight.validate_gpu_device([llvmpipe])
        self.assertIn("llvmpipe", str(ctx.exception).lower())

        spoofed_llvmpipe = {
            "name": "llvmpipe RADV spoof",
            "vendor_id": preflight.VENDOR_AMD,
            "device_id": preflight.DEVICE_RX6900XT,
            "shader_float64": True,
        }
        with self.assertRaises(preflight.GPUUnavailable):
            preflight.validate_gpu_device([spoofed_llvmpipe])

        no_fp64 = {
            "name": "AMD Radeon RX 6900 XT (RADV SIENNA_CICHLID)",
            "vendor_id": preflight.VENDOR_AMD,
            "device_id": preflight.DEVICE_RX6900XT,
            "shader_float64": False,
        }
        with self.assertRaises(preflight.VulkanError):
            preflight.validate_gpu_device([no_fp64])

        good = dict(no_fp64, shader_float64=True)
        chosen = preflight.validate_gpu_device([llvmpipe, good])
        self.assertEqual(chosen["device_id"], preflight.DEVICE_RX6900XT)

    def test_gpu_limits_validation_matches_real_backend_schema(self):
        limits = _valid_gpu_limits()
        self.assertNotIn("maxMemoryAllocationCount", limits)
        checked = preflight.validate_gpu_limits(limits, 16, heap_size_bytes=1 << 30)
        self.assertTrue(checked["all_ok"])
        self.assertNotIn("maxMemoryAllocationCount", checked["checks"])

        for key, bad_val in (
            ("maxStorageBufferRange", 100),
            ("maxComputeSharedMemorySize", 256),
            ("maxComputeWorkGroupInvocations", 64),
            ("maxComputeWorkGroupSize", [64, 1, 1]),
            ("maxComputeWorkGroupCount", [1, 1, 1]),
            ("maxPushConstantsSize", 8),
            ("maxPerStageDescriptorStorageBuffers", 1),
            ("maxDescriptorSetStorageBuffers", 1),
        ):
            mutated = dict(limits)
            mutated[key] = bad_val
            with self.assertRaises(preflight.VulkanError):
                preflight.validate_gpu_limits(mutated, 16, heap_size_bytes=1 << 30)

        missing = dict(limits)
        missing.pop("maxStorageBufferRange")
        with self.assertRaises(preflight.VulkanError):
            preflight.validate_gpu_limits(missing, 16, heap_size_bytes=1 << 30)

        with self.assertRaises(preflight.VulkanError):
            preflight.validate_gpu_limits(limits, 16, heap_size_bytes=128)

    def test_shared_backend_keeps_max_memory_allocation_guard(self):
        source = inspect.getsource(vulkan_fp64.VulkanOperator.initialize)
        self.assertIn('"maxMemoryAllocationCount"', source)
        self.assertIn("limits.maxMemoryAllocationCount >= 2", source)


class TestShaderValidation(unittest.TestCase):
    def test_makefile_targets_vulkan_1_0_instance_api(self):
        text = (HERE / "Makefile").read_text(encoding="utf-8")
        self.assertIn("--target-env=vulkan1.0", text)
        self.assertNotIn("--target-env=vulkan1.1", text)

    def test_validate_spirv_rejects_newer_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "operator.spv"
            bad.write_bytes(
                struct.pack("<5I", 0x07230203, 0x00010300, 0, 1, 0)
            )
            with self.assertRaises(bench_gpu_pcg.HarnessError) as ctx:
                bench_gpu_pcg.validate_spirv_file(bad)
            self.assertIn("1.3", str(ctx.exception))

    def test_shader_provenance_path_is_stable_and_redacted(self):
        valid = struct.pack("<5I", 0x07230203, 0x00010000, 0, 1, 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "gpu_pcg"
            standard = root / "build" / "operator.spv"
            standard.parent.mkdir(parents=True)
            standard.write_bytes(valid)
            with mock.patch.object(bench_gpu_pcg, "HERE", root), mock.patch.object(
                bench_gpu_pcg, "DEFAULT_SHADER", standard
            ):
                info = bench_gpu_pcg.validate_spirv_file(standard)
                self.assertEqual(info["path"], "build/operator.spv")
                local = root / "build" / "other.spv"
                local.write_bytes(valid)
                self.assertEqual(
                    bench_gpu_pcg.validate_spirv_file(local)["path"],
                    "build/other.spv",
                )
            external = Path(tmp) / "private" / "nested" / "operator.spv"
            external.parent.mkdir(parents=True)
            external.write_bytes(valid)
            info = bench_gpu_pcg.validate_spirv_file(external)
            self.assertEqual(info["path"], "<external>/operator.spv")
            self.assertNotIn(tmp, info["path"])

    def test_compiled_spirv_valid(self):
        spv = HERE / "build" / "operator.spv"
        if not spv.is_file():
            self.skipTest(
                f"missing compiled shader {spv}; run: "
                "flock /tmp/catory-heavy.lock make -C perf/phase5/gpu_pcg shader"
            )
        info = bench_gpu_pcg.validate_spirv_file(spv)
        self.assertGreater(info["bytes"], 20)
        self.assertEqual(info["bytes"] % 4, 0)
        self.assertEqual(info["spirv_version"], "1.0")


class TestOperatorAndPcgSolver(unittest.TestCase):
    def test_gather_matches_scatter_pkx_on_ny8_and_ny16(self):
        ke1, ke2 = reference_cpu.local_matrices()
        for ny in (8, 16):
            c = preflight.counts(ny)
            vec = [math.sin(0.37 * i + 0.1) for i in range(c["dofs"])]
            y_scatter = reference_cpu.apply_k_cpu(vec, ny, ke1, ke2, zero_fixed=True)
            y_gather = reference_cpu.apply_pkx_gather_cpu(vec, ny, ke1, ke2)
            for dof in reference_cpu.fixed_dofs(ny):
                self.assertEqual(y_scatter[dof], 0.0)
                self.assertEqual(y_gather[dof], 0.0)
            diff_sq = sum((a - b) ** 2 for a, b in zip(y_scatter, y_gather))
            ref_sq = sum(a * a for a in y_scatter)
            self.assertLess(math.sqrt(diff_sq / ref_sq), 1e-13)

    def test_cpu_ref_and_hybrid_simulated_ny8_and_ny16(self):
        for ny in (8, 16):
            ref = vulkan_pcg.run_cpu_reference_pcg(ny)
            hyb = vulkan_pcg.run_hybrid_simulated_pcg(ny)

            self.assertTrue(ref["verification"]["passed"], ref["verification"]["failures"])
            self.assertTrue(hyb["verification"]["passed"], hyb["verification"]["failures"])
            self.assertEqual(hyb["architecture"], vulkan_pcg.HYBRID_ARCHITECTURE)
            self.assertFalse(hyb["hybrid_split"]["full_gpu"])
            self.assertTrue(hyb["simulated"])

            self.assertLessEqual(
                ref["verification"]["independent_true_relative_residual"],
                reference_cpu.PCG_ACCEPT,
            )
            self.assertLessEqual(
                hyb["verification"]["independent_true_relative_residual"],
                reference_cpu.PCG_ACCEPT,
            )

            expected_calls = hyb["iterations"] + len(hyb["passes"])
            dofs = hyb["counts"]["dofs"]
            tr = hyb["transfers"]
            self.assertEqual(tr["h2d_transfers"], expected_calls)
            self.assertEqual(tr["d2h_transfers"], expected_calls)
            self.assertEqual(tr["gpu_dispatches"], expected_calls)
            self.assertEqual(tr["total_transfers"], 2 * expected_calls)
            self.assertEqual(tr["h2d_bytes"], expected_calls * dofs * 8)
            self.assertEqual(tr["d2h_bytes"], expected_calls * dofs * 8)

            cmp_res = reference_cpu.compare_solutions(
                ref["u"], hyb["u"], ref["verification"], hyb["verification"]
            )
            self.assertTrue(cmp_res["passed"], cmp_res["failures"])
            self.assertLess(cmp_res["u_relative_l2"], 1e-11)
            self.assertLess(cmp_res["energy_rel_gap"], 1e-11)

    def test_pcg_refuses_non_convergence_on_tiny_budget(self):
        with self.assertRaises(reference_cpu.SolveError):
            reference_cpu.solve_cpu_reference(8, max_iterations=5)


class _FakeVulkanOperator:
    """In-memory mock of vulkan_fp64.VulkanOperator (no Vulkan, no GPU)."""

    fail_initialize = False
    fail_record_begin = False
    fail_submit = False
    fail_wait = False
    bad_limits = None
    last = None

    def __init__(self, shader_path, ny, apps, vector):
        type(self).last = self
        self.shader_path = Path(shader_path)
        self.ny = ny
        c = preflight.counts(ny)
        self.nx = c["nx"]
        self.stride = c["nx"] + 1
        self.nodes = c["nodes"]
        self.dofs = c["dofs"]
        self.workgroups = (self.nodes + vulkan_fp64.WORKGROUP_SIZE - 1) // vulkan_fp64.WORKGROUP_SIZE
        self.limits = (
            dict(self.bad_limits) if self.bad_limits is not None
            else _valid_gpu_limits()
        )
        self.memory_info = {
            "buffer_bytes_each": self.dofs * 8,
            "buffer_bytes_total": 2 * self.dofs * 8,
            "heap_size_bytes": 1 << 30,
            "memory_type_host_visible": True,
            "memory_type_host_coherent": True,
        }
        self.use_timestamp = True
        self.timestamp_bits = 64
        self.chosen = {
            "name": "AMD Radeon RX 6900 XT (RADV Sienna Cichlid)",
            "vendor_id": vulkan_fp64.VENDOR_AMD,
            "device_id": vulkan_fp64.DEVICE_RX6900XT,
            "driver_version": 1,
            "api_version": 1 << 22,
            "shader_float64": True,
        }
        self.mapped = {}
        self.memories = {}
        self.fn = None
        self.device = None
        self.instance = None
        self.queue = object()
        self.command_buffer = vulkan_fp64.Handle(7)
        self.query_pool = 8
        self.pipeline = 9
        self.pipeline_layout = 10
        self.descriptor_set = 11
        self.close_calls = 0
        self.begin_calls = 0
        self.submit_calls = 0
        self.wait_calls = 0
        self.events = []
        self._timestamp = 1000

    def _fn(self, name):
        return getattr(self, "_vk_" + name)

    def _build_fn(self):
        names = (
            "BeginCommandBuffer", "CmdResetQueryPool", "CmdPipelineBarrier",
            "CmdWriteTimestamp", "CmdBindPipeline", "CmdBindDescriptorSets",
            "CmdPushConstants", "CmdDispatch", "EndCommandBuffer",
            "FlushMappedMemoryRanges", "QueueSubmit", "QueueWaitIdle",
            "GetQueryPoolResults", "InvalidateMappedMemoryRanges",
        )
        return {f"vk{n}": self._fn(n) for n in names}

    def initialize(self):
        self.instance = object()
        self.device = object()
        self.fn = self._build_fn()
        self.mapped = {
            "x": (ctypes.c_double * self.dofs)(),
            "y": (ctypes.c_double * self.dofs)(),
        }
        self.memories = {"x": 101, "y": 102}
        if self.fail_initialize:
            raise vulkan_fp64.VulkanError("simulated partial initialize failure")

    def close(self):
        self.close_calls += 1
        self.instance = None
        self.device = None
        self.fn = None

    def validate_output(self, values):
        for dof in reference_cpu.fixed_dofs(self.ny):
            if values[dof] != 0.0:
                raise vulkan_fp64.VulkanError(
                    f"mock PKx fixed dof {dof} is not zero"
                )

    def _vk_BeginCommandBuffer(self, command_buffer, begin_info):
        self.begin_calls += 1
        self.events.append("begin")
        return -1 if self.fail_record_begin else 0

    def _vk_CmdResetQueryPool(self, *args):
        self.events.append("reset_query_pool")

    def _vk_CmdPipelineBarrier(self, *args):
        pass

    def _vk_CmdWriteTimestamp(self, *args):
        pass

    def _vk_CmdBindPipeline(self, *args):
        pass

    def _vk_CmdBindDescriptorSets(self, *args):
        pass

    def _vk_CmdPushConstants(self, *args):
        pass

    def _vk_CmdDispatch(self, *args):
        self.events.append("dispatch")

    def _vk_EndCommandBuffer(self, command_buffer):
        self.events.append("end")
        return 0

    def _vk_FlushMappedMemoryRanges(self, device, count, ranges):
        self.events.append("flush")
        return 0

    def _vk_InvalidateMappedMemoryRanges(self, device, count, ranges):
        self.events.append("invalidate")
        return 0

    def _vk_QueueSubmit(self, queue, count, submit, fence):
        self.submit_calls += 1
        if self.fail_submit:
            return -1
        fixed = set(reference_cpu.fixed_dofs(self.ny))
        src = list(self.mapped["x"])
        out = [0.0 if i in fixed else 2.0 * value for i, value in enumerate(src)]
        ctypes.memmove(
            self.mapped["y"],
            (ctypes.c_double * self.dofs)(*out),
            self.dofs * 8,
        )
        self._timestamp += 250
        self.events.append("submit")
        return 0

    def _vk_QueueWaitIdle(self, queue):
        self.wait_calls += 1
        if self.fail_wait:
            return -1
        self.events.append("wait_idle")
        return 0

    def _vk_GetQueryPoolResults(self, device, pool, first, count, size,
                                results, stride, flags):
        results[0] = self._timestamp - 250
        results[1] = self._timestamp
        self.events.append("query_results")
        return 0


class TestReusableVulkanOperatorMock(unittest.TestCase):
    def _patch_backend(self, **attrs):
        fake = type("FakeVulkanOperator", (_FakeVulkanOperator,), attrs)
        return mock.patch.object(vulkan_fp64, "VulkanOperator", fake), fake

    def test_initialize_reuse_submit_wait_and_limits_schema(self):
        patcher, fake = self._patch_backend()
        with patcher:
            op = vulkan_pcg.ReusableVulkanPKxOperator("mock.spv", 8)
            with op as entered:
                self.assertIs(entered, op)
                self.assertTrue(op._initialized)
                self.assertTrue(op.limits_check["all_ok"])
                self.assertNotIn("maxMemoryAllocationCount", op._op.limits)
                self.assertEqual(op._op.begin_calls, 1)
                dofs = op.dofs
                fixed = set(reference_cpu.fixed_dofs(8))
                x1 = [0.1 * (i % 7) for i in range(dofs)]
                x2 = [-0.05 * (i % 5) for i in range(dofs)]
                y1 = op.apply(x1)
                y2 = op.apply(x2)
                self.assertEqual(
                    y1, [0.0 if i in fixed else 2.0 * v for i, v in enumerate(x1)]
                )
                self.assertEqual(
                    y2, [0.0 if i in fixed else 2.0 * v for i, v in enumerate(x2)]
                )
                self.assertEqual(op._op.begin_calls, 1)  # reused command buffer
                self.assertEqual(op._op.submit_calls, 2)
                self.assertEqual(op._op.wait_calls, 2)
                self.assertEqual(op.gpu_dispatches, 2)
                self.assertEqual(op.h2d_transfers, 2)
                self.assertEqual(op.d2h_transfers, 2)
                self.assertEqual(op.h2d_bytes, 2 * dofs * 8)
                self.assertEqual(op.d2h_bytes, 2 * dofs * 8)
                stats = op.transfer_and_timing_stats()
                self.assertEqual(
                    stats["transfer_timing_kind"],
                    "host_mapped_memory_copy_not_pcie_dma",
                )
                # 2 dispatches * 250 ticks * timestampPeriod 10.0 ns
                self.assertEqual(stats["gpu_timestamp_ns"], 5000.0)
                summary = op.device_summary()
                self.assertTrue(summary["limits_check"]["all_ok"])
            self.assertEqual(op._op.close_calls, 1)
            self.assertFalse(op._initialized)
            # Reuse submits the same recorded command buffer without re-recording.
            self.assertEqual(fake.last.begin_calls, 1)

    def test_apply_before_initialize_refused(self):
        patcher, _ = self._patch_backend()
        with patcher:
            op = vulkan_pcg.ReusableVulkanPKxOperator("mock.spv", 8)
            with self.assertRaises(vulkan_fp64.VulkanError):
                op.apply([0.0] * op.dofs)

    def test_partial_initialize_failure_releases_backend(self):
        patcher, fake = self._patch_backend(fail_initialize=True)
        with patcher:
            with self.assertRaises(vulkan_fp64.VulkanError):
                with vulkan_pcg.ReusableVulkanPKxOperator("mock.spv", 8):
                    self.fail("context body must not run")
            op = fake.last
            self.assertEqual(op.close_calls, 1)
            self.assertIsNone(op.instance)
            self.assertIsNone(op.device)

    def test_limits_failure_after_backend_init_releases_backend(self):
        patcher, fake = self._patch_backend(bad_limits={"maxStorageBufferRange": 1})
        with patcher:
            with self.assertRaises(vulkan_fp64.VulkanError):
                with vulkan_pcg.ReusableVulkanPKxOperator("mock.spv", 8):
                    self.fail("context body must not run")
            op = fake.last
            self.assertEqual(op.close_calls, 1)
            self.assertIsNone(op.instance)

    def test_record_failure_releases_backend(self):
        patcher, fake = self._patch_backend(fail_record_begin=True)
        with patcher:
            with self.assertRaises(vulkan_fp64.VulkanError):
                with vulkan_pcg.ReusableVulkanPKxOperator("mock.spv", 8):
                    self.fail("context body must not run")
            op = fake.last
            self.assertEqual(op.close_calls, 1)
            self.assertEqual(op.begin_calls, 1)

    def test_submit_and_wait_errors_propagate_without_counting_dispatch(self):
        for attr in ("fail_submit", "fail_wait"):
            with self.subTest(attr=attr):
                patcher, fake = self._patch_backend(**{attr: True})
                with patcher:
                    op = vulkan_pcg.ReusableVulkanPKxOperator("mock.spv", 8)
                    with self.assertRaises(vulkan_fp64.VulkanError):
                        with op:
                            op.apply([0.0] * op.dofs)
                    self.assertEqual(op._op.close_calls, 1)
                    self.assertEqual(op.gpu_dispatches, 0)
                    self.assertEqual(op.d2h_transfers, 0)
                    self.assertEqual(op.h2d_transfers, 1)
                    if attr == "fail_submit":
                        self.assertEqual(op._op.wait_calls, 0)
                    else:
                        self.assertEqual(op._op.wait_calls, 1)


class TestGuardsAndSimulatedHarness(unittest.TestCase):
    def test_default_lock_path_and_no_nested_lock(self):
        self.assertEqual(preflight.LOCK_PATH, Path("/tmp/catory-heavy.lock"))
        old = os.environ.get(preflight.LOCK_ENV_MARKER)
        try:
            os.environ[preflight.LOCK_ENV_MARKER] = "1"
            with self.assertRaises(preflight.PreflightError):
                preflight.assert_no_nested_lock()
        finally:
            if old is None:
                os.environ.pop(preflight.LOCK_ENV_MARKER, None)
            else:
                os.environ[preflight.LOCK_ENV_MARKER] = old

    def test_heavy_lock_exclusivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_file = Path(tmp) / "test.lock"
            with preflight.HeavyLock(lock_file):
                with open(lock_file, "a+b") as probe:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_timeout_and_rlimit_as_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(common.HarnessError):
                common.execute_guarded(
                    [sys.executable, "-I", "-c", "import time; time.sleep(5)"],
                    tmp,
                    "timeout-probe",
                    timeout=0.4,
                    address_limit_bytes=256 * 1024 * 1024,
                )
            with self.assertRaises(common.HarnessError):
                common.execute_guarded(
                    [sys.executable, "-I", "-c", "b = bytearray(128 * 1024 * 1024)"],
                    tmp,
                    "rlimit-probe",
                    timeout=5.0,
                    address_limit_bytes=64 * 1024 * 1024,
                )

    def test_end_to_end_simulated_harness_ny8(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_file = Path(tmp) / "sim.lock"
            report = bench_gpu_pcg.run_comparison(
                [8], simulated=True, lock_path=lock_file
            )
            self.assertTrue(report["all_passed"])
            self.assertTrue(report["simulated_only"])
            self.assertFalse(report["hybrid_split"]["full_gpu"])
            self.assertEqual(len(report["cases"]), 1)
            case = report["cases"][0]
            self.assertEqual(case["ny"], 8)
            self.assertIn("peak_rss_MiB", case["cpu_reference"]["process_cost"])
            self.assertIn("peak_rss_MiB", case["hybrid_candidate"]["process_cost"])
            self.assertIn("h2d_transfers", case["hybrid_candidate"]["result"]["transfers"])
            self.assertTrue(case["comparison"]["passed"])

    def test_dry_preflight_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preflight.json"
            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(HERE / "bench_gpu_pcg.py"),
                    "--dry-preflight",
                    "--ny",
                    "8",
                    "16",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("8", payload["preflight"])
            self.assertIn("16", payload["preflight"])

    def test_outputs_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "existing.json"
            existing.write_text("keep\n", encoding="utf-8")
            with self.assertRaises(OSError):
                vulkan_pcg._write_text_exclusive(existing, "new\n")
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep\n")
            self.assertEqual(
                vulkan_pcg.main(
                    ["--mode", "cpu-ref", "--ny", "8", "--out", str(existing)]
                ),
                2,
            )
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep\n")

            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(HERE / "bench_gpu_pcg.py"),
                    "--dry-preflight",
                    "--ny",
                    "8",
                    "--out",
                    str(existing),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(done.returncode, 2)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep\n")

    def test_gpu_availability_checked_before_any_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            spv = Path(tmp) / "operator.spv"
            spv.write_bytes(struct.pack("<5I", 0x07230203, 0x00010000, 0, 1, 0))
            with mock.patch.object(
                bench_gpu_pcg.vulkan_fp64,
                "device_info_public",
                side_effect=preflight.GPUUnavailable("no local GPU"),
            ), mock.patch.object(
                bench_gpu_pcg,
                "_run_guarded_worker",
                side_effect=AssertionError("worker must not launch"),
            ):
                with self.assertRaises(bench_gpu_pcg.HarnessError) as ctx:
                    bench_gpu_pcg.run_comparison(
                        [8], shader_path=spv, simulated=False
                    )
                self.assertIn("local Vulkan GPU unavailable", str(ctx.exception))

    def test_fail_fast_preserves_partial_results_in_exclusive_output(self):
        def fake_worker(mode, ny, **kwargs):
            return {
                "result": {
                    "counts": preflight.counts(ny),
                    "verification": {"passed": True},
                },
                "vector": [],
                "process_cost": {"peak_rss_MiB": 0},
                "preflight": {},
            }

        comparisons = [
            {"passed": True, "failures": []},
            {"passed": False, "failures": ["simulated_failure"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "partial.json"
            with mock.patch.object(
                bench_gpu_pcg, "_run_guarded_worker", side_effect=fake_worker
            ) as worker, mock.patch.object(
                reference_cpu,
                "compare_solutions",
                side_effect=comparisons,
            ):
                with self.assertRaises(bench_gpu_pcg.HarnessError):
                    bench_gpu_pcg.run_comparison(
                        [8, 16, 8],
                        shader_path=Path(tmp) / "absent.spv",
                        simulated=True,
                        out_path=out,
                    )
            # ny=8 completed, ny=16 failed comparison, third ny never launched.
            self.assertEqual(worker.call_count, 4)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(payload["all_passed"])
            self.assertTrue(payload["stopped_early"])
            self.assertIn("comparison failed at ny=16", payload["error"])
            self.assertEqual([c["ny"] for c in payload["cases"]], [8, 16])
            self.assertTrue(payload["cases"][0]["comparison"]["passed"])
            self.assertFalse(payload["cases"][1]["comparison"]["passed"])

    def test_existing_out_refused_before_worker_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "keep.json"
            out.write_text("keep\n", encoding="utf-8")
            with mock.patch.object(
                bench_gpu_pcg,
                "_run_guarded_worker",
                side_effect=AssertionError("worker must not launch"),
            ):
                with self.assertRaises(bench_gpu_pcg.HarnessError):
                    bench_gpu_pcg.run_comparison(
                        [8],
                        shader_path=Path(tmp) / "absent.spv",
                        simulated=True,
                        out_path=out,
                    )
            self.assertEqual(out.read_text(encoding="utf-8"), "keep\n")


if __name__ == "__main__":
    unittest.main()
