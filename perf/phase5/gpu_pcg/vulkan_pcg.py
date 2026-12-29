#!/usr/bin/env python3
"""Hybrid Vulkan FP64 PKx + deterministic CPU Jacobi/reductions/updates PCG.

Explicit architecture:
    hybrid_vulkan_pkx_cpu_jacobi_pcg_f64  (full_gpu = False)

- GPU (Vulkan compute FP64, shaderFloat64, perf/phase5/gpu/shader/operator.comp):
  mandatory linear operator y = P K x on every PCG iteration and true-residual
  check.  Reuses perf/phase5/gpu/vulkan_fp64.py by import without modifying it.
  Strictly requires AMD Radeon RX 6900 XT RADV (0x1002:0x73bf, shaderFloat64);
  refuses llvmpipe and every other software/hardware device.
- CPU (deterministic sequential Python f64):
  Jacobi diagonal preconditioning, fixed-order dot/norm reductions, vector
  updates (x, r, p), restart logic, and independent post-solve K u verification.

Every H2D and D2H transfer is counted explicitly.  Heavy processes are locked
by the caller (bench_gpu_pcg.py), never here, so there is no nested flock.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent

for _path in (HERE, PHASE5 / "gpu"):
    _s = str(_path)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import gpu_pcg_preflight as preflight  # noqa: E402
import reference_cpu  # noqa: E402
import vulkan_fp64  # noqa: E402

HYBRID_ARCHITECTURE = "hybrid_vulkan_pkx_cpu_jacobi_pcg_f64"
HYBRID_SPLIT = {
    "full_gpu": False,
    "gpu_mandatory": "Vulkan compute FP64 per-node gather operator y = P K x (operator.comp)",
    "cpu_deterministic": (
        "Jacobi inverse-diagonal preconditioning, fixed-order sequential f64 "
        "dot/norm reductions, x/r/p vector updates, restart control, and "
        "independent post-solve K u verification"
    ),
}
DEFAULT_SHADER = HERE / "build" / "operator.spv"


class ReusableVulkanPKxOperator:
    """Persistent Vulkan FP64 PKx session reusing vulkan_fp64.VulkanOperator."""

    def __init__(self, shader_path, ny):
        self.counts = preflight.check_case_allowed(ny)
        self.ny = ny
        self.dofs = self.counts["dofs"]
        self.bytes_total = self.dofs * 8
        self.shader_path = Path(shader_path)
        self._op = vulkan_fp64.VulkanOperator(
            self.shader_path, ny, 1, [0.0] * self.dofs
        )
        self._initialized = False
        self.limits_check = None
        self.init_ns = 0
        self.record_ns = 0
        self.upload_ns = 0
        self.submit_wall_ns = 0
        self.gpu_timestamp_ns = 0.0
        self.gpu_timestamp_available = False
        self.readback_ns = 0
        self.h2d_transfers = 0
        self.d2h_transfers = 0
        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.gpu_dispatches = 0

    def __enter__(self):
        try:
            self.initialize()
        except BaseException:
            # Partial initialization (backend opened, limits/recording failed)
            # must still release every acquired Vulkan resource.
            try:
                self.close()
            except Exception:
                pass
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        self._op.close()
        self._initialized = False

    def initialize(self):
        t0 = time.perf_counter_ns()
        self._op.initialize()
        self.limits_check = preflight.validate_gpu_limits(
            self._op.limits,
            self.ny,
            heap_size_bytes=self._op.memory_info["heap_size_bytes"],
        )
        t1 = time.perf_counter_ns()
        self.init_ns = t1 - t0
        self.gpu_timestamp_available = bool(self._op.use_timestamp)
        self._record_reusable_command_buffer()
        self._initialized = True

    def _record_reusable_command_buffer(self):
        """Record one reusable 1-dispatch command buffer (flags=0)."""
        op = self._op
        fn = op.fn
        t0 = time.perf_counter_ns()
        begin_info = vulkan_fp64.VkCommandBufferBeginInfo(
            sType=vulkan_fp64.S_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext=None,
            flags=0,  # Reusable across all PCG iterations
            pInheritanceInfo=None,
        )
        vulkan_fp64._check(
            fn["vkBeginCommandBuffer"](op.command_buffer, ctypes.byref(begin_info)),
            "vkBeginCommandBuffer",
        )
        if op.use_timestamp:
            fn["vkCmdResetQueryPool"](op.command_buffer, op.query_pool, 0, 2)
        host_to_compute = vulkan_fp64.VkMemoryBarrier(
            sType=vulkan_fp64.S_TYPE_MEMORY_BARRIER,
            pNext=None,
            srcAccessMask=vulkan_fp64.VK_ACCESS_HOST_WRITE_BIT,
            dstAccessMask=vulkan_fp64.VK_ACCESS_SHADER_READ_BIT,
        )
        fn["vkCmdPipelineBarrier"](
            op.command_buffer,
            vulkan_fp64.VK_PIPELINE_STAGE_HOST_BIT,
            vulkan_fp64.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            ctypes.byref(host_to_compute),
            0,
            None,
            0,
            None,
        )
        if op.use_timestamp:
            fn["vkCmdWriteTimestamp"](
                op.command_buffer,
                vulkan_fp64.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                op.query_pool,
                0,
            )
        fn["vkCmdBindPipeline"](
            op.command_buffer,
            vulkan_fp64.VK_PIPELINE_BIND_POINT_COMPUTE,
            op.pipeline,
        )
        sets = (vulkan_fp64.Handle * 1)(op.descriptor_set)
        fn["vkCmdBindDescriptorSets"](
            op.command_buffer,
            vulkan_fp64.VK_PIPELINE_BIND_POINT_COMPUTE,
            op.pipeline_layout,
            0,
            1,
            sets,
            0,
            None,
        )
        push_values = (vulkan_fp64.U32 * 4)(op.ny, op.nx, op.stride, op.nodes)
        fn["vkCmdPushConstants"](
            op.command_buffer,
            op.pipeline_layout,
            vulkan_fp64.VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            16,
            push_values,
        )
        fn["vkCmdDispatch"](op.command_buffer, op.workgroups, 1, 1)
        compute_to_host = vulkan_fp64.VkMemoryBarrier(
            sType=vulkan_fp64.S_TYPE_MEMORY_BARRIER,
            pNext=None,
            srcAccessMask=vulkan_fp64.VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask=vulkan_fp64.VK_ACCESS_HOST_READ_BIT,
        )
        fn["vkCmdPipelineBarrier"](
            op.command_buffer,
            vulkan_fp64.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vulkan_fp64.VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            ctypes.byref(compute_to_host),
            0,
            None,
            0,
            None,
        )
        if op.use_timestamp:
            fn["vkCmdWriteTimestamp"](
                op.command_buffer,
                vulkan_fp64.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                op.query_pool,
                1,
            )
        vulkan_fp64._check(
            fn["vkEndCommandBuffer"](op.command_buffer),
            "vkEndCommandBuffer",
        )
        self.record_ns = time.perf_counter_ns() - t0

    def apply(self, vector):
        """Upload vector (H2D), dispatch P K x on Vulkan GPU, read back y (D2H)."""
        if not self._initialized:
            raise vulkan_fp64.VulkanError("operator not initialized")
        if len(vector) != self.dofs:
            raise vulkan_fp64.VulkanError(
                f"input vector length {len(vector)} != {self.dofs}"
            )
        op = self._op
        fn = op.fn

        # H2D transfer
        t0 = time.perf_counter_ns()
        source = (ctypes.c_double * self.dofs)(*vector)
        ctypes.memmove(op.mapped["x"], source, self.bytes_total)
        xrange = vulkan_fp64.VkMappedMemoryRange(
            sType=vulkan_fp64.S_TYPE_MAPPED_MEMORY_RANGE,
            pNext=None,
            memory=op.memories["x"],
            offset=0,
            size=vulkan_fp64.VK_WHOLE_SIZE,
        )
        vulkan_fp64._check(
            fn["vkFlushMappedMemoryRanges"](op.device, 1, ctypes.byref(xrange)),
            "vkFlushMappedMemoryRanges",
        )
        t1 = time.perf_counter_ns()
        self.upload_ns += t1 - t0
        self.h2d_transfers += 1
        self.h2d_bytes += self.bytes_total

        # GPU dispatch
        t2 = time.perf_counter_ns()
        submit = vulkan_fp64.VkSubmitInfo(
            sType=vulkan_fp64.S_TYPE_SUBMIT_INFO,
            pNext=None,
            waitSemaphoreCount=0,
            pWaitSemaphores=None,
            pWaitDstStageMask=None,
            commandBufferCount=1,
            pCommandBuffers=ctypes.pointer(op.command_buffer),
            signalSemaphoreCount=0,
            pSignalSemaphores=None,
        )
        vulkan_fp64._check(
            fn["vkQueueSubmit"](op.queue, 1, ctypes.byref(submit), None),
            "vkQueueSubmit",
        )
        vulkan_fp64._check(fn["vkQueueWaitIdle"](op.queue), "vkQueueWaitIdle")
        t3 = time.perf_counter_ns()
        self.submit_wall_ns += t3 - t2
        self.gpu_dispatches += 1

        if op.use_timestamp:
            results = (vulkan_fp64.U64 * 2)()
            vulkan_fp64._check(
                fn["vkGetQueryPoolResults"](
                    op.device,
                    op.query_pool,
                    0,
                    2,
                    16,
                    results,
                    8,
                    vulkan_fp64.VK_QUERY_RESULT_64_BIT
                    | vulkan_fp64.VK_QUERY_RESULT_WAIT_BIT,
                ),
                "vkGetQueryPoolResults",
            )
            delta = int(results[1]) - int(results[0])
            bits = op.timestamp_bits
            if bits < 64:
                delta &= (1 << bits) - 1
            if delta < 0:
                raise vulkan_fp64.VulkanError("negative GPU timestamp delta")
            self.gpu_timestamp_ns += delta * float(op.limits["timestampPeriod"])

        # D2H transfer
        t4 = time.perf_counter_ns()
        yrange = vulkan_fp64.VkMappedMemoryRange(
            sType=vulkan_fp64.S_TYPE_MAPPED_MEMORY_RANGE,
            pNext=None,
            memory=op.memories["y"],
            offset=0,
            size=vulkan_fp64.VK_WHOLE_SIZE,
        )
        vulkan_fp64._check(
            fn["vkInvalidateMappedMemoryRanges"](op.device, 1, ctypes.byref(yrange)),
            "vkInvalidateMappedMemoryRanges",
        )
        raw = ctypes.string_at(op.mapped["y"], self.bytes_total)
        if len(raw) != self.bytes_total:
            raise vulkan_fp64.VulkanError("short readback from GPU output buffer")
        values = list((ctypes.c_double * self.dofs).from_buffer_copy(raw))
        t5 = time.perf_counter_ns()
        self.readback_ns += t5 - t4
        self.d2h_transfers += 1
        self.d2h_bytes += self.bytes_total

        op.validate_output(values)
        return values

    def device_summary(self):
        op = self._op
        return {
            "name": op.chosen["name"],
            "vendor_id": op.chosen["vendor_id"],
            "device_id": op.chosen["device_id"],
            "driver_version": op.chosen["driver_version"],
            "api_version": op.chosen["api_version"],
            "shader_float64": op.chosen["shader_float64"],
            "limits": op.limits,
            "limits_check": self.limits_check,
            "memory": op.memory_info,
            "workgroup_size": vulkan_fp64.WORKGROUP_SIZE,
            "workgroups": op.workgroups,
        }

    def transfer_and_timing_stats(self):
        # upload_ns/readback_ns measure host-side memcpy plus
        # vkFlushMappedMemoryRanges/vkInvalidateMappedMemoryRanges on
        # host-visible mapped memory, NOT a PCIe DMA transfer.  submit_wall_ns
        # is CPU submit + vkQueueWaitIdle wall time; gpu_timestamp_ns is the
        # GPU timestamp delta when exposed.  No speedup is claimed.
        return {
            "simulated": False,
            "transfer_timing_kind": "host_mapped_memory_copy_not_pcie_dma",
            "h2d_transfers": self.h2d_transfers,
            "d2h_transfers": self.d2h_transfers,
            "total_transfers": self.h2d_transfers + self.d2h_transfers,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "total_transfer_bytes": self.h2d_bytes + self.d2h_bytes,
            "gpu_dispatches": self.gpu_dispatches,
            "init_ns": self.init_ns,
            "record_ns": self.record_ns,
            "upload_ns": self.upload_ns,
            "submit_wall_ns": self.submit_wall_ns,
            "gpu_timestamp_ns": self.gpu_timestamp_ns if self.gpu_timestamp_available else None,
            "readback_ns": self.readback_ns,
        }


class SimulatedPKxOperator:
    """CPU-simulated per-node gather PKx operator for light unit tests ONLY.

    Mirrors operator.comp arithmetic and transfer accounting without touching
    Vulkan hardware.  Explicitly marked simulated=True.
    """

    def __init__(self, ny):
        self.counts = preflight.check_case_allowed(ny)
        self.ny = ny
        self.dofs = self.counts["dofs"]
        self.bytes_total = self.dofs * 8
        self.ke1, self.ke2 = reference_cpu.local_matrices()
        self.h2d_transfers = 0
        self.d2h_transfers = 0
        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.gpu_dispatches = 0
        self.apply_ns = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def apply(self, vector):
        if len(vector) != self.dofs:
            raise ValueError(f"input vector length {len(vector)} != {self.dofs}")
        self.h2d_transfers += 1
        self.h2d_bytes += self.bytes_total
        t0 = time.perf_counter_ns()
        out = reference_cpu.apply_pkx_gather_cpu(vector, self.ny, self.ke1, self.ke2)
        t1 = time.perf_counter_ns()
        self.apply_ns += t1 - t0
        self.gpu_dispatches += 1
        self.d2h_transfers += 1
        self.d2h_bytes += self.bytes_total
        for dof in reference_cpu.fixed_dofs(self.ny):
            if out[dof] != 0.0:
                raise RuntimeError(f"simulated PKx fixed dof {dof} is not zero")
        return out

    def transfer_and_timing_stats(self):
        return {
            "simulated": True,
            "h2d_transfers": self.h2d_transfers,
            "d2h_transfers": self.d2h_transfers,
            "total_transfers": self.h2d_transfers + self.d2h_transfers,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "total_transfer_bytes": self.h2d_bytes + self.d2h_bytes,
            "gpu_dispatches": self.gpu_dispatches,
            "init_ns": 0,
            "record_ns": 0,
            "upload_ns": 0,
            "submit_wall_ns": self.apply_ns,
            "gpu_timestamp_ns": None,
            "readback_ns": 0,
        }


def run_hybrid_vulkan_pcg(ny, shader_path, *, max_iterations=reference_cpu.DEFAULT_MAX_ITERATIONS):
    """Solve T3 bending with hybrid Vulkan FP64 PKx + CPU Jacobi/reductions/updates."""
    preflight.check_case_allowed(ny)
    t_total0 = time.perf_counter_ns()
    with ReusableVulkanPKxOperator(shader_path, ny) as op:
        solved = reference_cpu.solve_pcg_with_operator(
            ny, op.apply, max_iterations=max_iterations
        )
        device_info = op.device_summary()
        transfers = op.transfer_and_timing_stats()
    t_verify0 = time.perf_counter_ns()
    verification = reference_cpu.verify_solution_independently(ny, solved["u"])
    t_verify1 = time.perf_counter_ns()
    return {
        "mode": "hybrid-gpu",
        "architecture": HYBRID_ARCHITECTURE,
        "hybrid_split": HYBRID_SPLIT,
        "simulated": False,
        "ny": ny,
        "counts": solved["counts"],
        "iterations": solved["iterations"],
        "operator_calls": solved["operator_calls"],
        "passes": solved["passes"],
        "target": solved["target"],
        "accept": solved["accept"],
        "reported_relative_residual": solved["reported_relative_residual"],
        "solver_true_relative_residual": solved["solver_true_relative_residual"],
        "device": device_info,
        "transfers": transfers,
        "timings_ns": {
            **solved["timings_ns"],
            "verify_ns": t_verify1 - t_verify0,
            "total_ns": t_verify1 - t_total0,
        },
        "verification": verification,
        "u": solved["u"],
    }


def run_hybrid_simulated_pcg(ny, *, max_iterations=reference_cpu.DEFAULT_MAX_ITERATIONS):
    """Solve T3 bending with simulated gather PKx (light CPU test mode only)."""
    preflight.check_case_allowed(ny)
    t_total0 = time.perf_counter_ns()
    with SimulatedPKxOperator(ny) as op:
        solved = reference_cpu.solve_pcg_with_operator(
            ny, op.apply, max_iterations=max_iterations
        )
        transfers = op.transfer_and_timing_stats()
    t_verify0 = time.perf_counter_ns()
    verification = reference_cpu.verify_solution_independently(ny, solved["u"])
    t_verify1 = time.perf_counter_ns()
    return {
        "mode": "hybrid-simulated",
        "architecture": HYBRID_ARCHITECTURE,
        "hybrid_split": {
            **HYBRID_SPLIT,
            "note": "SIMULATED CPU gather operator used for light testing ONLY; no GPU executed",
        },
        "simulated": True,
        "ny": ny,
        "counts": solved["counts"],
        "iterations": solved["iterations"],
        "operator_calls": solved["operator_calls"],
        "passes": solved["passes"],
        "target": solved["target"],
        "accept": solved["accept"],
        "reported_relative_residual": solved["reported_relative_residual"],
        "solver_true_relative_residual": solved["solver_true_relative_residual"],
        "device": None,
        "transfers": transfers,
        "timings_ns": {
            **solved["timings_ns"],
            "verify_ns": t_verify1 - t_verify0,
            "total_ns": t_verify1 - t_total0,
        },
        "verification": verification,
        "u": solved["u"],
    }


def run_cpu_reference_pcg(ny, *, max_iterations=reference_cpu.DEFAULT_MAX_ITERATIONS):
    """Solve T3 bending with independent sequential CPU f64 reference."""
    preflight.check_case_allowed(ny)
    t_total0 = time.perf_counter_ns()
    solved = reference_cpu.solve_cpu_reference(ny, max_iterations=max_iterations)
    t_verify0 = time.perf_counter_ns()
    verification = reference_cpu.verify_solution_independently(ny, solved["u"])
    t_verify1 = time.perf_counter_ns()
    return {
        "mode": "cpu-ref",
        "architecture": solved["architecture"],
        "full_gpu": False,
        "simulated": False,
        "ny": ny,
        "counts": solved["counts"],
        "iterations": solved["iterations"],
        "operator_calls": solved["operator_calls"],
        "passes": solved["passes"],
        "target": solved["target"],
        "accept": solved["accept"],
        "reported_relative_residual": solved["reported_relative_residual"],
        "solver_true_relative_residual": solved["solver_true_relative_residual"],
        "device": None,
        "transfers": None,
        "timings_ns": {
            **solved["timings_ns"],
            "verify_ns": t_verify1 - t_verify0,
            "total_ns": t_verify1 - t_total0,
        },
        "verification": verification,
        "u": solved["u"],
    }


def _write_text_exclusive(path, text):
    """Write a new output file, refusing to overwrite an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        stream.write(text)


def _refuse_existing_output(path, what):
    if path is not None and Path(path).exists():
        raise OSError(f"refusing to overwrite existing {what}: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=("cpu-ref", "hybrid-gpu", "hybrid-simulated"),
        required=True,
    )
    parser.add_argument("--ny", type=int, required=True)
    parser.add_argument("--shader", type=Path, default=DEFAULT_SHADER)
    parser.add_argument(
        "--max-iterations", type=int, default=reference_cpu.DEFAULT_MAX_ITERATIONS
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vector-out", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        _refuse_existing_output(args.out, "result output")
        _refuse_existing_output(args.vector_out, "vector output")
        if args.mode == "cpu-ref":
            result = run_cpu_reference_pcg(args.ny, max_iterations=args.max_iterations)
        elif args.mode == "hybrid-gpu":
            result = run_hybrid_vulkan_pcg(
                args.ny, args.shader, max_iterations=args.max_iterations
            )
        else:
            result = run_hybrid_simulated_pcg(
                args.ny, max_iterations=args.max_iterations
            )

        u = result.pop("u")
        if args.vector_out is not None:
            _write_text_exclusive(
                args.vector_out, "".join(f"{val!r}\n" for val in u)
            )

        _write_text_exclusive(
            args.out,
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        if not result["verification"]["passed"]:
            print(
                f"p5gpu-pcg: independent verification failed: "
                f"{result['verification']['failures']}",
                file=sys.stderr,
            )
            return 1
        return 0
    except (
        preflight.PreflightError,
        vulkan_fp64.VulkanError,
        reference_cpu.SolveError,
        OSError,
        ValueError,
    ) as error:
        print(f"p5gpu-pcg: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
