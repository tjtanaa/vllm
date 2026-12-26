# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replace code in the workers and engine cores of a running engine, without a
restart.

`reconfigure` runs next to the API server. It drives every engine core and its
workers through the steps of `vllm.v1.worker.hot_reload`, and starts a step only
when all of them have finished the one before.
"""

import time
from typing import Any, Literal

import msgspec

from vllm.logger import init_logger
from vllm.plugins.live_changes import LiveChangeNotApplied, register_live_change
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.worker.hot_reload import CodeChange, run_step

logger = init_logger(__name__)

_LIVE_CHANGE = "vllm.reconfigure"

# Seconds. A rank that raises inside a collective leaves the others waiting in it.
_STEP_TIMEOUT = 600

# Any function of a worker may run inside a graph, so such a change re-records
# them all. The engine core runs nothing on the GPU.
_INVALIDATES = {
    "L0": [],
    "L2": ["graphs", "all_reduce_registrations", "prefix_cache"],
}

Acks = list[dict[str, Any]]


class EngineSpec(msgspec.Struct, forbid_unknown_fields=True):
    code: list[CodeChange]
    """All the replacements to have in place afterwards: `[]` is stock vLLM."""


class ReconfigureRequest(msgspec.Struct, forbid_unknown_fields=True):
    spec: EngineSpec
    max_level: Literal["L0", "L1", "L2", "L3", "L4", "L5", "L6"] = "L2"
    """Refuse a change that costs more than this."""
    dry_run: bool = False
    """Only build the replacements, next to the running code."""
    coverage: Literal["device", "host"] = "device"
    """`device` adds one GPU operation to each call of a replacement, to prove
    that captured graphs run it. Use `host` when measuring performance."""


class ReconfigureError(Exception):
    def __init__(self, message: str, *, serving: bool):
        super().__init__(message)
        self.serving = serving
        """Whether the engine serves on with the code it had before."""


def _run_step(engine_core: Any, name: str, args: tuple) -> Acks:
    if name.startswith("prepare"):
        changes, *rest = args
        args = (msgspec.convert(changes, list[CodeChange]), *rest)
    if name.endswith("_engine"):
        return [run_step(engine_core, name, args)]
    try:
        return engine_core.collective_rpc(run_step, _STEP_TIMEOUT, (name, args))
    except Exception as e:
        # The caller decides about the pause, not `call_live_change`.
        raise LiveChangeNotApplied(f"{type(e).__name__}: {e}") from e


def register() -> None:
    """Let this engine core run the steps."""
    register_live_change(_LIVE_CHANGE, _run_step)


async def _step(client: AsyncLLM, name: str, *args: Any) -> Acks:
    """Run a step on every worker. Raises if it failed on any."""
    results = await client.call_live_change(_LIVE_CHANGE, name, args)
    acks = [ack for r in results if r.status == "applied" for ack in r.value]
    errors = [f"engine {r.rank}: {r.error}" for r in results if r.status != "applied"]
    errors += [
        ("engine core" if a["rank"] is None else f"worker {a['rank']}")
        + f": {a['error']}"
        for a in acks
        if a["error"]
    ]
    if errors:
        raise RuntimeError(f"{name} failed on " + "; ".join(errors))
    return acks


def _check_matched(acks: Acks) -> None:
    for reports in zip(*(ack["code"] for ack in acks), strict=True):
        if not any(report["matched"] for report in reports):
            raise ValueError(f"No module matches {reports[0]['target']!r}")


def _check_ran(acks: Acks) -> None:
    for reports in zip(*(ack["code"] for ack in acks), strict=True):
        if reports[0]["kind"] == "forward":
            # A module runs wherever it exists, in the prefill and the decode batch.
            ran = all(
                any(counts.values())
                for report in reports
                if report["matched"]
                for counts in report["ran"].values()
            )
        else:
            # Warm-up counts too: `verify` prepares no inputs and samples nothing.
            # A pipeline stage may have no use for a function.
            ran = any(any(report["hits"].values()) for report in reports)
        if not ran:
            raise RuntimeError(f"The engine did not run {reports[0]['target']!r}")


async def _rollback(
    client: AsyncLLM, cause: Exception, core: bool, workers: bool
) -> None:
    logger.error("Reconfiguration failed, rolling back: %s", cause)
    try:
        if core:
            await _step(client, "rollback_engine")
        if workers:
            await _step(client, "rollback")
            await _step(client, "recapture")
    except Exception as e:
        raise ReconfigureError(
            f"{cause}. The rollback failed too ({e}), so the engine stays paused: "
            "restart it",
            serving=False,
        ) from e


async def reconfigure(client: AsyncLLM, request: ReconfigureRequest) -> dict[str, Any]:
    """Bring the engine to the code in `request`, or leave it as it was and raise
    `ReconfigureError`. The caller must not run two of these at a time."""
    seconds: dict[str, float] = {}

    async def timed(name: str, *args: Any) -> Acks:
        start = time.perf_counter()
        try:
            return await _step(client, name, *args)
        finally:
            seconds[name] = seconds.get(name, 0) + time.perf_counter() - start

    code = msgspec.to_builtins(request.spec.code)
    try:
        cores = await timed(
            "prepare_engine", [c for c in code if c["kind"] == "engine"]
        )
        acks = await timed(
            "prepare",
            [c for c in code if c["kind"] != "engine"],
            request.coverage == "device",
        )
        _check_matched(acks)
        core = not all(ack["unchanged"] for ack in cores)
        workers = not all(ack["unchanged"] for ack in acks)
        level = "L2" if workers else "L0"
        if request.max_level < level:
            raise ValueError(f"The change needs level {level}")
        if await client.is_paused():
            raise RuntimeError("The engine is paused or asleep")
    except Exception as e:
        raise ReconfigureError(str(e), serving=True) from e

    def result(status: str) -> dict[str, Any]:
        return {
            "status": status,
            "revision": acks[0]["revision"] + cores[0]["revision"],
            "level": level,
            "invalidates": _INVALIDATES[level],
            "timings": seconds,
            "workers": acks,
            "engine_cores": cores,
        }

    if request.dry_run:
        return result("prepared")
    if not core and not workers:
        return result("unchanged")

    # Warm-up reuses the KV blocks and the request slots, so running requests
    # are preempted and computed again. A KV connector may be moving their
    # blocks, so with one they finish first.
    # New scheduler code finds the requests and their blocks as they are.
    keep = not workers or client.vllm_config.kv_transfer_config is None
    paused_at = time.perf_counter()
    serving = True
    try:
        # `pause_generation` would reject new requests in `wait` mode. This queues
        # them, so the multimodal processor cache they may read has to stay too.
        await client.engine_core.call_utility_async(
            "pause_scheduler", "keep" if keep else "wait", workers, workers, False
        )
        seconds["pause"] = time.perf_counter() - paused_at
        try:
            if core:
                await timed("swap_engine")
                cores = await timed("report_engine")
            if workers:
                await timed("swap")
                eager = await timed("verify")
                await timed("recapture")
                acks = await timed("verify")
                # Host counts do not see a captured graph replay.
                _check_ran(acks if request.coverage == "device" else eager)
        except Exception as e:
            await _rollback(client, e, core, workers)
            raise
    except ReconfigureError:
        serving = False
        raise
    except Exception as e:
        raise ReconfigureError(str(e), serving=True) from e
    finally:
        if serving:
            try:
                await client.resume_generation()
            except Exception as e:
                raise ReconfigureError(f"Cannot resume: {e}", serving=False) from e
            seconds["downtime"] = time.perf_counter() - paused_at
    return result("applied")


async def report(client: AsyncLLM) -> dict[str, Any]:
    """What each process runs now, and how often it ran it."""
    acks, cores = await _step(client, "report"), await _step(client, "report_engine")
    return {
        "revision": acks[0]["revision"] + cores[0]["revision"],
        "workers": acks,
        "engine_cores": cores,
    }
