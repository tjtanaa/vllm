# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replace code in the workers of a running engine, without a restart.

`reconfigure` runs next to the API server. It drives every worker of every
engine core through the steps of `vllm.v1.worker.hot_reload`, and starts a step
only when all of them have finished the one before.
"""

import hashlib
import time
from pathlib import Path
from typing import Any, Literal

import msgspec

from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger
from vllm.plugins.live_changes import LiveChangeNotApplied, register_live_change
from vllm.v1.worker.hot_reload import CodeChange, run_step

logger = init_logger(__name__)

_LIVE_CHANGE = "vllm.reconfigure"

Acks = list[dict[str, Any]]


class CodeTarget(msgspec.Struct, forbid_unknown_fields=True):
    kind: Literal["forward", "python", "triton"]
    target: str
    path: str
    """Relative to `--hot-reload-dir`."""
    sha256: str | None = None


class ReconfigureRequest(msgspec.Struct, forbid_unknown_fields=True):
    code: list[CodeTarget]
    """All the replacements to have in place afterwards: `[]` is stock vLLM."""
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
    if name == "prepare":
        changes, count_on_device = args
        args = (msgspec.convert(changes, list[CodeChange]), count_on_device)
    try:
        return engine_core.collective_rpc(run_step, args=(name, args))
    except Exception as e:
        # The caller decides about the pause, not `call_live_change`.
        raise LiveChangeNotApplied(f"{type(e).__name__}: {e}") from e


def register() -> None:
    """Let this engine core run the steps."""
    register_live_change(_LIVE_CHANGE, _run_step)


async def _step(client: EngineClient, name: str, *args: Any) -> Acks:
    """Run a step on every worker. Raises if it failed on any."""
    results = await client.call_live_change(_LIVE_CHANGE, name, args)
    acks = [ack for r in results if r.status == "applied" for ack in r.value]
    errors = [f"engine {r.rank}: {r.error}" for r in results if r.status != "applied"]
    errors += [f"worker {a['rank']}: {a['error']}" for a in acks if a["error"]]
    if errors:
        raise RuntimeError(f"{name} failed on " + "; ".join(errors))
    return acks


def _read(code: list[CodeTarget], root: Path) -> list[CodeChange]:
    root = root.resolve()
    changes = []
    for item in code:
        path = (root / item.path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{item.path} is outside --hot-reload-dir")
        source = path.read_bytes()
        sha256 = hashlib.sha256(source).hexdigest()
        if item.sha256 not in (None, sha256):
            raise ValueError(f"{item.path} has sha256 {sha256}, not {item.sha256}")
        changes.append(
            CodeChange(item.kind, item.target, str(path), sha256, source.decode())
        )
    return changes


def _check_matched(acks: Acks) -> None:
    for reports in zip(*(ack["code"] for ack in acks), strict=True):
        if not any(report["matched"] for report in reports):
            raise ValueError(f"No module matches {reports[0]['target']!r}")


def _check_ran(acks: Acks) -> None:
    for reports in zip(*(ack["code"] for ack in acks), strict=True):
        ran = [
            any(any(counts.values()) for counts in report["ran"].values())
            for report in reports
            if report["matched"]
        ]
        # A module runs wherever it exists. A function exists on every rank, but
        # a pipeline stage may have no use for it.
        if not (all(ran) if reports[0]["kind"] == "forward" else any(ran)):
            raise RuntimeError(f"The engine did not run {reports[0]['target']!r}")


async def _rollback(client: EngineClient, cause: Exception) -> None:
    logger.error("Reconfiguration failed, rolling back: %s", cause)
    try:
        await _step(client, "rollback")
        await _step(client, "recapture")
    except Exception as e:
        raise ReconfigureError(
            f"{cause}. The rollback failed too ({e}), so the engine stays paused: "
            "restart it",
            serving=False,
        ) from e


async def reconfigure(
    client: EngineClient, request: ReconfigureRequest
) -> dict[str, Any]:
    """Bring the engine to the code in `request`, or leave it as it was and raise
    `ReconfigureError`. The caller must not run two of these at a time."""
    config = client.vllm_config
    assert config.model_config.hot_reload_dir is not None
    seconds: dict[str, float] = {}

    async def timed(name: str, *args: Any) -> Acks:
        start = time.perf_counter()
        try:
            return await _step(client, name, *args)
        finally:
            seconds[name] = time.perf_counter() - start

    try:
        changes = _read(request.code, Path(config.model_config.hot_reload_dir))
        acks = await timed(
            "prepare",
            [msgspec.to_builtins(change) for change in changes],
            request.coverage == "device",
        )
        _check_matched(acks)
        if await client.is_paused():
            raise RuntimeError("The engine is paused or asleep")
    except Exception as e:
        raise ReconfigureError(str(e), serving=True) from e
    if request.dry_run:
        return {"status": "prepared", "seconds": seconds, "workers": acks}

    # Warm-up reuses the KV blocks and the request slots, so running requests
    # are preempted and computed again. A KV connector may be moving their
    # blocks, so with one they finish first.
    mode = "keep" if config.kv_transfer_config is None else "wait"
    paused_at = time.perf_counter()
    serving = True
    try:
        await client.pause_generation(mode=mode, clear_cache=True)
        seconds["pause"] = time.perf_counter() - paused_at
        try:
            await timed("swap")
            await timed("recapture")
            acks = await timed("verify")
            _check_ran(acks)
        except Exception as e:
            await _rollback(client, e)
            raise
    except ReconfigureError:
        serving = False
        raise
    except Exception as e:
        raise ReconfigureError(str(e), serving=True) from e
    finally:
        if serving:
            await client.resume_generation()
            seconds["downtime"] = time.perf_counter() - paused_at
    return {"status": "applied", "seconds": seconds, "workers": acks}


async def report(client: EngineClient) -> Acks:
    """What each worker runs now, and how often it ran it."""
    return await _step(client, "report")
