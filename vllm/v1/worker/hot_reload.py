# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Steps of a live reconfiguration (`vllm.v1.engine.reconfigure`) in the workers
and, for the scheduler and other host code there, in the engine core.

They are functions that the engine core sends to the workers, not `Worker`
methods, so the `/collective_rpc` route, which looks a worker method up by name,
cannot run one of them without the pause and the rollback around it.
"""

import gc
import hashlib
import importlib
import importlib.util
import random
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, cast

import msgspec
import numpy as np
import torch
import torch.nn as nn
from torch._inductor.codecache import PyCodeCache

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.logger import init_logger
from vllm.triton_utils.dispatcher import _rebind_impls
from vllm.utils import jit_monitor
from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule
from vllm.v1.worker.gpu.eplb_utils import preserve_serving_state
from vllm.v1.worker.workspace import unlock_workspace

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


class CodeChange(  # type: ignore[call-arg]
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    """One replacement of code in the workers or in the engine core."""

    kind: Literal["forward", "python", "triton", "engine"]
    target: str
    """`forward`: a glob over the module names of the model ("" is the model
    itself, a "draft:" prefix selects the draft model). The others:
    "package.module:attribute"."""
    source: str
    """A Python module. `forward`: it defines `make_forward(original, module)`.
    `python` and `engine`: it defines `make_function(original)`. `engine` replaces
    the function in the engine core process, for example in the scheduler.
    `triton`: it defines a kernel with the name of the target."""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.source.encode()).hexdigest()


class Hits:
    """How often a replacement ran: `host` counts Python calls, `device` counts
    executions on the GPU, which also grows when a captured graph replays."""

    def __init__(self, device: torch.device | None):
        self.host = 0
        self.device = (
            None
            if device is None
            else torch.zeros((), dtype=torch.int64, device=device)
        )

    def count(self, fn: Callable) -> Callable:
        @wraps(fn)
        def counted(*args, **kwargs):
            self.host += 1
            if self.device is not None:
                self.device.add_(1)
            return fn(*args, **kwargs)

        return counted

    def read(self) -> dict[str, int]:
        hits = {"host": self.host}
        if self.device is not None:
            hits["device"] = int(self.device.item())
        return hits


def _stock(value: Any, installed: list["Patch"]) -> Any:
    """What `value` replaced, if it is the replacement of an installed patch."""
    return next((s.old for p in installed for s in p.slots if s.new is value), value)


class Slot:
    """An attribute that a patch replaces."""

    def __init__(self, owner: Any, name: str, installed: list["Patch"]):
        self.owner = owner
        self.name = name
        self._installed = installed
        # The stock value, also while an installed patch holds the attribute.
        # None if the owner inherits it from its class.
        self.old = _stock(vars(owner).get(name), installed)
        self.new: Any = None

    @property
    def original(self) -> Any:
        if self.old is not None:
            return self.old
        # `getattr` would find an installed patch, and unwrap a classmethod.
        is_class = isinstance(self.owner, type)
        for cls in self.owner.__mro__[1:] if is_class else type(self.owner).__mro__:
            if self.name in vars(cls):
                value = _stock(vars(cls)[self.name], self._installed)
                return value if is_class else value.__get__(self.owner)
        raise AttributeError(f"{self.owner!r} has no attribute {self.name!r}")

    def install(self) -> None:
        setattr(self.owner, self.name, self.new)

    def restore(self) -> None:
        if self.old is not None:
            setattr(self.owner, self.name, self.old)
        elif self.name in vars(self.owner):
            delattr(self.owner, self.name)


class Patch:
    """A `CodeChange` resolved against the objects of this worker."""

    def __init__(
        self,
        owner: "Worker | EngineCore",
        change: CodeChange,
        device: torch.device | None,
        installed: list["Patch"],
    ):
        self.change = change
        self.hits = Hits(device)
        self._counted_kernels: set[Any] = set()
        # Triton and Dynamo read source back from a file.
        self._copy = tempfile.TemporaryDirectory(prefix="vllm-hot-reload-")
        self.candidate = candidate = _load(change, Path(self._copy.name))
        if change.kind == "forward":
            make_forward = _get(candidate, "make_forward", change)
            self.slots = [
                Slot(module, "forward", installed)
                for module in _find_modules(cast("Worker", owner), change.target)
            ]
            for slot in self.slots:
                slot.new = self.hits.count(make_forward(slot.original, slot.owner))
            return
        module_name, _, path = change.target.partition(":")
        holder: Any = importlib.import_module(module_name)
        *parents, name = path.split(".")
        for parent in parents:
            holder = getattr(holder, parent)
        slot = Slot(holder, name, installed)
        self.slots = [slot]
        if change.kind == "triton":
            slot.new = _get(candidate, name, change)
            if _jit_function(slot.new) is None:
                raise TypeError(f"{name} in the source is no Triton kernel")
            return
        make_function = _get(candidate, "make_function", change)
        original = slot.original
        if isinstance(original, (staticmethod, classmethod)):
            slot.new = type(original)(self.hits.count(make_function(original.__func__)))
        else:
            slot.new = self.hits.count(make_function(original))

    def install(self) -> None:
        self._rebind_copies(lambda slot: (slot.old, slot.new))
        for slot in self.slots:
            slot.install()
        if self.change.kind == "triton":
            self._counted_kernels = _refresh_triton_kernels() | {self.slots[0].new}
            for kernel in self._counted_kernels:
                kernel.run = self.hits.count(kernel.run)

    def uninstall(self) -> None:
        """Also right after an `install` that failed half way, or none."""
        self._rebind_copies(lambda slot: (slot.new, slot.old))
        for slot in self.slots:
            slot.restore()
        for kernel in self._counted_kernels:
            vars(kernel).pop("run", None)
        self._counted_kernels = set()
        if self.change.kind == "triton":
            _refresh_triton_kernels()

    def _rebind_copies(self, pair: Callable[[Slot], tuple[Any, Any]]) -> None:
        """Rebind what `from module import name` copied to other modules."""
        if self.change.kind != "forward":
            _rebind_impls([pair(slot) for slot in self.slots if slot.old is not None])

    def report(self) -> dict[str, Any]:
        return {
            "kind": self.change.kind,
            "target": self.change.target,
            "sha256": self.change.sha256,
            "matched": len(self.slots),
            "hits": self.hits.read(),
        }


class _State:
    def __init__(self) -> None:
        self.prepared: list[Patch] = []
        self.installed: list[Patch] = []
        self.previous: list[Patch] = []
        # Counts the changes that were applied. A rollback restores it.
        self.revision = 0
        self.previous_revision = 0


def _state(owner: "Worker | EngineCore") -> _State:
    return vars(owner).setdefault("_hot_reload_state", _State())


def _load(change: CodeChange, directory: Path) -> ModuleType:
    name = f"vllm_hot_reload_{change.sha256[:16]}"
    file = directory / f"{name}.py"
    file.write_text(change.source)
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


def _get(candidate: ModuleType, name: str, change: CodeChange) -> Any:
    if not hasattr(candidate, name):
        raise AttributeError(f"The source for {change.target!r} must define `{name}`")
    return getattr(candidate, name)


def _find_modules(worker: "Worker", target: str) -> list[nn.Module]:
    model = worker.model_runner.get_model()
    if target.startswith("draft:"):
        target = target.removeprefix("draft:")
        draft_model = worker.model_runner.get_draft_model()
        if draft_model is None:
            raise ValueError("This engine has no draft model")
        model = draft_model
    return [m for name, m in model.named_modules() if fnmatchcase(name, target)]


def _check_supported(worker: "Worker", changes: list[CodeChange]) -> None:
    """Refuse, while the engine still serves, what a swap could not undo."""
    if not worker.use_v2_model_runner:
        raise ValueError("Start vLLM with VLLM_USE_V2_MODEL_RUNNER=1")
    if worker.vllm_config.parallel_config.data_parallel_size > 1:
        raise ValueError("Data parallelism is not supported")
    if worker.vllm_config.lora_config is not None:
        raise ValueError("Warm-up drops the loaded LoRA adapters")
    draft_model = worker.model_runner.get_draft_model()
    # A swap compiles the draft backbone again, but its compiled code does not go
    # through the `forward` of a module.
    models = [worker.model_runner.get_model()]
    if draft_model is not None and any(
        c.kind == "forward" and c.target.startswith("draft:") for c in changes
    ):
        models.append(draft_model)
    if any(has_compiled_submodule(model) for model in models):
        raise ValueError(
            "torch.compile may keep the old code. Start vLLM with "
            "--compilation-config.mode=0"
        )


def _jit_function(kernel: Any) -> Any:
    """The `@triton.jit` function below `@triton.autotune` and
    `@triton.heuristics`, None if `kernel` is no Triton kernel."""
    from triton.runtime.autotuner import Autotuner, Heuristics
    from triton.runtime.jit import JITFunction

    while isinstance(kernel, (Autotuner, Heuristics)):
        kernel = kernel.fn
    return kernel if isinstance(kernel, JITFunction) else None


def _refresh_triton_kernels() -> set[Any]:
    """Drop the compiled code of each Triton kernel whose source, or that of a
    function it inlines, is no longer what it was compiled from.
    Returns these kernels."""
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import JITFunction

    # Objects frozen after startup are invisible to `gc.get_objects`.
    gc.unfreeze()
    objects = gc.get_objects()
    # Inductor strips the function off its own kernels, which inline no others.
    kernels = [o for o in objects if isinstance(o, JITFunction) and o.hash and o.fn]
    old_keys = [kernel.hash for kernel in kernels]
    for kernel in kernels:
        kernel.hash = None
    changed = {
        kernel
        for kernel, old_key in zip(kernels, old_keys, strict=True)
        if kernel.cache_key != old_key
    }
    for kernel in changed:
        kernel.device_caches.clear()
    for tuner in (o for o in objects if isinstance(o, Autotuner)):
        fn = _jit_function(tuner)
        if any(fn is kernel for kernel in changed):
            tuner.cache.clear()
    return changed


def _runner(worker: "Worker") -> "GPUModelRunner":
    """`_check_supported` refuses the other model runner."""
    return cast("GPUModelRunner", worker.model_runner)


def _release_cuda_graphs(worker: "Worker") -> None:
    """Release every captured graph and move to a fresh graph pool."""
    # The GPU may still run the graphs and the compiled kernels freed below.
    torch.accelerator.synchronize()
    runner = _runner(worker)
    if runner.model_state.supports_mm_inputs:
        runner.model_state.encoder_runner.clear()
    # The manager clears the breakable wrappers only when it runs through them.
    CUDAGraphWrapper.clear_all_graphs()
    BreakableCUDAGraphWrapper.clear_all_graphs()
    worker.elastic_ep_executor._release_cuda_graphs()
    # Its torch.compiler.reset() keeps every module Inductor ever loaded. Their
    # kernels stay in GPU memory, 2 MiB each on ROCm, and each re-capture compiles
    # new ones.
    PyCodeCache.cache_clear()


def _recapture_cuda_graphs(worker: "Worker") -> None:
    """Warm up and capture as at startup, which also locks the workspace."""
    runner = _runner(worker)
    unlock_workspace()
    with _dummy_batches(worker):
        runner._dummy_run(
            runner.max_num_tokens,
            is_profile=True,
            skip_eplb=True,
            randomize_inputs=worker.randomize_dummy_inputs,
        )
        worker.compile_or_warm_up_model()


@contextmanager
def _dummy_batches(worker: "Worker") -> Iterator[None]:
    """Keep dummy batches out of the requests, the KV cache and the JIT monitor."""
    runner = _runner(worker)
    with jit_monitor.suspend(), preserve_serving_state(runner):
        try:
            yield
        finally:
            # A dummy run that raised leaves it disabled.
            runner.kv_connector.set_disabled(False)


def _replace(worker: "Worker", patches: list[Patch], revision: int) -> None:
    """Drop the graphs, which still point at the old kernels, then exchange the
    installed patches for `patches`."""
    # The new code may need more of it. The re-capture locks it again.
    unlock_workspace()
    _release_cuda_graphs(worker)
    AiterCustomAllreduce.release_graph_buffers()
    # Give back the cached blocks of the last requests before the re-capture
    # allocates buffers that it keeps: one of them pins the whole block.
    gc.collect()
    if torch.cuda.is_available():
        torch.accelerator.empty_cache()
    _exchange(worker, patches, revision)


def _exchange(
    owner: "Worker | EngineCore", patches: list[Patch], revision: int
) -> None:
    state = _state(owner)
    for patch in reversed(state.installed):
        patch.uninstall()
    state.installed = []
    for patch in patches:
        state.installed.append(patch)
        patch.install()
    state.revision = revision


def prepare(
    worker: "Worker", changes: list[CodeChange], count_on_device: bool
) -> dict[str, Any]:
    """Build the replacements next to the running code. The engine still serves:
    no graph work and no collectives here."""
    _check_supported(worker, changes)
    return _prepare(worker, changes, worker.device if count_on_device else None)


def _prepare(
    owner: "Worker | EngineCore",
    changes: list[CodeChange],
    device: torch.device | None,
) -> dict[str, Any]:
    state = _state(owner)
    state.previous, state.previous_revision = state.installed, state.revision
    state.prepared = []
    prepared = [Patch(owner, change, device, state.installed) for change in changes]
    replaced = [
        (id(slot.owner), slot.name) if slot.old is None else id(slot.old)
        for patch in prepared
        for slot in patch.slots
    ]
    if len(set(replaced)) != len(replaced):
        raise ValueError("Two changes replace the same function")
    _link(prepared, state.installed)
    state.prepared = prepared
    unchanged = [p.change for p in state.installed] == changes and all(
        (p.hits.device is None) == (device is None) for p in state.installed
    )
    return {"code": [patch.report() for patch in prepared], "unchanged": unchanged}


def _link(prepared: list[Patch], installed: list[Patch]) -> None:
    """Point what the new sources imported at the code that will be in place."""
    new = {id(s.old): s.new for p in prepared for s in p.slots if s.old is not None}
    for patch in prepared:
        own = [slot.new for slot in patch.slots]
        for name, value in list(vars(patch.candidate).items()):
            stock = _stock(value, installed)
            linked = new.get(id(stock), stock)
            # A source may call what it replaces.
            linked = stock if any(linked is slot for slot in own) else linked
            if linked is not value and not any(value is slot for slot in own):
                setattr(patch.candidate, name, linked)


def swap(worker: "Worker") -> dict[str, Any]:
    state = _state(worker)
    _replace(worker, state.prepared, state.previous_revision + 1)
    return {}


def rollback(worker: "Worker") -> dict[str, Any]:
    state = _state(worker)
    _replace(worker, state.previous, state.previous_revision)
    return {}


def prepare_engine(core: "EngineCore", changes: list[CodeChange]) -> dict[str, Any]:
    return _prepare(core, changes, None)


def swap_engine(core: "EngineCore") -> dict[str, Any]:
    state = _state(core)
    _exchange(core, state.prepared, state.previous_revision + 1)
    return {}


def rollback_engine(core: "EngineCore") -> dict[str, Any]:
    state = _state(core)
    _exchange(core, state.previous, state.previous_revision)
    return {}


def reset_caches_engine(core: "EngineCore") -> dict[str, Any]:
    """Preempt the requests and drop what the old code computed, also in a KV
    connector. The processor cache stays: queued requests may point into it."""
    if not core.reset_prefix_cache(reset_running_requests=True, reset_connector=True):
        raise RuntimeError("Failed to reset the KV connector cache")
    core.reset_encoder_cache()
    return {}


def report_engine(core: "EngineCore") -> dict[str, Any]:
    return {"code": [patch.report() for patch in _state(core).installed]}


def recapture(worker: "Worker") -> dict[str, Any]:
    # Warm-up seeds them again, which would repeat the samples since startup.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [worker.device] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices):
            _recapture_cuda_graphs(worker)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return {}


def verify(worker: "Worker") -> dict[str, Any]:
    """Run prefill and decode batches, and count how often each change ran.

    The batches do not leave the pipeline stage. So this also comes before
    `recapture`, eagerly: there, a stage whose new code raises would leave the
    other stages waiting for its output."""
    patches = _state(worker).installed
    runner = _runner(worker)
    ran: list[dict[str, dict[str, int]]] = [{} for _ in patches]
    batches: dict[str, tuple[int, dict[str, Any]]] = {
        # One request: several of one token each would be a decode batch.
        "prefill": (min(runner.max_num_tokens, 64), {"max_reqs": 1}),
        # A model may have other code for these (VLLM_K3_SP_PREFILL).
        "long_prefill": (
            min(runner.max_num_tokens, runner.max_model_len),
            {"max_reqs": 1},
        ),
        "decode": (runner.decode_query_len, {"uniform_decode": True}),
    }
    with _dummy_batches(worker):
        for name, (num_tokens, options) in batches.items():
            before = [patch.hits.read() for patch in patches]
            runner._dummy_run(num_tokens, skip_eplb=True, **options)
            torch.accelerator.synchronize()
            for patch, old, counts in zip(patches, before, ran, strict=True):
                new = patch.hits.read()
                counts[name] = {key: new[key] - old[key] for key in new}
    return {
        "code": [p.report() | {"ran": r} for p, r in zip(patches, ran, strict=True)]
    }


def report(worker: "Worker") -> dict[str, Any]:
    return {
        "code": [patch.report() for patch in _state(worker).installed],
        "free_bytes": torch.accelerator.get_memory_info(worker.device)[0],
    }


STEPS: dict[str, Callable[..., dict[str, Any]]] = {
    step.__name__: step
    for step in (
        *(prepare, swap, rollback, recapture, verify, report),
        *(prepare_engine, swap_engine, rollback_engine, report_engine),
        reset_caches_engine,
    )
}


def run_step(owner: "Worker | EngineCore", name: str, args: tuple) -> dict[str, Any]:
    """Run a step and report a failure instead of raising it: `collective_rpc`
    raises the first error only, and the caller needs the state of every rank."""
    start = time.perf_counter()
    try:
        ack = {"error": None} | STEPS[name](owner, *args)
    except Exception as e:
        logger.exception("Reconfiguration step %s failed", name)
        ack = {"error": f"{type(e).__name__}: {e}"}
    return ack | {
        "rank": getattr(owner, "rank", None),
        "revision": _state(owner).revision,
        "seconds": time.perf_counter() - start,
    }
