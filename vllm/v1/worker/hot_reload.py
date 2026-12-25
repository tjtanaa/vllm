# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker steps of a live reconfiguration (`vllm.v1.engine.reconfigure`).

They are functions that the engine core sends to the workers, not `Worker`
methods, so the `/collective_rpc` route, which looks a worker method up by name,
cannot run one of them without the pause and the rollback around it.
"""

import gc
import importlib
import importlib.util
import sys
import tempfile
import time
from collections.abc import Callable
from fnmatch import fnmatchcase
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

import msgspec
import torch
import torch.nn as nn

from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.logger import init_logger
from vllm.triton_utils.dispatcher import _is_triton_kernel, _rebind_impls
from vllm.utils import jit_monitor
from vllm.v1.worker.gpu.warmup import preserve_serving_state

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


class CodeChange(msgspec.Struct, frozen=True):
    """One replacement of code in the workers."""

    kind: Literal["forward", "python", "triton"]
    target: str
    """`forward`: a glob over the module names of the model ("" is the model
    itself, a "draft:" prefix selects the draft model). `python` and `triton`:
    "package.module:attribute"."""
    path: str
    sha256: str
    source: str
    """What the frontend read from `path`, so that every rank runs the same."""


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


class Slot:
    """An attribute that a patch replaces."""

    def __init__(self, owner: Any, name: str, installed: list["Patch"]):
        self.owner = owner
        self.name = name
        # The stock value, also while another patch occupies the attribute.
        # None if the owner inherits it from its class.
        self.old = next(
            (
                slot.old
                for patch in installed
                for slot in patch.slots
                if slot.owner is owner and slot.name == name
            ),
            vars(owner).get(name),
        )
        self.new: Any = None

    @property
    def original(self) -> Any:
        if self.old is not None:
            return self.old
        cls = type(self.owner) if isinstance(self.owner, nn.Module) else self.owner
        inherited = getattr(cls, self.name)
        if isinstance(self.owner, nn.Module):
            return inherited.__get__(self.owner)
        return inherited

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
        worker: "Worker",
        change: CodeChange,
        count_on_device: bool,
        installed: list["Patch"],
    ):
        self.change = change
        self.hits = Hits(worker.device if count_on_device else None)
        self._counted_kernels: set[Any] = set()
        candidate = _load(change)
        if change.kind == "forward":
            make_forward = _get(candidate, "make_forward", change)
            self.slots = [
                Slot(module, "forward", installed)
                for module in _find_modules(worker, change.target)
            ]
            for slot in self.slots:
                slot.new = self.hits.count(make_forward(slot.original, slot.owner))
            return
        module_name, _, path = change.target.partition(":")
        owner: Any = importlib.import_module(module_name)
        *parents, name = path.split(".")
        for parent in parents:
            owner = getattr(owner, parent)
        slot = Slot(owner, name, installed)
        self.slots = [slot]
        if change.kind == "triton":
            slot.new = _get(candidate, name, change)
            if not _is_triton_kernel(slot.new):
                raise TypeError(f"{name} in {change.path} is no Triton kernel")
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


def _state(worker: "Worker") -> _State:
    return vars(worker).setdefault("_hot_reload_state", _State())


def _load(change: CodeChange) -> ModuleType:
    """Import the candidate from a private copy: Triton and Dynamo read source
    back from the file, which the user may be editing again by then."""
    name = f"vllm_hot_reload_{change.sha256[:16]}"
    file = Path(tempfile.mkdtemp(prefix="vllm-hot-reload-")) / f"{name}.py"
    file.write_text(change.source)
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _get(candidate: ModuleType, name: str, change: CodeChange) -> Any:
    if not hasattr(candidate, name):
        raise AttributeError(f"{change.path} must define `{name}`")
    return getattr(candidate, name)


def _find_modules(worker: "Worker", target: str) -> list[nn.Module]:
    model = worker.model_runner.get_model()
    if target.startswith("draft:"):
        target = target.removeprefix("draft:")
        draft_model = getattr(worker.model_runner.speculator, "model", None)
        if draft_model is None:
            raise ValueError("This engine has no draft model")
        model = draft_model
    modules = [m for name, m in model.named_modules() if fnmatchcase(name, target)]
    for module in modules:
        if isinstance(module, TorchCompileWithNoGuardsWrapper) and not getattr(
            module, "do_not_compile", False
        ):
            raise ValueError(
                f"torch.compile owns the forward of {type(module).__name__}; "
                "patch the modules inside it"
            )
    return modules


def _refresh_triton_kernels() -> set[Any]:
    """Drop the compiled code of each Triton kernel whose source, or that of a
    function it inlines, is no longer what it was compiled from.
    Returns these kernels."""
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import JITFunction

    # Objects frozen after startup are invisible to `gc.get_objects`.
    gc.unfreeze()
    objects = gc.get_objects()
    kernels = [o for o in objects if isinstance(o, JITFunction) and o.hash]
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
        fn = tuner.fn
        while not isinstance(fn, JITFunction):
            fn = fn.fn
        if fn in changed:
            tuner.cache.clear()
    return changed


def _replace(worker: "Worker", patches: list[Patch]) -> None:
    """Drop the graphs, which still point at the old kernels, then exchange the
    installed patches for `patches`."""
    worker.release_cuda_graphs()
    AiterCustomAllreduce.release_graph_buffers()
    state = _state(worker)
    for patch in reversed(state.installed):
        patch.uninstall()
    state.installed = []
    for patch in patches:
        state.installed.append(patch)
        patch.install()


def prepare(
    worker: "Worker", changes: list[CodeChange], count_on_device: bool
) -> dict[str, Any]:
    """Build the replacements next to the running code. The engine still serves:
    no graph work and no collectives here."""
    state = _state(worker)
    state.prepared = []
    prepared = [
        Patch(worker, change, count_on_device, state.installed) for change in changes
    ]
    slots = {(id(slot.owner), slot.name) for p in prepared for slot in p.slots}
    if len(slots) != sum(len(patch.slots) for patch in prepared):
        raise ValueError("Two changes replace the same function")
    state.prepared = prepared
    return {"code": [patch.report() for patch in prepared]}


def swap(worker: "Worker") -> dict[str, Any]:
    state = _state(worker)
    state.previous = state.installed
    _replace(worker, state.prepared)
    return {}


def rollback(worker: "Worker") -> dict[str, Any]:
    _replace(worker, _state(worker).previous)
    return {}


def recapture(worker: "Worker") -> dict[str, Any]:
    with jit_monitor.suspend():
        worker.recapture_cuda_graphs()
    return {"allocated_bytes": torch.accelerator.memory_allocated()}


def verify(worker: "Worker") -> dict[str, Any]:
    """Run a prefill and a decode batch, and count how often each change ran."""
    patches = _state(worker).installed
    runner = worker.model_runner
    ran: list[dict[str, dict[str, int]]] = [{} for _ in patches]
    batches = {
        "prefill": (min(runner.max_num_tokens, 64), False),
        "decode": (runner.decode_query_len, True),
    }
    with preserve_serving_state(runner):
        for name, (num_tokens, uniform_decode) in batches.items():
            before = [patch.hits.read() for patch in patches]
            runner._dummy_run(num_tokens, uniform_decode=uniform_decode, skip_eplb=True)
            torch.accelerator.synchronize()
            for patch, old, counts in zip(patches, before, ran, strict=True):
                new = patch.hits.read()
                counts[name] = {key: new[key] - old[key] for key in new}
    return {
        "code": [p.report() | {"ran": r} for p, r in zip(patches, ran, strict=True)]
    }


def report(worker: "Worker") -> dict[str, Any]:
    return {"code": [patch.report() for patch in _state(worker).installed]}


STEPS = {
    step.__name__: step for step in (prepare, swap, rollback, recapture, verify, report)
}


def run_step(worker: "Worker", name: str, args: tuple) -> dict[str, Any]:
    """Run a step and report a failure instead of raising it: `collective_rpc`
    raises the first error only, and the caller needs the state of every rank."""
    start = time.perf_counter()
    try:
        ack = {"error": None} | STEPS[name](worker, *args)
    except Exception as e:
        logger.exception("Reconfiguration step %s failed", name)
        ack = {"error": f"{type(e).__name__}: {e}"}
    return ack | {"rank": worker.rank, "seconds": time.perf_counter() - start}
