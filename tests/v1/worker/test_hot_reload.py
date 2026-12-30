# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live reconfiguration: the worker steps and the order they run in."""

import asyncio
import importlib
import random
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call

import msgspec
import pytest
import torch
import torch.nn as nn

from vllm.triton_utils.importing import HAS_TRITON
from vllm.v1.engine import reconfigure
from vllm.v1.engine.core import EngineCore
from vllm.v1.worker import hot_reload

pytestmark = pytest.mark.cpu_test

FORWARD = """
def make_forward(original, module):
    def forward(x):
        return original(x) + {}
    return forward
"""
FUNCTION = """
def make_function(original):
    return lambda x: original(x) * 10
"""
ONE, TWO = FORWARD.format(1), FORWARD.format(2)
BAD = "def make_forward(original, module):\n    raise ValueError('no')"
CRASH = "def make_forward(original, module):\n    return lambda x: 1 / 0"


class Layer(nn.Module):
    def forward(self, x):
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer(), Layer()])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.fixture
def worker(monkeypatch):
    model = Model()
    x = torch.zeros(())
    runner = SimpleNamespace(
        get_model=lambda: model,
        get_draft_model=lambda: None,
        max_num_tokens=128,
        max_model_len=128,
        decode_query_len=1,
        _dummy_run=lambda *args, **kwargs: model(x),
    )
    worker = SimpleNamespace(
        rank=0,
        device=torch.device("cpu"),
        model_runner=runner,
        use_v2_model_runner=True,
        vllm_config=SimpleNamespace(
            lora_config=None, parallel_config=SimpleNamespace(data_parallel_size=1)
        ),
        recapture=lambda: None,
    )
    monkeypatch.setattr(hot_reload, "_dummy_batches", nullcontext)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(hot_reload, "unlock_workspace", lambda: None)
    monkeypatch.setattr(hot_reload, "_release_cuda_graphs", lambda worker: None)
    monkeypatch.setattr(
        hot_reload, "_recapture_cuda_graphs", lambda worker: worker.recapture()
    )
    worker.model = lambda: model(x).item()
    return worker


@pytest.fixture
def modules(monkeypatch):
    """`user` imported `function` from `lib` by name."""
    lib, user = ModuleType("hr_lib"), ModuleType("hr_user")
    vars(lib)["function"] = vars(user)["function"] = lambda x: x + 1
    monkeypatch.setitem(sys.modules, "hr_lib", lib)
    monkeypatch.setitem(sys.modules, "hr_user", user)
    return lib, user


class Client:
    """An engine client with one engine core and one worker."""

    def __init__(self, worker):
        self.worker = worker
        self.calls = []
        self.vllm_config = SimpleNamespace(kv_transfer_config=None)
        self.engine_core = SimpleNamespace(
            call_utility_async=self.call_utility,
            call_utility_all_async=self.call_utility_all,
        )
        self.connector_resets = True
        self.core = SimpleNamespace(
            collective_rpc=lambda fn, timeout, args: [fn(self.worker, *args)],
            reset_prefix_cache=lambda **kwargs: self.connector_resets,
            reset_encoder_cache=lambda: None,
        )

    async def call_utility_all(self, method, step, args):
        assert method == "reconfigure_step"
        self.calls.append(step)
        return [EngineCore.reconfigure_step(self.core, step, args)]

    async def is_paused(self):
        return False

    async def call_utility(self, method, mode, clear_cache):
        assert method == "pause_scheduler"
        assert not clear_cache
        self.calls.append(f"pause:{mode}")

    async def resume_generation(self):
        self.calls.append("resume")

    def put(self, *code, **kwargs):
        fields = ("kind", "target", "source")
        spec = {"code": [dict(zip(fields, item, strict=True)) for item in code]}
        request = msgspec.convert(
            {"spec": spec, **kwargs}, reconfigure.ReconfigureRequest
        )
        return asyncio.run(reconfigure.reconfigure(self, request))


@pytest.fixture
def client(worker):
    return Client(worker)


PREPARE = ["prepare_engine", "prepare"]
SWAP = [*PREPARE, "pause:keep", "reset_caches_engine", "swap", "verify"]
STEPS = [*SWAP, "recapture", "verify", "resume"]
ROLLBACK = ["rollback", "recapture", "resume"]


def test_swap_replace_and_restore(client, worker):
    result = client.put(("forward", "layers.*", ONE))
    assert client.calls == STEPS
    assert (result["status"], result["revision"]) == ("applied", 1)
    assert worker.model() == 2
    [change] = result["workers"][0]["code"]
    assert change["matched"] == 2
    assert change["ran"]["decode"] == {"host": 2, "device": 2}

    # The next set replaces this one; it does not stack on top of it.
    client.put(("forward", "layers.1", TWO))
    assert worker.model() == 2
    client.put()
    assert worker.model() == 0
    assert all("forward" not in vars(m) for m in worker.model_runner.get_model().layers)


def test_python_function_is_replaced_in_every_importer(client, worker, modules):
    lib, user = modules
    stock = lib.function
    model = worker.model_runner.get_model()
    model.layers[0].forward = lambda x: user.function(x)
    client.put(("python", "hr_lib:function", FUNCTION))
    assert lib.function(1) == user.function(1) == 20
    client.put()
    assert lib.function is stock
    assert user.function is stock


def test_stock_is_restored_after_a_change_of_alias(client, worker, modules):
    lib, user = modules
    stock = lib.function
    model = worker.model_runner.get_model()
    model.layers[0].forward = lambda x: user.function(x)
    client.put(("python", "hr_lib:function", FUNCTION))
    client.put(("python", "hr_user:function", FUNCTION))
    assert lib.function(1) == user.function(1) == 20
    client.put()
    assert lib.function is stock
    assert user.function is stock


def test_inherited_classmethod(client, worker, modules):
    class Base:
        @classmethod
        def name(cls, x):
            return x + len(cls.__name__)

    class Sub(Base):
        pass

    class SubSub(Sub):
        pass

    vars(modules[0])["Sub"] = Sub
    model = worker.model_runner.get_model()
    model.layers[0].forward = lambda x: SubSub().name(x)
    code = (
        "def make_function(original):\n    return lambda cls, x: original(cls, x) * {}"
    )
    for factor in (10, 100):  # The second does not stack on the first.
        client.put(("python", "hr_lib:Sub.name", code.format(factor)))
        assert SubSub.name(0) == SubSub().name(0) == 6 * factor
        assert Base.name(0) == 4
    client.put()
    assert "name" not in vars(Sub)


def test_unsupported_engine_is_refused_before_the_pause(client, worker):
    worker.vllm_config.parallel_config.data_parallel_size = 2
    with pytest.raises(reconfigure.ReconfigureError, match="Data parallel") as e:
        client.put()
    assert e.value.serving
    assert client.calls == PREPARE


@pytest.mark.parametrize("compiled", ["target", "draft"])
def test_compiled_model(client, worker, monkeypatch, compiled):
    """A compiled draft only rules out changes of its own modules."""
    target, draft = worker.model_runner.get_model(), Model()
    worker.model_runner.get_draft_model = lambda: draft
    model = target if compiled == "target" else draft
    monkeypatch.setattr(hot_reload, "has_compiled_submodule", lambda m: m is model)
    with pytest.raises(reconfigure.ReconfigureError, match="compile"):
        client.put(("forward", "draft:layers.*", ONE))
    change = ("forward", "layers.*", ONE)
    if compiled == "draft":
        assert client.put(change)["status"] == "applied"
    else:
        with pytest.raises(reconfigure.ReconfigureError, match="compile"):
            client.put(change)


def test_connector_that_cannot_reset_changes_nothing(client, worker):
    client.connector_resets = False
    with pytest.raises(reconfigure.ReconfigureError, match="connector") as e:
        client.put(("forward", "layers.*", ONE))
    assert e.value.serving
    assert client.calls == [*PREPARE, "pause:keep", "reset_caches_engine", "resume"]
    assert worker.model() == 0


def test_change_above_max_level_is_refused(client):
    with pytest.raises(reconfigure.ReconfigureError, match="L2"):
        client.put(("forward", "layers.*", ONE), max_level="L1")
    assert client.calls == PREPARE


def test_engine_core_code_keeps_graphs_and_caches(client, worker, modules):
    lib, _ = modules
    forward = ("forward", "layers.*", ONE)
    client.put(forward)
    client.calls.clear()
    change = ("engine", "hr_lib:function", FUNCTION)
    result = client.put(forward, change, max_level="L0")
    steps = [*PREPARE, "pause:keep", "swap_engine", "report_engine", "resume"]
    assert client.calls == steps
    assert (result["level"], result["revision"]) == ("L0", 2)
    assert (lib.function(1), worker.model()) == (20, 2)

    client.calls.clear()
    assert client.put(forward, change)["status"] == "unchanged"
    assert client.calls == PREPARE

    client.put()
    assert (lib.function(1), worker.model()) == (2, 0)


def test_failed_worker_change_restores_the_engine_core(client, worker, modules):
    lib, _ = modules
    with pytest.raises(reconfigure.ReconfigureError):
        client.put(
            ("engine", "hr_lib:function", FUNCTION), ("forward", "layers.*", CRASH)
        )
    assert (lib.function(1), worker.model()) == (2, 0)


def test_dry_run_does_not_pause(client, worker):
    client.put(("forward", "layers.*", ONE), dry_run=True)
    assert client.calls == PREPARE
    assert worker.model() == 0


@pytest.mark.parametrize(
    "code",
    [
        [("forward", "layers.*", BAD)],
        [("forward", "nothing.*", ONE)],
        [("forward", "layers.*", "x = 1")],
        [("forward", "layers.*", ONE), ("forward", "layers.0", TWO)],
        [("python", "hr_lib:function", FUNCTION)] * 2,
        [("python", "vllm.no_such_module:f", FUNCTION)],
    ],
    ids=["candidate", "no_match", "no_factory", "overlap", "twice", "import"],
)
def test_refused_before_the_pause(client, worker, modules, code):
    with pytest.raises(reconfigure.ReconfigureError) as e:
        client.put(*code)
    assert e.value.serving
    assert "pause:keep" not in client.calls
    assert worker.model() == 0


def test_rollback_to_the_previous_change(client, worker, modules):
    client.put(("forward", "layers.*", ONE))
    client.calls.clear()
    warm_up = [*SWAP, "recapture", "verify"]
    for code, steps in (
        (("forward", "layers.*", CRASH), SWAP),
        (("python", "hr_lib:function", FUNCTION), warm_up),  # Nothing calls it.
    ):
        with pytest.raises(reconfigure.ReconfigureError) as e:
            client.put(code)
        assert e.value.serving
        assert client.calls == [*steps, *ROLLBACK]
        assert worker.model() == 2
        assert hot_reload._state(worker).revision == 1
        client.calls.clear()


def test_stays_paused_when_the_rollback_fails(client, worker):
    def fail():
        raise RuntimeError("out of memory")

    worker.recapture = fail
    with pytest.raises(reconfigure.ReconfigureError, match="restart it") as e:
        client.put(("forward", "layers.*", ONE))
    assert not e.value.serving
    assert "resume" not in client.calls


def test_waits_for_requests_with_a_kv_connector(client):
    client.vllm_config.kv_transfer_config = object()
    client.put(("forward", "layers.*", ONE))
    assert "pause:wait" in client.calls


def test_reports_a_forward_that_decode_does_not_run(client, worker):
    """Specialized decode does not call the modules; prefill still does."""
    dummy_run = worker.model_runner._dummy_run
    worker.model_runner._dummy_run = lambda *args, uniform_decode=False, **kwargs: (
        None if uniform_decode else dummy_run()
    )
    [change] = client.put(("forward", "layers.*", ONE))["workers"][0]["code"]
    assert change["ran"]["decode"] == {"host": 0, "device": 0}
    assert change["ran"]["prefill"] == {"host": 2, "device": 2}

    worker.model_runner._dummy_run = lambda *args, **kwargs: None
    with pytest.raises(reconfigure.ReconfigureError, match="did not run"):
        client.put(("forward", "layers.*", TWO))
    assert worker.model() == 2


def test_dummy_batches_leave_the_kv_connector_enabled(monkeypatch):
    connector = SimpleNamespace(disabled=True)
    connector.set_disabled = lambda value: setattr(connector, "disabled", value)
    worker = SimpleNamespace(model_runner=SimpleNamespace(kv_connector=connector))
    monkeypatch.setattr(
        hot_reload, "preserve_serving_state", lambda runner: nullcontext()
    )
    with pytest.raises(ValueError), hot_reload._dummy_batches(worker):
        raise ValueError
    assert not connector.disabled


def test_release_drops_every_graph(monkeypatch):
    calls = []
    encoder = SimpleNamespace(clear=lambda: calls.append("encoder"))
    state = SimpleNamespace(supports_mm_inputs=True, encoder_runner=encoder)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(model_state=state),
        elastic_ep_executor=SimpleNamespace(
            _release_cuda_graphs=lambda: calls.append("managers")
        ),
    )
    for name in ("CUDAGraphWrapper", "BreakableCUDAGraphWrapper"):
        monkeypatch.setattr(
            getattr(hot_reload, name),
            "clear_all_graphs",
            lambda n=name: calls.append(n),
        )
    monkeypatch.setattr(
        hot_reload.torch.accelerator, "synchronize", lambda: calls.append("wait")
    )
    # Old compiled kernels leave GPU memory only once Inductor forgets them.
    monkeypatch.setattr(
        hot_reload.PyCodeCache, "cache_clear", lambda: calls.append("forget")
    )
    hot_reload._release_cuda_graphs(worker)
    assert calls == [
        "wait",
        "encoder",
        "CUDAGraphWrapper",
        "BreakableCUDAGraphWrapper",
        "managers",
        "forget",
    ]


def test_host_coverage_accepts_code_that_only_runs_in_a_graph(client, worker):
    """After the capture a decode batch replays its graph: no Python runs."""
    dummy_run, captured = worker.model_runner._dummy_run, []
    worker.recapture = lambda: captured.append(True)
    worker.model_runner._dummy_run = lambda *args, uniform_decode=False, **kwargs: (
        None if uniform_decode and captured else dummy_run()
    )
    client.put(("forward", "layers.*", ONE), coverage="host")
    assert worker.model() == 2


def test_a_new_source_does_not_keep_the_previous_code(client, worker, modules):
    lib, user = modules
    lib.other = lambda x: lib.function(x)
    worker.model_runner._dummy_run = lambda *args, **kwargs: (
        lib.function(0),
        lib.other(0),
    )
    client.put(("python", "hr_lib:function", FUNCTION))
    assert lib.function(1) == 20
    importer = """
from hr_lib import function

def make_function(original):
    return lambda x: function(x)
"""
    client.put(("python", "hr_lib:other", importer))
    assert lib.other(1) == 2
    client.put(
        ("python", "hr_lib:other", importer), ("python", "hr_lib:function", FUNCTION)
    )
    assert lib.other(1) == 20


def test_a_module_forward_replaces_a_class_forward(client, worker, monkeypatch):
    lib = ModuleType("hr_layer")
    vars(lib)["Layer"] = Layer
    monkeypatch.setitem(sys.modules, "hr_layer", lib)
    whole_class = """
def make_function(original):
    return lambda self, x: original(self, x) + 5
"""
    client.put(("python", "hr_layer:Layer.forward", whole_class))
    assert worker.model() == 10
    client.put(("forward", "layers.*", ONE))
    assert worker.model() == 2
    client.put()
    assert worker.model() == 0


def test_samples_do_not_repeat_after_a_reload(client, worker):
    worker.recapture = lambda: (random.seed(0), torch.manual_seed(0))
    client.put(("forward", "layers.*", ONE))
    first = random.random(), torch.rand(()).item()
    client.put()
    assert (random.random(), torch.rand(()).item()) != first


KERNEL = """
from vllm.triton_utils import tl, triton

@triton.jit
def helper(x):
    return x + {0}

@triton.heuristics({{}})
@triton.jit
def wrapped(ptr):
    tl.store(ptr, {0})

@triton.jit
def kernel(ptr):
    tl.store(ptr, helper(tl.load(ptr)))
"""


@pytest.mark.skipif(not HAS_TRITON, reason="Triton needs a GPU")
def test_triton_kernels_that_inline_the_target_recompile(client, worker, tmp_path):
    (tmp_path / "hr_kernels.py").write_text(KERNEL.format(1))
    sys.path.insert(0, str(tmp_path))
    try:
        lib = importlib.import_module("hr_kernels")
        stock, stock_key = lib.helper, lib.kernel.cache_key
        lib.kernel.device_caches[0] = "compiled"
        with pytest.raises(reconfigure.ReconfigureError, match="did not run"):
            client.put(("triton", "hr_kernels:helper", KERNEL.format(2)))
        assert lib.helper is stock
        assert lib.kernel.cache_key == stock_key

        change = hot_reload.CodeChange("triton", "hr_kernels:helper", KERNEL.format(2))
        lib.kernel.device_caches[0] = "compiled"
        patch = hot_reload.Patch(worker, change, worker.device, [])
        patch.install()
        assert lib.kernel.cache_key != stock_key
        assert not lib.kernel.device_caches
        assert "run" in vars(lib.kernel)
        patch.uninstall()
        assert lib.kernel.cache_key == stock_key
        assert "run" not in vars(lib.kernel)
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("hr_kernels", None)


def test_release_graph_buffers_rebuilds_the_aiter_communicators(monkeypatch):
    impl = MagicMock(side_effect=lambda *args, **kwargs: MagicMock())
    name = "aiter.dist.device_communicators.custom_all_reduce"
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), MagicMock())
    monkeypatch.setitem(sys.modules, name, MagicMock(CustomAllreduce=impl))
    cls = hot_reload.AiterCustomAllreduce
    monkeypatch.setattr(cls, "_instances", [])
    monkeypatch.setattr(
        cls, "registers_graph_buffers", property(lambda c: c._register_graph_buffers)
    )
    comm = cls("group", 0, max_size=16)
    unregistered = cls("group", 0, register_graph_buffers=False)
    old, kept = comm.aiter_ca, unregistered.aiter_ca

    cls.release_graph_buffers()
    old.close.assert_called_once_with()
    assert comm.aiter_ca is not old
    assert unregistered.aiter_ca is kept
    assert impl.call_args == call("group", 0, max_size=16)
