# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live reconfiguration: the worker steps and the order they run in."""

import asyncio
import hashlib
import importlib
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.plugins.live_changes import LiveChangeResult
from vllm.triton_utils.importing import HAS_TRITON
from vllm.v1.engine import reconfigure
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
        decode_query_len=1,
        _dummy_run=lambda *args, **kwargs: model(x),
    )
    worker = SimpleNamespace(
        rank=0,
        device=torch.device("cpu"),
        model_runner=runner,
        cache_config=SimpleNamespace(enable_extensible_kv_cache=False),
        vllm_config=SimpleNamespace(lora_config=None),
        release_cuda_graphs=lambda: None,
        recapture_cuda_graphs=lambda: None,
    )
    monkeypatch.setattr(hot_reload, "preserve_serving_state", nullcontext)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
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

    def __init__(self, worker, hot_reload_dir):
        self.worker = worker
        self.calls = []
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hot_reload_dir=str(hot_reload_dir)),
            kv_transfer_config=None,
        )

    async def call_live_change(self, name, step, args):
        self.calls.append(step)
        engine_core = SimpleNamespace(
            collective_rpc=lambda fn, args: [fn(self.worker, *args)]
        )
        value = reconfigure._run_step(engine_core, step, args)
        return [LiveChangeResult("applied", value, rank=0)]

    async def is_paused(self):
        return False

    async def pause_generation(self, *, mode, clear_cache):
        self.calls.append(f"pause:{mode}")

    async def resume_generation(self):
        self.calls.append("resume")

    def put(self, *code, **kwargs):
        code = [reconfigure.CodeTarget(*item) for item in code]
        request = reconfigure.ReconfigureRequest(code, **kwargs)
        return asyncio.run(reconfigure.reconfigure(self, request))


@pytest.fixture
def client(worker, tmp_path):
    for name, source in {
        "one": FORWARD.format(1),
        "two": FORWARD.format(2),
        "function": FUNCTION,
        "bad": "def make_forward(original, module):\n    raise ValueError('no')",
        "crash": "def make_forward(original, module):\n    return lambda x: 1 / 0",
    }.items():
        (tmp_path / f"{name}.py").write_text(source)
    return Client(worker, tmp_path)


STEPS = ["prepare", "pause:keep", "swap", "recapture", "verify", "resume"]


def test_swap_replace_and_restore(client, worker):
    result = client.put(("forward", "layers.*", "one.py"))
    assert client.calls == STEPS
    assert worker.model() == 2
    [change] = result["workers"][0]["code"]
    assert change["matched"] == 2
    assert change["ran"]["decode"] == {"host": 2, "device": 2}

    # The next set replaces this one; it does not stack on top of it.
    client.put(("forward", "layers.1", "two.py"))
    assert worker.model() == 2
    client.put()
    assert worker.model() == 0
    assert all("forward" not in vars(m) for m in worker.model_runner.get_model().layers)


def test_python_function_is_replaced_in_every_importer(client, worker, modules):
    lib, user = modules
    stock = lib.function
    model = worker.model_runner.get_model()
    model.layers[0].forward = lambda x: user.function(x)
    client.put(("python", "hr_lib:function", "function.py"))
    assert lib.function(1) == user.function(1) == 20
    client.put()
    assert lib.function is stock
    assert user.function is stock


def test_stock_is_restored_after_a_change_of_alias(client, worker, modules):
    lib, user = modules
    stock = lib.function
    model = worker.model_runner.get_model()
    model.layers[0].forward = lambda x: user.function(x)
    client.put(("python", "hr_lib:function", "function.py"))
    client.put(("python", "hr_user:function", "function.py"))
    assert lib.function(1) == user.function(1) == 20
    client.put()
    assert lib.function is stock
    assert user.function is stock


def test_unsupported_engine_is_refused_before_the_pause(client, worker):
    worker.cache_config.enable_extensible_kv_cache = True
    with pytest.raises(reconfigure.ReconfigureError, match="extensible") as e:
        client.put()
    assert e.value.serving
    assert client.calls == ["prepare"]


def test_dry_run_does_not_pause(client, worker):
    client.put(("forward", "layers.*", "one.py"), dry_run=True)
    assert client.calls == ["prepare"]
    assert worker.model() == 0


@pytest.mark.parametrize(
    "code",
    [
        [("forward", "layers.*", "bad.py")],
        [("forward", "nothing.*", "one.py")],
        [("forward", "layers.*", "one.py", "0" * 64)],
        [("forward", "layers.*", "../one.py")],
        [("forward", "layers.*", "one.py"), ("forward", "layers.0", "two.py")],
        [("python", "hr_lib:function", "function.py")] * 2,
        [("python", "vllm.no_such_module:f", "function.py")],
    ],
    ids=["candidate", "no_match", "sha256", "outside", "overlap", "twice", "import"],
)
def test_refused_before_the_pause(client, worker, modules, code):
    with pytest.raises(reconfigure.ReconfigureError) as e:
        client.put(*code)
    assert e.value.serving
    assert "pause:keep" not in client.calls
    assert worker.model() == 0


def test_rollback_to_the_previous_change(client, worker, modules):
    client.put(("forward", "layers.*", "one.py"))
    client.calls.clear()
    # `verify` fails: the new forward raises, or nothing calls the function.
    for code in (
        ("forward", "layers.*", "crash.py"),
        ("python", "hr_lib:function", "function.py"),
    ):
        with pytest.raises(reconfigure.ReconfigureError) as e:
            client.put(code)
        assert e.value.serving
        assert client.calls == [*STEPS[:-1], "rollback", "recapture", "resume"]
        assert worker.model() == 2
        client.calls.clear()


def test_stays_paused_when_the_rollback_fails(client, worker):
    def fail():
        raise RuntimeError("out of memory")

    worker.recapture_cuda_graphs = fail
    with pytest.raises(reconfigure.ReconfigureError, match="restart it") as e:
        client.put(("forward", "layers.*", "one.py"))
    assert not e.value.serving
    assert "resume" not in client.calls


def test_waits_for_requests_with_a_kv_connector(client):
    client.vllm_config.kv_transfer_config = object()
    client.put()
    assert "pause:wait" in client.calls


def test_sha256_of_the_file_is_accepted(client, worker, tmp_path):
    sha256 = hashlib.sha256((tmp_path / "one.py").read_bytes()).hexdigest()
    client.put(("forward", "layers.0", "one.py", sha256))
    assert worker.model() == 1


KERNEL = """
from vllm.triton_utils import tl, triton

@triton.jit
def helper(x):
    return x + {}

@triton.jit
def kernel(ptr):
    tl.store(ptr, helper(tl.load(ptr)))
"""


@pytest.mark.skipif(not HAS_TRITON, reason="Triton needs a GPU")
def test_triton_kernels_that_inline_the_target_recompile(client, worker, tmp_path):
    (tmp_path / "hr_kernels.py").write_text(KERNEL.format(1))
    (tmp_path / "helper.py").write_text(KERNEL.format(2))
    sys.path.insert(0, str(tmp_path))
    try:
        lib = importlib.import_module("hr_kernels")
        stock, stock_key = lib.helper, lib.kernel.cache_key
        lib.kernel.device_caches[0] = "compiled"
        with pytest.raises(reconfigure.ReconfigureError, match="did not run"):
            client.put(("triton", "hr_kernels:helper", "helper.py"))
        assert lib.helper is stock
        assert lib.kernel.cache_key == stock_key

        [change] = reconfigure._read(
            [reconfigure.CodeTarget("triton", "hr_kernels:helper", "helper.py")],
            tmp_path,
        )
        lib.kernel.device_caches[0] = "compiled"
        patch = hot_reload.Patch(worker, change, True, [])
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
