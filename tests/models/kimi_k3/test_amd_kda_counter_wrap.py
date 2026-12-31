# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The joined KDA launches wait on int32 counters that only grow. After 2^31 / 5
launches (a day or more of decode) they pass the end of int32: a launch there must
still wait for its partial sums.

Only a card decides this test. An emulator (rocJITsu, 3 requests) passed the old text
of kda_in_core.cu, which fails here. On a card, too, that text went wrong in about 1 of
400 tries while nothing was slowed, so one workgroup is made late."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import kda_in_core, kda_six_rows

KS, TILES, STRIDE = 5, 50, 1088
OVER = 2**31 // KS  # this launch, counted from 0, is the first one past the end
# One chunk of every seventh tile stores its partial sums late.
AT = 'asm volatile("s_nop 15\\n\\ts_nop 15");\n'
LATE = (
    "if (c == 2 && t % 7 == 3)\n"
    "  for (int z = 0; z < 60; z++) __builtin_amdgcn_s_sleep(127);\n"
)


def _counters(launches: int, device) -> torch.Tensor:
    """As after that many launches."""
    c = torch.zeros(256 * STRIDE, dtype=torch.int32)
    arrived = (launches * KS + 2**31) % 2**32 - 2**31
    for word in (KS * 32, 544, 576):  # arrived in kda_in_core; started, arrived
        c[word::STRIDE][:TILES] = arrived
    c[512::STRIDE] = launches  # of each workgroup
    started = c.view(torch.int64)
    started[250 * STRIDE // 2] = launches * TILES * KS
    return c.to(device)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason="needs a ROCm GPU"
)
@pytest.mark.parametrize("module, q", [(kda_in_core, 4), (kda_six_rows, 6)])
def test_waits_for_partial_sums_past_int32(module, q, tmp_path):
    device = torch.device("cuda", 0)
    if "gfx950" not in torch.cuda.get_device_properties(device).gcnArchName:
        pytest.skip("gfx950 kernel")
    with open(module.SOURCE) as f:
        text = f.read()
    assert text.count(AT) == 1
    source = tmp_path / "late.cu"
    source.write_text(text.replace(AT, AT + LATE))
    lib = kda_in_core.load(str(source))

    torch.manual_seed(0)
    requests, bf16 = 180 // q, torch.bfloat16
    rows = requests * q

    def rand(*shape, k=1.0, dtype=bf16):
        return (torch.randn(shape) * k).to(device, dtype)

    weight = lambda t, **kw: SimpleNamespace(weight=t, **kw)  # noqa: E731
    f32 = torch.float32
    layer = SimpleNamespace(
        f_b_proj=weight(rand(1536, 128, k=0.1)),
        A_log=rand(12, k=0.3, dtype=f32),
        dt_bias=rand(1536, dtype=f32),
        decode_conv1d_weight=rand(3, 4, 1536, k=0.5, dtype=f32),
        o_norm=weight(1 + rand(128, k=0.1), eps=1e-5),
        gate_lower_bound=-5.0,
    )
    in_proj = rand(6288, 7168, k=0.0118)
    inputs = [rand(rows, 7168) for _ in range(5)]
    slots = torch.randperm(rows)[:rows].to(device, torch.int32).view(requests, q)
    m = SimpleNamespace(spec_state_indices_tensor=slots, num_spec_decodes=requests)
    accepted = torch.randint(1, q + 1, (requests,), dtype=torch.int32, device=device)
    states0 = rand(rows, 12, 128, 128, k=0.05, dtype=f32)
    conv0 = rand(rows, 8, 4608)
    part = torch.zeros(250 * 14 * 8 * 1024, dtype=torch.uint8, device=device)

    def outputs(launches: int) -> list[torch.Tensor]:
        states, conv = states0.clone(), conv0.clone()
        counters, outs = _counters(launches, device), []
        for x in inputs:
            out = torch.empty(rows, 12, 128, dtype=bf16, device=device)
            args = kda_in_core.core_args(
                layer, m, conv.transpose(1, 2), states, accepted, out
            )
            if module is kda_six_rows:  # without tags: every state is stored
                fields = {f[0]: getattr(args, f[0]) for f in args._fields_}
                args = kda_six_rows.Core(**fields, q=q)
            v = ctypes.c_void_p
            err = lib.kda_in_core(
                v(x.data_ptr()),
                x.stride(0),
                v(in_proj.data_ptr()),
                v(part.data_ptr()),
                v(counters.data_ptr()),
                ctypes.byref(args),
                v(torch.cuda.current_stream().cuda_stream),
            )
            assert err == 0
            outs.append(out)
        torch.accelerator.synchronize()
        return [*outs, states, conv]

    want, got = outputs(0), outputs(OVER - 2)
    assert not torch.equal(want[0], want[1])
    assert [torch.equal(a, b) for a, b in zip(want, got)] == [True] * len(want)
