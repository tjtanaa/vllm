# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts, workgroups ordered by compute die: every tile runs exactly once and
one weight tile stays on one die."""

import pytest
import torch

pytest.importorskip("amd_kernels")
pytest.importorskip("flydsl")

from vllm.models.kimi_k3.amd.ops.third_party.moe_front import (  # noqa: E402
    experts_die_order,
)


class _Int:
    """The arithmetic of the kernel's Int32 on a tensor of all group numbers."""

    def __init__(self, v):
        self.v = v


def _op(name):
    def f(self, other):
        return _Int(getattr(self.v, name)(getattr(other, "v", other)))

    return f


for _name in ("add", "radd", "sub", "mul", "rmul", "mod", "floordiv", "lt", "le"):
    setattr(_Int, f"__{_name}__", _op(f"__{_name}__"))


def _select(self, a, b):
    a, b = (torch.as_tensor(getattr(x, "v", x)) for x in (a, b))
    return _Int(torch.where(self.v, a, b))


setattr(_Int, "select", _select)  # noqa: B010


@pytest.mark.parametrize("order, tiles", [("order1", 12), ("order2", 7)])
@pytest.mark.parametrize("blocks", [1, 7, 63, 64, 65, 128, 200, 1056, 1299])
def test_every_tile_once_and_on_one_die(order, tiles, blocks):
    group = torch.arange(blocks * tiles)
    out = getattr(experts_die_order, order)(_Int(group), blocks).v
    assert torch.equal(out.sort().values, group)
    whole = blocks // 64 * 64 * tiles  # the rest keeps the plain order
    assert torch.equal(out[whole:], group[whole:])
    if order == "order1":
        for tile in range(8):
            dies = group[:whole][out[:whole] % tiles == tile] % 8
            assert bool((dies == tile).all())
