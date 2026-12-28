# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SP ShardQ with three small whole weights per DSA layer.

ShardQ (rocm_sp_shardq.py) lets a rank attend only its own rows with all heads.
That needs five whole weights. q_b_proj, W_UK and W_UV carry the query and the
sparse MLA kernel and are small (2 GB for all DSA layers of Kimi-K3.1); g_proj
and o_proj are 8 GB. With VLLM_K3_SP_KEEP_DSA=1 the three small ones stay on
every GPU, and a step too small for the weight stream takes ShardQ as well: the
values [own rows, all heads] go back to the owners of the heads, and the gate and
o_proj run on this rank's heads as without ShardQ.
"""

import torch

import vllm.envs as envs
from vllm.models.kimi_k3.amd.ops import sp_collectives as sc
from vllm.triton_utils import tl, triton

_CHUNKS = 2
_CTAS_PER_RANK = 16


def wanted(sp) -> bool:
    """Whether a DSA layer call of the current step uses the kept weights only."""
    stream = getattr(sp, "stream", None)
    return envs.VLLM_K3_SP_KEEP_DSA and stream is not None and not stream.on_dsa


@triton.jit
def _push_heads(
    src_ptr,
    src_stride,
    dst_a32,
    dst_row,
    Cr,
    K,
    n_tiles,
    rank,
    ctas,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Rows dst_row .. dst_row + Cr of owner o's [rows, K] buffer = columns
    o*K .. (o+1)*K of the Cr rows at src."""
    pid = tl.program_id(0)
    o = (rank + 1 + pid) % WORLD
    pb = (tl.load(dst_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
    sc._push_loop(
        src_ptr + o * K,
        src_stride,
        Cr,
        pb,
        o,
        dst_row,
        0,
        K,
        n_tiles,
        pid,
        ctas,
        WORLD,
        BR,
        BC,
    )


def rows_to_heads(comm, v: torch.Tensor, rows: int) -> torch.Tensor:
    """V [R, world * K]: this rank's rows (block-cyclic, _CHUNKS chunks) of all
    heads. Returns [rows, K], every row of this rank's heads in token order, in
    the buffer "x": read it before the next collective on "x" is issued."""
    R, W = v.shape[0], comm.world
    K, Cr = v.shape[1] // W, R // _CHUNKS
    assert rows == R * W and v.shape[1] == K * W and v.stride(1) == 1
    assert Cr % sc.BR == 0
    b = comm._buf("x", rows * K)
    bc, ctas = sc._bc(K), _CTAS_PER_RANK * W
    comm._barrier(b)
    for j in range(_CHUNKS):
        _push_heads[(ctas,)](
            v[j * Cr :],
            v.stride(0),
            b.a32,
            j * Cr * W + comm.rank * Cr,
            Cr,
            K,
            (Cr // sc.BR) * (K // bc) * W,
            comm.rank,
            ctas,
            WORLD=W,
            BR=sc.BR,
            BC=bc,
            num_warps=4,
        )
    comm._barrier(b)
    return b.t[: rows * K].view(rows, K)


def _own_block(st: dict, r: dict, y: torch.Tensor) -> torch.Tensor:
    """The n attended rows y at their places among this rank's R rows."""
    R = st["cr"] * _CHUNKS
    if y.shape[0] == R:
        return y
    out, p = y.new_zeros(R, y.shape[1]), 0
    for j, ((a0, _), (a, b)) in enumerate(zip(st["sl"], r["sl"])):
        lo = j * st["cr"] + a - a0
        out[lo : lo + b - a] = y[p : p + b - a]
        p += b - a
    return out


def gather_input(st: dict) -> None:
    """The gate needs every row of the layer input. If the layer projected own
    rows only, gather it on the side stream beside the sparse MLA kernel (called
    after the KV gather, which would share the links with it)."""
    if st["own"] is None:
        return
    x, cr, T = st["x"], st["cr"], st["T"]
    own = x.new_zeros(cr * _CHUNKS, x.shape[1])
    for j, (a, b) in enumerate(st["sl"]):
        a, b = min(a, T), min(b, T)
        own[j * cr : j * cr + b - a] = x[a:b]
    st["wide"] = (own, *st["sp"].ag_async(own, "x"))


def finish(st: dict, r: dict, v: torch.Tensor | None, output: torch.Tensor) -> None:
    """From the values of own rows (None: no rows) to the rows of o_proj."""
    from vllm.model_executor.layers.mla import mla_output_gate

    layer, sp, rows, T, nd = st["layer"], st["sp"], st["rows"], r["T"], r["nd"]
    own, x, evs = st.pop("wide", (None, st["x"], ()))
    if evs:
        torch.cuda.current_stream().wait_event(evs[-1])
    width = output.shape[1] * sp.world
    if v is None:
        v = output.new_empty(0, width)
    a = rows_to_heads(sp.comm, _own_block(st, r, v), rows)
    if nd:
        a[:nd] = output[:nd]

    def produce(j: int) -> torch.Tensor:
        s = sp.chunk(j, rows, T)
        gate = torch.mm(x[s], layer.g_proj.weight.t())
        return torch.mm(
            mla_output_gate(a[s].contiguous(), gate, True), layer.o_proj.weight.t()
        )

    # A replayed graph runs its collectives without the host state that lets a
    # reduce-scatter skip its entry barrier: before and after this sequence.
    sp.comm.begin_forward()
    st["out"].copy_(sp.rs_pipelined(rows, layer.o_proj.weight.shape[0], produce))
    sp.comm.begin_forward()
    del own
