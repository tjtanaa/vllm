# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exchange-free ShardQ for sparse MLA on sequence-parallel prefill (ROCm).

Sequence-parallel prefill keeps the residual stream row-sharded, but each DSA
layer still attends all T tokens with the rank's local heads and reduce-scatters
o_proj. With VLLM_K3_SP_SHARDQ=1 a rank attends only its own prefill rows with
every head: q_b_proj, W_UK, W_UV, g_proj and o_proj are all-gathered once per
layer, so the rank finishes the o_proj output of its rows locally. No query or
output exchange and no o_proj reduce-scatter.

Breakable CUDA graphs replay everything outside the attention op, so the
wrapper only registers tensors (capture) and the per-step work runs inside the
attention op (enter / attend / leave). A step whose prefill rows do not take
the KV-gather path runs the normal math eagerly instead.
"""

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.logger import init_logger

logger = init_logger(__name__)

_CHUNKS = 2
_cap: dict | None = None
_rt: dict | None = None
_stash: dict[int, dict] = {}
_weights: dict[int, dict] = {}
_kept: dict[int, dict] = {}
# A layer call registered for a dropped graph would still answer own_topk_rows:
# if the new code no longer takes ShardQ, the top-k of the other rows is missing.
BreakableCUDAGraphWrapper.on_clear_all.append(_stash.clear)


def _capturing() -> bool:
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    return BreakableCUDAGraphCapture.is_active()


def begin(sp, rows: int, T: int) -> dict | None:
    """Open a sequence-parallel DSA layer call (rows padded rows, T tokens)."""
    from vllm.models.kimi_k3.amd.ops import sp_dsa_split_tail

    global _cap
    _cap = None
    stream = getattr(sp, "stream", None)
    # A step too small for streamed weights uses the kept ones, or takes the path
    # without ShardQ. The choice depends on `rows` only, so every step of a graph
    # size makes the same.
    split = sp_dsa_split_tail.wanted(sp)
    if envs.VLLM_K3_SP_SHARDQ and (stream is None or stream.on_dsa or split):
        _cap = dict(
            sp=sp,
            rows=rows,
            T=T,
            cr=rows // _CHUNKS // sp.world,
            R=rows // sp.world,
            sl=[(s.start, s.stop) for s in sp.own_rows(rows)],
            st=None,
            own=None,
            split=split,
        )
    return _cap


def end() -> None:
    global _cap
    _cap = None


def shards(layer) -> list | None:
    """This rank's part of the projections a layer needs whole. None: the layer
    does not take ShardQ."""
    from vllm.models.kimi_k3.amd.ops.weight_stream import Shard

    ml = layer.mla_attn
    qb, og, gp = layer.q_b_proj, layer.o_proj, layer.g_proj
    plain = layer.rotary_emb is None and not layer.dcp_q_replicate and layer.is_sparse
    uk, uv = getattr(ml, "W_UK_T", None), getattr(ml, "W_UV", None)
    if (
        not plain
        or getattr(ml.impl, "sp_shardq", None) is None
        or qb is None
        or gp is None
        or uk is None
        or uv is None
        or any(x.dtype != torch.bfloat16 for x in (qb.weight, og.weight, gp.weight))
        or any(x.dtype != torch.bfloat16 for x in (uk, uv))
        or any(getattr(m, "bias", None) is not None for m in (qb, og, gp))
    ):
        return None
    big = [Shard("g", gp.weight, 0), Shard("o", og.weight, 1)]
    if id(layer) in _kept:
        return big
    return big + [
        Shard("q", qb.weight, 0),
        Shard("uk", uk.contiguous().flatten(0, 1), 0, (-1, *uk.shape[1:])),
        Shard("uv", uv.contiguous().flatten(0, 1), 0, (-1, *uv.shape[1:])),
    ]


def keep_small(layer, sp) -> int:
    """Gather and keep q_b_proj, W_UK and W_UV of a layer; returns the bytes.
    Collective."""
    if shards(layer) is None:
        return 0
    ml, ag = layer.mla_attn, sp.tp.all_gather
    w = dict(
        q_t=ag(layer.q_b_proj.weight.detach().contiguous(), dim=0).t().contiguous(),
        uk=ag(ml.W_UK_T.detach().contiguous(), dim=0),
        uv=ag(ml.W_UV.detach().contiguous(), dim=0),
    )
    size = sum(x.numel() * x.element_size() for x in w.values())
    og = layer.o_proj.weight
    w["out"] = og.new_zeros(sp.max_rows // sp.world, og.shape[0])
    _kept[id(layer)] = w
    return size


def _full_weights(layer, sp) -> dict | None:
    if _cap is not None and _cap["split"]:
        return _kept.get(id(layer))
    w = _weights.get(id(layer))
    if w is not None:
        return w or None
    if _capturing() or torch.cuda.is_current_stream_capturing():
        return None
    own = shards(layer)
    if own is None:
        _weights[id(layer)] = {}
        return None
    if (stream := getattr(sp, "stream", None)) is not None:
        whole = stream.dsa(own)
        if whole is None:
            _weights[id(layer)] = {}
            return None
        w = {f"{n}_t": whole[n].t() for n in ("q", "g", "o") if n in whole}
        if (kept := _kept.get(id(layer))) is not None:
            w.update(kept)
        else:
            w.update(uk=whole["uk"], uv=whole["uv"])
            w["out"] = torch.zeros(
                sp.max_rows // sp.world,
                w["o_t"].shape[1],
                dtype=w["o_t"].dtype,
                device=w["o_t"].device,
            )
        _weights[id(layer)] = w
        return w
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    ml = layer.mla_attn
    qb, og, gp, uk, uv = layer.q_b_proj, layer.o_proj, layer.g_proj, ml.W_UK_T, ml.W_UV

    def ag(x: torch.Tensor, dim: int) -> torch.Tensor:
        return tp.all_gather(x.detach().contiguous(), dim=dim)

    o_t = ag(og.weight, 1).t().contiguous()
    w = dict(
        q_t=ag(qb.weight, 0).t().contiguous(),
        uk=ag(uk, 0),
        uv=ag(uv, 0),
        g_t=ag(gp.weight, 0).t().contiguous(),
        o_t=o_t,
        out=torch.zeros(
            sp.max_rows // sp.world, o_t.shape[1], dtype=o_t.dtype, device=o_t.device
        ),
    )
    _weights[id(layer)] = w
    return w


def will_capture(layer, T: int) -> bool:
    """Whether `capture` takes the open call of `layer` with T tokens."""
    c = _cap
    if c is None or c["T"] != T:
        return False
    if torch.cuda.is_current_stream_capturing() and not _capturing():
        return False
    w = _full_weights(layer, c["sp"])
    return w is not None and c["R"] <= w["out"].shape[0]


def set_own_inputs(own):
    """The open call computes its projections from own rows (sp_own_inputs.py)."""
    assert _cap is not None
    _cap["own"] = own
    return own


def find_own_inputs(prefix: str, index_q: torch.Tensor) -> dict | None:
    """The registered call with own-row inputs that made this indexer query."""
    for st in _stash.values():
        own = st.get("own")
        if (
            own is not None
            and st["T"] == index_q.shape[0]
            and own.index_q.data_ptr() == index_q.data_ptr()
            and st["layer"].indexer.k_cache.prefix == prefix
        ):
            return st
    return None


def capture(layer, x: torch.Tensor, q_c: torch.Tensor):
    """Register a DSA layer call; returns the query placeholder, or None."""
    from vllm.utils.torch_utils import weak_ref_tensor

    c = _cap
    if not will_capture(layer, x.shape[0]):
        if c is not None and c["own"] is not None:
            raise RuntimeError("SP ShardQ: own-row inputs without ShardQ")
        return None
    assert c is not None
    w = _full_weights(layer, c["sp"])
    assert w is not None
    # A one-element key: the attention op finds this call by its address.
    q = q_c.new_empty((1, 1, 1)).expand(x.shape[0], layer.num_heads, layer.qk_head_dim)
    st = dict(
        layer=layer,
        x=weak_ref_tensor(x),
        q_c=weak_ref_tensor(q_c),
        q=q,
        out=w["out"][: c["R"]],
        w=w,
        sp=c["sp"],
        T=c["T"],
        rows=c["rows"],
        cr=c["cr"],
        sl=c["sl"],
        own=c["own"],
        split=c["split"],
        eager=not _capturing(),
    )
    if st["eager"]:
        for k in [k for k, v in _stash.items() if v["eager"]]:
            del _stash[k]
    _stash[q.data_ptr()] = st
    c["st"] = st
    return q


def o_proj_forward(c: dict | None, base, o_proj, result: list):
    """o_proj.forward for the layer call: the finished rows when registered."""

    def forward(input_):
        if c is not None and c["st"] is not None:
            out = c["st"]["out"]
            result.append(out)
            return (out, None) if o_proj.return_bias else out
        return base(input_)

    return forward


def _gate(layer, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Local heads' attention output times sigmoid(g_proj(x))."""
    from vllm.model_executor.layers.mla import mla_output_gate

    gate = F.linear(x, layer.g_proj.weight)
    return mla_output_gate(a.contiguous(), gate, True)


def taking() -> bool:
    return _rt is not None and _rt["fast"]


def num_decode() -> int:
    return _rt["nd"] if taking() else 0  # type: ignore[index]


def prefill_rows(t: int) -> int:
    return _rt["T"] - _rt["nd"] if taking() else t  # type: ignore[index]


def _takes_kvgather(ml, md, q_rep=None) -> bool:
    """Whether the step's prefill rows attend a gathered copy of their context."""
    impl = ml.impl
    T, nd = int(md.num_actual_tokens), int(md.num_decode_tokens)
    sq = getattr(md, "shardq", None) if ml.use_shardq else None
    qrep = q_rep is not None and getattr(sq, "gathered_context", None) is None
    return (
        nd < T
        and md.num_prefills is not None
        and impl.dcp_world_size > 1
        and impl.is_sparse
        and not ml.use_pcp
        and not qrep
        and not ml._use_sparse_mha(md)
        and hasattr(impl, "sparse_dcp_prefill_kvgather")
        and impl.use_dcp_prefill_kvgather(md, T)
        # Contexts too long for one gather buffer: the normal path splits them.
        and getattr(md, "_dcp_kvgather_groups", None) is None
    )


def own_topk_rows(prefix: str, T: int, metadata: dict) -> list[tuple[int, int]] | None:
    """The rows [a, b) of a T token step whose top-k this rank reads in the layer
    with indexer cache `prefix`; None: any row."""
    for st in _stash.values():
        layer = st["layer"]
        if st["T"] != T or layer.indexer.k_cache.prefix != prefix:
            continue
        ml = layer.mla_attn
        if not _takes_kvgather(ml, metadata[ml.layer_name]):
            return None
        st["own_topk"] = True
        return st["sl"]
    return None


def enter(ml, q: torch.Tensor, md, q_rep, quant_key) -> torch.Tensor:
    """Start of the attention op: build the step's queries, pick the path."""
    global _rt
    _rt = None
    st = _stash.get(q.data_ptr())
    if st is None:
        return q
    q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    layer, w = st["layer"], st["w"]
    T, nd = int(md.num_actual_tokens), int(md.num_decode_tokens)
    fast = quant_key is None and _takes_kvgather(ml, md, q_rep)
    if st.pop("own_topk", False) and not fast:
        raise RuntimeError("SP ShardQ: top-k of own rows only on the normal path")
    r = dict(st=st, nd=nd, T=T, fast=fast, done=False)
    h, qk = q.shape[1], q.shape[2]
    q_c = st["q_c"]
    if not fast:
        q[:T] = F.linear(q_c[:T], layer.q_b_proj.weight).view(T, h, qk)
        _rt = r
        return q
    if nd:
        q[:nd] = F.linear(q_c[:nd], layer.q_b_proj.weight).view(nd, h, qk)
    st["out"].zero_()
    sl = [(min(max(a, nd), T), min(max(b, nd), T)) for a, b in st["sl"]]
    oi = torch.cat([torch.arange(a, b, device=q.device) for a, b in sl])
    n = oi.numel()
    if n:
        P, L, Rp = ml.qk_nope_head_dim, ml.kv_lora_rank, ml.qk_rope_head_dim
        heads = w["uk"].shape[0]
        qf = torch.mm(q_c.index_select(0, oi), w["q_t"]).view(n, heads, P + Rp)
        qa = torch.empty(n, heads, L + Rp, dtype=qf.dtype, device=q.device)
        torch.bmm(qf[..., :P].transpose(0, 1), w["uk"], out=qa[..., :L].transpose(0, 1))
        qa[..., L:] = qf[..., P:]
        r["q"] = qa
        if not st["split"]:
            r["gate"] = torch.mm(st["x"].index_select(0, oi), w["g_t"])
    r.update(sl=sl, oi=oi, n=n)
    _rt = r
    logger.info_once(
        "VLLM_K3_SP_SHARDQ: sparse MLA prefill attends own rows with all heads."
    )
    return q


def attend(impl, gathered: torch.Tensor, idx: torch.Tensor, md, layer) -> bool:
    """KV-gather prefill path: attend own rows with all heads, through o_proj."""
    r = _rt
    if r is None or not r["fast"] or r["done"]:
        return False
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as be

    st, n = r["st"], r["n"]
    r["done"] = True
    if st["split"]:
        from vllm.models.kimi_k3.amd.ops import sp_dsa_split_tail

        sp_dsa_split_tail.gather_input(st)
    if not n:
        return True
    w, q, dev = st["w"], r["q"], gathered.device
    heads, lat = q.shape[1], impl.kv_lora_rank
    indptr, packed = be._compact_dcp_indices(idx.index_select(0, r["oi"] - r["nd"]))
    o = torch.empty(n, heads, lat, dtype=md.attn_out_dtype, device=dev)
    if getattr(impl, "kv_per_tensor", False):
        # 576 B per-tensor fp8 rows: the FlyDSL fp8 kernel with an fp8 query,
        # the same contract as the backend's _kvgather_consume.
        from vllm import _custom_ops as ops
        from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
            flydsl_sparse_mla_fp8ds_fwd,
            flydsl_sparse_mla_fp8ds_heads_supported,
        )

        if layer is None or not flydsl_sparse_mla_fp8ds_heads_supported(heads):
            raise ValueError(f"SP ShardQ: no 576 B fp8 kernel for {heads} heads")
        q8, _ = ops.scaled_fp8_quant(q.reshape(n, -1), layer._q_scale)
        res, _ = flydsl_sparse_mla_fp8ds_fwd(
            q8.view(n, heads, q.shape[2]),
            gathered,
            indptr,
            packed,
            impl.scale * layer._q_scale_float * layer._k_scale_float,
            kv_per_tensor=True,
            output_scale=layer._k_scale_float,
        )
        o.copy_(res)
    else:
        ds = impl.kv_cache_dtype == "fp8_ds_mla"
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            gathered.unsqueeze(1) if ds else gathered.view(-1, 1, 1, q.shape[2]),
            o,
            impl.scale,
            indptr,
            packed,
            kv_lora_rank=lat,
            qk_rope_head_dim=impl.qk_rope_head_dim,
            has_invalid=False,
        )
    v = torch.empty(n, heads, w["uv"].shape[2], dtype=o.dtype, device=dev)
    torch.bmm(o.transpose(0, 1), w["uv"], out=v.transpose(0, 1))
    if st["split"]:
        r["q"], r["v"] = None, v.view(n, -1)
        return True
    from vllm.model_executor.layers.mla import mla_output_gate

    fin = torch.mm(mla_output_gate(v.view(n, -1), r["gate"], True), w["o_t"])
    r["q"] = r["gate"] = None
    out, p = st["out"], 0
    for j, ((a0, _), (a, b)) in enumerate(zip(st["sl"], r["sl"])):
        lo = j * st["cr"] + a - a0
        out[lo : lo + (b - a)] = fin[p : p + (b - a)]
        p += b - a
    return True


def leave(ml, output: torch.Tensor) -> None:
    """End of the attention op: finish decode rows, or the whole normal path."""
    global _rt
    r, _rt = _rt, None
    if r is None:
        return
    st = r["st"]
    layer, out, cr = st["layer"], st["out"], st["cr"]
    if not r["fast"]:
        T = r["T"]
        g = _gate(layer, output[:T], st["x"][:T])
        # A graph replay runs its own collectives without the host state that
        # lets a reduce-scatter skip its entry barrier.
        st["sp"].comm.begin_forward()
        out.copy_(st["sp"].rs_rows(F.linear(g, layer.o_proj.weight), st["rows"]))
        return
    if not r["done"]:
        raise RuntimeError("SP ShardQ: the KV-gather prefill path was not taken")
    if st["split"]:
        from vllm.models.kimi_k3.amd.ops import sp_dsa_split_tail

        sp_dsa_split_tail.finish(st, r, r.pop("v", None), output)
        return
    nd = r["nd"]
    if nd:
        from vllm.distributed import get_tp_group

        g = _gate(layer, output[:nd], st["x"][:nd])
        dec = get_tp_group().all_reduce(F.linear(g, layer.o_proj.weight))
        for j, (a, _) in enumerate(st["sl"]):
            k = min(a + cr, nd) - a
            if k > 0:
                out[j * cr : j * cr + k] = dec[a : a + k]
