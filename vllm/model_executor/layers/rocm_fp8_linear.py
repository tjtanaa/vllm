# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online FP8 for unquantized (bf16) linears on ROCm, using AITER's
per-token x per-channel FP8 GEMM (``gemm_a8w8_bpreshuffle``).

Two switches, both off by default:

* ``VLLM_ROCM_FP8_LINEAR=1`` quantizes every eligible bf16 linear once, right
  after weight loading (after all ``process_weights_after_loading`` hooks, so
  MLA weight folds still read bf16). Each converted weight is checked against
  the bf16 GEMM at M=1 and M=4096 and stays bf16 if the relative error is
  0.08 or more. The bf16 weight is then replaced by a zero-stride stub of the
  same shape and its memory is returned before vLLM measures model memory, so
  the KV cache grows instead of holding two weight copies. Converted weights
  always take the FP8 path.
* ``VLLM_ROCM_FP8_LINEAR_MIN_M`` (default 1024, 0 disables) also runs the
  remaining bf16 linears through FP8 when a call has at least that many rows,
  quantizing their weights lazily on first use (an extra cached copy).

Weights that other kernels read directly cannot be converted: the stub would
reach them. ``VLLM_ROCM_FP8_LINEAR_SKIP`` (comma-separated name substrings)
lists them; the default covers Kimi-K3 (attention-residual vectors, latent MoE
projections run by fused ops, router gates, ``f_b_proj``, ``lm_head``).
"""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_SKIP = (
    "res_proj,routed_expert_up_proj,routed_expert_down_proj,"
    "routed_output_transform,.gate,lm_head,f_b_proj"
)

ENABLED = os.environ.get("VLLM_ROCM_FP8_LINEAR", "0") == "1"
MIN_M = int(os.environ.get("VLLM_ROCM_FP8_LINEAR_MIN_M", "1024"))
SKIP = tuple(
    s for s in os.environ.get("VLLM_ROCM_FP8_LINEAR_SKIP", _DEFAULT_SKIP).split(",")
    if s
)
MAX_REL_ERR = 0.08

# data_ptr of a converted weight's stub -> packed FP8 weight
_converted: dict[int, tuple] = {}
# (data_ptr, shape) of a still-bf16 weight -> lazily packed FP8 copy
_lazy: dict[tuple, tuple] = {}
_lazy_bad: set[tuple] = set()


def _eligible_shape(weight: torch.Tensor) -> bool:
    k = weight.shape[1]
    return weight.dtype == torch.bfloat16 and k % 64 == 0 and k > 192


def _pack(weight: torch.Tensor) -> tuple:
    """Quantize per output channel, pad N to a multiple of 256 when the kernel
    needs it, and pre-shuffle for gemm_a8w8_bpreshuffle."""
    import aiter
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight

    n, k = weight.shape
    wq, ws = aiter.pertoken_quant(weight.contiguous(), quant_dtype=dtypes.fp8)
    pad = -n % 256 if n % 64 else 0
    if pad:
        wq = torch.cat([wq, wq.new_zeros(pad, k)])
        ws = torch.cat([ws, ws.new_ones(pad, 1)])
    return shuffle_weight(wq, layout=(16, 16)), ws.contiguous(), n, pad


def _run(x: torch.Tensor, pack: tuple) -> torch.Tensor:
    import aiter
    from aiter import dtypes
    from aiter.ops.quant import per_token_quant_hip

    wsh, ws, n_out, pad = pack
    x2 = x.reshape(-1, x.size(-1))
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    xq, xs = per_token_quant_hip(x2, quant_dtype=dtypes.fp8)
    y = aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, torch.bfloat16)
    if pad:
        y = y[:, :n_out].contiguous()
    return y.reshape(*x.shape[:-1], n_out)


def maybe_apply(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, n: int
) -> torch.Tensor | None:
    """Called from rocm_unquantized_gemm_impl; returns None to use bf16."""
    if _converted:
        pack = _converted.get(weight.data_ptr())
        if pack is not None:
            out = _run(x, pack)
            return out if bias is None else out + bias
    if not (
        MIN_M
        and n >= MIN_M
        and bias is None
        and x.dtype == torch.bfloat16
        and _eligible_shape(weight)
    ):
        return None
    bad_key = (tuple(weight.shape), n >= 8192)
    if bad_key in _lazy_bad:
        return None
    try:
        key = (weight.data_ptr(), tuple(weight.shape))
        pack = _lazy.get(key)
        if pack is None:
            pack = _lazy[key] = _pack(weight)
        return _run(x, pack)
    except Exception as e:  # noqa: BLE001
        _lazy_bad.add(bad_key)
        logger.warning(
            "ROCm FP8 linear: bf16 fallback for %s (M=%d): %r",
            tuple(weight.shape), n, e,
        )
        return None


@torch.no_grad()
def convert_model(model: torch.nn.Module) -> None:
    """Quantize eligible bf16 linears in place and free their bf16 weights."""
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )

    done, skipped, freed = 0, [], 0
    for name, m in model.named_modules():
        if not isinstance(m, LinearBase) or not isinstance(
            getattr(m, "quant_method", None), UnquantizedLinearMethod
        ):
            continue
        w = getattr(m, "weight", None)
        if (
            w is None
            or getattr(m, "bias", None) is not None
            or w.dim() != 2
            or not _eligible_shape(w)
            or w.shape[0] < 64
            or w.stride(0) == 0
            or w.data_ptr() in _converted
            or any(s in name for s in SKIP)
        ):
            continue
        n, k = w.shape
        try:
            pack = _pack(w.data)
            for m_rows in (1, 4096):
                xt = torch.randn(m_rows, k, dtype=w.dtype, device=w.device) * 0.5
                ref = (xt @ w.data.t()).float()
                err = ((_run(xt, pack).float() - ref).norm() / ref.norm()).item()
                if not err < MAX_REL_ERR:
                    raise RuntimeError(f"rel err {err:.3f} at M={m_rows}")
        except Exception as e:  # noqa: BLE001
            skipped.append((name, (n, k), repr(e)[:80]))
            continue
        stub = torch.zeros(1, 1, dtype=w.dtype, device=w.device).expand(n, k)
        m.weight.data = stub
        _converted[stub.data_ptr()] = pack
        done += 1
        freed += n * k * w.element_size()
    torch.cuda.empty_cache()
    logger.info(
        "ROCm FP8 linear: converted %d linears in place, freed %.2f GiB bf16, "
        "kept bf16 for %d: %s",
        done, freed / 2**30, len(skipped), skipped[:6],
    )
