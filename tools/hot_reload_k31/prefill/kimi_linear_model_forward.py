# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Marks the MoE layers whose output goes only into the next attn_res, which can add the shared-expert output itself (p_moe.py).
Not marked: layers tapped for aux hidden states, and the last layer of a PP stage that is not the last one."""


def make_function(original):
    from vllm.distributed import get_pp_group
    from vllm.models.kimi_k3.amd import linear

    def forward(self, *a, **k):
        marked = []
        # Only while h_ar.py is installed: the stock attn_res would drop the deferred output.
        if self.config.attn_res_block_size is not None and getattr(
            linear.attn_res, "_a4_adds", False
        ):
            last = get_pp_group().is_last_rank
            for i in range(self.start_layer, self.end_layer):
                moe = getattr(self.layers[i], "block_sparse_moe", None)
                if (
                    moe is not None
                    and moe.experts.moe_config.tp_size == 1
                    and i + 1 not in self.aux_hidden_state_layers
                    and (last or i + 1 < self.end_layer)
                ):
                    moe.__dict__["_a4_defer"] = True
                    marked.append(moe)
        try:
            return original(self, *a, **k)
        finally:
            for moe in marked:
                del moe.__dict__["_a4_defer"]

    return forward
