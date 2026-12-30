# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How much device memory is really free (VLLM_ROCM_COUNT_VRAM_IN_USE).

The free memory that torch reports on ROCm counts every allocation as whole 2 MiB
pages, also the few KiB that each captured graph takes for its kernel arguments:
1000 graphs of 40 kernels count as 2000 MiB and take 137. Memory that is missing
there only by this rounding can be allocated. The kernel driver knows what is in use.
"""

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# More than this is not the rounding but a file that belongs to something else.
_MAX_ROUNDING = 4 << 30


def _vram_used_file() -> str:
    p = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    return (
        f"/sys/bus/pci/devices/{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:"
        f"{p.pci_device_id:02x}.0/mem_info_vram_used"
    )


def mem_get_info() -> tuple[int, int]:
    """(free, total) as torch reports it, without the rounding."""
    free, total = torch.accelerator.get_memory_info()
    if not envs.VLLM_ROCM_COUNT_VRAM_IN_USE:
        return free, total
    try:
        with open(_vram_used_file()) as f:
            rounding = total - free - int(f.read())
    except (OSError, ValueError, AttributeError) as e:
        logger.warning_once("Memory in use is not readable: %s", e)
        return free, total
    if not 0 <= rounding <= _MAX_ROUNDING:
        logger.warning_once(
            "Memory in use does not fit the free memory: %.2f GiB apart.",
            rounding / 2**30,
        )
        return free, total
    return free + rounding, total
