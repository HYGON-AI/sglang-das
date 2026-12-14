# SPDX-License-Identifier: Apache-2.0
"""Manage the two rolling convolution windows used by fused GDN decode."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_gdn_conv_parity(
    indices,
    buffers,
    latest,
    parity_ptr,
    parity,
    LAYERS: tl.constexpr,
    SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    if request == 0:
        tl.store(parity_ptr, parity)
    slot = tl.load(indices + request)
    if (slot >= 0) & (slot < SLOTS):
        previous = tl.load(latest + slot)
        if (previous >= 0) & (previous != parity):
            lane = tl.arange(0, BLOCK)
            # Each active slot has one owner. A slot that skipped a decode step
            # may still have its current window in the other parity buffer.
            for row_tile in range(tl.cdiv(LAYERS * WIDTH, BLOCK)):
                linear = row_tile * BLOCK + lane
                layer = linear // WIDTH
                col = linear % WIDTH
                row = (layer * 2 * SLOTS + slot) * WIDTH + col
                value = tl.load(
                    buffers + row + previous * SLOTS * WIDTH, linear < LAYERS * WIDTH, 0
                )
                tl.store(
                    buffers + row + parity * SLOTS * WIDTH,
                    value,
                    linear < LAYERS * WIDTH,
                )
        tl.store(latest + slot, 1 - parity)


@triton.jit
def _sync_gdn_conv_windows(
    indices,
    canonical,
    buffers,
    parity_ptr,
    SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    TO_PARITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.load(indices + tl.program_id(0))
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = slot * WIDTH + col
    valid = (slot >= 0) & (slot < SLOTS) & (col < WIDTH)
    if TO_PARITY:
        value = tl.load(canonical + offset, valid, 0)
        tl.store(buffers + offset, value, valid)
        tl.store(buffers + SLOTS * WIDTH + offset, value, valid)
    else:
        parity = tl.load(parity_ptr)
        value = tl.load(buffers + parity * SLOTS * WIDTH + offset, valid, 0)
        tl.store(canonical + offset, value, valid)


class GDNConvBuffers:
    """Keep slot history across decode batches and transitions to the separate kernels."""

    def __init__(self, conv: torch.Tensor):
        self.buffers = conv[:, None].repeat(1, 2, 1, 1, 1)
        self.latest = torch.full(
            (conv.shape[1],), -1, device=conv.device, dtype=torch.int32
        )
        self.parity = torch.zeros(1, device=conv.device, dtype=torch.int32)
        self._parity_cpu = 0

    def prepare(self, indices: torch.Tensor):
        if indices.numel() == 0:
            return
        self._parity_cpu ^= 1
        layers, _, slots, channels, window = self.buffers.shape
        _prepare_gdn_conv_parity[(indices.numel(),)](
            indices,
            self.buffers,
            self.latest,
            self.parity,
            self._parity_cpu,
            layers,
            slots,
            channels * window,
            1024,
        )

    def sync(self, layer_idx, conv_states, indices, *, to_parity):
        if indices.numel() == 0:
            return
        slots, channels, window = conv_states.shape
        width = channels * window
        _sync_gdn_conv_windows[(indices.numel(), triton.cdiv(width, 1024))](
            indices,
            conv_states,
            self.buffers[layer_idx],
            self.parity,
            slots,
            width,
            to_parity,
            1024,
        )
