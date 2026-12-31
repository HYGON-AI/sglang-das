# SPDX-License-Identifier: Apache-2.0
"""Greedy reductions for full or TP-sharded Qwen3.5 logits on gfx946."""

import torch
import triton
import triton.language as tl


@triton.jit
def _shb_argmax_tiles(
    X, Scratch, WIDTH: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr
):
    tile = tl.program_id(0)
    row = tile // TILES
    col = (tile % TILES) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, mask=col < WIDTH, other=-float("inf"))

    # Signed magnitude -> ordered integers. Collapse signed zeros, put every
    # NaN above +infinity, then select the lowest column for ties.
    bits = value.to(tl.float32).to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    key = tl.where(mag > 0x7F800000, 0x7FFFFFFF, tl.where(bits < 0, -mag, mag))
    best = tl.max(key, axis=0)
    first = tl.min(tl.where(key == best, col, 0x7FFFFFFF), axis=0)
    tl.store(Scratch + tile, best)
    tl.store(Scratch + tile + tl.num_programs(0), first)


@triton.jit
def _shb_argmax_rows(
    Scratch, Ids, Offset, TILES: tl.constexpr, PAD: tl.constexpr, PACK: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, PAD)
    start = Scratch + row * TILES + lane
    key = tl.load(start, mask=lane < TILES, other=-2147483647)
    ids = tl.load(
        start + tl.num_programs(0) * TILES, mask=lane < TILES, other=2147483647
    )
    best = tl.max(key, axis=0)
    first = tl.min(tl.where(key == best, ids, 2147483647), axis=0)
    if PACK:
        tl.store(Ids + 2 * row, best)
        tl.store(Ids + 2 * row + 1, first + Offset)
    else:
        tl.store(Ids + row, first.to(tl.int64))


def shb_greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Return the first maximum like torch.argmax, including inf, NaN and ties."""
    if (
        logits.ndim != 2
        or logits.dtype != torch.float32
        or not logits.is_cuda
        or not logits.is_contiguous()
        or logits.shape[1] != 248320
        or not 0 < logits.shape[0] <= 128
    ):
        return torch.argmax(logits, dim=-1)
    rows, width = logits.shape
    if rows == 1:
        block, warps = 4096, 4
    elif rows < 32:
        block, warps = 1024, 1
    elif rows <= 64:
        block, warps = 2048, 1
    else:
        block, warps = 4096, 2
    tiles = triton.cdiv(width, block)
    partial = torch.empty((2, rows, tiles), dtype=torch.int32, device=logits.device)
    ids = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _shb_argmax_tiles[(rows * tiles,)](
        logits, partial, width, tiles, block, num_warps=warps
    )
    _shb_argmax_rows[(rows,)](
        partial, ids, 0, tiles, triton.next_power_of_2(tiles), False, num_warps=1
    )
    return ids


@triton.jit
def _shb_merge_top1(Pairs, Ids, N: tl.constexpr):
    row = tl.program_id(0)
    base = Pairs + (tl.arange(0, N) * tl.num_programs(0) + row) * 2
    key = tl.load(base)
    ids = tl.load(base + 1)
    best = tl.max(key, axis=0)
    first = tl.min(tl.where(key == best, ids, 2147483647), axis=0)
    tl.store(Ids + row, first.to(tl.int64))


def shb_gather_top1(logits: torch.Tensor, group) -> torch.Tensor:
    """Exchange one ordered score and one global column per row and rank."""
    rows, width = logits.shape
    tp = group.world_size
    assert tp in (2, 4, 8) and width * tp == 248320
    assert logits.is_contiguous() and logits.dtype in (torch.bfloat16, torch.float32)
    parts = torch.empty((rows, 2), device=logits.device, dtype=torch.int32)
    gathered = torch.empty((tp * rows, 2), device=logits.device, dtype=torch.int32)
    out = torch.empty(rows, device=logits.device, dtype=torch.int64)
    block = 1024 if rows < 32 else 2048
    tiles = triton.cdiv(width, block)
    workspace = torch.empty((2, rows, tiles), device=logits.device, dtype=torch.int32)
    _shb_argmax_tiles[(rows * tiles,)](
        logits, workspace, width, tiles, block, num_warps=1
    )
    _shb_argmax_rows[(rows,)](
        workspace,
        parts,
        group.rank_in_group * width,
        tiles,
        triton.next_power_of_2(tiles),
        True,
        num_warps=1,
    )
    group.all_gather_into_tensor(gathered, parts)
    _shb_merge_top1[(rows,)](gathered, out, tp, num_warps=1)
    return out
