from array import array
from itertools import islice
import logging

_reported = False


def _plain(req):
    return (
        req.multimodal_inputs is None
        and req.input_embeds is None
        and req.session is None
    )


def _prompt_bytes(req):
    ids = req.origin_input_ids
    cached = getattr(req, "_pending_prefix_bytes", None)
    if cached is None or cached[0] is not ids or cached[1] != len(ids):
        tokens = ids if isinstance(ids, array) and ids.typecode == "q" else array("q", ids)
        cached = ids, len(ids), tokens.tobytes()
        req._pending_prefix_bytes = cached
    return cached[2]


def _shared_depth(current, peer, end, grid):
    width = 8 * grid
    hi = min(len(current) // width, len(peer) // width, end // grid)
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if current[lo*width:mid*width] == peer[lo*width:mid*width]:
            lo = mid
        else:
            hi = mid-1
    return lo * grid


def _branch(req, peers, grid):
    start = len(req.prefix_indices)
    end = min(req.extend_range.end, len(req.origin_input_ids))
    natural = req.mamba_branching_seqlen
    if end-start < 2*grid or start % grid or (natural is not None and start < natural < end):
        return None
    depths = []
    current = _prompt_bytes(req)
    for peer in peers:
        if peer.extra_key != req.extra_key or peer.cache_salt != req.cache_salt:
            continue
        depth = _shared_depth(current, _prompt_bytes(peer), end, grid)
        seen = max(start, len(peer.prefix_indices))
        if depth-seen >= grid:
            depths.append((depth, seen))
    default = end // grid * grid
    if not depths:
        return None

    def utility(pos):
        return sum(max(0, pos-seen) for depth, seen in depths if depth >= pos)

    best = max({d for d, _ in depths} | {default}, key=lambda pos: (utility(pos), pos))
    return best if best < default and utility(best)-utility(default) >= max(512, grid) else None


def prepare_with_pending_prefixes(batch, waiting):
    global _reported
    from sglang.srt.managers.schedule_batch import mamba_checkpoint_grid
    grid = mamba_checkpoint_grid(batch.tree_cache.page_size)
    peers = [req for req in islice(waiting, 16) if _plain(req)]
    saved = []
    try:
        for req in batch.reqs:
            if not peers or not _plain(req):
                continue
            hint = _branch(req, peers, grid)
            if hint is not None:
                if not _reported:
                    logging.getLogger(__name__).info("Queued prompt prefix selected for Mamba checkpoint, depth=%d", hint)
                    _reported = True
                saved.append((req, req.mamba_branching_seqlen))
                req.mamba_branching_seqlen = hint
        batch.prepare_for_extend()
    finally:
        for req, original in saved:
            req.mamba_branching_seqlen = original
