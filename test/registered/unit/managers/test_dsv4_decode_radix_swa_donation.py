"""Unit tests for DSV4 decode-side radix cache prompt donation & SWA accounting.

Verifies under SGLANG_INVARIANT_CHECK=STRICT that:
1. Warm overlap of a donated prompt page frees duplicate full KV via
   FreeDeviceKVFullOnly with _SWA_PEER_RELEASED satisfied and zero SWA/full leak.
2. Prompt lengths with L % page_size <= sliding_window_size never donate or
   repoint pages intersecting the active SWA window (preventing slot-0 reads).
3. swa_evicted_seqlen advances monotonically (no finally rollback) and remains
   consistent across pre-eviction, multi-step decode, concurrent same-batch
   donation, EAGLE bigram keys, and checkpoint exceptions.

Usage:
    python -m pytest test/registered/unit/managers/test_dsv4_decode_radix_swa_donation.py -v
"""

from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.decode import alloc_for_decode_prealloc
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache, release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.invariants import resolve_level
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _DecodePromptReq:
    """Minimal request harness exercising the real KV/radix/SWA lifecycle."""

    def __init__(self, rid: str, prompt_ids: list[int], first_output_id: int = 999999):
        self.rid = rid
        self.origin_input_ids = array("q", prompt_ids)
        self.output_ids = array("q", [first_output_id])
        self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids
        self.extend_end = len(prompt_ids)
        self.prefix_len = 0
        self.last_node = None
        self.last_host_node = None
        self.best_match_node = None
        self.host_hit_length = 0
        self.swa_host_hit_length = 0
        self.mamba_host_hit_length = 0
        self.num_matched_prefix_tokens = 0
        self.swa_branching_seqlen = None
        self.mamba_branching_seqlen = None
        self.lock = None
        self.extra_key = None
        self.cache_salt = None
        self.priority = 0
        self.session = None
        self.session_id = None
        self.kv_rotation_base = None
        self.skip_radix_cache_insert = True
        self.allow_radix_cache_insert_once = False
        self.force_radix_leaf_creation = False
        self.dsv4_decode_radix_cache_prompt_once = False
        self.dsv4_decode_radix_cache_prompt_len = None
        self.dsv4_donated_swa_len = 0
        self.finished_reason = None
        self.finished_len = None
        self.decode_batch_idx = 0
        self.kv = ReqKvInfo()

    @property
    def seqlen(self) -> int:
        return len(self.origin_input_ids) + len(self.output_ids)

    def get_fill_ids(self) -> array:
        return self.full_untruncated_fill_ids[: self.extend_end]

    def refresh_fill_ids(self) -> None:
        self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids

    def finished(self) -> bool:
        return self.finished_reason is not None

    def owned_kv_len(self) -> int:
        return self.kv.kv_committed_len

    def _compute_max_prefix_len(self, total_len: int) -> int:
        return total_len


class _CpuSWAKVPool(BaseSWAKVPool):
    """Lightweight BaseSWAKVPool for CPU unit tests (layout-agnostic)."""

    def __init__(self, *, size: int, size_swa: int, page_size: int, dtype: torch.dtype):
        self.size = size
        self.size_swa = size_swa
        self.page_size = page_size
        self.dtype = dtype
        self.device = "cpu"
        self.full_kv_pool = SimpleNamespace(size=size, page_size=page_size, device="cpu")
        self.swa_kv_pool = SimpleNamespace(size=size_swa, page_size=page_size, device="cpu")
        self.full_to_swa_index_mapping = None

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor) -> None:
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return self.full_to_swa_index_mapping[kv_indices]

    def get_state_buf_infos(self):
        return [], [], []

    def get_key_buffer(self, layer_id: int):
        return None

    def get_value_buffer(self, layer_id: int):
        return None

    def get_kv_buffer(self, layer_id: int):
        return None

    def set_kv_buffer(self, layer, loc, cache_k, cache_v, **kwargs):
        pass


def _build_fixture(
    *,
    page_size: int = 256,
    sliding_window_size: int = 128,
    full_pages: int = 96,
    swa_pages: int = 48,
    max_context_len: int = 8192,
    is_eagle: bool = False,
):
    req_to_token_pool = ReqToTokenPool(
        size=8,
        max_context_len=max_context_len,
        device="cpu",
        enable_memory_saver=False,
    )
    kv_pool = _CpuSWAKVPool(
        size=full_pages * page_size,
        size_swa=swa_pages * page_size,
        page_size=page_size,
        dtype=torch.bfloat16,
    )
    allocator = SWATokenToKVPoolAllocator(
        size=full_pages * page_size,
        size_swa=swa_pages * page_size,
        page_size=page_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
        req_to_token_pool=req_to_token_pool,
    )
    for sub in (allocator.full_attn_allocator, allocator.swa_attn_allocator):
        sub.sglang_kvalloc_kernel = False
        sub.use_triton_kernels = False
    cache = UnifiedRadixCache(
        params=CacheInitParams(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            disable=False,
            is_eagle=is_eagle,
            sliding_window_size=sliding_window_size,
            tree_components=(ComponentType.FULL, ComponentType.SWA),
        )
    )
    processor = SchedulerBatchResultProcessor(
        is_generation=True,
        disaggregation_mode=None,
        enable_overlap=False,
        enable_overlap_mlx=False,
        model_config=SimpleNamespace(
            sliding_window_size=sliding_window_size,
            think_end_ids=None,
        ),
        token_to_kv_pool_allocator=allocator,
        tree_cache=cache,
        hisparse_coordinator=None,
        req_to_token_pool=req_to_token_pool,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=Mock(),
        draft_worker=None,
        model_worker=Mock(),
        logprob_result_processor=None,
        output_streamer=Mock(),
        beam_coordinator=Mock(),
        abort_request=lambda *args, **kwargs: None,
    )
    return cache, allocator, req_to_token_pool, processor


def _swa_tail_len(seq_len: int, window_size: int, page_size: int) -> int:
    window_start = max(0, seq_len - 1 - max(window_size, page_size))
    window_start = (window_start // page_size) * page_size
    return seq_len - window_start


def _prealloc_dsv4_decode_req(
    req: _DecodePromptReq,
    *,
    cache: UnifiedRadixCache,
    allocator: SWATokenToKVPoolAllocator,
    req_to_token_pool: ReqToTokenPool,
    window_size: int,
    force_miss: bool = False,
) -> int:
    """Replicate DecodePreallocQueue match + lock + alloc_extend_swa_tail."""
    page_size = allocator.page_size
    fill_len = len(req.origin_input_ids)
    tail_len = _swa_tail_len(fill_len, window_size, page_size)
    max_prefix_len = fill_len - tail_len

    if force_miss:
        prefix_len = 0
        prefix_indices = None
        req.lock = None
        req.last_node = cache.root_node
    else:
        match_result = match_kv_cache(
            req,
            cache,
            req.origin_input_ids,
            return_full_match=True,
            max_prefix_len=max_prefix_len,
        )
        req.lock = cache.lock(match_result.last_device_node)
        prefix_len = (match_result.device_prefix_len // page_size) * page_size
        prefix_indices = (
            cache.path_device_indices(match_result.last_device_node)[:prefix_len]
            if prefix_len > 0
            else None
        )
        if match_result.device_prefix_len > 0:
            cache.release_swa(req.lock)
        if match_result.device_prefix_len > 0 and prefix_len == 0:
            cache.unlock(req.lock)
            req.lock = None

    req.kv.cache_protected_len = prefix_len
    allocated = req_to_token_pool.alloc([req])
    assert allocated is not None
    req.kv.kv_committed_len = fill_len

    if prefix_len > 0:
        req_to_token_pool.write((req.kv.req_pool_idx, slice(0, prefix_len)), prefix_indices)

    kv_loc = alloc_for_decode_prealloc(
        allocator,
        req=req,
        fill_len=fill_len,
        delta_len=fill_len - prefix_len,
        prefix_len=prefix_len,
        total_prefix_len=prefix_len,
        prefix_indices=prefix_indices,
        uses_swa_tail=True,
        swa_tail_len=tail_len,
        req_to_token_pool=req_to_token_pool,
    )
    assert kv_loc is not None
    req_to_token_pool.write((req.kv.req_pool_idx, slice(prefix_len, fill_len)), kv_loc)

    req.dsv4_decode_radix_cache_prompt_len = fill_len
    req.dsv4_decode_radix_cache_prompt_once = True
    req.skip_radix_cache_insert = True
    # Mirror process_prebuilt() -> checkpoint_kv_cache() updating prefix_len.
    req.extend_end = fill_len
    req.prefix_len = fill_len
    return prefix_len


def _alloc_decode_tokens(
    req: _DecodePromptReq,
    *,
    allocator: SWATokenToKVPoolAllocator,
    req_to_token_pool: ReqToTokenPool,
    num_tokens: int,
    token_base: int,
) -> None:
    """Append `num_tokens` decode slots to req using real paged alloc_decode."""
    for step in range(num_tokens):
        cur_len = req.kv.kv_committed_len
        last_loc = req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, cur_len - 1 : cur_len
        ].to(dtype=torch.int64)
        new_seq_len = cur_len + 1
        seq_lens = torch.tensor([new_seq_len], dtype=torch.int64)
        new_loc = allocator.alloc_decode(
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=last_loc,
        )
        assert new_loc is not None
        req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(cur_len, new_seq_len)), new_loc
        )
        req.kv.kv_committed_len = new_seq_len
        req.kv.kv_allocated_len = new_seq_len
        req.output_ids.append(token_base + step)


class TestDSV4DecodeRadixSWADonation(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        override = envs.SGLANG_INVARIANT_CHECK.override(
            int(InvariantCheckLevel.STRICT)
        )
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        self.assertEqual(resolve_level(), InvariantCheckLevel.STRICT)

    def _assert_idle_pool_accounting(
        self,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
        *,
        expected_evictable_full: int | None = None,
    ) -> None:
        full_avail = allocator.full_available_size()
        full_evict = cache.full_evictable_size()
        full_prot = cache.full_protected_size()
        swa_avail = allocator.swa_available_size()
        swa_evict = cache.swa_evictable_size()
        swa_prot = cache.swa_protected_size()

        self.assertEqual(full_prot, 0, f"leaked full_protected={full_prot}")
        self.assertEqual(swa_prot, 0, f"leaked swa_protected={swa_prot}")
        self.assertEqual(swa_evict, 0, f"unexpected live swa in tree={swa_evict}")
        self.assertEqual(
            full_avail + full_evict + full_prot,
            allocator.size_full,
            f"full leak detected: avail={full_avail}, evict={full_evict}, total={allocator.size_full}",
        )
        self.assertEqual(
            swa_avail + swa_evict + swa_prot,
            allocator.size_swa,
            f"SWA leak detected: avail={swa_avail}, evict={swa_evict}, total={allocator.size_swa}",
        )
        if expected_evictable_full is not None:
            self.assertEqual(full_evict, expected_evictable_full)

    def _assert_active_swa_window_intact(
        self,
        req: _DecodePromptReq,
        *,
        allocator: SWATokenToKVPoolAllocator,
        req_to_token_pool: ReqToTokenPool,
        window_size: int,
        expected_prompt_swa: torch.Tensor | None = None,
        prompt_len: int | None = None,
    ) -> None:
        active_start = max(0, req.kv.kv_committed_len - window_size)
        row = req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, active_start : req.kv.kv_committed_len
        ]
        swa_mapped = allocator.full_to_swa_index_mapping[row]
        self.assertTrue(
            bool((swa_mapped > 0).all()),
            f"Active SWA window [{active_start}, {req.kv.kv_committed_len}) mapped to slot 0 "
            f"(zero count={(swa_mapped == 0).sum().item()})",
        )
        if expected_prompt_swa is not None and prompt_len is not None:
            prompt_overlap_end = min(prompt_len, req.kv.kv_committed_len)
            if active_start < prompt_overlap_end:
                cur_slice = allocator.full_to_swa_index_mapping[
                    req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, active_start:prompt_overlap_end
                    ]
                ]
                orig_slice = expected_prompt_swa[active_start:prompt_overlap_end]
                self.assertTrue(
                    torch.equal(cur_slice, orig_slice),
                    f"Active prompt SWA slots mutated in [{active_start}, {prompt_overlap_end})",
                )

    def _assert_watermark_matches_mapping(
        self,
        req: _DecodePromptReq,
        *,
        allocator: SWATokenToKVPoolAllocator,
        req_to_token_pool: ReqToTokenPool,
    ) -> None:
        wm = req.kv.get_evicted_seqlen(ComponentType.SWA)
        row = req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : req.kv.kv_committed_len
        ]
        mapping = allocator.full_to_swa_index_mapping[row]
        if wm > 0:
            self.assertTrue(
                bool((mapping[:wm] == 0).all()),
                f"Positions [0, {wm}) below swa_evicted_seqlen still have live SWA mapping",
            )
        if wm < req.kv.kv_committed_len:
            self.assertTrue(
                bool((mapping[wm:] > 0).all()),
                f"Positions [{wm}, {req.kv.kv_committed_len}) above swa_evicted_seqlen lost SWA mapping",
            )

    def _run_request(
        self,
        rid: str,
        prompt_ids: list[int],
        *,
        cache: UnifiedRadixCache,
        allocator: SWATokenToKVPoolAllocator,
        req_to_token_pool: ReqToTokenPool,
        processor: SchedulerBatchResultProcessor,
        window_size: int = 128,
        decode_steps: int = 2,
        tokens_per_step: int = 1,
        force_miss: bool = False,
        pre_evict_before_insert: bool = False,
    ) -> tuple[int, int]:
        req = _DecodePromptReq(rid, prompt_ids)
        prompt_len = len(prompt_ids)
        matched_prefix = _prealloc_dsv4_decode_req(
            req,
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            window_size=window_size,
            force_miss=force_miss,
        )
        orig_prompt_swa = allocator.full_to_swa_index_mapping[
            req_to_token_pool.req_to_token[req.kv.req_pool_idx, :prompt_len]
        ].clone()

        # First decode step allocates KV for the handoff token(s).
        req.decode_batch_idx = 1
        _alloc_decode_tokens(
            req,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            num_tokens=tokens_per_step,
            token_base=100000,
        )
        if pre_evict_before_insert:
            allocator.free_group_begin()
            cache.evict_sliding_windows(req, req.seqlen - 1)
            allocator.free_group_end()

        pre_insert_wm = req.kv.get_evicted_seqlen(ComponentType.SWA)
        allocator.free_group_begin()
        processor._maybe_insert_dsv4_decode_radix_prompt(req)
        allocator.free_group_end()

        post_insert_wm = req.kv.get_evicted_seqlen(ComponentType.SWA)
        self.assertGreaterEqual(
            post_insert_wm,
            pre_insert_wm,
            "swa_evicted_seqlen must be monotonically non-decreasing",
        )
        self.assertEqual(getattr(req, "dsv4_donated_swa_len", 0), 0)
        self._assert_watermark_matches_mapping(
            req, allocator=allocator, req_to_token_pool=req_to_token_pool
        )
        self._assert_active_swa_window_intact(
            req,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            window_size=window_size,
            expected_prompt_swa=orig_prompt_swa,
            prompt_len=prompt_len,
        )
        donated_len = req.kv.cache_protected_len

        for step in range(decode_steps):
            req.decode_batch_idx += 1
            _alloc_decode_tokens(
                req,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                num_tokens=tokens_per_step,
                token_base=200000 + step * 16,
            )
            allocator.free_group_begin()
            cache.evict_sliding_windows(req, req.seqlen - 1)
            allocator.free_group_end()
            self._assert_watermark_matches_mapping(
                req, allocator=allocator, req_to_token_pool=req_to_token_pool
            )
            self._assert_active_swa_window_intact(
                req,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                window_size=window_size,
                expected_prompt_swa=orig_prompt_swa,
                prompt_len=prompt_len,
            )

        req.finished_reason = "stop"
        allocator.free_group_begin()
        release_kv_cache(req, cache, checkpoint=True)
        allocator.free_group_end()
        return matched_prefix, donated_len

    def test_warm_overlap_one_page_strict_invariant_no_swa_leak(self):
        """Reproduces the 1P1D warm_b1[1] L=5106 1-page overlap SWA leak."""
        cache, allocator, req_to_token_pool, processor = _build_fixture(
            page_size=256, sliding_window_size=128
        )
        prompt = list(range(1, 5107))  # L=5106: radix_key=4864, E_pre=4608

        matched_cold, donated_cold = self._run_request(
            "cold-5106",
            prompt,
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
        )
        self.assertEqual(matched_cold, 0)
        self.assertEqual(donated_cold, 4864)
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=4864
        )

        # Repeated warm hits overlap page 18 [4608, 4864) every time.
        for i in range(5):
            matched_warm, donated_warm = self._run_request(
                f"warm-5106-{i}",
                prompt,
                cache=cache,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                processor=processor,
            )
            self.assertEqual(matched_warm, 4608)
            self.assertEqual(donated_warm, 4864)
            self._assert_idle_pool_accounting(
                cache, allocator, expected_evictable_full=4864
            )

        # Evict full cache and verify 100% pool restoration.
        cache.evict(EvictParams(num_tokens=4864))
        self.assertEqual(allocator.full_available_size(), allocator.size_full)
        self.assertEqual(allocator.swa_available_size(), allocator.size_swa)

    def test_boundary_sentinels_mod_page_size_no_slot0_and_no_leak(self):
        """Sweeps L % 256 in {0, 1, 36, 127, 128, 129, 242, 255} plus short prompts."""
        page_size = 256
        window_size = 128
        cases = [
            # (prompt_len, expected_safe_donate_len, expected_warm_match_len)
            (100, 0, 0),
            (256, 0, 0),
            (300, 0, 0),
            (384, 0, 0),
            (385, 256, 0),
            (512, 256, 0),
            (4863, 4608, 4352),
            (4864, 4608, 4352),
            (4865, 4608, 4608),
            (4900, 4608, 4608),
            (4991, 4608, 4608),
            (4992, 4608, 4608),
            (4993, 4864, 4608),
            (5106, 4864, 4608),
            (5119, 4864, 4608),
            (5120, 4864, 4608),
            (5121, 4864, 4864),
        ]
        for prompt_len, expected_donate, expected_warm_match in cases:
            with self.subTest(prompt_len=prompt_len, mod=prompt_len % page_size):
                cache, allocator, req_to_token_pool, processor = _build_fixture(
                    page_size=page_size, sliding_window_size=window_size
                )
                prompt = list(range(10, 10 + prompt_len))

                matched_cold, donated_cold = self._run_request(
                    f"cold-{prompt_len}",
                    prompt,
                    cache=cache,
                    allocator=allocator,
                    req_to_token_pool=req_to_token_pool,
                    processor=processor,
                    decode_steps=4,
                )
                self.assertEqual(matched_cold, 0)
                self.assertEqual(donated_cold, expected_donate)
                self._assert_idle_pool_accounting(
                    cache, allocator, expected_evictable_full=expected_donate
                )

                matched_warm, donated_warm = self._run_request(
                    f"warm-{prompt_len}",
                    prompt,
                    cache=cache,
                    allocator=allocator,
                    req_to_token_pool=req_to_token_pool,
                    processor=processor,
                    decode_steps=4,
                )
                self.assertEqual(matched_warm, expected_warm_match)
                self.assertEqual(donated_warm, expected_donate)
                self._assert_idle_pool_accounting(
                    cache, allocator, expected_evictable_full=expected_donate
                )

                if expected_donate > 0:
                    cache.evict(EvictParams(num_tokens=expected_donate))
                self.assertEqual(allocator.full_available_size(), allocator.size_full)
                self.assertEqual(allocator.swa_available_size(), allocator.size_swa)

    def test_cross_length_node_split_and_multi_page_overlap(self):
        """Tests splitting an existing longer leaf, L%256<128 reuse, and full overlap."""
        cache, allocator, req_to_token_pool, processor = _build_fixture(
            page_size=256, sliding_window_size=128
        )
        base_prompt = list(range(1, 5250))  # 5249 tokens -> safe_donate_len = 5120

        # 1. Cold insert 5120 tokens (20 pages).
        m1, d1 = self._run_request(
            "long-5249",
            base_prompt,
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
        )
        self.assertEqual((m1, d1), (0, 5120))
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=5120
        )

        # 2. L=5120 (exact page multiple): matches 4608, overlaps [4608, 4864)
        # splitting the [0, 5120) leaf while keeping page 19 [4864, 5120) live.
        m2, d2 = self._run_request(
            "exact-5120",
            base_prompt[:5120],
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
        )
        self.assertEqual((m2, d2), (4608, 4864))
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=5120
        )

        # 3. L=4900 (r=36 < 128): matches 4608, safe_donate_len==4608<=protected,
        # keeps [4608, 4900) live without touching the tree.
        m3, d3 = self._run_request(
            "window-4900",
            base_prompt[:4900],
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
        )
        self.assertEqual((m3, d3), (4608, 4608))
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=5120
        )

        # 4. In-flight prealloc race (force_miss=True): overlaps all 19 pages
        # [0, 4864) spanning FULL-only [0, 4608) + live-SWA [4608, 4864).
        m4, d4 = self._run_request(
            "race-5106",
            base_prompt[:5106],
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
            force_miss=True,
        )
        self.assertEqual((m4, d4), (0, 4864))
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=5120
        )

    def test_concurrent_same_batch_donation_inside_single_free_group(self):
        """Two identical prompts donated in the same free_group (cold + hot overlap)."""
        cache, allocator, req_to_token_pool, processor = _build_fixture(
            page_size=256, sliding_window_size=128
        )
        prompt = list(range(1, 5107))  # L=5106
        reqs = [_DecodePromptReq("batch-a", prompt), _DecodePromptReq("batch-b", prompt)]
        orig_swas = []
        for req in reqs:
            _prealloc_dsv4_decode_req(
                req,
                cache=cache,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                window_size=128,
            )
            orig_swas.append(
                allocator.full_to_swa_index_mapping[
                    req_to_token_pool.req_to_token[req.kv.req_pool_idx, : len(prompt)]
                ].clone()
            )
            req.decode_batch_idx = 1
            _alloc_decode_tokens(
                req,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                num_tokens=1,
                token_base=100000,
            )

        allocator.free_group_begin()
        for req in reqs:
            processor._maybe_insert_dsv4_decode_radix_prompt(req)
        allocator.free_group_end()

        for req, orig_swa in zip(reqs, orig_swas):
            self.assertEqual(req.kv.cache_protected_len, 4864)
            self.assertEqual(req.kv.get_evicted_seqlen(ComponentType.SWA), 4864)
            self._assert_watermark_matches_mapping(
                req, allocator=allocator, req_to_token_pool=req_to_token_pool
            )
            self._assert_active_swa_window_intact(
                req,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                window_size=128,
                expected_prompt_swa=orig_swa,
                prompt_len=len(prompt),
            )

        allocator.free_group_begin()
        for req in reqs:
            req.finished_reason = "stop"
            release_kv_cache(req, cache, checkpoint=True)
        allocator.free_group_end()
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=4864
        )

    def test_pre_evicted_before_insert_and_checkpoint_exception_no_rollback(self):
        """Tests pre-evicted SWA (no double-free) and exception safety (no rollback)."""
        cache, allocator, req_to_token_pool, processor = _build_fixture(
            page_size=256, sliding_window_size=128
        )
        prompt_5120 = list(range(1, 5121))

        # 1. Pre-eviction already freed [4608, 4864) before prompt donation.
        self._run_request(
            "pre-evicted-5120-cold",
            prompt_5120,
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
            pre_evict_before_insert=True,
        )
        self._run_request(
            "pre-evicted-5120-warm",
            prompt_5120,
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            processor=processor,
            pre_evict_before_insert=True,
        )
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=4864
        )

        # 2. If checkpoint raises after SWA is freed, swa_evicted_seqlen must
        # NOT roll back, so abort cleanup frees FULL-only below watermark cleanly.
        req = _DecodePromptReq("abort-after-free", list(range(5000, 10106)))
        _prealloc_dsv4_decode_req(
            req,
            cache=cache,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            window_size=128,
        )
        self.assertEqual(req.kv.get_evicted_seqlen(ComponentType.SWA), 4608)
        with patch.object(cache, "checkpoint", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                allocator.free_group_begin()
                try:
                    processor._maybe_insert_dsv4_decode_radix_prompt(req)
                finally:
                    allocator.free_group_end()
        self.assertEqual(req.kv.get_evicted_seqlen(ComponentType.SWA), 4864)
        self._assert_watermark_matches_mapping(
            req, allocator=allocator, req_to_token_pool=req_to_token_pool
        )
        req.finished_reason = "abort"
        allocator.free_group_begin()
        release_kv_cache(req, cache, checkpoint=False)
        allocator.free_group_end()
        self._assert_idle_pool_accounting(
            cache, allocator, expected_evictable_full=4864
        )

    def test_multi_step_dspark_like_decode_and_eagle_bigram(self):
        """Tests multi-token decode steps crossing pages and EAGLE bigram keys."""
        # 1. DSPARK-like 5 tokens/step across multiple page boundaries.
        cache, allocator, req_to_token_pool, processor = _build_fixture(
            page_size=256, sliding_window_size=128
        )
        prompt = list(range(1, 5107))
        for tag in ("dspark-cold", "dspark-warm"):
            self._run_request(
                tag,
                prompt,
                cache=cache,
                allocator=allocator,
                req_to_token_pool=req_to_token_pool,
                processor=processor,
                decode_steps=64,  # 64 * 5 = 320 decode tokens (> 1 full page)
                tokens_per_step=5,
            )
            self._assert_idle_pool_accounting(
                cache, allocator, expected_evictable_full=4864
            )

        # 2. EAGLE bigram key: up_to must include +1 boundary token so all
        # safe_donate_len bigrams are inserted cleanly without off-by-one page loss.
        # On warm match, max_prefix_len=4608 raw tokens yields 4607 bigrams ->
        # 4352 page-aligned bigrams, exercising a 2-page overlap [4352, 4864).
        eagle_cache, eagle_alloc, eagle_req_pool, eagle_proc = _build_fixture(
            page_size=256, sliding_window_size=128, is_eagle=True
        )
        for tag, expected_match in (("eagle-cold", 0), ("eagle-warm", 4352)):
            matched, donated = self._run_request(
                tag,
                prompt,
                cache=eagle_cache,
                allocator=eagle_alloc,
                req_to_token_pool=eagle_req_pool,
                processor=eagle_proc,
                decode_steps=3,
            )
            self.assertEqual(matched, expected_match)
            self.assertEqual(donated, 4864)
            self._assert_idle_pool_accounting(
                eagle_cache, eagle_alloc, expected_evictable_full=4864
            )


if __name__ == "__main__":
    unittest.main()
