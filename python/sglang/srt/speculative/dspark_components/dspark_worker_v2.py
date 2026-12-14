import logging
import os
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Optional, Protocol, runtime_checkable

import torch

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.layers.aux_hidden_states import CPShardedAuxHiddenStates
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.layers.moe.utils import (
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
    compute_position,
)
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    DSV4_DRAFT_ATTENTION_BACKEND,
    draft_is_deepseek_v4,
    resolve_runtime_config,
    resolve_single_owner_pp_rank,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    make_next_draft_input,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    maybe_build_draft_sampler,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkStepObservers,
    InfoSegment,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    alloc_verify_window,
    dp_global_verify_tier_num_tokens,
    idle_ragged_layout,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
    verify_logits_adjustments_are_noop,
)
from sglang.srt.speculative.spec_sampling_mask import (
    SpeculativeSamplingMaskCapture,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    GrammarTree,
    build_grammar_vocab_mask,
    draft_pp_context,
    draft_tp_context,
    prepare_mamba_track_for_verify,
)
from sglang.srt.utils import (
    is_cuda,
    is_cuda_alike,
    is_hcu,
    is_hip,
    is_npu,
    is_pin_memory_available,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_is_hip = is_hip()
_is_npu = is_npu()
_is_hcu = is_hcu()


@runtime_checkable
class _SupportsDSparkTargetHiddenProjection(Protocol):
    def set_dspark_target_hidden_projector(
        self,
        projector: Callable[[torch.Tensor], torch.Tensor],
        *,
        num_context_features: int,
    ) -> bool: ...

    def should_project_dspark_target_hidden(
        self,
        *,
        forward_mode: ForwardMode,
        capture_hidden_mode: CaptureHiddenMode,
    ) -> bool: ...


def _configure_target_hidden_projection(
    *, target_model, draft_model, is_deepseek_v4_draft: bool
) -> bool:
    """Install the optional token-major projection before the target SP gather."""
    if is_deepseek_v4_draft:
        return False
    if not draft_model.supports_pre_gather_target_hidden_projection:
        return False
    if not isinstance(target_model, _SupportsDSparkTargetHiddenProjection):
        return False
    return bool(
        target_model.set_dspark_target_hidden_projector(
            draft_model.project_target_hidden,
            num_context_features=int(draft_model.num_context_features),
        )
    )


def _is_context_only_pp_prefill_rank(
    *, disaggregation_mode: str, pp_rank: int, pp_size: int
) -> bool:
    return disaggregation_mode == "prefill" and pp_size > 1 and pp_rank < pp_size - 1


class DSparkWorkerV2(BaseSpecWorker):
    """Non-last PP stages run only the target; draft state belongs to the last stage."""

    def weight_update_runners(self) -> list[tuple[str, "ModelRunner"]]:
        return (
            [("draft", self.draft_model_runner)]
            if self._hosts_draft and not self._is_lifecycle_only_pp_prefill_rank
            else []
        )

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
        draft_worker_cls: type[TpModelWorker] = TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.nccl_port = nccl_port
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.device = target_worker.device
        self._draft_worker = None
        self.enable_dp_spec_prefill_coordination = (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        )
        self.ps = ps = get_parallel()
        self._draft_is_moe = draft_is_deepseek_v4()
        disaggregation_mode = get_disagg().disaggregation_mode
        self._is_pd_prefill = disaggregation_mode == "prefill"
        self._is_context_only_pp_prefill_rank = (
            _is_hcu
            and self._draft_is_moe
            and _is_context_only_pp_prefill_rank(
                disaggregation_mode=disaggregation_mode,
                pp_rank=ps.pp_rank,
                pp_size=ps.pp_size,
            )
        )
        self._hosts_draft = ps.pp_group.is_last_rank or (
            self._is_context_only_pp_prefill_rank
        )
        self._is_lifecycle_only_pp_prefill_rank = False
        if not self._hosts_draft:
            return

        self._draft_dp_context_enabled = (
            get_parallel().attn_dp_enabled and not self._draft_is_moe
        )
        self._use_full_projection_prefill = False
        if self._is_pd_prefill and self._draft_is_moe and ps.pp_size > 1:
            target_layer_ids = [
                int(layer_id)
                for layer_id in (
                    self.model_runner.spec_aux_config.dflash_target_layer_ids or []
                )
            ]
            owner_pp_rank = resolve_single_owner_pp_rank(
                target_layer_ids=target_layer_ids,
                num_hidden_layers=self.model_runner.model_config.num_hidden_layers,
                pp_size=ps.pp_size,
            )
            self._use_full_projection_prefill = (
                owner_pp_rank == ps.pp_size - 1 and ps.pp_rank == owner_pp_rank
            )
        self._decode_graph_allowed = (
            get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and not self._is_pd_prefill
        )
        if (
            get_parallel().attn_dp_enabled
            and self._draft_is_moe
            and get_parallel().attn_tp_size > 1
        ):
            raise ValueError(
                "DSpark + dp attention with a DeepSeek-V4 (MoE) draft requires "
                "attn_tp == 1 (set --dp-size == --tp). attn_tp > 1 corrupts the "
                "MoE-under-DP all-reduce."
            )

        # Inside the draft scope the context answers the draft's narrowed rank.
        self._target_tp_rank = get_parallel().tp_rank
        load_group = get_pp_stage_load_group()
        # HCU context-only ranks must retain their original PP placement so
        # the draft model can decide whether it owns target features.
        draft_pp_scope = (
            nullcontext()
            if self._is_context_only_pp_prefill_rank
            else draft_pp_context()
        )
        with draft_pp_scope, self._draft_context():
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DSPARK",
                attention_backend_override=(
                    DSV4_DRAFT_ATTENTION_BACKEND if self._draft_is_moe else None
                ),
                draft_worker_cls=draft_worker_cls,
                random_seed=target_worker.random_seed,
                load_group=load_group,
            )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self.draft_model = bundle.draft_model
        self._draft_sampler = None
        self._is_lifecycle_only_pp_prefill_rank = (
            self._draft_is_moe and self.draft_model.is_lifecycle_only
        )
        self._linear_accept_index_cache = None

        # The mask token is input-only (it is embedded, never sampled), so its
        # bound is the embedding-table row count: the PADDED vocab when the
        # target pads its embedding (e.g. Inkling true vocab 200058, padded
        # 201024, mask 200064), else the plain vocab size.
        target_model_config = self.target_worker.model_runner.model_config
        target_embed_rows = (
            getattr(target_model_config.hf_text_config, "padded_vocab_size", None)
            or target_model_config.vocab_size
        )
        # muP targets declare logits_mup_width_multiplier; the draft was
        # trained against the folded head, so compute_base_logits divides.
        self.draft_model.logits_mup_width_multiplier = getattr(
            target_model_config.hf_text_config, "logits_mup_width_multiplier", None
        )
        self._target_is_mambaish = mambaish_config(target_model_config) is not None
        runtime_config = resolve_runtime_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config,
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            target_vocab_size=int(target_embed_rows),
        )
        self.gamma = runtime_config.gamma
        self.verify_num_draft_tokens = runtime_config.verify_num_draft_tokens
        self.sample_from_anchor = bool(self.draft_model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.speculative_num_draft_tokens = self.verify_num_draft_tokens
        self._mask_token_id = runtime_config.mask_token_id
        self._pp_context_feature_indices: Optional[list[int]] = None
        self._next_pp_proxy_tensors = None

        if self._is_lifecycle_only_pp_prefill_rank:
            self._init_lifecycle_only_prefill()
            return

        parallel = get_parallel()
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._draft_graph_group = (
            parallel.attn_tp_group
            if self._draft_dp_context_enabled
            else parallel.tp_group
        )

        if get_parallel().tp_rank == 0:
            logger.info(
                "Initialized DSpark draft runner. attention_backend=%s, model=%s, "
                "gamma=%s, verify_num_draft_tokens=%s, query_token_num=%s, "
                "sample_from_anchor=%s, mask_token_id=%s, markov_head=%s",
                bundle.resolved_attention_backend,
                self.draft_model.__class__.__name__,
                self.gamma,
                self.verify_num_draft_tokens,
                self.query_token_num,
                self.sample_from_anchor,
                self._mask_token_id,
                type(self.draft_model.markov_head).__name__,
            )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.verify_num_draft_tokens, device=self.device
        )
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.query_token_num), device=self.device
        )

        if not getattr(self.draft_model, "uses_own_vocab_modules", False):
            self._attach_shared_modules()
        vp_size = get_spec().speculative_draft_lm_head_vp_size
        if vp_size > 1:
            if not self._draft_is_moe or not hasattr(
                self.draft_model, "enable_draft_lm_head_vp"
            ):
                raise ValueError(
                    "DSPARK draft LM-head VP currently requires a DeepSeek-V4 draft."
                )
        self._target_hidden_projection_enabled = False

        self._verify_planner = DSparkVerifyPlanner(
            draft_model=self.draft_model,
            gamma=self.gamma,
            model_runner=self.model_runner,
            device=self.device,
            tp_rank=get_parallel().tp_rank,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_sync=self._tp_sync,
        )
        if (
            get_parallel().attn_dp_enabled
            and not self._draft_is_moe
            and self._verify_planner.is_compact_mode
            and self._decode_graph_allowed
        ):
            raise ValueError(
                "DSpark dense-draft compact verify under attention DP does not "
                "yet support cuda graph (idle DP groups cannot join the token-keyed "
                "compact graph). Re-run with --disable-cuda-graph (eager is lossless), "
                "or use SGLANG_RAGGED_VERIFY_MODE=static. The dsv4 (MoE) draft supports "
                "cuda graph under DP."
            )
        self._kv_injector = TargetHiddenKvInjector(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            model_runner=self.model_runner,
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
        )
        self._simulate_acc_len = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
        # The step's simulated correct length, read by the eager and graph accepts.
        self._simulated_correct_len = (
            torch.zeros((1,), dtype=torch.int64, device=self.device)
            if self._simulate_acc_len > 0
            else None
        )
        self._greedy_draft = envs.SGLANG_DSPARK_USE_GREEDY_DRAFT.get()
        self._proposer = DraftBlockProposer(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            gamma=self.gamma,
            mask_token_id=self._mask_token_id,
            draft_block_spec_info=self._draft_block_spec_info,
            tp_sync=self._tp_sync,
            random_seed=target_worker.random_seed,
            greedy_draft=self._greedy_draft,
            dp_moe_sync=self._draft_is_moe and get_parallel().attn_dp_enabled,
        )
        self._verify_epilogue = None
        target_is_dsv41 = (
            getattr(
                self.target_worker.model_runner.model_config.hf_text_config,
                "model_type",
                None,
            )
            == "deepseek_v41"
        )
        static_epilogue_supported = (
            target_is_dsv41
            and self._verify_planner.mode_value == "static"
            and self._draft_is_moe
            and not get_parallel().attn_dp_enabled
            and get_parallel().pp_size == 1
        )
        # ROCm (V4.1 target only): inside a HIP graph the accept-site TP broadcasts
        # need the group's pynccl communicator
        if (
            (self._verify_planner.is_compact_mode or static_epilogue_supported)
            and self._decode_graph_allowed
            and (is_cuda() or (is_cuda_alike() and target_is_dsv41))
        ):
            self._verify_epilogue = DsparkVerifyEpilogue(
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                device=self.device,
                tp_sync=self._tp_sync,
                fused_argmax=target_is_dsv41,
                simulated_correct_len=self._simulated_correct_len,
                simulate_fold=_is_hip and envs.SGLANG_DSPARK_SIMULATE_FOLD.get(),
                commit_ctx=CommitInjectCtx(
                    draft_model=self.draft_model,
                    block_pos_offsets=self._block_pos_offsets,
                    resolve_pool=lambda: self.draft_model_runner.token_to_kv_pool,
                    resolve_req_to_token=lambda: (
                        self.model_runner.req_to_token_pool.req_to_token
                    ),
                    kv_injector=self._kv_injector,
                ),
            )
            self.model_runner.capture_tail_hooks.append(
                self._verify_epilogue.capture_hook
            )

        self._simulate_acc_greedy = (
            _is_hip
            and self._simulate_acc_len > 0
            and envs.SGLANG_SIMULATE_ACC_GREEDY.get()
        )
        if (
            self._simulate_acc_len > 0
            and self._simulate_acc_len != 1.0
            and not self._verify_planner.is_verify_all
        ):
            raise ValueError(
                "SGLANG_SIMULATE_ACC_LEN>1.0 with DSpark requires a verify-all "
                "schedule (SGLANG_RAGGED_VERIFY_MODE=static, or =compact with the "
                "uninitialized/flat SPS table): a constant simulated correct_len>0 "
                "can exceed a trimmed request's verify budget (cap-accept, or "
                "compact with a profiled SPS table) and break the cutoff/cap "
                "accounting. SGLANG_SIMULATE_ACC_LEN=1.0 yields correct_len=0 "
                "(commit is the bonus token only), which stays within every verify "
                "budget and is safe in any mode. Got mode="
                f"{self._verify_planner.mode_value!r}, simulate_acc_len="
                f"{self._simulate_acc_len}."
            )

        self._verify_executor = TargetVerifyExecutor(
            target_worker=self.target_worker,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            kv_injector=self._kv_injector,
            tp_sync=self._tp_sync,
            verify_epilogue=self._verify_epilogue,
            simulate_acc_len=self._simulate_acc_len,
            simulated_correct_len=self._simulated_correct_len,
            block_verification=get_spec().speculative_use_block_verification,
        )

        self._forced_budget_frac: Optional[float] = None
        self._need_mamba_verify_commit = False

        self._observers = DsparkStepObservers(
            planner=self._verify_planner,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_rank=get_parallel().tp_rank,
            device=self.device,
            simulate_acc_len=self._simulate_acc_len,
        )

        if self._is_pd_prefill:
            if self._draft_is_moe and self._is_context_only_pp_prefill_rank:
                self.draft_model.prune_to_ctx_projection()
            elif not self._draft_is_moe:
                self.draft_model.prune_to_ctx_kv_injection()
            if _is_hcu and self._draft_is_moe:
                self._init_pp_context_feature_indices()

    def _init_lifecycle_only_prefill(self) -> None:
        self._verify_planner = None
        self._kv_injector = None
        self._proposer = None
        self._verify_epilogue = None
        self._verify_executor = None
        self._simulate_acc_len = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
        self._forced_budget_frac = None
        self._need_mamba_verify_commit = False
        self._observers = None

    def _attach_shared_modules(self) -> None:
        if getattr(self.draft_model, "uses_own_vocab_modules", False):
            if self.ps.tp_rank == 0:
                logger.info(
                    "DSpark draft uses its checkpoint-local embedding and LM head."
                )
            return

        # Non-final PP prefill ranks only compute their partial context
        # projection. They do not own the target embedding or LM head.
        if self._is_context_only_pp_prefill_rank:
            return

        target_model = self.target_worker.model_runner.model
        lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if lm_head is None or not hasattr(lm_head, "weight"):
            raise RuntimeError(
                "DSpark requires the target model to expose `lm_head` with `weight`."
            )
        self.draft_model.attach_shared_modules(
            embed_tokens=unwrap_lora_layer(
                self._resolve_target_embed_tokens(target_model)
            ),
            lm_head=lm_head,
        )

    def _resolve_target_embed_tokens(self, target_model):
        if hasattr(target_model, "get_input_embeddings"):
            return target_model.get_input_embeddings()
        return target_model.model.get_input_embeddings()

    def _init_pp_context_feature_indices(self) -> None:
        if not (_is_hcu and self._is_pd_prefill and self._draft_is_moe):
            return
        if self.ps.pp_size <= 1:
            return

        target_layer_ids = self.model_runner.spec_aux_config.dflash_target_layer_ids
        if not target_layer_ids:
            return

        target_model = self.target_worker.model_runner.model
        start_layer = int(target_model.start_layer)
        end_layer = int(target_model.end_layer)
        target_layer_to_feature = {
            int(layer_id): idx for idx, layer_id in enumerate(target_layer_ids)
        }
        local_feature_indices = [
            target_layer_to_feature[layer_id]
            for layer_id in range(start_layer, end_layer)
            if layer_id in target_layer_to_feature
        ]
        if not local_feature_indices:
            return

        self._pp_context_feature_indices = local_feature_indices
        if self._draft_is_moe and not self._use_full_projection_prefill:
            self.draft_model.prepare_target_hidden_partial(local_feature_indices)
        if self.ps.tp_rank == 0:
            logger.info(
                "DSpark PP-local context projection will accumulate feature indices %s "
                "from target layers %s for PP rank %s local layers [%s, %s).",
                local_feature_indices,
                list(target_layer_ids),
                self.ps.pp_rank,
                start_layer,
                end_layer,
            )

    @property
    def carries_confidence(self) -> bool:
        if (
            not self._hosts_draft
            or self._is_context_only_pp_prefill_rank
            or self._is_lifecycle_only_pp_prefill_rank
        ):
            return False
        return self._verify_planner.carries_confidence

    @property
    def is_lifecycle_only_pp_prefill_rank(self) -> bool:
        return self._is_lifecycle_only_pp_prefill_rank

    def _draft_model_runners(self) -> tuple:
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return ()
        return super()._draft_model_runners()

    @property
    def spec_v2_attn_backends(self) -> tuple:
        if not self._hosts_draft:
            return super().spec_v2_attn_backends
        if self._is_context_only_pp_prefill_rank:
            return (self._target_worker.model_runner.attn_backend,)
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def __getattr__(self, name):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    @contextmanager
    def _draft_context(self):
        with ExitStack() as stack:
            if self._draft_dp_context_enabled:
                stack.enter_context(draft_tp_context(True))
            stack.enter_context(speculative_moe_backend_context())
            stack.enter_context(speculative_moe_a2a_backend_context())
            yield

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return
        vp_size = get_spec().speculative_draft_lm_head_vp_size
        target_vp_size = int(os.environ.get("SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE", "1"))
        if target_vp_size not in (1, 4, 8, 16):
            raise ValueError("SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE must be 1, 4, 8 or 16.")
        if (vp_size > 1 or target_vp_size > 1) and get_exec().features.enable_memory_saver:
            raise ValueError("DSPARK LM-head VP does not support --enable-memory-saver.")
        if memory_pool_config is not None and self._is_context_only_pp_prefill_rank:
            page_size = int(self.page_size)

            def _minimal_capacity(capacity):
                if capacity is None or capacity == 0:
                    return capacity
                return page_size

            memory_pool_config = replace(
                memory_pool_config,
                max_total_num_tokens=page_size,
                full_max_total_num_tokens=_minimal_capacity(
                    memory_pool_config.full_max_total_num_tokens
                ),
                swa_max_total_num_tokens=_minimal_capacity(
                    memory_pool_config.swa_max_total_num_tokens
                ),
            )
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        # Allocate projection buffers once, after request-pool sizing and before
        # graph capture. A standalone VP keeps the other head's full weight.
        if vp_size == 1 and target_vp_size == 1:
            return
        if not self._draft_is_moe or not hasattr(self.draft_model, "enable_draft_lm_head_vp"):
            raise ValueError("DSPARK LM-head VP currently requires a DeepSeek-V4 draft.")
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
        from sglang.srt.speculative.draft_lm_head_vp import (
            DSparkLMHeadVocabParallel,
            channelwise_lm_head_scale,
        )

        parallel = get_parallel()
        target_model = self.target_worker.model_runner.model
        target_logits = target_model.logits_processor
        head = target_model.lm_head
        head_scale = channelwise_lm_head_scale(head)
        both_vp = vp_size > 1 and target_vp_size > 1
        if target_vp_size > 1:
            if (
                self._is_pd_prefill
                or get_disagg().disaggregation_mode not in ("decode", "null")
                or parallel.pp_size != 1
                or parallel.attn_cp_size != 1
                or not parallel.enable_dp_lm_head
                or (both_vp and target_vp_size != vp_size)
            ):
                raise ValueError(
                    "Target VP requires PD decode or standalone, PP1/CP1, DP LM-head, and matching sizes when both heads use VP."
                )
            if (
                int(head.tp_size) != 1
                or target_logits.use_fp32_lm_head
                or hasattr(head, "set_lora")
                or (
                    head_scale is None
                    and should_apply_lm_head_quant_method(head, head.quant_method)
                )
            ):
                raise ValueError(
                    "Target VP requires an unquantized, channelwise-FP8 or INT8 replicated "
                    "LM-head without LoRA or FP32-head mode."
                )
        if both_vp:
            if self.draft_model.lm_head.weight is not head.weight:
                raise ValueError("Compact target+draft VP requires a shared LM-head weight.")
            storage = head.weight.untyped_storage().data_ptr()
            for embed in (
                getattr(target_model.model, "embed_tokens", None),
                getattr(self.draft_model, "embed_tokens", None),
            ):
                weight = getattr(embed, "weight", None)
                if (
                    weight is not None
                    and weight.device == head.weight.device
                    and weight.untyped_storage().data_ptr() == storage
                ):
                    raise ValueError("Full-head release cannot discard tied input embeddings.")
        if vp_size > 1 and getattr(self.draft_model, "draft_lm_head_vp", None) is None:
            max_bs = max(
                self.draft_model_runner.req_to_token_pool.size,
                max(get_exec().graph.cuda_graph_config.decode.bs or [1]),
            )
            self.draft_model.enable_draft_lm_head_vp(
                vp_size=vp_size,
                max_rows_per_rank=max_bs * self.gamma,
                local_world_size=parallel.tp_size // parallel.nnodes,
                activation_dtype=self.draft_model_runner.dtype,
            )
        if target_vp_size > 1 and target_logits.target_lm_head_vp is None:
            max_bs = max(
                self.target_worker.model_runner.req_to_token_pool.size,
                max(get_exec().graph.cuda_graph_config.decode.bs or [1]),
            )
            draft_vp = getattr(self.draft_model, "draft_lm_head_vp", None)
            target_logits.target_lm_head_vp = DSparkLMHeadVocabParallel(
                full_weight=head.weight,
                vocab_size=int(head.org_vocab_size),
                vp_size=target_vp_size,
                max_rows_per_rank=max_bs * self.verify_num_draft_tokens,
                local_world_size=parallel.tp_size // parallel.nnodes,
                weight_shard_t=draft_vp.weight_shard_t if both_vp else None,
                workspace=draft_vp if both_vp else None,
                weight_scale=head_scale,
                activation_dtype=self.target_worker.model_runner.dtype,
            )
            if both_vp:
                if getattr(draft_vp, "is_channelwise_int8", False):
                    from sglang.kernels.ops.gemm.dsv41_int8 import release_weight_cache

                    release_weight_cache(head.weight)
                # Both paths now use the same GPU shard. Release the complete
                # weight without a CPU backup; keep only interface metadata.
                metadata_weight = torch.nn.Parameter(
                    torch.empty(head.weight.shape, dtype=head.weight.dtype, device="meta"),
                    requires_grad=head.weight.requires_grad,
                )
                head.weight = metadata_weight
                self.draft_model.lm_head.weight = metadata_weight
                if draft_vp.device.type == "cuda":
                    with torch.cuda.device(draft_vp.device):
                        torch.cuda.empty_cache()
        DSparkLMHeadVocabParallel.guard_online_weight_updates(target_model, self.draft_model)

    def init_attention_backends(self):
        if not self._hosts_draft or self._is_context_only_pp_prefill_rank:
            return
        with draft_pp_context(), self._draft_context():
            self._draft_worker.init_attention_backends()
        self._target_hidden_projection_enabled = _configure_target_hidden_projection(
            target_model=self.target_worker.model_runner.model,
            draft_model=self.draft_model,
            is_deepseek_v4_draft=self._draft_is_moe,
        )
        if self._target_hidden_projection_enabled and get_parallel().tp_rank == 0:
            logger.info(
                "DSpark prefill target-hidden projection runs before "
                "sequence-parallel gather."
            )
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )

    def init_cuda_graphs(self):
        if (
            not self._hosts_draft
            or self._is_context_only_pp_prefill_rank
            or self._is_lifecycle_only_pp_prefill_rank
        ):
            return
        capture_decode_cuda_graph = self._decode_graph_allowed
        available_mem = self._tp_sync.available_memory_gb(
            SpecTpSyncSite.DSPARK_MEM,
            self.device,
            self.gpu_id,
            group=self._draft_graph_group,
        )
        if is_cuda_alike() and capture_decode_cuda_graph:
            if available_mem < 1.0:
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disable DSpark draft cuda graph because only %.2f GB GPU "
                    "memory is available after target backend initialization.",
                    available_mem,
                )
        # Draft graph capture is inference-only.  Keep autograd disabled during
        # both warmup and capture: some HCU/AITER MoE outputs are views of leaf
        # tensors, so the shared-expert in-place accumulation is otherwise
        # rejected by PyTorch even though no backward pass can occur here.
        with draft_pp_context(), self._draft_context(), torch.inference_mode():
            if capture_decode_cuda_graph:
                # Keep the draft model graph enabled when folded proposal is
                # disabled, but do not capture the proposal head as a tail
                # hook. The proposer will compute base logits and the Markov
                # block eagerly from the graph's hidden states instead. Apart
                # from being the intended precision fallback, skipping the
                # unused hook avoids paying for two proposal computations.
                if envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get():
                    self._draft_sampler = self._maybe_build_draft_sampler()
                    if self._draft_sampler is not None:
                        self.draft_model_runner.capture_tail_hooks.append(
                            make_draft_sampler_capture_hook(self._draft_sampler)
                        )
                self._proposer.attach_draft_sampler(self._draft_sampler)
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )

    def _maybe_build_draft_sampler(self):
        return maybe_build_draft_sampler(
            draft_model=self.draft_model,
            gamma=self.gamma,
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
            device=self.device,
            tp_rank=self._target_tp_rank,
            noise=self._proposer.noise,
            greedy_draft=self._greedy_draft,
            tp_sync=self._tp_sync,
            out=(
                self._verify_epilogue.draft_tokens_buf
                if self._verify_epilogue is not None
                else None
            ),
        )

    def clear_cache_pool(self):
        pass

    def _refresh_partial_projection(self) -> None:
        if (
            self._draft_is_moe
            and not self._is_lifecycle_only_pp_prefill_rank
            and not self._use_full_projection_prefill
            and self._pp_context_feature_indices is not None
        ):
            self.draft_model.prepare_target_hidden_partial(
                self._pp_context_feature_indices
            )

    def update_weights_from_disk(self, recv_req):
        success, message = super().update_weights_from_disk(recv_req)
        if success:
            self._refresh_partial_projection()
        return success, message

    def update_weights_from_ipc(self, recv_req):
        success, message = super().update_weights_from_ipc(recv_req)
        if success:
            self._refresh_partial_projection()
        return success, message

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        if not self._hosts_draft:
            return
        self._forced_budget_frac = frac
        if self._is_lifecycle_only_pp_prefill_rank:
            return
        self._verify_planner.set_forced_budget_frac(frac)

    def dump_info_records(self) -> Optional[dict]:
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return None
        return self._observers.dump_info_records()

    def clear_info_records(self) -> None:
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return
        self._observers.clear_info_records()

    def block_accept_estimate_log_suffix(self) -> Optional[str]:
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return None
        return self._observers.block_accept_estimate_log_suffix()

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return
        self._observers.note_request_finished(rid=rid, natural_stop=natural_stop)

    def set_pp_proxy_tensors_for_next_forward(self, pp_proxy_tensors) -> None:
        self._next_pp_proxy_tensors = pp_proxy_tensors

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if pp_proxy_tensors is None:
            pp_proxy_tensors = getattr(self, "_next_pp_proxy_tensors", None)
        self._next_pp_proxy_tensors = None
        if not self._hosts_draft:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            return batch_output

        if self._is_lifecycle_only_pp_prefill_rank:
            return self._forward_lifecycle_only_prefill(
                batch=batch,
                on_publish=on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
            )

        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if batch.is_extend_in_batch and self.enable_dp_spec_prefill_coordination:
                plan = DPSpecPrefillCoordinationPlan(
                    *batch.dp_spec_prefill_coordination_metadata,
                    draft_width=self._proposer.query_token_num,
                    verify_width=self.verify_num_draft_tokens,
                )
                if plan.heterogeneous:
                    return self._forward_dp_spec_prefill_coordination(
                        batch, plan, on_publish, grammar_barrier, pp_proxy_tensors
                    )
            self._verify_planner.note_non_decode_step()
            self._observers.note_prefill_step()
            return self._forward_prefill(batch, on_publish, pp_proxy_tensors)

        return self._forward_decode(batch, on_publish, grammar_barrier)

    def _forward_lifecycle_only_prefill(
        self, *, batch: ScheduleBatch, on_publish, pp_proxy_tensors
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_idle():
            return self._forward_idle_prefill(
                batch=batch,
                on_publish=on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.NULL,
            )
        if not (batch.forward_mode.is_extend() or batch.is_extend_in_batch):
            raise RuntimeError(
                "Lifecycle-only DSpark worker only supports prefill batches."
            )

        batch_output = self.target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        batch_output.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)
        if batch_output.logits_output is not None:
            batch_output.logits_output.hidden_states = None
        incoming_ctx = (
            pp_proxy_tensors.tensors.get("dspark_ctx_acc")
            if pp_proxy_tensors is not None
            else None
        )
        outgoing_proxy = batch_output.pp_hidden_states_proxy_tensors
        if incoming_ctx is not None and outgoing_proxy is not None:
            outgoing_proxy.tensors["dspark_ctx_acc"] = incoming_ctx
        return batch_output

    def _forward_dp_spec_prefill_coordination(
        self, batch, plan, on_publish, grammar_barrier, pp_proxy_tensors
    ):
        """Pair local prefill with peer verification after the shared draft pass."""
        if not batch.forward_mode.is_extend():
            return self._forward_decode(
                batch, on_publish, grammar_barrier, coordination_plan=plan
            )

        rank = get_parallel().attn_dp_rank
        target_local_only = len(batch.global_num_tokens) == 1
        plan.apply(
            batch,
            "draft",
            rank,
            local_only=target_local_only or self._draft_dp_context_enabled,
        )
        with self._draft_context():
            self._proposer.run_idle_participation(batch)
        plan.apply(batch, "target", rank, local_only=target_local_only)
        self._verify_planner.note_non_decode_step()
        self._observers.note_prefill_step()
        return self._forward_prefill(batch, on_publish, pp_proxy_tensors)

    def _forward_prefill(
        self, batch: ScheduleBatch, on_publish, pp_proxy_tensors=None
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_idle():
            return self._forward_idle_prefill(
                batch=batch,
                on_publish=on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )

        defer_cp_aux = None
        if (
            _is_hcu
            and self._is_pd_prefill
            and self._draft_is_moe
            and self.ps.pp_size == 1
            and not self._target_hidden_projection_enabled
            and batch.extend_lens is not None
        ):
            defer_cp_aux = getattr(
                self.target_worker.model_runner.model, "defer_dspark_cp_aux", None
            )
        with (
            defer_cp_aux(sum(batch.extend_lens))
            if defer_cp_aux is not None
            else nullcontext()
        ):
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                return_kv_loc_plan=True,
            )
        logits_output = batch_output.logits_output
        output_pp_proxy_tensors = batch_output.pp_hidden_states_proxy_tensors
        target_hidden = (
            logits_output.hidden_states if logits_output is not None else None
        )
        if logits_output is not None and logits_output.cp_aux_hidden_states is not None:
            target_hidden = logits_output.cp_aux_hidden_states
        if target_hidden is None and output_pp_proxy_tensors is not None:
            target_hidden = output_pp_proxy_tensors.tensors.get(
                "dspark_aux_hidden_states"
            )
        next_token_ids = batch_output.next_token_ids
        self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)
        new_seq_lens = batch.seq_lens
        batch_output.new_seq_lens = new_seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        if target_hidden is None and self.ps.pp_size <= 1:
            raise RuntimeError(
                "DSpark requires target aux hidden capture for prefill, but got None. "
                "Make sure the target model has DFlash layers-to-capture configured."
            )
        deferred_cp_aux = isinstance(target_hidden, CPShardedAuxHiddenStates)
        has_local_target_hidden = target_hidden is not None and (
            deferred_cp_aux or target_hidden.numel() > 0
        )

        if batch.extend_lens is None or batch.prefix_lens is None:
            raise RuntimeError(
                "DSpark expected extend_lens / prefix_lens in extend mode, got None."
            )
        if batch.out_cache_loc is None:
            raise RuntimeError("DSpark prefill expected out_cache_loc, but got None.")

        # Must inject before prefill returns: the scheduler may update radix
        # afterward, invalidating out_cache_loc.
        device = self.device
        pin_memory = is_pin_memory_available(device)
        ctx_lens = torch.tensor(
            batch.extend_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        draft_seq_lens = torch.tensor(
            batch.prefix_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        positions, _ = compute_position(
            self.model_runner.prefill_attention_backend_str,
            draft_seq_lens,
            ctx_lens,
            int(sum(batch.extend_lens)),
        )

        # A SWA ring is keyed by (draft req slot, position); thread the per-token
        # state_slot + the req's final position so the injector keeps only the
        # last SWA window (older prefill tokens share a ring slot and would race).
        state_slot = final_pos = None
        if self._kv_injector.swa_ring_size is not None:
            repeats = ctx_lens.to(torch.int64)
            num_tokens = sum(batch.extend_lens)
            state_slot = torch.repeat_interleave(
                batch.req_pool_indices.to(device=device, dtype=torch.int64),
                repeats,
                output_size=num_tokens,
            )
            final_pos = torch.repeat_interleave(
                (draft_seq_lens + ctx_lens - 1).to(torch.int64),
                repeats,
                output_size=num_tokens,
            )
        target_hidden_is_projected = (
            self._target_hidden_projection_enabled
            and self.target_worker.model_runner.model.should_project_dspark_target_hidden(
                forward_mode=batch.forward_mode,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )

        draft_pool = self._kv_injector.draft_model_runner.token_to_kv_pool
        if (
            getattr(draft_pool, "swa_valid_from", None) is not None
            and batch.encoder_swa_reset is not None
        ):
            # A newly placed request's ring holds nothing below its cached prefix.
            placed = [i for i, reset in enumerate(batch.encoder_swa_reset) if reset]
            if placed:
                draft_pool.set_swa_valid_from(
                    batch.req_pool_indices[placed],
                    torch.tensor(
                        [batch.prefix_lens[i] for i in placed],
                        dtype=torch.int64,
                        device=device,
                    ),
                )
        # The draft KV goes to the slots the target prefill just wrote.
        cache_loc = self._kv_injector.ids_for(batch_output.kv_loc_plan)
        batch_output.kv_loc_plan = None
        token_indices = logits_output.hidden_states_token_indices
        if token_indices is not None:
            cache_loc = cache_loc[token_indices]
            positions = positions[token_indices]
            if state_slot is not None:
                state_slot = state_slot[token_indices]
                final_pos = final_pos[token_indices]

        hcu_pp_context = (
            _is_hcu
            and self._is_pd_prefill
            and self._draft_is_moe
            and self.ps.pp_size > 1
        )
        if not hcu_pp_context:
            if not has_local_target_hidden:
                raise RuntimeError("DSpark prefill requires target hidden states.")
            if deferred_cp_aux:
                assert token_indices is None and not target_hidden_is_projected
                self._inject_cp_aux_hidden(
                    target_hidden, cache_loc, positions, state_slot, final_pos
                )
            else:
                self._kv_injector.inject_target_hidden(
                    target_hidden=target_hidden,
                    cache_loc=cache_loc,
                    positions=positions,
                    state_slot=state_slot,
                    final_pos=final_pos,
                    target_hidden_is_projected=target_hidden_is_projected,
                )
        elif self._use_full_projection_prefill:
            if not has_local_target_hidden or output_pp_proxy_tensors is not None:
                raise RuntimeError(
                    "Single-owner DSpark prefill requires target hidden states "
                    "on the final PP rank."
                )
            self._kv_injector.inject_target_hidden(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                state_slot=state_slot,
                final_pos=final_pos,
            )
        else:
            incoming_ctx = (
                pp_proxy_tensors.tensors.get("dspark_ctx_acc")
                if pp_proxy_tensors is not None
                else None
            )
            local_ctx = None
            if (
                self.ps.pp_size > 1
                and has_local_target_hidden
                and self._pp_context_feature_indices is not None
            ):
                local_ctx = self.draft_model.project_target_hidden_partial(
                    target_hidden, self._pp_context_feature_indices
                )
            if output_pp_proxy_tensors is not None:
                output_pp_proxy_tensors.tensors.pop("dspark_aux_hidden_states", None)
            ctx_acc = None
            if incoming_ctx is not None and local_ctx is not None:
                ctx_acc = (
                    incoming_ctx.to(device=local_ctx.device, dtype=local_ctx.dtype)
                    + local_ctx
                )
            elif incoming_ctx is not None:
                ctx_acc = incoming_ctx.to(device=self.device, non_blocking=True)
            elif local_ctx is not None:
                ctx_acc = local_ctx

            if output_pp_proxy_tensors is not None:
                if ctx_acc is not None:
                    output_pp_proxy_tensors.tensors["dspark_ctx_acc"] = ctx_acc
            elif ctx_acc is not None:
                self._kv_injector.inject_projected_context(
                    projected_context=ctx_acc,
                    cache_loc=cache_loc,
                    positions=positions,
                    state_slot=state_slot,
                    final_pos=final_pos,
                )
            elif has_local_target_hidden and not (
                self.ps.pp_size > 1 and not self._draft_is_moe
            ):
                self._kv_injector.inject_target_hidden(
                    target_hidden=target_hidden,
                    cache_loc=cache_loc,
                    positions=positions,
                    state_slot=state_slot,
                    final_pos=final_pos,
                )
        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        if logits_output is not None:
            logits_output.hidden_states = None
            logits_output.cp_aux_hidden_states = None
            logits_output.hidden_states_token_indices = None

        if next_token_ids is not None:
            batch_output.next_draft_input = make_next_draft_input(
                bonus_tokens=next_token_ids,
                new_seq_lens=batch.seq_lens,
            )
        return batch_output

    def _inject_cp_aux_hidden(
        self, target_hidden, cache_loc, positions, state_slot, final_pos
    ) -> None:
        from sglang.srt.layers.utils.hcu_cp_utils import iter_cp_aux_hidden_chunks

        assert target_hidden.total_tokens == positions.shape[0]
        if not getattr(self, "_cp_aux_stream_audited", False):
            self._cp_aux_stream_audited = True
            logger.info(
                "DSpark CP aux streaming: rows=%d, full_gather=%.2f MiB; "
                "bounded buffers <=128 MiB; preserving every token",
                target_hidden.total_tokens,
                target_hidden.local_hidden.numel()
                * target_hidden.cp_size
                * target_hidden.local_hidden.element_size()
                / 2**20,
            )
        for start, hidden_chunk in iter_cp_aux_hidden_chunks(target_hidden):
            end = start + hidden_chunk.shape[0]
            self._kv_injector.inject_target_hidden(
                target_hidden=hidden_chunk,
                cache_loc=cache_loc[start:end],
                positions=positions[start:end],
                state_slot=state_slot[start:end] if state_slot is not None else None,
                final_pos=final_pos[start:end] if final_pos is not None else None,
            )

    def _forward_idle_prefill(
        self,
        *,
        batch: ScheduleBatch,
        on_publish,
        pp_proxy_tensors,
        capture_hidden_mode: CaptureHiddenMode,
    ) -> GenerationBatchResult:
        expert_distribution_metrics = None
        if get_parallel().attn_dp_enabled:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=capture_hidden_mode,
            )
            if self._is_context_only_pp_prefill_rank:
                return batch_output
            expert_distribution_metrics = batch_output.expert_distribution_metrics
        return self._decode_idle_result(
            on_publish=on_publish,
            expert_distribution_metrics=expert_distribution_metrics,
        )

    def _idle_verify_ragged_layout(self, batch: ScheduleBatch):
        if batch.global_num_tokens is None or not self._verify_planner.is_compact_mode:
            return None
        global_bs = max(batch.global_num_tokens)
        if global_bs <= 0:
            return None
        return idle_ragged_layout(
            tier_num_reqs=global_bs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
        )

    def _dp_verify_tier_num_tokens(self, batch: ScheduleBatch) -> Optional[int]:
        if not (
            self._draft_is_moe
            and get_parallel().attn_dp_enabled
            and batch.global_num_tokens is not None
            and self._verify_planner.is_compact_mode
        ):
            return None
        return dp_global_verify_tier_num_tokens(
            global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
        )

    def inject_pd_hidden_chunk(
        self,
        req,
        hidden: torch.Tensor,
        hidden_start: int,
    ) -> Optional[torch.cuda.Event]:
        if hidden is None or hidden.numel() == 0:
            return None
        row_len = int(hidden.shape[0])
        pos = torch.arange(
            int(hidden_start),
            int(hidden_start) + row_len,
            dtype=torch.int64,
            device=self.device,
        )
        req_pool_idx = int(req.kv.req_pool_idx)
        cache_loc = self.model_runner.req_to_token_pool.req_to_token[req_pool_idx, pos]
        return self._kv_injector.inject_target_hidden(
            target_hidden=hidden,
            cache_loc=cache_loc,
            positions=pos,
        )

    def _decode_idle_result(
        self,
        *,
        on_publish,
        expert_distribution_metrics=None,
    ) -> GenerationBatchResult:
        next_draft_input = make_next_draft_input(
            bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            expert_distribution_metrics=expert_distribution_metrics,
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_decode(
        self,
        batch: ScheduleBatch,
        on_publish,
        grammar_barrier=None,
        coordination_plan=None,
    ) -> GenerationBatchResult:
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DSpark spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        global_num_reqs = (
            max(batch.global_num_tokens)
            if self._draft_is_moe
            and get_parallel().attn_dp_enabled
            and batch.global_num_tokens is not None
            else None
        )
        if coordination_plan is not None:
            rank = get_parallel().attn_dp_rank
            target_local_only = len(batch.global_num_tokens) == 1
            coordination_plan.apply(
                batch,
                "draft",
                rank,
                local_only=target_local_only or self._draft_dp_context_enabled,
            )

        if batch.forward_mode.is_idle():
            self._observers.note_idle_decode_step()
            expert_distribution_metrics = None
            if get_parallel().attn_dp_enabled:
                if self._draft_is_moe:
                    with self._draft_context():
                        self._proposer.run_idle_participation(batch)
                if coordination_plan is not None:
                    coordination_plan.apply(
                        batch, "target", rank, local_only=target_local_only
                    )
                target_verify = self._verify_executor.run_idle_participation(
                    batch=batch, idle_layout=self._idle_verify_ragged_layout(batch)
                )
                expert_distribution_metrics = target_verify.expert_distribution_metrics
            return self._decode_idle_result(
                on_publish=on_publish,
                expert_distribution_metrics=expert_distribution_metrics,
            )

        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        device = self.device
        prefix_lens = batch.seq_lens

        self._observers.begin_step()

        target_model = self.target_worker.model_runner.model
        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
        )

        sampling_info = batch.sampling_info
        # Simulated acceptance overrides correct_len, so only the bonus token needs the
        # request's temperature: draft + accept run greedy, the bonus is still sampled.
        simulate_bonus_sampling_info = None
        if (
            self._simulate_acc_greedy
            and sampling_info is not None
            and not sampling_info.is_all_greedy
            and not batch.has_grammar
            and verify_logits_adjustments_are_noop(sampling_info)
            and not sampling_info.need_top_p_sampling
            and not sampling_info.need_top_k_sampling
            and not sampling_info.need_min_p_sampling
        ):
            simulate_bonus_sampling_info = sampling_info
            sampling_info = None
        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
            proposal = self._proposer.propose(
                batch=batch,
                draft_input=draft_input,
                verify_window=verify_window,
                bs=bs,
                device=device,
                target_model=target_model,
                sampling_info=sampling_info,
            )
        draft_block_ids = proposal.draft_block_ids
        draft_block = proposal.draft_block
        draft_tokens = draft_block.draft_tokens
        if coordination_plan is not None:
            coordination_plan.apply(batch, "target", rank, local_only=target_local_only)

        confidence = proposal.confidence

        verify_token_budget = self._verify_planner.resolve_verify_token_budget(
            draft_input=draft_input,
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
        )

        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=device,
            confidence=confidence,
            budget=verify_token_budget,
            global_num_reqs=global_num_reqs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
        )
        run_compact = self._verify_planner.should_run_compact(layout=layout)

        verify_ids_2d = torch.cat(
            [draft_block_ids[:, :1], draft_tokens], dim=1
        ).contiguous()

        # Must stay ahead of the target verify launch below.
        grammar_tree = (
            GrammarTree.from_linear_chain(verify_ids_2d) if batch.has_grammar else None
        )

        # A live grammar forces the eager path: the folded epilogue accepts inside
        # the cuda graph off its own buffers, where the mask below never lands.
        fold_eligible = (
            self._verify_executor.verify_epilogue is not None
            and proposal.folded
            # The epilogue's in-graph accept is greedy (AcceptGreedy);
            # sampling batches must take the eager accept path even when the
            # draft proposal itself folded.
            and (sampling_info is None or sampling_info.is_all_greedy)
            and verify_logits_adjustments_are_noop(sampling_info)
            # The graph accept is greedy: a sampled simulated bonus stays in the graph
            # only when the epilogue draws it there (SGLANG_DSPARK_SIMULATE_FOLD).
            and (
                simulate_bonus_sampling_info is None
                or self._verify_executor.verify_epilogue.simulate_fold
            )
            and not batch.has_grammar
        )
        self._verify_executor.begin_simulated_step()
        if fold_eligible and self._verify_executor.verify_epilogue.simulate_fold:
            self._verify_executor.verify_epilogue.begin_sim_bonus(
                bs,
                (
                    None
                    if simulate_bonus_sampling_info is None
                    else simulate_bonus_sampling_info.temperatures[:bs]
                ),
            )
        prepare_mamba_track_for_verify(batch)
        with self._observers.segment(InfoSegment.TARGET_VERIFY):
            if run_compact:
                target_verify, hidden_strided = self._verify_executor.run_compact(
                    batch=batch,
                    layout=layout,
                    draft_block_ids=draft_block_ids,
                    draft_tokens=draft_tokens,
                    bs=bs,
                    device=device,
                    sampling_info=sampling_info,
                    verify_window=verify_window,
                    inject_gate=fold_eligible,
                )
            else:
                if (
                    self._verify_epilogue is not None
                    and self._verify_planner.mode_value == "static"
                ):
                    self._verify_epilogue.begin_static_step(bs, fold_eligible)
                target_verify = self._verify_executor.run_non_compact(
                    batch=batch,
                    draft_input=draft_input,
                    verify_ids_2d=verify_ids_2d,
                    verify_window=verify_window,
                    sampling_info=sampling_info,
                )
                hidden_strided = None
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph
        if batch.has_grammar:
            # run_compact scatters its rows back to (bs * chain_len), so the mask
            # lines up with the logits on both verify paths.
            grammar_mask = build_grammar_vocab_mask(
                reqs=batch.reqs,
                tree=grammar_tree,
                sampling_info=sampling_info,
                device=logits_output.next_token_logits.device,
                barrier=grammar_barrier,
            )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

        epilogue = self._verify_executor.verify_epilogue
        folded_accept = (
            fold_eligible
            and can_run_cuda_graph
            and (run_compact or self._verify_planner.mode_value == "static")
        )
        accept = self._verify_executor.accept_and_finalize(
            folded_accept=folded_accept,
            bs=bs,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            layout=layout,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
        )
        self.model_runner.ngram_embedding_manager.update_after_verify(
            verify_ids_2d=verify_ids_2d,
            req_pool_indices=batch.req_pool_indices,
            commit_lens=accept.commit_lens,
        )
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=self.verify_num_draft_tokens,
            bs=bs,
            greedy_mask=draft_block.greedy_mask,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                out_tokens=accept.out_tokens,
                commit_lens=accept.commit_lens,
            )
        if batch.return_logprob:
            compute_spec_logprobs(
                batch,
                logits_output,
                accept.out_tokens.reshape(-1),
                chain_stride=self.verify_num_draft_tokens,
            )

        if on_publish is not None:
            if confidence is not None:
                on_publish(accept.new_seq_lens, confidence=confidence)
            else:
                on_publish(accept.new_seq_lens)

        self._commit_target_mamba_states_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=accept.new_seq_lens,
            commit_lens=accept.commit_lens,
        )

        folded_commit = folded_accept and epilogue.folds_commit
        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        if not folded_commit:
            self._verify_executor.commit_hidden(
                batch=batch,
                layout=layout,
                hidden_strided=hidden_strided,
                verify_window=verify_window,
                logits_output=logits_output,
                commit_lens=accept.commit_lens,
                bs=bs,
                run_compact=run_compact,
            )
        logits_output.hidden_states = None

        self._observers.observe_verify_step(
            forward_ct=int(batch.forward_iter),
            reqs=batch.reqs,
            bs=bs,
            proposal_folded=proposal.folded,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            layout=layout,
            confidence=confidence,
            confidence_raw=proposal.confidence_raw,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            draft_block=draft_block,
            sampling_info=sampling_info,
            correct_len=accept.correct_len,
            cap_trim_lens=accept.cap_trim_lens,
            bonus=accept.bonus,
            commit_lens=accept.commit_lens,
            verify_token_budget=verify_token_budget,
            req_pool_indices=batch.req_pool_indices,
            verify_tier_num_tokens=int(batch.spec_verify_tier_num_tokens),
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
        )

        next_draft_input = make_next_draft_input(
            bonus_tokens=accept.bonus,
            new_seq_lens=accept.new_seq_lens,
        )
        return GenerationBatchResult(
            expert_distribution_metrics=target_verify.expert_distribution_metrics,
            logits_output=logits_output,
            next_token_ids=accept.out_tokens.reshape(-1),
            accept_lens=accept.commit_lens,
            block_accept_lens=accept.commit_lens + accept.cap_trim_lens,
            cap_lens=(
                layout.verify_lens.to(torch.int32) if layout is not None else None
            ),
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
        )

    def _commit_target_mamba_states_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit the last accepted verify step's KDA/mamba state (chain
        layout: step index = commit_lens - 1) into the persistent caches."""
        if not self._need_mamba_verify_commit:
            return
        # Chain layout only: step index = commit_lens - 1. A tree (topk > 1)
        # layout would need the accept-index mapping the shared spec_utils
        # commit helper does.
        assert get_spec().speculative_eagle_topk in (None, 1)
        attn_backend = self.target_worker.model_runner.attn_backend

        last_correct_step_indices = commit_lens.to(torch.int64) - 1
        mamba_steps_to_track = None
        mamba_track_indices = batch.mamba_track_indices

        if mamba_track_indices is not None:
            mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
            seq_lens_cpu = batch.seq_lens_cpu
            if (
                _is_npu
                and seq_lens_cpu is not None
                and seq_lens_cpu.device.type == "cpu"
                and seq_lens_cpu.ndim == 1
                and seq_lens_cpu.numel() == seq_lens_pre_verify.numel()
                and seq_lens_cpu.dtype in (torch.int32, torch.int64)
            ):
                # Verify restores the CPU prefix lengths before the forward.
                # Acceptance can commit at most this many tokens, so this
                # check needs no device readback. Passing None also avoids
                # the NPU backend's conv-state self-copy for untracked rows.
                if all(
                    seq_len >= 0
                    and seq_len // mamba_track_interval
                    == (seq_len + self.verify_num_draft_tokens) // mamba_track_interval
                    for seq_len in seq_lens_cpu.tolist()
                ):
                    mamba_track_indices = None

        if mamba_track_indices is not None:
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != seq_lens_post_verify // mamba_track_interval
            )
            tracking_point = (
                seq_lens_post_verify // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            can_track_mask = to_track_mask & (
                to_track_ith < commit_lens.to(to_track_ith.dtype)
            )
            mamba_steps_to_track = torch.where(
                can_track_mask,
                to_track_ith.to(torch.int64),
                torch.full_like(to_track_ith, -1, dtype=torch.int64),
            )

        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices,
        )

    def get_confidence_budget_prepare(self):
        if not self._hosts_draft or self._is_lifecycle_only_pp_prefill_rank:
            return None
        return self._verify_planner.confidence_budget_prepare()
