# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm.config import (
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig

pytestmark = pytest.mark.skip_global_cleanup

TARGET = "Qwen/Qwen3-4B"


def _write_speculators_checkpoint(tmp_path, speculators_model_type: str):
    """Write a minimal speculators-format config.json like the speculators
    trainer saves, with the given model type, and return its path."""
    sample_from_anchor = speculators_model_type == "dflex"
    speculative_tokens = 15 if sample_from_anchor else 14
    config = {
        "speculators_model_type": speculators_model_type,
        "architectures": [f"{speculators_model_type.capitalize()}Speculator"],
        "sample_from_anchor": sample_from_anchor,
        "draft_vocab_size": 32,
        "block_size": 15,
        "mask_token_id": 31,
        "aux_hidden_state_layer_ids": [2, 5],
        "sliding_window_non_causal": False,
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 16,
            "vocab_size": 32,
            "num_hidden_layers": 2,
        },
        "speculators_config": {
            "algorithm": speculators_model_type,
            "proposal_methods": [
                {
                    "type": "greedy_token_proposal",
                    "speculative_tokens": speculative_tokens,
                }
            ],
            "default_proposal_method": "greedy",
            "verifier": {"name_or_path": "Qwen/Qwen3-4B"},
        },
    }
    draft_dir = tmp_path / f"draft_{speculators_model_type}"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps(config))
    return draft_dir


def _vllm_config(tmp_path, method: str) -> VllmConfig:
    draft_dir = _write_speculators_checkpoint(tmp_path, method)
    draft_hf_config = SpeculatorsConfig.from_pretrained(draft_dir)
    assert draft_hf_config.architectures == ["DFlashDraftModel"]
    draft_model_config = MagicMock(
        model=str(draft_dir),
        hf_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
    )
    model_config = ModelConfig(TARGET, max_model_len=128)
    parallel_config = ParallelConfig(distributed_executor_backend="uni")
    with patch("vllm.config.speculative.ModelConfig", return_value=draft_model_config):
        speculative_config = SpeculativeConfig(
            method=method,
            model=str(draft_dir),
            num_speculative_tokens=15,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    return VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
        ),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )


def test_dflex_scheduling_uses_anchor_layout(tmp_path) -> None:
    """The dflex method samples from the anchor like DSpark: the anchor query
    is the first prediction, so lookahead is num_speculative_tokens (not the
    +1 in-fill margin DFlash's bonus-anchor layout needs)."""
    cfg = _vllm_config(tmp_path, "dflex")
    spec = cfg.speculative_config

    assert spec.method == "dflex"
    assert spec.use_dflex()
    assert spec.use_eagle()
    assert not spec.use_dflash()
    assert spec.parallel_drafting
    assert cfg.num_lookahead_tokens == 15


def test_dflash_scheduling_unchanged(tmp_path) -> None:
    cfg = _vllm_config(tmp_path, "dflash")

    assert cfg.speculative_config.use_dflash()
    assert not cfg.speculative_config.use_dflex()
    assert cfg.speculative_config.parallel_drafting
    assert cfg.num_lookahead_tokens == 16


@pytest.mark.parametrize("anchor,expected", [(True, 15), (False, 16)])
def test_single_request_draft_graph_preserves_target_width(anchor, expected):
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator

    target = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[16], max_cudagraph_capture_size=16
        )
    )
    draft = SimpleNamespace(
        vllm_config=target,
        sample_from_anchor=anchor,
        max_num_reqs=1,
        num_query_per_req=expected,
        device="cpu",
        attn_cg_support=SimpleNamespace(
            min_cg_support=AttentionCGSupport.UNIFORM_BATCH
        ),
    )
    with patch.object(speculator, "DFlashCudaGraphManager") as manager:
        speculator.DFlashSpeculator.init_cudagraph_manager(
            draft, CUDAGraphMode.FULL_DECODE_ONLY
        )
    config = manager.call_args.args[0].compilation_config
    assert config.cudagraph_capture_sizes == [expected]
    assert config.max_cudagraph_capture_size == expected
    assert target.compilation_config.cudagraph_capture_sizes == [16]
    assert target.compilation_config.max_cudagraph_capture_size == 16


def test_ssd_process_can_select_another_visible_device(tmp_path):
    from vllm.config.speculative import DFlexTreeConfig

    spec = _vllm_config(tmp_path, "dflex").speculative_config
    spec.dflex_tree = DFlexTreeConfig(
        mode="ssd", draft_process=True, draft_device_index=1
    )
    spec._verify_args()
    spec.dflex_tree.profile_ssd_rounds = True
    with pytest.raises(ValueError, match="round profiling disabled"):
        spec._verify_args()


def test_tree_scheduler_and_drafter_use_separate_widths(tmp_path) -> None:
    from vllm.config.speculative import DFlexTreeConfig

    cfg = _vllm_config(tmp_path, "dflex")
    spec = cfg.speculative_config
    spec.dflex_tree = DFlexTreeConfig(max_verify_depth=24, max_verify_nodes=40)
    spec._verify_args()
    assert spec.num_speculative_tokens == cfg.num_lookahead_tokens == 15
    assert cfg.num_speculative_tokens == 40
    assert cfg.uniform_decode_query_len == 41


def test_tree_scoring_and_redrafting_are_independent():
    from vllm.config.speculative import DFlexTreeConfig

    default = DFlexTreeConfig()
    assert default.scoring_method == "ar-prefix"
    assert default.redraft_method == "ar-correction"
    for scoring in ("ar-prefix", "diffusion-prefix"):
        for redraft, capacity in [("ar-correction", 120), ("suffix", 60)]:
            tree = DFlexTreeConfig(
                scoring_method=scoring,
                redraft_method=redraft,
                num_rejection_points=4,
            )
            assert tree.node_capacity(15) == capacity


def test_repair_schedules_packed_rows_but_keeps_draft_width(tmp_path):
    from vllm.config.speculative import DFlexTreeConfig

    cfg = _vllm_config(tmp_path, "dflex")
    spec = cfg.speculative_config
    spec.dflex_tree = DFlexTreeConfig(
        mode="repair", draft_process=True, draft_device_index=1, repair={}
    )
    spec._verify_args()
    assert spec.dflex_tree.repair.futures == 3
    assert not spec.dflex_tree.repair.full_verify_width
    assert spec.num_speculative_tokens == cfg.num_lookahead_tokens == 15
    assert cfg.uniform_decode_query_len == 32
    spec.dflex_tree.max_verify_nodes = 23
    assert cfg.uniform_decode_query_len == 24


def test_variable_repair_runs_with_unchanged_verifier_budget(tmp_path):
    from dataclasses import asdict

    from vllm.config.speculative import DFlexTreeConfig

    cfg = _vllm_config(tmp_path, "dflex")
    spec = cfg.speculative_config
    spec.dflex_tree = DFlexTreeConfig(
        mode="repair",
        draft_process=True,
        draft_device_index=1,
        max_verify_nodes=31,
        repair=dict(
            futures=2,
            tail_futures=12,
            branches=8,
            repairs=15,
            reserve_repairs=True,
            spine_width=12,
            spine_topk=3,
            rescore_nodes=11,
            tail=15,
            tail_topk=3,
            tail_budget=96,
            tail_min=5,
            tail_weight=1.8,
            lazy_tail_trees=True,
            early_score=True,
            overlap_lookup=True,
            overlap_commit=True,
            overlap_features=True,
            fresh_topk=4,
            full_verify_width=True,
        ),
    )
    spec._verify_args()
    assert cfg.uniform_decode_query_len == 32
    assert spec.num_speculative_tokens == 15
    # The dedicated process reconstructs its policy from the serialized tree.
    worker = DFlexTreeConfig(**json.loads(json.dumps(asdict(spec.dflex_tree))))
    assert worker.repair == spec.dflex_tree.repair
    assert worker.repair.repair_min == 4


@pytest.mark.parametrize(
    "option,reason",
    [
        ({"draft_device_index": None}, "draft_device_index"),
        ({"max_verify_nodes": 14}, "fresh DFlex block"),
        ({"repair": {"repairs": 10}}, "repair budget"),
        ({"repair": {"tail": 16}}, "block width"),
        ({"repair": {"full_verify_width": True}}, "branching fresh drafts"),
        ({"repair": {"marginal": [0.25, 1]}}, "nonincreasing"),
        ({"repair": None}, "repair policy"),
        ({"scoring_method": "diffusion-prefix"}, "AR scoring"),
        ({"mode": "ssd"}, "requires mode=repair"),
    ],
)
def test_invalid_repair_options(tmp_path, option, reason):
    from vllm.config.speculative import DFlexTreeConfig

    spec = _vllm_config(tmp_path, "dflex").speculative_config
    options = dict(mode="repair", draft_process=True, draft_device_index=1, repair={})
    spec.dflex_tree = DFlexTreeConfig(**(options | option))
    with pytest.raises(ValueError, match=reason):
        spec._verify_args()


@pytest.mark.parametrize("scoring", ["ar-prefix", "diffusion-prefix"])
@pytest.mark.parametrize("redraft", ["ar-correction", "suffix"])
def test_ssd_scheduler_reserves_only_the_linear_block(tmp_path, scoring, redraft):
    from vllm.config.speculative import DFlexTreeConfig

    cfg = _vllm_config(tmp_path, "dflex")
    cfg.speculative_config.dflex_tree = DFlexTreeConfig(
        mode="ssd", num_rejection_points=4, num_correction_candidates=3,
        successor_length=8, scoring_method=scoring, redraft_method=redraft,
    )
    cfg.speculative_config._verify_args()
    assert cfg.num_speculative_tokens == cfg.num_lookahead_tokens == 15
    assert cfg.uniform_decode_query_len == 16


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"max_verify_depth": 31}, "two DFlex blocks"),
        ({"redraft_method": "suffix", "max_verify_depth": 16}, "one DFlex block"),
        ({"max_verify_nodes": 14, "always_verify_original": True}, "reserved original"),
        ({"mode": "ssd", "successor_length": 16}, "trained block width"),
        ({"mode": "ssd", "max_verify_nodes": 30}, "linear verification"),
        ({"successor_length": 8}, "requires DFlex SSD"),
    ],
)
def test_tree_invalid_limits(tmp_path, options, error):
    from vllm.config.speculative import DFlexTreeConfig

    spec = _vllm_config(tmp_path, "dflex").speculative_config
    spec.dflex_tree = DFlexTreeConfig(**options)
    with pytest.raises(ValueError, match=error):
        spec._verify_args()
