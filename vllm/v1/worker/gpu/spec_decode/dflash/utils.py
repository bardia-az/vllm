# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.model_executor.model_loader import get_model
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config


def load_dflash_model(
    target_model: nn.Module,
    vllm_config: VllmConfig,
    device: torch.device | None = None,
) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_pp_safe_draft_load_config(vllm_config.load_config),
    )
    if device is not None:
        draft_vllm_config = replace(
            draft_vllm_config,
            load_config=replace(draft_vllm_config.load_config, device=str(device)),
        )
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    draft_embed = getattr(draft_inner, "embed_tokens", None)
    target_embed_weight = None
    if device is None or not getattr(dflash_model, "has_own_embed_tokens", False):
        maybe_share_target_embed(dflash_model, draft_inner, target_inner)
        if device is not None and draft_inner.embed_tokens is not draft_embed:
            # Keep the draft module and its runtime process group in place.
            # Only checkpoint state needs to cross devices.
            target_embed = draft_inner.embed_tokens
            draft_embed.load_state_dict(target_embed.state_dict())
            target_embed_weight = target_embed.weight
            draft_inner.embed_tokens = draft_embed

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and (device is None or not getattr(dflash_model, "has_own_lm_head", False))
        and _should_share(dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
        if device is None:
            dflash_model.lm_head = target_lm_head
        elif (
            target_embed_weight is target_lm_head.weight
            and getattr(target_lm_head, "bias", None) is None
        ):
            dflash_model.lm_head = draft_lm_head.tie_weights(draft_embed)
        else:
            draft_lm_head.load_state_dict(target_lm_head.state_dict())
    return dflash_model
