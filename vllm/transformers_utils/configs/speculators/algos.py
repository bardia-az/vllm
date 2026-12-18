# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

SUPPORTED_SPECULATORS_TYPES = {}


def register_speculator(name):
    def decorator(fn):
        SUPPORTED_SPECULATORS_TYPES[name] = fn
        return fn

    return decorator


@register_speculator("eagle3")
def update_eagle3(config_dict: dict, pre_trained_config: dict) -> None:
    """
    Apply Eagle-3 specific configuration transformations to the `dict` used to
    construct the Transformers PreTrainedConfig.

    Eagle-3 specific fields:
    - draft_vocab_size: Size of the draft model's vocabulary
    - target_hidden_size: Hidden size of the target model
    - norm_before_residual: Whether to apply norm before residual connection
    - norm_before_fc: Whether to apply RMSNorm before the fc projection
    - eagle_aux_hidden_state_layer_ids: List of layer indices from the base
        model to use as auxiliary inputs for the Eagle3 drafter. These layers
        provide intermediate hidden states that help the drafter make better
        predictions. This is the standard field used in Eagle3 checkpoints.
    """

    pre_trained_config["draft_vocab_size"] = config_dict.get("draft_vocab_size")
    if config_dict.get("target_hidden_size") is not None:
        pre_trained_config["target_hidden_size"] = config_dict["target_hidden_size"]
    pre_trained_config["norm_before_residual"] = config_dict.get(
        "norm_before_residual", True
    )
    pre_trained_config["norm_before_fc"] = config_dict.get("norm_before_fc", False)
    pre_trained_config["fc_norm"] = config_dict.get("fc_norm", False)
    pre_trained_config["norm_output"] = config_dict.get("norm_output", False)
    eagle3_arch_map = {
        "qwen3": "Eagle3Qwen3ForCausalLM",
        "llama": "Eagle3LlamaForCausalLM",
    }
    model_type = pre_trained_config.get("model_type", "llama")
    if model_type not in eagle3_arch_map:
        raise ValueError(f"Unsupported model_type {model_type} for Eagle3 speculator")
    pre_trained_config["architectures"] = [eagle3_arch_map[model_type]]
    if config_dict.get("eagle_aux_hidden_state_layer_ids"):
        pre_trained_config["eagle_aux_hidden_state_layer_ids"] = config_dict[
            "eagle_aux_hidden_state_layer_ids"
        ]


@register_speculator("peagle")
def update_peagle(config_dict: dict, pre_trained_config: dict) -> None:
    """
    Apply PEagle (Parallel Eagle) specific configuration transformations to
    the `dict` used to construct the Transformers PreTrainedConfig.

    PEagle specific fields:
    - draft_vocab_size: Size of the draft model's vocabulary
    - target_hidden_size: Hidden size of the target model
    - norm_before_residual: Whether to apply norm before residual connection
    - norm_before_fc: Whether to apply RMSNorm before the fc projection
    - mask_token_id (required): Token ID used for parallel drafting mask
        placeholders, mapped to pard_token for the proposer
    - eagle_aux_hidden_state_layer_ids: Layer indices from the target model
        whose intermediate hidden states are used as auxiliary inputs
    """
    pre_trained_config["draft_vocab_size"] = config_dict.get("draft_vocab_size")
    if config_dict.get("target_hidden_size") is not None:
        pre_trained_config["target_hidden_size"] = config_dict["target_hidden_size"]
    pre_trained_config["norm_before_residual"] = config_dict.get(
        "norm_before_residual", False
    )
    pre_trained_config["norm_before_fc"] = config_dict.get("norm_before_fc", False)
    peagle_arch_map = {
        "qwen3": "PeagleQwen3ForCausalLM",
        "llama": "PeagleLlamaForCausalLM",
    }
    model_type = pre_trained_config.get("model_type", "llama")
    if model_type not in peagle_arch_map:
        raise ValueError(f"Unsupported model_type {model_type} for PEagle speculator")
    pre_trained_config["architectures"] = [peagle_arch_map[model_type]]
    pre_trained_config["pard_token"] = config_dict["mask_token_id"]
    if config_dict.get("eagle_aux_hidden_state_layer_ids"):
        pre_trained_config["eagle_aux_hidden_state_layer_ids"] = config_dict[
            "eagle_aux_hidden_state_layer_ids"
        ]


@register_speculator("dflash")
def update_dflash(config_dict: dict, pre_trained_config: dict) -> None:
    """
    Apply DFlash specific configuration transformations to the `dict` used to
    construct the Transformers PreTrainedConfig.

    DFlash specific fields:
    - draft_vocab_size: Size of the draft model's vocabulary
    - target_hidden_size: Hidden size of the target model
    - mask_token_id (required): Token ID used for parallel drafting mask
        placeholders
    - aux_hidden_state_layer_ids (required): Layer indices from the target
        model whose intermediate hidden states are used as context for the
        DFlash drafter. Mapped to both eagle_aux_hidden_state_layer_ids
        (for gpu_model_runner) and dflash_config.target_layer_ids (for the
        DFlash model).
    - sample_from_anchor: Whether to sample from the anchor position. Default
        False (anchor is a bonus token, only mask tokens predict, yielding
        block_size - 1 speculative tokens).
    """
    pre_trained_config["architectures"] = ["DFlashDraftModel"]
    pre_trained_config["draft_vocab_size"] = config_dict.get("draft_vocab_size")
    if config_dict.get("target_hidden_size") is not None:
        pre_trained_config["target_hidden_size"] = config_dict["target_hidden_size"]

    aux_layer_ids = config_dict["aux_hidden_state_layer_ids"]
    pre_trained_config["eagle_aux_hidden_state_layer_ids"] = aux_layer_ids

    # DFlash configs use different indexing for the target layers, see #40727
    pre_trained_config["dflash_config"] = {
        "mask_token_id": config_dict["mask_token_id"],
        "target_layer_ids": [i - 1 for i in aux_layer_ids],
        "sample_from_anchor": config_dict.get("sample_from_anchor", False),
    }
    # Enable causal masking in SWA for vllm-project/speculators models
    pre_trained_config["dflash_config"]["causal"] = not config_dict.get(
        "sliding_window_non_causal", True
    )


@register_speculator("dflex")
def update_dflex(config_dict: dict, pre_trained_config: dict) -> None:
    """Apply dflex specific configuration transformations.

    dflex is DFlash with next-token (anchor-inclusive) output indexing: the
    output at block position ``i`` predicts the token at sequence position
    ``a + i + 1``, so the anchor's own output is the first draft token and a
    block of ``block_size`` positions drafts ``block_size`` tokens (DFlash
    drafts ``block_size - 1`` from the same inputs). For SSD fusion checkpoints,
    propagate the prefix projection choice to the DFlash runtime.
    """
    update_dflash(config_dict, pre_trained_config)
    if config_dict.get("sample_from_anchor") is False:
        raise ValueError(
            "dflex checkpoints must set sample_from_anchor=True (a False "
            "value is the DFlash bonus-anchor layout; the checkpoint's "
            "speculators_model_type says dflex)."
        )
    pre_trained_config["dflash_config"]["sample_from_anchor"] = True
    pre_trained_config["dflash_config"]["block_size"] = config_dict.get("block_size")
    if config_dict.get("dflex_ar_only", False):
        raise ValueError("AR-only DFlex checkpoints require joint training before serving")
    mode = config_dict.get("dflex_prefix_mode", "native")
    if mode not in ("native", "ar_fusion", "ar_fusion_shared"):
        raise ValueError(f"Unknown DFlex prefix mode: {mode}")
    if mode != "native":
        if config_dict.get("attention_mode") != "causal":
            raise ValueError("DFlex AR fusion requires causal attention")
        if pre_trained_config.get("is_causal") is False:
            raise ValueError("Contradictory DFlex causal attention settings")
        if (
            mode == "ar_fusion_shared"
            and len(config_dict["aux_hidden_state_layer_ids"])
            != pre_trained_config.get("num_hidden_layers")
        ):
            raise ValueError("Shared DFlex AR fusion needs one tap per draft layer")
        pre_trained_config["is_causal"] = True
        pre_trained_config["dflash_config"]["dflex_prefix_mode"] = mode


@register_speculator("dflash2")
def update_dflash2(config_dict: dict, pre_trained_config: dict) -> None:
    """
    Apply DFlash2 specific configuration transformations to the `dict` used
    to construct the Transformers PreTrainedConfig.

    DFlash2 extends DFlash with a grouped convolution layer and a
    low-rank candidate selector head. It reuses the same DFlash runtime
    (method="dflash") but has its own architecture (DFlash2DraftModel)
    and additional config fields for the convolution and selector.
    """
    update_dflash(config_dict, pre_trained_config)
    pre_trained_config["architectures"] = ["DFlash2DraftModel"]

    for key in (
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
    ):
        if config_dict.get(key) is not None:
            pre_trained_config["dflash_config"][key] = config_dict[key]


@register_speculator("dnest")
def update_dnest(config_dict: dict, pre_trained_config: dict) -> None:
    """Apply dnest specific configuration transformations.

    dnest is a DFlash drafter whose decoder layers were initialised from
    target-model layers at training time. It is architecturally identical
    to DFlash (the init_mode / fusion_init / copied_lr_scale config fields
    only describe how training started), so it reuses the DFlash runtime
    (method="dflash") and model loader unchanged.

    context_mode="per_layer" is the exception: each draft layer conditions
    on its own extracted target hidden state (no fc fusion), and kv_mode
    selects the context key/value path (frozen_shared / split /
    split_trainable / trainable_shared). Both flow into dflash_config for
    the drafter.
    """
    update_dflash(config_dict, pre_trained_config)
    if config_dict.get("context_mode") == "per_layer":
        pre_trained_config["dflash_config"]["context_mode"] = "per_layer"
        pre_trained_config["dflash_config"]["kv_mode"] = config_dict.get(
            "kv_mode", "frozen_shared"
        )


@register_speculator("dspark")
def update_dspark(config_dict: dict, pre_trained_config: dict) -> None:
    """
    Apply DSpark specific configuration transformations to the `dict` used to
    construct the Transformers PreTrainedConfig.

    DSpark extends DFlash with a Markov logit-bias head, reusing the same
    Qwen3DSparkModel loader and DSparkSpeculator runtime as the dense DSpark
    checkpoints (e.g. deepseek-ai/dspark_qwen3_8b_block7).

    DSpark specific fields:
    - draft_vocab_size: draft vocab size; when smaller than the target vocab the
        checkpoint also ships d2t/t2d remap tables.
    - mask_token_id (required): token id for parallel-drafting mask slots.
    - markov_rank / markov_head_type: low-rank Markov logit-bias head.
    - block_size: semi-autoregressive draft block size.
    - enable_confidence_head / confidence_head_with_markov: confidence head.
    - aux_hidden_state_layer_ids (required): target layer indices feeding the
        drafter. Mapped to both eagle_aux_hidden_state_layer_ids and
        target_layer_ids (DSpark's i-1 layer semantics).
    - sample_from_anchor: Whether to sample from the anchor position. Default
        False (anchor is a bonus token, only mask tokens predict, yielding
        block_size - 1 speculative tokens).
    """
    architectures = config_dict.get("architectures") or []
    supported_architectures = {
        "Qwen3DSparkModel",
        "Qwen3OmniDSparkModel",
    }
    selected_architectures = [
        architecture
        for architecture in architectures
        if architecture in supported_architectures
    ]
    # Legacy msModelSpec checkpoints use a training-only architecture name.
    pre_trained_config["architectures"] = selected_architectures or ["Qwen3DSparkModel"]

    sample_from_anchor = config_dict.get("sample_from_anchor", False)
    pre_trained_config["sample_from_anchor"] = sample_from_anchor
    pre_trained_config["dspark_bonus_anchor"] = not sample_from_anchor

    aux_layer_ids = config_dict["aux_hidden_state_layer_ids"]
    pre_trained_config["eagle_aux_hidden_state_layer_ids"] = aux_layer_ids
    # DSpark indexes target layers as aux_id - 1 (matches the dense configs).
    pre_trained_config["target_layer_ids"] = [i - 1 for i in aux_layer_ids]

    for key in (
        "draft_vocab_size",
        "target_hidden_size",
        "mask_token_id",
        "markov_rank",
        "markov_head_type",
        "block_size",
        "enable_confidence_head",
        "confidence_head_with_markov",
        "use_aux_hidden_state",
    ):
        if config_dict.get(key) is not None:
            pre_trained_config[key] = config_dict[key]
