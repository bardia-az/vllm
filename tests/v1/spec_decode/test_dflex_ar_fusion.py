# SPDX-License-Identifier: Apache-2.0
"""Numerical tests for DFlex private AR prefix memory, without device kernels."""

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.models import qwen3_dflash
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)


class Layer:
    def __init__(self, index):
        self.index = index
        self.self_attn = SimpleNamespace(
            attn=SimpleNamespace(layer_name=f"layer.{index}"),
            k_norm=nn.RMSNorm(2, eps=1e-6),
            rotary_emb=self.rotate,
        )

    def __call__(self, positions, hidden_states, residual):
        # Simulate a fused in-place residual add in the following layer.
        if residual is None:
            residual = hidden_states
        else:
            residual.add_(hidden_states)
        return torch.full_like(residual, self.index + 1), residual

    @staticmethod
    def rotate(positions, keys, unused):
        return keys + positions[:, None], None


@pytest.mark.parametrize("shared", [True, False])
@torch.no_grad()
def test_scoring_preserves_logits_and_replaces_only_private_memory(shared):
    torch.manual_seed(82)
    x = torch.randn(16, 4)
    layers = [Layer(0), Layer(1)]
    fc, norm = nn.Linear(8, 4, bias=False), nn.RMSNorm(4, eps=1e-6)
    model = SimpleNamespace(
        dflex_prefix_mode="ar_fusion_shared" if shared else "ar_fusion",
        layers=layers,
        embed_input_ids=lambda ids: x[ids],
        norm=lambda h, r: (10 * (h + r), None),
        _num_attn_layers=2,
        _head_dim=2,
        _num_kv_heads=1,
        _kv_size=2,
        _fused_kv_weight=torch.randn(8, 4),
        _fused_kv_bias=None,
    )
    if shared:
        model.fc, model.hidden_norm = fc, norm
    else:
        model.ar_prefix_fc, model.ar_prefix_norm = fc, norm
    for name in ("_decode", "_project_normalized_kv"):
        setattr(model, name, MethodType(getattr(DFlashQwen3Model, name), model))

    for width in range(1, 16):
        ids = torch.arange(width + 1)
        positions = ids + 39
        baseline = DFlashQwen3Model.forward(model, ids, positions)
        hidden, features = DFlashQwen3Model.forward_ar(model, ids, positions)
        torch.testing.assert_close(hidden, baseline, rtol=0, atol=0)
        expected = norm(fc(torch.cat((x[ids] + 1, x[ids] + 3), dim=1)))
        torch.testing.assert_close(features, expected)
        memory = DFlashQwen3Model.project_ar_prefix(model, features, positions)
        assert set(memory) == {"layer.0", "layer.1"}
        for i, layer in enumerate(layers):
            key, value = memory[f"layer.{i}"]
            wk, wv = model._fused_kv_weight.chunk(2)[i].chunk(2)
            k = layer.self_attn.k_norm(expected @ wk.T) + positions[:, None]
            torch.testing.assert_close(key, k[:, None])
            torch.testing.assert_close(value, (expected @ wv.T)[:, None])


@pytest.mark.parametrize(
    ("mode", "weights", "message"),
    [
        ("ar_fusion", ["fc", "hidden_norm"], "prefix weight mismatch"),
        ("ar_fusion", ["fc", "hidden_norm", "ar_prefix_fc"], "ar_prefix_norm"),
        ("ar_fusion", ["ar_prefix_fc", "ar_prefix_norm"], "context fusion"),
        ("ar_fusion_shared", ["fc"], "context fusion"),
        ("ar_fusion_shared", ["fc", "hidden_norm", "ar_prefix_fc"], "prefix weight"),
        ("native", ["ar_prefix_norm"], "prefix weight"),
    ],
)
def test_serving_rejects_incompatible_fusion_weights(monkeypatch, mode, weights, message):
    # Reject mismatches before any device-backed loader can run.
    monkeypatch.setattr(qwen3_dflash, "process_eagle_weight", lambda *args: None)
    model = SimpleNamespace(model=SimpleNamespace(dflex_prefix_mode=mode))
    tensors = [(f"{name}.weight", torch.ones(1)) for name in weights]
    with pytest.raises(ValueError, match=message):
        DFlashQwen3ForCausalLM.load_weights(model, tensors)
