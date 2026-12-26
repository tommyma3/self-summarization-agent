from copy import deepcopy
from functools import partial

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet

from self_summarization_agent.qwen_interval_attention import interval_linear_attention

# flash-linear-attention's recurrent kernels require CUDA tensors.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA device')

DEVICE = 'cuda'


def tiny_config():
    return Qwen3_5TextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, layer_types=['linear_attention'])


def packed_inputs(device=DEVICE):
    torch.manual_seed(8)
    # Two interval boundaries, a boundary-straddling shard, and SP padding.
    x = torch.randn(1, 64, 32, device=device)
    pos = torch.cat([torch.arange(n, device=device) for n in (19, 12, 30, 3)])[None]
    weights = torch.randn_like(x)
    weights[:, -3:] = 0
    return x, pos, weights


@pytest.mark.parametrize('reverse', [False, True])
def test_packed_mixer_matches_independent_values_and_gradients(reverse):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    layer = Qwen3_5GatedDeltaNet(tiny_config(), 0).cuda()
    reference = deepcopy(layer)
    x, pos, weights = packed_inputs()
    if reverse:
        x = x.flip(1); weights = weights.flip(1)
    a = x.clone().requires_grad_(); b = x.clone().requires_grad_()
    actual = interval_linear_attention(Qwen3_5GatedDeltaNet.forward, layer, a, pos)
    boundaries = [0, 19, 31, 61, 64]
    expected = torch.cat([reference(b[:, start:end]) for start, end in zip(boundaries, boundaries[1:])], dim=1)
    torch.testing.assert_close(actual, expected)
    (actual * weights).sum().backward(); (expected * weights).sum().backward()
    torch.testing.assert_close(a.grad, b.grad)
    for left, right in zip(layer.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad)
    # The uncorrected operation really leaks across the same boundaries.
    with torch.no_grad():
        assert not torch.allclose(reference(x)[:, 19:61], expected[:, 19:61])


def test_packed_mixer_rejects_ambiguous_boundaries_and_caches():
    layer = Qwen3_5GatedDeltaNet(tiny_config(), 0).cuda()
    x, pos, _ = packed_inputs()
    bad = pos.clone(); bad[0, 10] = 100
    with pytest.raises(ValueError, match='contiguous'):
        interval_linear_attention(Qwen3_5GatedDeltaNet.forward, layer, x, bad)
    with pytest.raises(ValueError, match='aligned'):
        interval_linear_attention(Qwen3_5GatedDeltaNet.forward, layer, x, None)
    with pytest.raises(ValueError, match='caches'):
        interval_linear_attention(Qwen3_5GatedDeltaNet.forward, layer, x, pos, cache_params=object())


def test_padded_rows_keep_native_semantics():
    layer = Qwen3_5GatedDeltaNet(tiny_config(), 0).cuda()
    x = torch.randn(2, 12, 32, device=DEVICE)
    mask = torch.ones(2, 12, device=DEVICE); mask[1, 8:] = 0
    actual = interval_linear_attention(Qwen3_5GatedDeltaNet.forward, layer, x, None, attention_mask=mask)
    torch.testing.assert_close(actual, layer(x, attention_mask=mask))


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("seed", [3, 9])
def test_decoder_patch_preserves_checkpointed_gradients(monkeypatch, moe, checkpointing, seed):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeGatedDeltaNet
    from self_summarization_agent.qwen_interval_attention import _patch_pair

    decoder_class = Qwen3_5MoeDecoderLayer if moe else Qwen3_5DecoderLayer
    mixer_class = Qwen3_5MoeGatedDeltaNet if moe else Qwen3_5GatedDeltaNet
    # Restore process-global classes after the test, including on failure.
    monkeypatch.setattr(decoder_class, "forward", decoder_class.forward)
    monkeypatch.setattr(mixer_class, "forward", mixer_class.forward)
    config = tiny_config()
    if moe:
        config = Qwen3_5MoeTextConfig(**{**config.to_dict(), "num_experts": 4,
            "num_experts_per_tok": 2, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16})
    torch.manual_seed(seed)
    layer = decoder_class(config, 0).cuda()
    if moe:
        # Standalone expert modules allocate empty weights; model.post_init()
        # normally initializes these when loading a complete HF model.
        for parameter in layer.parameters():
            torch.nn.init.normal_(parameter, std=0.05)
    reference = deepcopy(layer)
    x, pos, weights = packed_inputs()
    a = x.clone().requires_grad_()
    b = x.clone().requires_grad_()
    boundaries = [0, 19, 31, 61, 64]
    # Keep token-local operations at the packed shape on both paths. Running
    # the entire decoder separately changes MLP GEMM shapes: FP32 roundoff in
    # those otherwise identical operations is amplified by the mixer backward.
    # The reference still resets the ORIGINAL, unpatched mixer independently
    # at each boundary, so cross-interval recurrent leakage cannot pass here.
    normalized = reference.input_layernorm(b)
    mixed = torch.cat([reference.linear_attn(normalized[:, start:end])
                       for start, end in zip(boundaries, boundaries[1:])], dim=1)
    residual = b + mixed
    expected = residual + reference.mlp(reference.post_attention_layernorm(residual))
    with torch.no_grad():
        independent = torch.cat([reference(b[:, start:end], position_embeddings=None,
                                position_ids=pos[:, start:end])
                                for start, end in zip(boundaries, boundaries[1:])], dim=1)
    torch.testing.assert_close(expected, independent)
    (expected * weights).sum().backward()
    _patch_pair(decoder_class, mixer_class)
    installed = decoder_class.forward
    _patch_pair(decoder_class, mixer_class)
    assert installed is decoder_class.forward
    layer.gradient_checkpointing = checkpointing
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    actual = layer(a, position_embeddings=None, position_ids=pos)
    # Another forward must not replace the first graph's checkpoint metadata.
    layer(x[:, :19], position_embeddings=None, position_ids=pos[:, :19])
    torch.testing.assert_close(actual, expected)
    (actual * weights).sum().backward()
    torch.testing.assert_close(a.grad, b.grad)
    for left, right in zip(layer.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad)


def test_feed_forward_layouts_agree_with_fp64_and_finite_difference():
    """The downstream GEMM roundoff is bounded without a new tolerance budget."""
    from pathlib import Path
    import runpy
    diagnostic = Path(__file__).resolve().parents[1] / "scripts/diagnose_qwen_interval_gradients.py"
    reference_feed_forward = runpy.run_path(str(diagnostic))["reference_feed_forward"]

    torch.manual_seed(3)
    base = Qwen3_5DecoderLayer(tiny_config(), 0).cuda()
    x, _, weights = packed_inputs()
    boundaries = [0, 19, 31, 61, 64]
    with torch.no_grad():
        normalized = base.input_layernorm(x)
        hidden = x + torch.cat([base.linear_attn(normalized[:, start:end])
                               for start, end in zip(boundaries, boundaries[1:])], 1)
    oracle = deepcopy(base).cpu().double()
    precise_input = hidden.cpu().double().requires_grad_()
    precise = reference_feed_forward(oracle, precise_input)
    (precise * weights.cpu().double()).sum().backward()

    # Keep the original FP32 assert_close defaults for both layouts, including
    # every MLP/norm parameter gradient and the gradient sent to attention.
    for segmented in (False, True):
        model = deepcopy(base)
        inp = hidden.clone().requires_grad_()
        def suffix(tensor):
            return tensor + model.mlp(model.post_attention_layernorm(tensor))
        actual = (torch.cat([suffix(inp[:, start:end])
                             for start, end in zip(boundaries, boundaries[1:])], 1)
                  if segmented else suffix(inp))
        (actual * weights).sum().backward()
        torch.testing.assert_close(actual, precise.detach().to(actual))
        torch.testing.assert_close(inp.grad, precise_input.grad.to(inp.grad))
        reference_parameters = dict(oracle.named_parameters())
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, reference_parameters[name].grad.to(parameter.grad))

    # Validate the analytic FP64 oracle independently by perturbing its input.
    index = (0, 0, 0)
    with torch.no_grad():
        original = precise_input[index].item()
        step = 1e-5
        precise_input[index] = original + step
        plus = (reference_feed_forward(oracle, precise_input) * weights.cpu().double()).sum()
        precise_input[index] = original - step
        minus = (reference_feed_forward(oracle, precise_input) * weights.cpu().double()).sum()
        precise_input[index] = original
    torch.testing.assert_close((plus - minus) / (2 * step), precise_input.grad[index])



def test_layout_is_reused_only_within_one_checkpointed_text_forward(monkeypatch):
    from self_summarization_agent import qwen_interval_attention as attention
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    for cls in (Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet, Qwen3_5TextModel):
        monkeypatch.setattr(cls, "forward", cls.forward)
    attention._patch_pair(Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet)
    config = tiny_config()
    config.num_hidden_layers = 2
    config.layer_types = ["linear_attention"] * 2
    config.use_cache = False
    torch.manual_seed(42)
    model = Qwen3_5TextModel(config).cuda().train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    x, pos, weights = packed_inputs()
    reference = x.clone().requires_grad_()
    y = model(inputs_embeds=reference, position_ids=pos).last_hidden_state
    (y * weights).sum().backward()
    gradients = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)

    attention._patch_text_forward(Qwen3_5TextModel)
    calls = []
    original = attention._boundaries

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(attention, "_boundaries", count)
    x.requires_grad_()
    actual = model(inputs_embeds=x, position_ids=pos).last_hidden_state
    model(inputs_embeds=x, position_ids=torch.arange(64, device=x.device)[None])
    (actual * weights).sum().backward()
    assert len(calls) == 2
    torch.testing.assert_close(actual, y)
    torch.testing.assert_close(reference.grad, x.grad)
    for observed, expected in zip((p.grad for p in model.parameters() if p.grad is not None), gradients, strict=True):
        torch.testing.assert_close(observed, expected)
