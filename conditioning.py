# Krea2 Conditioning Rebalance is based on Conditioning Krea2 Rebalance by nova452
# (https://github.com/nova452/ComfyUI-ConditioningKrea2Rebalance), Apache-2.0.
# Modified: reduced to the per-tap gain, strict 12-weight parsing, V3 node API.
#
# Krea2T Enhancer Advanced is based on ComfyUI-Krea2T-Enhancer by capitan01R
# (https://github.com/capitan01R/ComfyUI-Krea2T-Enhancer), MIT, Copyright (c) 2026 capitan01R.
# Modified: installed through ModelPatcher object patches, enabled/debug inputs removed.
# Full license texts are in THIRD_PARTY_LICENSES.

import torch
from comfy_api.latest import io

from .krea2 import KREA2_FEATURE_DIM, KREA2_N_TAPS, KREA2_TAP_DIM

REBALANCE_DEFAULT_WEIGHTS = "1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.5,5.0,1.1,4.0,1.0"

# capitan01R's enhancer profile: the 12 values are applied to 24 half-tap chunks of
# 1280 features, twice over, so they do not line up with taps one to one.
ENHANCER_PROFILE = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.5, 5.0, 1.1, 4.0, 1.0) * 2
ENHANCER_CHUNK_DIM = 1280
ENHANCER_GLOBAL_MULTIPLIER = 15.0
ENHANCER_TOKEN_REL_CAP = 0.75


def _parse_tap_weights(text):
    try:
        weights = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"Krea2 Conditioning Rebalance: per_layer_weights must be numbers, got {text!r}.")
    if len(weights) != KREA2_N_TAPS:
        raise ValueError(
            f"Krea2 Conditioning Rebalance: per_layer_weights needs exactly {KREA2_N_TAPS} values, "
            f"one per Qwen3-VL tap; got {len(weights)}."
        )
    return weights


class Krea2ConditioningRebalance(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2ConditioningRebalance",
            display_name="Krea2 Conditioning Rebalance",
            category="KreaExtensions/conditioning",
            description=(
                "Scale each of the 12 Qwen3-VL layers in Krea2 conditioning separately, then "
                "by an overall multiplier. Based on Conditioning Krea2 Rebalance by nova452."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Float.Input("multiplier", default=4.0, min=-1e9, max=1e9, step=0.01),
                io.String.Input(
                    "per_layer_weights", default=REBALANCE_DEFAULT_WEIGHTS,
                    tooltip="12 comma-separated gains, one per tapped Qwen3-VL layer (2, 5, 8 ... 35).",
                ),
            ],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, conditioning, multiplier, per_layer_weights) -> io.NodeOutput:
        weights = _parse_tap_weights(per_layer_weights)
        out = []
        for tensor, keys in conditioning:
            if tensor.shape[-1] != KREA2_FEATURE_DIM:
                raise ValueError(
                    f"Krea2 Conditioning Rebalance expects Krea2 conditioning with {KREA2_FEATURE_DIM} "
                    f"features but got {tensor.shape[-1]}. Load the text encoder with CLIPLoader type 'krea2'."
                )
            gains = torch.tensor([w * multiplier for w in weights], device=tensor.device, dtype=tensor.dtype)
            scaled = tensor.unflatten(-1, (KREA2_N_TAPS, KREA2_TAP_DIM)) * gains.view(KREA2_N_TAPS, 1)
            out.append([scaled.flatten(-2), keys.copy()])
        return io.NodeOutput(out)


def _enhanced_txtfusion(forward, strength):
    gains = [(1.0 + strength * (g - 1.0)) * (1.0 + strength * (ENHANCER_GLOBAL_MULTIPLIER - 1.0))
             for g in ENHANCER_PROFILE]

    def enhanced_forward(x, mask=None, transformer_options={}):
        reference = forward(x, mask=mask, transformer_options=transformer_options)
        g = torch.tensor(gains, device=x.device, dtype=x.dtype)
        scaled = (x.unflatten(-1, (-1, ENHANCER_CHUNK_DIM)).flatten(-3, -2) * g.view(-1, 1)).reshape(x.shape)
        candidate = forward(scaled, mask=mask, transformer_options=transformer_options)

        # Keep each token's change at most ENHANCER_TOKEN_REL_CAP of its original magnitude.
        ref = reference.float()
        delta = candidate.float() - ref
        base_rms = ref.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        delta_rms = delta.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        token_scale = (ENHANCER_TOKEN_REL_CAP * base_rms / delta_rms).clamp(max=1.0)
        return ref.addcmul(delta, token_scale).to(candidate.dtype)
    return enhanced_forward


def _scaled_txtmlp(forward, scale):
    def scaled_forward(x):
        return forward(x) * scale
    return scaled_forward


class Krea2TEnhancerAdvanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2TEnhancerAdvanced",
            display_name="Krea2T Enhancer Advanced",
            category="KreaExtensions/conditioning",
            description=(
                "Prompt-adherence enhancer for Krea2 by capitan01R: reweights the text-fusion "
                "input and blends the result back with a per-token cap, plus a text_scale on "
                "the fused text tokens. Runs text fusion twice per model call."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=2.0, step=0.05,
                    tooltip="Blends the enhancement from neutral (0) to full (1) and beyond (2).",
                ),
                io.Float.Input(
                    "text_scale", default=1.0, min=0.25, max=4.0, step=0.05,
                    tooltip=(
                        "Multiplies the fused text tokens after txtmlp, before they enter the "
                        "shared blocks. 1 is neutral; 1.5 to 2 is a suggested starting range."
                    ),
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, strength, text_scale) -> io.NodeOutput:
        if strength == 0.0 and text_scale == 1.0:
            return io.NodeOutput(model)
        m = model.clone()
        if strength != 0.0:
            key = "diffusion_model.txtfusion.forward"
            m.add_object_patch(key, _enhanced_txtfusion(m.get_model_object(key), strength))
        if text_scale != 1.0:
            key = "diffusion_model.txtmlp.forward"
            m.add_object_patch(key, _scaled_txtmlp(m.get_model_object(key), text_scale))
        return io.NodeOutput(m)
