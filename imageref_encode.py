import math

import torch
import torch.nn.functional as F
from comfy_api.latest import io, ui
from server import PromptServer

from .krea2 import (
    ABSTRACT_TEMPLATE,
    DESCRIPTIVE_TEMPLATE,
    IMAGE_MARKER,
    STYLE_TEMPLATE,
    generate_caption,
    merge_conditioning,
    scale_reference,
)

# Abstraction levels mapped to spatial downsampling factors.
# Based on empirical testing:
#   1.00 to 1.03 -> no visible effect
#   1.04 to 1.14 -> lowest
#   1.15 to 1.23 -> low
#   1.24 to 1.36 -> medium
#   1.37 to 1.52 -> high
ABSTRACTION_VALUES = {
    "none": 1.0,
    "lowest": 1.1,
    "low": 1.2,
    "medium": 1.32,
    "high": 1.45,
}

MODE_TEMPLATES = {
    "descriptive": DESCRIPTIVE_TEMPLATE,
    "style": STYLE_TEMPLATE,
    "abstract": ABSTRACT_TEMPLATE,
}


# Adapted from ReduxAdvanced in ComfyUI_AdvancedRefluxControl by kaibioinfo
# (https://github.com/kaibioinfo/ComfyUI_AdvancedRefluxControl), MIT, Copyright (c) 2024 kaibioinfo.
def _downsample_tokens(tensor, factor):
    """Spatially downsample a (B, seq, hidden) conditioning tensor.

    Assumes the token sequence forms a roughly square grid, reshapes to
    2-D, downsamples with area interpolation, and flattens back.
    """
    b, seq, h = tensor.shape
    m = int(math.sqrt(seq))
    if m * m != seq:
        m = int(math.ceil(math.sqrt(seq)))
        tensor = F.pad(tensor, (0, 0, 0, m * m - seq))
    new_m = max(round(m / factor), 1)
    grid = tensor.reshape(b, m, m, h).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new_m, new_m), mode="area")
    return grid.permute(0, 2, 3, 1).reshape(b, new_m * new_m, h)


class Krea2ImageRefEncode(io.ComfyNode):
    """Encodes a single reference image through the vision-token (CLIP) pathway.

    Chain multiple Encode nodes via the ``conditioning`` input to combine
    several reference images.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2ImageRefEncode",
            display_name="Krea Image Ref (Encode)",
            category="KreaExtensions/reference",
            description=(
                "Single-image reference encoder for Krea2. "
                "Chain multiple nodes via the conditioning input. "
                "text_weight generates a description of the image and "
                "injects it as pure text conditioning."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("image"),
                io.Combo.Input(
                    "mode",
                    options=["auto", "descriptive", "style", "abstract"],
                    default="auto",
                    tooltip=(
                        "Template fed to the VL encoder and text generation. "
                        "auto: use the CLIP's default. "
                        "descriptive: pure feature description. "
                        "style: medium, style, and colors only; ignore subjects. "
                        "abstract: a fixed six-line schema of adjectives only "
                        "(colour, value, contrast, form, texture, light) with object "
                        "nouns forbidden. It barely moves the vision tokens, so pair "
                        "it with text_weight."
                    ),
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=10.0,
                    step=0.05,
                    tooltip=(
                        "Magnitude multiply on the image tokens. Krea2 normalises token "
                        "magnitude per token, so this acts only through second-order "
                        "effects and is not monotone: small values swing the result hard, "
                        "large values change little. 0 drops the image tokens entirely "
                        "rather than fading them."
                    ),
                ),
                io.Float.Input(
                    "text_weight",
                    default=0.0,
                    min=0.0,
                    max=10.0,
                    step=0.05,
                    tooltip=(
                        "Generates a text description of the image using the "
                        "mode template, re-encodes it as pure text, and scales "
                        "it by this weight. 0 = off (no generation). "
                        "Use with style or abstract mode to inject colour, medium "
                        "and form as text without image content leaking through."
                    ),
                ),
                io.Combo.Input(
                    "abstraction",
                    options=list(ABSTRACTION_VALUES),
                    default="none",
                    tooltip=(
                        "How abstract the image reference is. "
                        "none: full detail (literal). "
                        "Higher levels blur spatial structure while "
                        "keeping colour/texture/style."
                    ),
                ),
                io.Int.Input(
                    "resolution",
                    default=0,
                    min=0,
                    max=1280,
                    step=32,
                    tooltip=(
                        "Longest side the image is scaled to before tokenizing; 0 uses "
                        "it as supplied. Qwen3-VL emits one vision token per 32x32 "
                        "pixels, so a 1024px reference becomes about 1000 tokens against "
                        "a 40-token prompt, and token count is share of attention. Set "
                        "this to match other reference nodes you are combining with, or "
                        "they will be buried."
                    ),
                ),
                io.Conditioning.Input(
                    "conditioning", optional=True,
                    tooltip="Chain from another Encode node or text conditioning.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(),
                io.Clip.Output(display_name="clip", tooltip="The input clip, for chaining the next Image Ref."),
                io.String.Output(
                    display_name="caption",
                    tooltip=(
                        "Description generated from the image with the mode template. "
                        "Empty when text_weight is 0, since generation is skipped."
                    ),
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, clip, image, mode, strength, text_weight, abstraction, resolution,
                conditioning=None) -> io.NodeOutput:
        if resolution > 0:
            image = scale_reference(image, resolution)

        template_kwargs = {}
        if mode in MODE_TEMPLATES:
            template_kwargs["llama_template"] = MODE_TEMPLATES[mode]
        tokens = clip.tokenize(IMAGE_MARKER, images=[image], **template_kwargs)
        cond = clip.encode_from_tokens_scheduled(tokens)
        vision_raw, vision_keys = cond[0][0], cond[0][1].copy()

        caption = ""
        parts = []
        cond_keys = {}

        if strength > 0.0:
            v = vision_raw
            factor = ABSTRACTION_VALUES[abstraction]
            if factor > 1.0:
                v = _downsample_tokens(v, factor)
            if strength != 1.0:
                v = v * strength
            parts.append(v)
            cond_keys = vision_keys

        if text_weight > 0.0:
            caption = generate_caption(clip, tokens)
            text_cond = clip.encode_from_tokens_scheduled(clip.tokenize(caption))
            parts.append(text_cond[0][0] * text_weight)
            if not cond_keys:
                cond_keys = text_cond[0][1].copy()
            else:
                for k, val in text_cond[0][1].items():
                    cond_keys.setdefault(k, val)

        if parts:
            tensor = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        else:
            tensor = vision_raw * 0.0
            cond_keys = vision_keys

        if cls.hidden.unique_id:
            PromptServer.instance.send_progress_text(caption, cls.hidden.unique_id)
        return io.NodeOutput(merge_conditioning(tensor, cond_keys, conditioning), clip, caption,
                             ui=ui.PreviewText(caption))
