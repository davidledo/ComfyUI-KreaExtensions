"""Krea2 reference conditioning: monotone amplitude plus a per-reference scramble.

Layer Args carries everything that can meaningfully differ per reference; Layers
encodes them all into one sequence, which is the layout the encoder was trained on
("Picture 1:", "Picture 2:", ... as in Ostris' Krea 2 edit training).

The scramble generalises the token downsampling from ReduxAdvanced in
ComfyUI_AdvancedRefluxControl by kaibioinfo
(https://github.com/kaibioinfo/ComfyUI_AdvancedRefluxControl), MIT, Copyright (c)
2024 kaibioinfo.  It does not pool the picture.  It forces a reference's span onto a
``ceil(sqrt(seq))`` square and area-averages that, so tokens that are not spatial
neighbours get mixed together.  Correct grid pooling gives a coherent picture at
lower resolution, which stays literal; this instead keeps the local feature mix
while dissolving the arrangement.

Abstraction is normalised, with 0 off and 1 as far as the scramble stays useful,
both ends derived from the span.  The range is interpolated in pooled-side rather
than token space: pooling by a factor k averages k-squared tokens into each output,
so k is what governs how much mixing happens, and measurements across 256, 512 and
1024 put the point where the reference stops surviving at a consistent k of about
2 -- half the source side.
"""

import math

import torch
import torch.nn.functional as F
from comfy_api.latest import io

from .krea2 import (
    DESCRIPTIVE_TEMPLATE,
    blend_toward_null,
    clip_outlier_tokens,
    encode_null_references,
    encode_references,
    merge_conditioning,
)

Krea2ImageRefLayer = io.Custom("KREA2_IMAGEREF_LAYER")

MAX_REFERENCES = 8

# Above roughly 384px Qwen3-VL parks attention-sink activations worth ~100x the
# typical token on the middle-layer taps. Capping them is a correctness fix
# rather than a creative choice, so it is not exposed.
OUTLIER_LIMIT = 4.0

# How far the pooled grid may depart from square. Mild rectangles pool almost the
# same shape as a square and roughly double how many token counts are reachable;
# degenerate ones such as 1x7 average whole strips of the sequence together and
# behave quite differently.
NEAR_SQUARE_SKEW = 2

# Default floor, as a fraction of the source square's side. Overridable per image
# via min_tokens, since images with more spatial redundancy tolerate more mixing.
DEFAULT_FLOOR_SIDE = 0.5


def _square_side(seq):
    """Side of the smallest square that holds *seq* tokens."""
    side = math.isqrt(seq)
    return side if side * side == seq else side + 1


def _pool_shape(side, target, ceiling):
    """Near-square (rows, cols) inside a *side* x *side* grid whose product is
    closest to *target* without exceeding *ceiling*. Ties go to the squarer shape."""
    best = None
    best_key = None
    for rows in range(1, side + 1):
        for cols in range(rows, min(rows + NEAR_SQUARE_SKEW, side) + 1):
            product = rows * cols
            if product > ceiling:
                continue
            key = (abs(product - target), cols - rows)
            if best_key is None or key < best_key:
                best, best_key = (rows, cols), key
    return best


def _abstraction_shape(seq, amount, min_tokens):
    """Map *amount* in (0, 1] onto a pooled grid shape.

    The ceiling is the largest near-square that fits without inflating the
    sequence -- targets above it would hand back the zero padding as real tokens.
    """
    side = _square_side(seq)
    ceiling = _pool_shape(side, seq, seq)
    top = ceiling[0] * ceiling[1]
    floor = min_tokens if min_tokens > 0 else round((side * DEFAULT_FLOOR_SIDE) ** 2)
    floor = min(max(1, floor), top)

    # Interpolate the side, not the count, so equal steps are equal mixing.
    target_side = math.sqrt(top) + (math.sqrt(floor) - math.sqrt(top)) * amount
    return _pool_shape(side, max(1, round(target_side ** 2)), top)


def _scramble_pool(tensor, rows, cols):
    """Pad the span out to a square, reshape, and area-pool to (rows, cols)."""
    batch, seq, hidden = tensor.shape
    side = _square_side(seq)
    if side * side != seq:
        tensor = F.pad(tensor, (0, 0, 0, side * side - seq))
    grid = tensor.reshape(batch, side, side, hidden).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(rows, cols), mode="area")
    return grid.permute(0, 2, 3, 1).reshape(batch, rows * cols, hidden)


class Krea2ImageRefLayerArgs(io.ComfyNode):
    """One reference image plus the settings that vary per reference."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2ImageRefLayerArgs",
            display_name="Krea Image Ref (Layer Args)",
            category="KreaExtensions/reference",
            description=(
                "Bundle a reference image with its own amplitude, abstraction and "
                "resolution, for Krea Image Ref (Layers). Several of these feed one "
                "joint encode, so the references share a sequence rather than "
                "competing as separate ones."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Float.Input(
                    "amplitude",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip=(
                        "How far to move from neutral grey toward this reference. "
                        "Changes token direction rather than magnitude, which is what "
                        "survives Krea2's per-token norm, so it is monotone and it "
                        "reweights this reference without changing its token count. "
                        "0 is neutral, 1 is the reference as encoded."
                    ),
                ),
                io.Float.Input(
                    "abstraction",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip=(
                        "How far to scramble this reference's own tokens, normalised. "
                        "0 is off, just above 0 is the gentlest pool that does not "
                        "inflate the span, and 1 is as far as the reference survives. "
                        "Both ends come from the span, so the slider covers the same "
                        "range at any resolution. Scrambling also cuts the token count, "
                        "which costs this reference some share of attention -- raise its "
                        "resolution to compensate."
                    ),
                ),
                io.Int.Input(
                    "min_tokens",
                    default=0,
                    min=0,
                    max=2048,
                    step=1,
                    tooltip=(
                        "Token count that abstraction 1.0 maps to. 0 derives it from the "
                        "span, at half the square side, which measured about right across "
                        "256, 512 and 1024. Raise it for images that fall apart early, "
                        "lower it for ones that tolerate more mixing. Calibration rather "
                        "than a control to sweep."
                    ),
                ),
                io.Int.Input(
                    "resolution",
                    default=256,
                    min=64,
                    max=1280,
                    step=32,
                    tooltip=(
                        "Longest side before tokenizing, at one vision token per 32x32 "
                        "pixels: 256 gives about 40 tokens, 512 about 160. Token count "
                        "is share of attention, so giving references different "
                        "resolutions weights them unequally. Keep them equal for a "
                        "balanced blend and use amplitude to bias instead."
                    ),
                ),
                io.Boolean.Input(
                    "enabled",
                    default=True,
                    tooltip=(
                        "Off drops this reference from the Layers encode entirely, as if "
                        "it were not connected, so the remaining references renumber."
                    ),
                ),
            ],
            outputs=[
                Krea2ImageRefLayer.Output(display_name="layer"),
            ],
        )

    @classmethod
    def execute(cls, image, amplitude, abstraction, min_tokens, resolution, enabled) -> io.NodeOutput:
        return io.NodeOutput({
            "enabled": enabled,
            "image": image,
            "amplitude": amplitude,
            "abstraction": abstraction,
            "min_tokens": min_tokens,
            "resolution": resolution,
        })


class Krea2ImageRefLayers(io.ComfyNode):
    """Joint encode of several Layer Args with per-reference amplitude and scramble."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2ImageRefLayers",
            display_name="Krea Image Ref (Layers)",
            category="KreaExtensions/reference",
            description=(
                "Krea2 reference conditioning. Layer Args nodes carry each reference's "
                "own amplitude, abstraction and resolution; this node encodes them all "
                "into one sequence as Picture 1, Picture 2 and so on, which is the "
                "layout the encoder was trained on, then scrambles each reference's "
                "tokens by its own amount."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Autogrow.Input(
                    "layers",
                    template=io.Autogrow.TemplatePrefix(
                        Krea2ImageRefLayer.Input("layer"),
                        prefix="layer_",
                        min=1,
                        max=MAX_REFERENCES,
                    ),
                    tooltip=(
                        "References from Layer Args nodes, encoded into one sequence "
                        "rather than chained. Chaining separate encoders gives each "
                        "reference its own chat scaffolding and leaves them competing on "
                        "token count, so whichever emits more takes over instead of "
                        "blending."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Text encoded inside the reference sequence, after the Picture "
                        "markers, which is how Krea2 edit prompts are built. Because the "
                        "encoder is causal these tokens attend to the references, so the "
                        "prompt is read in light of the images. Leave empty to rely on "
                        "the conditioning input alone."
                    ),
                ),
                io.Conditioning.Input(
                    "conditioning", optional=True,
                    tooltip=(
                        "Text encoded elsewhere, kept in front of the references. Always "
                        "honoured, and independent of the prompt input -- fill both and "
                        "you get upstream text plus a prompt that sees the references, "
                        "at the cost of a second assistant turn in the sequence."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip, layers, prompt, conditioning=None) -> io.NodeOutput:
        layers = layers or {}
        stack = [layers[name] for name in sorted(layers, key=lambda n: int(n.rsplit("_", 1)[-1]))
                 if layers[name] is not None and layers[name]["enabled"]]
        if not stack:
            raise ValueError("Krea Image Ref (Layers): connect at least one enabled Layer Args node.")

        images = [layer["image"] for layer in stack]
        amplitudes = [layer["amplitude"] for layer in stack]
        resolutions = [layer["resolution"] for layer in stack]
        abstractions = [layer["abstraction"] for layer in stack]
        floors = [layer["min_tokens"] for layer in stack]

        tensor, keys, spans, grids = encode_references(
            clip, images, DESCRIPTIVE_TEMPLATE, resolutions, prompt=(prompt or "").strip())

        out = tensor.clone()
        for start, end in spans:
            clip_outlier_tokens(out, start, end, OUTLIER_LIMIT)

        # Amplitude before abstraction: it needs each span at its original grid, and
        # scrambling changes the span's length.
        if any(a != 1.0 for a in amplitudes):
            nulls = encode_null_references(clip, DESCRIPTIVE_TEMPLATE, grids)
            for (start, end), null, amplitude in zip(spans, nulls, amplitudes):
                if amplitude == 1.0:
                    continue
                clip_outlier_tokens(null, 0, null.shape[1], OUTLIER_LIMIT)
                blend_toward_null(out, null, start, end, amplitude)

        # Scramble each span on its own, keeping the markers between them and the
        # prompt tail intact, so every reference carries its own abstraction.
        if any(a > 0.0 for a in abstractions):
            pieces = []
            cursor = 0
            for i, (start, end) in enumerate(spans):
                pieces.append(out[:, cursor:start, :])
                span = out[:, start:end, :]
                if abstractions[i] > 0.0:
                    rows, cols = _abstraction_shape(end - start, abstractions[i], floors[i])
                    if rows * cols != end - start:
                        span = _scramble_pool(span, rows, cols)
                pieces.append(span)
                cursor = end
            pieces.append(out[:, cursor:, :])
            out = torch.cat(pieces, dim=1)

        return io.NodeOutput(merge_conditioning(out, keys, conditioning))
