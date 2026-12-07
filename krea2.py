"""Shared Krea2 reference-encoding primitives.

Krea2 conditions on hidden states tapped from 12 layers of Qwen3-VL-4B,
flattened into the feature dim as (B, seq, 12*2560), and feeds them to the
DiT's txtfusion adapter alongside the text prompt.  A reference image is
therefore not an IPAdapter-style embedding; it is the encoder's reading of
the scene, occupying the same channel as the prompt.

Two consequences drive everything here.  ``txtmlp`` opens with a per-token
RMSNorm, so scaling conditioning tokens is erased before the DiT sees them
and magnitude is not a usable control.  And ``txtpos`` is all zeros, so
context tokens carry no positional encoding and their count is free to
change -- which makes token count the control that actually works.
"""

import math

import torch
import comfy.utils
from comfy.text_encoders.krea2 import KREA2_TAP_LAYERS, KREA2_TEMPLATE

KREA2_TAP_DIM = 2560
KREA2_N_TAPS = len(KREA2_TAP_LAYERS)
KREA2_FEATURE_DIM = KREA2_N_TAPS * KREA2_TAP_DIM

# Qwen3-VL emits one merged vision token per 32x32 pixels.
QWEN3VL_PATCH = 16
QWEN3VL_MERGE = 2
QWEN3VL_FACTOR = QWEN3VL_PATCH * QWEN3VL_MERGE
QWEN3VL_MIN_PIXELS = 3136
QWEN3VL_MAX_PIXELS = 12845056

IMAGE_MARKER_PREFIX = "Picture 1: "
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_MARKER = IMAGE_MARKER_PREFIX + VISION_BLOCK

# The template Krea2 was trained with: a literal description of the scene.
DESCRIPTIVE_TEMPLATE = KREA2_TEMPLATE

STYLE_TEMPLATE = (
    "<|im_start|>system\n"
    "Ignoring the subjects of the image, describe the medium, style, and "
    "colors. Do not mention any of the subjects or what the image "
    "is.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

SYSTEM_TEMPLATE = (
    "<|im_start|>system\n{}<|im_end|>\n"
    "<|im_start|>user\n{{}}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Adjectives-only schema. The looser "do not name objects" phrasings leak nouns
# ("tracks", "glass roof"), which puts the subject straight back into the caption.
ABSTRACT_SYSTEM = (
    "You are a colour and composition analyst. Reply with exactly six lines and "
    "nothing else:\n"
    "COLOUR: <colour names and adjectives>\n"
    "VALUE: <adjectives>\n"
    "CONTRAST: <adjectives>\n"
    "FORM: <abstract shape adjectives such as arched, angular, radial, layered, "
    "converging>\n"
    "TEXTURE: <adjectives>\n"
    "LIGHT: <adjectives>\n"
    "Every line is a short comma-separated list of adjectives. You are forbidden "
    "from writing any noun that names an object, material, vehicle, building, "
    "place, or person."
)


def vision_token_count(height, width):
    """Merged vision tokens Qwen3-VL emits for an image of this size.

    Mirrors the resize math in comfy.text_encoders.qwen_vl.process_qwen2vl_images
    so the vision span can be located without re-running the preprocessor.
    """
    h_bar = round(height / QWEN3VL_FACTOR) * QWEN3VL_FACTOR
    w_bar = round(width / QWEN3VL_FACTOR) * QWEN3VL_FACTOR
    if h_bar * w_bar > QWEN3VL_MAX_PIXELS:
        beta = math.sqrt((height * width) / QWEN3VL_MAX_PIXELS)
        h_bar = max(QWEN3VL_FACTOR, math.floor(height / beta / QWEN3VL_FACTOR) * QWEN3VL_FACTOR)
        w_bar = max(QWEN3VL_FACTOR, math.floor(width / beta / QWEN3VL_FACTOR) * QWEN3VL_FACTOR)
    elif h_bar * w_bar < QWEN3VL_MIN_PIXELS:
        beta = math.sqrt(QWEN3VL_MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / QWEN3VL_FACTOR) * QWEN3VL_FACTOR
        w_bar = math.ceil(width * beta / QWEN3VL_FACTOR) * QWEN3VL_FACTOR
    return (h_bar // QWEN3VL_FACTOR) * (w_bar // QWEN3VL_FACTOR)


def scale_reference(image, longest_side):
    """Fit the reference to *longest_side*, snapped to the 32px token grid."""
    samples = image.movedim(-1, 1)
    h, w = samples.shape[2], samples.shape[3]
    scale = longest_side / max(h, w)
    nh = max(QWEN3VL_FACTOR, round(h * scale / QWEN3VL_FACTOR) * QWEN3VL_FACTOR)
    nw = max(QWEN3VL_FACTOR, round(w * scale / QWEN3VL_FACTOR) * QWEN3VL_FACTOR)
    if nh == h and nw == w:
        return image
    return comfy.utils.common_upscale(samples, nw, nh, "area", "disabled").movedim(1, -1)


def build_template(system):
    """Wrap a system message in Krea2's chat scaffolding.

    Braces in the system text are escaped so the remaining ``{}`` is the one the
    tokenizer substitutes the user prompt into.  The system block also has to be
    present: with no template the tokenizer falls back to Qwen3-VL's image
    template, which puts the vision block ahead of the substitution slot and
    leaves Krea2's prefix stripping pointing into the middle of the image tokens.
    """
    system = system.strip().replace("{", "{{").replace("}", "}}")
    if not system:
        raise ValueError("Krea Image Ref: the system template must not be empty.")
    return SYSTEM_TEMPLATE.format(system)


ABSTRACT_TEMPLATE = build_template(ABSTRACT_SYSTEM)


def _image_entry_indices(tokens):
    """Token-row positions of the image placeholders, and the row length.

    process_tokens drops each placeholder and splices that image's embeddings in
    at its index, so offsets between placeholders survive the expansion even
    though absolute positions do not.
    """
    row = next(iter(tokens.values()))[0]
    positions = [i for i, entry in enumerate(row)
                 if isinstance(entry[0], dict) and entry[0].get("type") == "image"]
    if not positions:
        raise ValueError("Krea Image Ref: the tokenizer did not bind any reference image.")
    return positions, len(row)


def encode_references(clip, images, template, resolutions, prompt=""):
    """Encode reference images into one sequence and locate each one's tokens.

    One sequence is what the encoder was trained on.  Encoding separately and
    concatenating the results instead gives the model a second set of chat
    scaffolding and a second assistant turn, and leaves the references competing
    on token count rather than blending.

    ``prompt`` is appended after the markers, matching how Krea2 edit prompts are
    built.  Leave it empty to encode references alone and merge with a prompt that
    was encoded elsewhere.

    Returns ``(tensor, keys, spans, grids)``, where ``spans`` holds a
    ``(start, end)`` per image and ``grids`` a ``(height, width)`` in token units.
    """
    refs = [scale_reference(image, res) for image, res in zip(images, resolutions)]
    counts = [vision_token_count(r.shape[1], r.shape[2]) for r in refs]
    grids = [(r.shape[1] // QWEN3VL_FACTOR, r.shape[2] // QWEN3VL_FACTOR) for r in refs]

    # One declaration, then a vision block per image -- the layout stock Qwen3-VL uses
    # for multiple images. Numbering them "Picture 1:", "Picture 2:" is the edit-model
    # convention and it tells the model they are distinct pictures, which makes it
    # render a collage instead of blending them.
    marker = IMAGE_MARKER_PREFIX + VISION_BLOCK * len(refs)
    tokens = clip.tokenize(marker + prompt, images=refs, llama_template=template)
    positions, row_len = _image_entry_indices(tokens)
    if len(positions) != len(refs):
        raise ValueError(
            f"Krea Image Ref: passed {len(refs)} reference images but the tokenizer bound "
            f"{len(positions)}."
        )

    cond = clip.encode_from_tokens_scheduled(tokens)
    tensor = cond[0][0]
    keys = cond[0][1].copy()

    if tensor.shape[-1] != KREA2_FEATURE_DIM:
        raise ValueError(
            f"Krea Image Ref expects Krea2 conditioning with "
            f"{KREA2_N_TAPS}x{KREA2_TAP_DIM}={KREA2_FEATURE_DIM} features but got "
            f"{tensor.shape[-1]}. Load the text encoder with CLIPLoader type 'krea2'."
        )

    # Walk back from the last span. Only offsets from the sequence end and gaps
    # between placeholders are needed, so the encoder's prefix strip -- which is a
    # token-row index applied to the expanded sequence -- never has to be redone.
    spans = [None] * len(refs)
    end = tensor.shape[1] - (row_len - 1 - positions[-1])
    for i in range(len(refs) - 1, -1, -1):
        spans[i] = (end - counts[i], end)
        if i > 0:
            end = spans[i][0] - (positions[i] - positions[i - 1] - 1)

    if spans[0][0] < 0:
        raise ValueError(
            f"Krea Image Ref: computed vision spans {spans} that do not fit the "
            f"{tensor.shape[1]}-token sequence. The encoder's image preprocessing "
            "has changed."
        )

    return tensor, keys, spans, grids


def clip_outlier_tokens(tensor, vision_start, vision_end, limit):
    """Cap vision tokens whose per-tap magnitude exceeds *limit* medians.

    Above roughly 384px Qwen3-VL parks massive attention-sink activations on a
    few vision tokens in the middle layers; they dominate every tap statistic
    while carrying no image content.  Returns the number of tap-tokens capped.
    """
    batch = tensor.shape[0]
    n_vision = vision_end - vision_start
    span = tensor[:, vision_start:vision_end, :].reshape(
        batch, n_vision, KREA2_N_TAPS, KREA2_TAP_DIM)
    rms = span.pow(2).mean(dim=-1, keepdim=True).sqrt()
    scale = (rms.median(dim=1, keepdim=True).values * limit
             / rms.clamp_min(1e-6)).clamp(max=1.0)
    tensor[:, vision_start:vision_end, :] = (span * scale).reshape(
        batch, n_vision, KREA2_FEATURE_DIM)
    return int((scale < 1.0).sum())


def encode_null_references(clip, template, grids):
    """Encode flat mid-grey frames on *grids*, returning one vision span each.

    Same template, same grids and same marker layout as the real encode, so the
    two are token-for-token comparable and can be interpolated between.  Each
    frame is built at its grid's exact pixel size, so the rescale is a no-op.
    """
    greys = [torch.full((1, h * QWEN3VL_FACTOR, w * QWEN3VL_FACTOR, 3), 0.5)
             for h, w in grids]
    resolutions = [max(h, w) * QWEN3VL_FACTOR for h, w in grids]
    tensor, _, spans, _ = encode_references(clip, greys, template, resolutions)
    return [tensor[:, start:end, :] for start, end in spans]


def blend_toward_null(tensor, null_span, vision_start, vision_end, strength):
    """Move the vision tokens along the path from a neutral reference to this one.

    Magnitude is not a usable control here -- txtmlp normalises every context token
    -- so strength has to change direction instead.  A flat-grey encode at the same
    grid gives a zero point with the same token count and statistics (the neutral-image
    idea cubiq's ComfyUI_IPAdapter_plus uses for its unconditional embeds), and a straight
    line between the two is monotone by construction.  Per-slice magnitude is
    restored afterwards so the midpoint does not sag toward zero, which would
    reintroduce a magnitude effect on top of the direction one.
    """
    batch = tensor.shape[0]
    n_vision = vision_end - vision_start
    span = tensor[:, vision_start:vision_end, :].reshape(
        batch, n_vision, KREA2_N_TAPS, KREA2_TAP_DIM)
    null = null_span.reshape(1, n_vision, KREA2_N_TAPS, KREA2_TAP_DIM).to(
        device=span.device, dtype=span.dtype)

    ref_rms = span.pow(2).mean(dim=-1, keepdim=True).sqrt()
    null_rms = null.pow(2).mean(dim=-1, keepdim=True).sqrt()
    blend = null + (span - null) * strength
    target = null_rms + (ref_rms - null_rms) * strength
    scale = target / blend.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

    tensor[:, vision_start:vision_end, :] = (blend * scale).reshape(
        batch, n_vision, KREA2_FEATURE_DIM)


def generate_caption(clip, tokens):
    """Have the VLM describe the reference under the active system template."""
    generated = clip.generate(
        tokens,
        do_sample=False,
        max_length=256,
        temperature=1.0,
        top_k=50,
        top_p=0.95,
        min_p=0.0,
        repetition_penalty=1.0,
        seed=0,
    )
    return clip.decode(generated)


def merge_conditioning(img_tensor, img_keys, conditioning):
    """Append the reference tokens to each upstream conditioning entry."""
    if conditioning is None:
        return [[img_tensor, img_keys]]
    merged = []
    for entry in conditioning:
        txt, keys = entry[0], entry[1].copy()
        for k, v in img_keys.items():
            if k not in keys:
                keys[k] = v
        merged.append([torch.cat((txt, img_tensor), dim=1), keys])
    return merged
