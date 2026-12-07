# Based on Krea2 Prompt Weight by kijai, from ComfyUI-KJNodes
# (https://github.com/kijai/ComfyUI-KJNodes), GPL-3.0: phrase parsing, token matching
# and the weight formulas.
# The emphasis path follows the attention-weighted phrase encoder in ComfyUI-Krea2T-Enhancer
# by capitan01R (https://github.com/capitan01R/ComfyUI-Krea2T-Enhancer), MIT,
# Copyright (c) 2026 capitan01R: the key bias rides on padded Q/K through ComfyUI's
# attention override so the optimized backend still runs, and only image queries get it.
# Modified: weights apply to the positive prompt only, value scaling uses attn1_patch.
# Full license texts are in LICENSE and THIRD_PARTY_LICENSES.

import logging
import re

import torch
from comfy_api.latest import io

_QWEN_IM_START, _QWEN_USER, _QWEN_NL, _QWEN_IM_END = 151644, 872, 198, 151645
WEIGHT_RE = re.compile(r"\(([^():]+):(-?\d*\.?\d+)\)")
HEAD_DIM_ALIGNMENT = 8


def _user_content_span(ids):
    """Token span of the user prompt, between '<|im_start|>user\\n' and the next '<|im_end|>'."""
    for i in range(len(ids) - 2):
        if ids[i] == _QWEN_IM_START and ids[i + 1] == _QWEN_USER and ids[i + 2] == _QWEN_NL:
            start = i + 3
            end = start
            while end < len(ids) and ids[end] != _QWEN_IM_END:
                end += 1
            return start, end
    return None, None


def _token_ids(clip, text):
    tok = clip.tokenize(text)
    return [t[0] for t in next(iter(tok.values()))[0]]


def _find_subsequence(seq, sub, lo, hi):
    n = len(sub)
    return [i for i in range(lo, hi - n + 1) if n and seq[i:i + n] == sub]


def _positive_ranges(transformer_options, batch):
    """Batch rows that belong to the positive prompt, as (start, end) ranges."""
    cond_or_uncond = transformer_options["cond_or_uncond"]
    per = batch // len(cond_or_uncond)
    return [(i * per, (i + 1) * per) for i, c in enumerate(cond_or_uncond) if c == 0]


def _value_patch(value_weights):
    """Scale the VALUE of de-emphasised tokens: 0 mutes a phrase, negatives subtract it."""
    def patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
        txtlen = extra_options["img_slice"][0]
        ranges = _positive_ranges(extra_options, v.shape[0])
        if not ranges:
            return {}
        factors = [1.0] * txtlen
        for pos, factor in value_weights:
            if pos < txtlen:
                factors[pos] *= factor
        factors = torch.tensor(factors, device=v.device, dtype=v.dtype).view(1, 1, -1, 1)
        v = v.clone()
        for start, end in ranges:
            v[start:end, :, :txtlen] *= factors
        return {"v": v}
    return patch


def _bias_override(key_biases, previous_override):
    """Add a logit bias where image queries read emphasised text keys.

    The bias is carried as one extra Q/K dimension: image queries get 1 there and
    emphasised text keys get bias / scale, so with the original scale the score
    becomes ``original + bias``.  Padding the head dim to a multiple of eight keeps
    optimized backends usable.  Text queries run unpadded in a separate call, which
    is exact because attention is separable over query rows.
    """
    def call(func, *args, **kwargs):
        if previous_override is None:
            return func(*args, **kwargs)
        return previous_override(func, *args, **kwargs)

    def override(func, q, k, v, heads, *args, **kwargs):
        transformer_options = kwargs.get("transformer_options") or {}
        if "block_index" not in transformer_options or "img_slice" not in transformer_options:
            return call(func, q, k, v, heads, *args, **kwargs)
        txtlen = transformer_options["img_slice"][0]
        ranges = _positive_ranges(transformer_options, q.shape[0])
        biases = [0.0] * txtlen
        for pos, bias in key_biases:
            if pos < txtlen:
                biases[pos] += bias
        if not ranges or not any(biases):
            return call(func, q, k, v, heads, *args, **kwargs)

        text_out = call(func, q[:, :, :txtlen], k, v, heads, *args, **kwargs)

        dim = q.shape[-1]
        extra = (-(dim + 1)) % HEAD_DIM_ALIGNMENT + 1
        scale = kwargs.get("scale", dim ** -0.5)
        q_img = q[:, :, txtlen:]
        q_extra = q_img.new_zeros(*q_img.shape[:-1], extra)
        q_extra[..., 0] = 1.0
        k_extra = k.new_zeros(*k.shape[:-1], extra)
        bias_row = torch.tensor(biases, device=k.device, dtype=k.dtype) / scale
        for start, end in ranges:
            k_extra[start:end, :, :txtlen, 0] = bias_row
        image_kwargs = dict(kwargs, scale=scale)
        image_out = call(func, torch.cat((q_img, q_extra), dim=-1), torch.cat((k, k_extra), dim=-1),
                         torch.cat((v, v.new_zeros(*v.shape[:-1], extra)), dim=-1), heads, *args, **image_kwargs)

        if kwargs.get("skip_output_reshape", False):
            return torch.cat((text_out, image_out[..., :dim]), dim=-2)
        b, n = image_out.shape[:2]
        image_out = image_out.reshape(b, n, heads, dim + extra)[..., :dim].reshape(b, n, heads * dim)
        return torch.cat((text_out, image_out), dim=1)
    return override


class Krea2PromptWeightPlus(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2PromptWeightPlus",
            display_name="Krea2 Prompt Weight+",
            category="KreaExtensions/conditioning",
            description=(
                "Per-phrase prompt weighting for Krea2, where ComfyUI's normal (word:weight) does "
                "nothing. (word:-1) removes a concept, (word:0) mutes it, (word:1.5) emphasises it. "
                "Applies to the positive prompt only, so it works at any CFG. Based on kijai's "
                "Krea2 Prompt Weight, with capitan01R's attention-bias method for emphasis."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Model.Input("model"),
                io.String.Input(
                    "text", multiline=True, default="",
                    tooltip=(
                        "Prompt with per-phrase weights in parentheses, e.g. (red jacket:1.5). "
                        "Weights below 1 scale the phrase's attention values (0 mutes, negatives "
                        "subtract); weights above 1 raise how strongly the image attends to it."
                    ),
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=4.0, step=0.05,
                    tooltip=(
                        "Global multiplier on the weighting effect. It compounds over all 28 "
                        "blocks; lower it if results break up."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Conditioning.Output(display_name="conditioning"),
            ],
        )

    @classmethod
    def execute(cls, clip, model, text, strength) -> io.NodeOutput:
        terms = [(m.group(1).strip(), float(m.group(2))) for m in WEIGHT_RE.finditer(text)]
        clean = WEIGHT_RE.sub(lambda m: m.group(1), text)

        tok = clip.tokenize(clean)
        ids = [t[0] for t in next(iter(tok.values()))[0]]
        cond = clip.encode_from_tokens_scheduled(tok)
        cond_len = cond[0][0].shape[1]
        visible_start = len(ids) - cond_len  # conditioning == ids[visible_start:]
        start, end = _user_content_span(ids)
        if start is None:
            start, end = visible_start, len(ids)

        value_weights = []
        key_biases = []
        for phrase, w in terms:
            if w > 1.0:
                bias, factor = strength * (w - 1.0) * 2.0, 1.0
            else:
                bias, factor = 0.0, 1.0 + strength * (w - 1.0)
            if bias == 0.0 and factor == 1.0:
                continue
            positions = []
            for variant in (" " + phrase, phrase):  # words usually carry a leading-space token in context
                sub = _token_ids(clip, variant)
                ps, pe = _user_content_span(sub)
                if ps is None:
                    continue
                sub = sub[ps:pe]
                matches = _find_subsequence(ids, sub, start, end)
                if matches:
                    positions = [mi + off - visible_start for mi in matches for off in range(len(sub))]
                    break
            if not positions:
                logging.warning("Krea2 Prompt Weight+: phrase '%s' not found in prompt; skipped.", phrase)
                continue
            for pos in positions:
                if 0 <= pos < cond_len:
                    if bias != 0.0:
                        key_biases.append((pos, bias))
                    else:
                        value_weights.append((pos, factor))

        if not value_weights and not key_biases:
            return io.NodeOutput(model, cond)

        m = model.clone()
        if value_weights:
            m.set_model_attn1_patch(_value_patch(value_weights))
        if key_biases:
            transformer_options = m.model_options["transformer_options"]
            transformer_options["optimized_attention_override"] = _bias_override(
                key_biases, transformer_options.get("optimized_attention_override"))
        return io.NodeOutput(m, cond)
