import logging
import math
import re

import comfy.lora
import comfy.lora_convert
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter
import folder_paths
from comfy_api.latest import io, ui

from .blocks import NUM_KREA_BLOCKS, SelectedDitBlocks, block_ratios

# ".blocks.<i>." avoids matching txtfusion's layerwise_blocks/refiner_blocks.
MODEL_BLOCK_RE = re.compile(r"\.blocks\.(\d+)\.")
STEP_RANGE_KEY = "kreaext_lora_step_range"


def _load_lora(model, clip, lora_name):
    lora = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    if clip is not None:
        key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)
    return comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), key_map)


def _block_index(key):
    m = MODEL_BLOCK_RE.search(key[0] if isinstance(key, tuple) else key)
    return int(m.group(1)) if m else None


def _apply_block_ratios(loaded, ratios):
    """Scale each block's LoRA by its ratio. 0 removes the block's keys whatever their format."""
    unscaled = set()
    for key in list(loaded):
        ratio = ratios.get(_block_index(key))
        if ratio is None or ratio == 1.0:
            continue
        if ratio == 0.0:
            del loaded[key]
            continue
        adapter = loaded[key]
        if isinstance(adapter, (comfy.weight_adapter.LoRAAdapter, comfy.weight_adapter.LoHaAdapter)):
            # weights[1] is the down/w1b matrix whose first dim is the rank, weights[2] the alpha.
            w = list(adapter.weights)
            w[2] = (w[2] if w[2] is not None else w[1].shape[0]) * ratio
            adapter.weights = tuple(w)
        else:
            unscaled.add(type(adapter).__name__)
    if unscaled:
        logging.warning("Krea2 Block LoRA Loader: block weights only scale LoRA and LoHa; %s applied at full strength.",
                        ", ".join(sorted(unscaled)))


def _step_range_wrapper(adapters, strength, start, end):
    def wrapper(executor, *args, **kwargs):
        transformer_options = args[5]
        schedule = transformer_options["sample_sigmas"].tolist()
        sigma = transformer_options["sigmas"].flatten()[0].item()
        steps = len(schedule) - 1
        step = min(range(steps), key=lambda i: abs(schedule[i] - sigma))
        multiplier = strength if start <= step / steps < end else 0.0
        for adapter in adapters:
            adapter.multiplier = multiplier
        return executor(*args, **kwargs)
    return wrapper


def _patch_step_range(model, loaded, strength, start, end):
    """Apply the model side in bypass mode so the LoRA can switch per step."""
    m = model.clone()
    model_keys = set(m.model.state_dict().keys())
    manager = comfy.weight_adapter.BypassInjectionManager()
    adapters = []
    merged = {}
    for key, patch in loaded.items():
        if isinstance(key, str) and key in model_keys and isinstance(patch, comfy.weight_adapter.WeightAdapterBase):
            manager.add_adapter(key, patch, strength=strength)
            adapters.append(patch)
        else:
            merged[key] = patch
    if merged:
        m.add_patches(merged, strength)
    if adapters:
        injections = manager.create_injections(m.model)
        m.set_injections(STEP_RANGE_KEY, (m.get_injections(STEP_RANGE_KEY) or []) + injections)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, STEP_RANGE_KEY,
                               _step_range_wrapper(adapters, strength, start, end))
    return m


class Krea2BlockLoraLoader(io.ComfyNode):
    """Load a LoRA onto Krea 2 with a per-block strength multiplier and an optional step range.

    Unlike KJNodes' DiTBlockLoraLoader (which overwrites each block's LoRA alpha, so a value
    of 1.0 is not full strength), the block value here multiplies the block's existing LoRA
    scale: 1.0 leaves a block identical to a normal LoRA load, 0.0 removes it, 0.5 halves it,
    negatives invert. Blocks with no entry (and every non-block key) are applied at full strength.
    """

    @classmethod
    def define_schema(cls):
        strength = dict(default=1.0, min=-100.0, max=100.0, step=0.01)
        return io.Schema(
            node_id="Krea2BlockLoraLoader",
            display_name="Krea2 Block LoRA Loader",
            category="KreaExtensions/blocks",
            description=(
                "Load a LoRA with per-block strength from Krea2 Block Weights or Block Toggle. "
                "A block value multiplies that block's LoRA: 1 is a normal load, 0 removes it. "
                "start and end limit the model LoRA to part of the sampling steps."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                io.Float.Input("strength_model", **strength),
                io.Float.Input(
                    "start", default=0.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Fraction of the sampling steps at which the model LoRA turns on. "
                        "Counts steps, not noise levels: with 16 steps, 0.25 is step 4."
                    ),
                ),
                io.Float.Input(
                    "end", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Fraction of the sampling steps at which the model LoRA turns off again. "
                        "With start 0 and end 1 the LoRA is merged into the weights as usual; any "
                        "other range runs it alongside the weights so it can switch per step."
                    ),
                ),
                io.Clip.Input("clip", optional=True),
                io.Float.Input("strength_clip", optional=True, **strength),
                SelectedDitBlocks.Input("blocks", optional=True),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.Clip.Output(display_name="clip"),
            ],
        )

    @classmethod
    def execute(cls, model, lora_name, strength_model, start, end, clip=None, strength_clip=1.0,
                blocks=None) -> io.NodeOutput:
        loaded = _load_lora(model, clip, lora_name)
        if blocks:
            _apply_block_ratios(loaded, block_ratios(blocks))

        if start <= 0.0 and end >= 1.0:
            model_out = model.clone()
            model_out.add_patches(loaded, strength_model)
        else:
            model_out = _patch_step_range(model, loaded, strength_model, start, end)

        clip_out = None
        if clip is not None:
            clip_out = clip.clone()
            clip_out.add_patches(loaded, strength_clip)
        return io.NodeOutput(model_out, clip_out)


def _lora_delta_norm_sq(adapter):
    """Squared Frobenius norm of a plain LoRA's weight delta, via rank-sized Gram matrices."""
    if not isinstance(adapter, comfy.weight_adapter.LoRAAdapter) or adapter.weights[3] is not None:
        return None
    up, down, alpha = adapter.weights[0].float().flatten(1), adapter.weights[1].float().flatten(1), adapter.weights[2]
    scale = alpha / down.shape[0] if alpha is not None else 1.0
    return float(((up.T @ up) * (down @ down.T)).sum()) * scale * scale


class Krea2LoraBlockInspector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2LoraBlockInspector",
            display_name="Krea2 LoRA Block Inspector",
            category="KreaExtensions/blocks",
            description=(
                "Report which of Krea 2's 28 blocks a LoRA changes and how strongly, to pick "
                "values for Krea2 Block Weights. Reads the file only; the model is unchanged."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
            ],
            outputs=[io.String.Output(display_name="report")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, model, lora_name) -> io.NodeOutput:
        loaded = _load_lora(model, None, lora_name)
        counts = [0] * NUM_KREA_BLOCKS
        energy = [0.0] * NUM_KREA_BLOCKS
        elsewhere = 0
        unsized = 0
        for key, patch in loaded.items():
            i = _block_index(key)
            if i is None or not 0 <= i < NUM_KREA_BLOCKS:
                elsewhere += 1
                continue
            counts[i] += 1
            sq = _lora_delta_norm_sq(patch)
            if sq is None:
                unsized += 1
            else:
                energy[i] += sq

        norms = [math.sqrt(e) for e in energy]
        top = max(norms)
        lines = [
            f"{lora_name}: {len(loaded)} patched weights, {sum(counts)} in blocks, {elsewhere} elsewhere",
            "block  layers      change",
        ]
        for i in range(NUM_KREA_BLOCKS):
            bar = "#" * round(20 * norms[i] / top) if top > 0.0 else ""
            lines.append(f"  {i:02d}    {counts[i]:4d}  {norms[i]:10.4f}  {bar}")
        if unsized:
            lines.append(f"{unsized} block weights use a format other than plain LoRA and are counted but not sized.")
        report = "\n".join(lines)
        return io.NodeOutput(report, ui=ui.PreviewText(report))
