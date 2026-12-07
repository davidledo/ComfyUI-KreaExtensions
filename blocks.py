"""Per-block controls for Krea 2's 28 single-stream blocks.

Block Weights and Block Toggle emit kijai's ``SELECTEDDITBLOCKS`` format from
ComfyUI-KJNodes (https://github.com/kijai/ComfyUI-KJNodes, GPL-3.0): a dict of
``"blocks.<i>."`` -> float.  The same payload feeds Krea2 Block LoRA Loader,
Krea2 Apply Block Weights, and KJNodes' DiTBlockLoraLoader.
"""

import logging
import re

import torch
from comfy_api.latest import io

NUM_KREA_BLOCKS = 28
BLOCK_PATH = "diffusion_model.blocks"
BLOCK_KEY_RE = re.compile(r"^blocks\.(\d+)\.$")

SelectedDitBlocks = io.Custom("SELECTEDDITBLOCKS")


def parse_block_list(text):
    """Comma-separated block indices, e.g. '3, 7,12'."""
    out = set()
    for part in text.split(","):
        part = part.strip()
        if part:
            out.add(int(part))
    return out


def block_ratios(blocks):
    """Map a SELECTEDDITBLOCKS dict onto {block index: ratio}, skipping other key formats."""
    ratios = {}
    for key, value in (blocks or {}).items():
        m = BLOCK_KEY_RE.match(key)
        if m:
            ratios[int(m.group(1))] = float(value)
    return ratios


def _weighted_block(forward, weight):
    # Krea2 SingleStreamBlock is a pure residual (x = x + attn; x = x + mlp), so
    # interpolating between the input and the block's output scales its contribution.
    # Object patches replace the instance `forward`, so this is called unbound.
    def weighted_forward(x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
        if weight == 0.0:
            return x
        out = forward(x, vec, freqs, mask, timestep_zero_index=timestep_zero_index,
                      transformer_options=transformer_options)
        return torch.lerp(x, out, weight)
    return weighted_forward


class Krea2BlockWeights(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2BlockWeights",
            display_name="Krea2 Block Weights",
            category="KreaExtensions/blocks",
            description=(
                "Per-block weights for Krea 2's 28 blocks. 1 leaves a block unchanged, "
                "0 removes it, values in between scale it. Feeds Krea2 Block LoRA Loader "
                "(scales that block's LoRA) or Krea2 Apply Block Weights (scales the "
                "block itself). Output format from kijai's KJNodes."
            ),
            inputs=[
                io.Float.Input(f"block_{i:02d}", default=1.0, min=-2.0, max=2.0, step=0.05)
                for i in range(NUM_KREA_BLOCKS)
            ],
            outputs=[SelectedDitBlocks.Output(display_name="blocks")],
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        return io.NodeOutput({f"blocks.{i}.": kwargs[f"block_{i:02d}"] for i in range(NUM_KREA_BLOCKS)})


class Krea2BlockToggle(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2BlockToggle",
            display_name="Krea2 Block Toggle",
            category="KreaExtensions/blocks",
            description=(
                "Turn Krea 2 blocks on or off. On is 1, off is 0. Feeds Krea2 Block LoRA "
                "Loader (removes that block's LoRA) or Krea2 Apply Block Weights (skips "
                "the block). Output format from kijai's KJNodes."
            ),
            inputs=[
                io.String.Input(
                    "disabled_blocks", default="",
                    tooltip="Comma-separated indices of blocks to turn off, e.g. '3,7,12'.",
                ),
            ],
            outputs=[SelectedDitBlocks.Output(display_name="blocks")],
        )

    @classmethod
    def execute(cls, disabled_blocks) -> io.NodeOutput:
        disabled = parse_block_list(disabled_blocks)
        return io.NodeOutput({f"blocks.{i}.": (0.0 if i in disabled else 1.0) for i in range(NUM_KREA_BLOCKS)})


class Krea2ApplyBlockWeights(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2ApplyBlockWeights",
            display_name="Krea2 Apply Block Weights",
            category="KreaExtensions/blocks",
            description=(
                "Scale each Krea 2 block's own contribution: 1 is unchanged, 0 skips the "
                "block, above 1 amplifies it, negatives invert it."
            ),
            inputs=[
                io.Model.Input("model"),
                SelectedDitBlocks.Input("blocks"),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, blocks) -> io.NodeOutput:
        ratios = {i: w for i, w in block_ratios(blocks).items() if w != 1.0}
        if not ratios:
            return io.NodeOutput(model)

        num_blocks = len(model.get_model_object(BLOCK_PATH))
        m = model.clone()
        for i in sorted(ratios):
            if not 0 <= i < num_blocks:
                logging.warning("Krea2 Apply Block Weights: block %d out of range (0-%d), ignoring.", i, num_blocks - 1)
                continue
            key = f"{BLOCK_PATH}.{i}.forward"
            m.add_object_patch(key, _weighted_block(m.get_model_object(key), ratios[i]))
        return io.NodeOutput(m)
