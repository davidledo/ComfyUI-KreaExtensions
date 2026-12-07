# KreaExtensions

ComfyUI nodes for Krea 2: per-block model and LoRA control, prompt weighting, conditioning
rebalance, a prompt-adherence enhancer, and image-reference conditioning through the Qwen3-VL
text encoder.

All nodes are Krea 2 specific (28 single-stream blocks, 12-layer Qwen3-VL conditioning). They do
not apply to FLUX.1 Krea [dev].

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/davidledo/ComfyUI-KreaExtensions.git
```

Restart ComfyUI. No extra Python packages are needed.

## Nodes

### Blocks (`KreaExtensions/blocks`)

**Krea2 Block Weights** - 28 sliders, one per block, default 1.0, with All→0 / All→1 buttons.
Outputs `SELECTEDDITBLOCKS`, so it also feeds KJNodes' DiTBlockLoraLoader.

**Krea2 Block Toggle** - the same output as on/off switches: on is 1, off is 0.

**Krea2 Apply Block Weights** - scales each block's own contribution, `x + w·(block(x) − x)`.
1 is unchanged, 0 skips the block, above 1 amplifies it. Block Toggle into this node skips blocks.

**Krea2 Block LoRA Loader** - loads a LoRA with a per-block multiplier from Block Weights or Block
Toggle: 1 is a normal load, 0 removes that block's LoRA, 0.5 halves it. Block scaling applies to
LoRA and LoHa files; other formats load at full strength (a 0 still removes the block).

`start` and `end` limit the model LoRA to part of the sampling run. They count steps, not noise
levels: with 16 steps, `start` 0.25 and `end` 0.75 run the LoRA on steps 4-11. The positive and
negative passes of a step count as one step. At 0 and 1 the LoRA is merged into the weights as
usual; any other range runs it alongside the weights (ComfyUI's bypass LoRA mode) so it can switch
per step, which costs a little extra compute per step. The CLIP side always applies in full.

**Krea2 LoRA Block Inspector** - reports how many layers of each block a LoRA changes and how large
the change is, to help pick Block Weights values. It only reads the file.

### Conditioning (`KreaExtensions/conditioning`)

**Krea2 Conditioning Rebalance** - scales each of the 12 tapped Qwen3-VL layers separately, then
by `multiplier`. `per_layer_weights` takes exactly 12 numbers. Based on nova452's Conditioning
Krea2 Rebalance.

**Krea2T Enhancer Advanced** - capitan01R's prompt-adherence enhancer. Place it between the model
loader and the sampler. `strength` blends the enhancement in (0 neutral, 1 full); `text_scale`
multiplies the fused text tokens (try 1.5-2). Text fusion runs twice per model call.

**Krea2 Prompt Weight+** - `(phrase:weight)` weighting for Krea 2, where ComfyUI's normal syntax
does nothing. Connect its `model` output to the sampler and its `conditioning` output to positive.

- `(word:-1)` subtracts a concept, `(word:0)` mutes it, values below 1 fade it (attention value scaling).
- `(word:1.5)` emphasises it: image tokens attend more strongly to the phrase.
- Only the positive prompt is weighted, so it works at any CFG with any negative prompt.
- Emphasis pads the attention head size from 128 to 136 to stay on the optimized attention
  backend. If an int8 backend such as SageAttention gives worse results with emphasis, compare
  against PyTorch attention.

Based on kijai's Krea2 Prompt Weight, with capitan01R's attention-bias method for emphasis.

### Image reference (`KreaExtensions/reference`)

**Krea Image Ref (Encode)** - encodes one reference image through Qwen3-VL. `mode` picks the
template, `abstraction` blurs the token grid, `text_weight` captions the image and adds the caption
as text, `resolution` sets the token budget (one token per 32×32 pixels). `strength` multiplies the
image tokens, but Krea 2 normalises token magnitude, so its effect is strong at low values and
flat at high ones. Chain several through `conditioning`; the `clip` output passes the text encoder
on to the next one.

**Krea Image Ref (Layer Args)** - one reference with its own amplitude (a monotone fade from a
neutral grey reference), abstraction (a per-reference token scramble), and resolution.

**Krea Image Ref (Layers)** - encodes up to 8 Layer Args into one sequence as Picture 1,
Picture 2 and so on, with an optional prompt inside the sequence.

## Example workflows

In `example_workflows/` (also listed under this pack in ComfyUI's template browser):

From simplest to most complete:

- `01_Krea2_Prompt_Weight_Rebalance` - `(phrase:weight)` prompts with Prompt Weight+ and
  Conditioning Rebalance.
- `02_Krea2_ImageRef_Encode_2refs` - two references through chained Krea Image Ref (Encode).
- `03_Krea2_ImageRef_Layers_2refs` - two references through Layer Args and Layers.
- `04_Krea2_Block_LoRAs` - block LoRAs, step ranges, the block inspector and Apply Block Weights.
- `05_Krea2_KreaExtensions_Core` - full pipeline with only KreaExtensions and core nodes.
- `06_Krea2_With_rgthree_RES4LYF_DetailDaemon` - the same with rgthree's Power Lora Loader,
  RES4LYF's ClownSampler and Detail Daemon's Lying Sigma Sampler.
- `07_Krea2_Full_Pipeline` - everything at once: five references through both reference paths,
  background removal, and an optional Raw → Turbo LoRA. Download links are in the workflow.

01-04 use 8 steps at CFG 1, the full pipelines (05-07) 12 steps at CFG 1.5 (Krea 2 Turbo). Images
are `example.png` and LoRA loaders start bypassed with no file selected: pick your own files, then
press Ctrl+B on the loaders.

## Notes

- Older packs this one grew from (ComfyUI-KreaLayers, ComfyUI_ImageRef_dl) can stay installed;
  every node ID here is different, so both load side by side.
- Krea2 Prompt Weight+ uses a different ID from KJNodes' Krea2 Prompt Weight, so both can be
  installed.

## Credits

- **nova452** - Conditioning Krea2 Rebalance
  ([ComfyUI-ConditioningKrea2Rebalance](https://github.com/nova452/ComfyUI-ConditioningKrea2Rebalance), Apache-2.0).
- **capitan01R** - Krea2T Enhancer Advanced and the padded-Q/K attention bias used by Prompt Weight+
  ([ComfyUI-Krea2T-Enhancer](https://github.com/capitan01R/ComfyUI-Krea2T-Enhancer), MIT).
- **kijai** - Krea2 Prompt Weight and the `SELECTEDDITBLOCKS` block-select format
  ([ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), GPL-3.0).
- **kaibioinfo** - the token downsampling behind Image Ref (Encode)'s abstraction and Image Ref
  (Layers)' scramble, from ReduxAdvanced
  ([ComfyUI_AdvancedRefluxControl](https://github.com/kaibioinfo/ComfyUI_AdvancedRefluxControl), MIT).
- **cubiq** - the neutral-reference idea behind Image Ref (Layer Args)' amplitude: a blank image's
  encoding as the zero point, as in
  [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus).
- **Ostris** - the "Picture N:" multi-reference layout from Krea 2 edit training, used by Image Ref (Layers).
- **rgthree** - the toggle drawing used by Block Toggle
  ([rgthree-comfy](https://github.com/rgthree/rgthree-comfy), MIT).

Full third-party license texts are in `THIRD_PARTY_LICENSES`.

## License

GPL-3.0. See `LICENSE`.
