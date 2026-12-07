"""KreaExtensions – block, LoRA, conditioning and image-reference nodes for Krea 2."""

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .blocks import Krea2ApplyBlockWeights, Krea2BlockToggle, Krea2BlockWeights
from .conditioning import Krea2ConditioningRebalance, Krea2TEnhancerAdvanced
from .imageref_encode import Krea2ImageRefEncode
from .imageref_layers import Krea2ImageRefLayerArgs, Krea2ImageRefLayers
from .lora import Krea2BlockLoraLoader, Krea2LoraBlockInspector
from .prompt_weight import Krea2PromptWeightPlus

WEB_DIRECTORY = "./web"


class KreaExtensions(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            Krea2BlockWeights, Krea2BlockToggle, Krea2ApplyBlockWeights,
            Krea2BlockLoraLoader, Krea2LoraBlockInspector,
            Krea2ConditioningRebalance, Krea2TEnhancerAdvanced, Krea2PromptWeightPlus,
            Krea2ImageRefEncode, Krea2ImageRefLayerArgs, Krea2ImageRefLayers,
        ]


async def comfy_entrypoint() -> KreaExtensions:
    return KreaExtensions()
