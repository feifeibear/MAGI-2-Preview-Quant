"""MAGI-2-Preview-Quant: Offline Low-Precision Quantization & Checkpoint Packing (NVFP4 / FP8)."""

from magi2_quant.config import BUILTIN_RECIPES, ComponentPolicy, QuantRecipe, get_recipe
from magi2_quant.format import QUANT_FORMAT_VERSION

__version__ = "0.1.0"
__all__ = ["BUILTIN_RECIPES", "ComponentPolicy", "QuantRecipe", "QUANT_FORMAT_VERSION", "get_recipe", "__version__"]
