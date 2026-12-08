"""VLoop: adaptive looped latent reasoning for video (arXiv 2611.40542)."""
from .model import VLoopModel
from .pipeline import VLoopPipeline

__all__ = ["VLoopModel", "VLoopPipeline"]
__version__ = "0.1.0"
