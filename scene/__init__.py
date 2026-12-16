"""Scene package.

``Scene`` and ``GaussianModel`` are loaded on first access, so importing a lightweight submodule
(e.g. ``scene.colmap_loader``) does not pull in the CUDA extensions (diff-gauss, tiny-cuda-nn).
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gaussian_model import GaussianModel
    from .scene import Scene

__all__ = ["Scene", "GaussianModel"]


def __getattr__(name: str):
    """Import ``Scene`` / ``GaussianModel`` lazily (PEP 562)."""
    if name == "Scene":
        from .scene import Scene
        return Scene
    if name == "GaussianModel":
        from .gaussian_model import GaussianModel
        return GaussianModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
