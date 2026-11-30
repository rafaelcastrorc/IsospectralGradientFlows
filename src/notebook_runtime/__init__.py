"""Colab and Kaggle adapters for the shared experiment runtime."""
import sys

from experiment_runtime import (
    ComputeProvider, GPURequirement, LocalProvider, LocalStorage, RunpodProvider,
    RunpodStorage, StorageInfo, StorageProvider, TorchContext, Workspace,
    __version__ as __version__,
)
from experiment_runtime import archives, dependencies, torch_support, workspace

from .providers import ColabProvider, KaggleProvider, detect_provider, resolve_provider
from .storage import ColabStorage, KaggleStorage

# Keep the module paths used by earlier releases while sharing the same implementation.
for _module in (archives, dependencies, torch_support, workspace):
    sys.modules[f"{__name__}.{_module.__name__.rsplit('.', 1)[-1]}"] = _module
del _module

__all__ = ["ComputeProvider", "StorageProvider", "ColabProvider", "KaggleProvider",
           "RunpodProvider", "LocalProvider", "ColabStorage", "KaggleStorage",
           "RunpodStorage", "LocalStorage", "StorageInfo", "GPURequirement",
           "TorchContext", "Workspace", "detect_provider", "resolve_provider"]
