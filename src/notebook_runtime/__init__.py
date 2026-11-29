"""Shared notebook compute/storage adapters; safe to import before scientific packages."""
from .providers import (ColabProvider, ComputeProvider, KaggleProvider, LocalProvider,
                        RunpodProvider, detect_provider, resolve_provider)
from .storage import (ColabStorage, KaggleStorage, LocalStorage, RunpodStorage,
                      StorageInfo, StorageProvider)
from .torch_support import GPURequirement, TorchContext
from .workspace import Workspace

__version__ = "0.2.1"

__all__ = ["ComputeProvider", "StorageProvider", "ColabProvider", "KaggleProvider",
           "RunpodProvider", "LocalProvider", "ColabStorage", "KaggleStorage",
           "RunpodStorage", "LocalStorage", "StorageInfo", "GPURequirement",
           "TorchContext", "Workspace", "detect_provider", "resolve_provider"]
