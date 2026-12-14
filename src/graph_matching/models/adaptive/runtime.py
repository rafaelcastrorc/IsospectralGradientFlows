"""Load per-matcher tensors and build portable CPU kernels once per installation."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

weights = ContextVar("adaptive_weights")


def state(key):
    return weights.get()[key]


@lru_cache(None)
def kernel(name):
    source = Path(__file__).parent / (name + ".cpp")
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
    if name in ("transport", "point"):
        flags += ["-ffast-math"]
    if sys.platform == "darwin" and name == "transport":
        flags += ["-framework", "Accelerate"]
    tag = sha256(
        source.read_bytes() + repr((platform.machine(), sys.platform, flags)).encode()
    ).hexdigest()[:24]
    cache = (
        Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "graph_matching"
        / tag
    )
    cache.mkdir(parents=True, exist_ok=True)
    result = cache / (name + ".so")
    if not result.is_file():
        compiler = shutil.which(os.getenv("CXX", "c++"))
        if compiler is None:
            raise RuntimeError(
                "Adaptive structural repair requires a C++17 compiler. Install g++ or Apple command line tools, or set CXX."
            )
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp) / result.name
            subprocess.run([compiler, *flags, str(source), "-o", str(out)], check=True)
            os.replace(out, result)
    return str(result)
