"""Optional PyTorch device setup. PyTorch is imported only when explicitly used."""
from collections.abc import Iterable
from dataclasses import dataclass
import math
import os
from typing import Any


@dataclass(frozen=True)
class GPURequirement:
    """Require CUDA, optionally a GPU name substring and a minimum visible VRAM."""
    name: str | None = None
    min_memory_gib: float = 0.0

    def __post_init__(self):
        if self.name is not None and not self.name.strip():
            raise ValueError("GPU name must be nonempty, or None for any CUDA GPU.")
        if not math.isfinite(self.min_memory_gib) or self.min_memory_gib < 0:
            raise ValueError("min_memory_gib must be finite and nonnegative.")


@dataclass(frozen=True)
class TorchContext:
    device: Any
    gpu: dict | None


def _cuda_operation_check(torch, device, solve_shapes: Iterable[tuple[int, int]]) -> None:
    """Exercise convolution, batched multiplication, solve and backward without RNG drift."""
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))), torch.enable_grad():
        torch.manual_seed(0)
        image = torch.randn(2, 4, 8, 8, device=device, requires_grad=True)
        weights = torch.randn(4, 4, 1, 1, device=device, requires_grad=True)
        convolution = torch.nn.functional.conv2d(image, weights).square().mean()
        convolution.backward()
        torch.cuda.synchronize(device)
        if not all(bool(torch.isfinite(value).all()) for value in (convolution, image.grad, weights.grad)):
            raise RuntimeError("The CUDA convolution check produced invalid values.")

        # Different matrix and batch sizes can dispatch to different CUDA kernels.
        for batch_size, size in solve_shapes:
            try:
                raw = torch.randn(batch_size, size, size, device=device, requires_grad=True)
                skew = 0.01 * (raw - raw.transpose(-1, -2))
                identity = torch.eye(size, device=device)
                cayley, info = torch.linalg.solve_ex(identity - skew, identity + skew)
                objective = (raw @ cayley)[:, 0, 0].square().mean()
                objective.backward()
                torch.cuda.synchronize(device)
                if bool((info != 0).any()) or not all(bool(torch.isfinite(value).all())
                        for value in (objective, raw.grad)):
                    raise RuntimeError("The solve or its gradient produced invalid values.")
            except RuntimeError as exc:
                raise RuntimeError(f"CUDA solve failed for batch size {batch_size}, matrix size {size}.") from exc


def configure_torch(requirement: GPURequirement | None = None, *,
                    check_cuda: bool = False, allow_tf32: bool = False,
                    cpu_threads: int = 4,
                    cuda_solve_shapes: Iterable[tuple[int, int]] = ((2, 8),)) -> TorchContext:
    """Select CUDA/MPS/CPU and enforce an optional GPU requirement.

    Pass (batch size, matrix size) pairs to check the solves used by a workload.
    TF32 is disabled by default.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    elif device.type == "cpu":
        torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
    if requirement is not None and device.type != "cuda":
        raise RuntimeError("CUDA is unavailable but a GPU is required. Select a GPU runtime "
                           "with a compatible CUDA-enabled PyTorch image.")
    gpu = None
    if device.type == "cuda":
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        capability = torch.cuda.get_device_capability(index)
        memory_gib = properties.total_memory / 1024**3
        if requirement is not None:
            if requirement.name is not None and requirement.name.casefold() not in properties.name.casefold():
                raise RuntimeError(f"Expected {requirement.name}, but this runtime has {properties.name}.")
            if memory_gib < requirement.min_memory_gib:
                raise RuntimeError(f"{properties.name} exposes {memory_gib:.1f} GiB; "
                                   f"at least {requirement.min_memory_gib:g} GiB is required.")
        preferred_linalg = getattr(torch.backends.cuda, "preferred_linalg_library", None)
        linalg_backend = preferred_linalg().name.lower() if preferred_linalg is not None else None
        # The default and MAGMA paths failed on sm_75 with this wheel, while cuSOLVER
        # passed the same batched solve. Select it before preflight launches a kernel.
        if linalg_backend == "default" and capability == (7, 5) and torch.__version__ == "2.14.1+cu130":
            linalg_backend = preferred_linalg("cusolver").name.lower()
        if requirement is not None or check_cuda:
            try:
                _cuda_operation_check(torch, device, cuda_solve_shapes)
            except RuntimeError as exc:
                raise RuntimeError(f"CUDA operation check failed on {properties.name} with "
                                   f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, and "
                                   f"linear algebra preference {linalg_backend or 'unavailable'}. "
                                   f"{exc}") from exc
        gpu = {"name": properties.name, "memory_gib": round(memory_gib, 2),
               "compute_capability": list(capability), "linalg_backend": linalg_backend,
               "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "cuda_operation_check": "passed" if requirement is not None or check_cuda else "not_requested"}
    return TorchContext(device, gpu)
