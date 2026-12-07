"""Optional PyTorch device setup. PyTorch is imported only when explicitly used."""
from collections.abc import Iterable
from dataclasses import dataclass
import math
from numbers import Integral
import os
from types import ModuleType
from typing import TYPE_CHECKING, TypeAlias, TypedDict

if TYPE_CHECKING:
    import torch

CudaSolveShape: TypeAlias = tuple[int, int]
"""A pair of batch size and square matrix size for a CUDA solve."""

DEFAULT_CUDA_SOLVE_SHAPES: tuple[CudaSolveShape, ...] = ((2, 8),)
DEFAULT_CPU_THREADS = 4
_AFFECTED_TORCH_BUILD = "2.14.1+cu130"
_TURING_CAPABILITY = (7, 5)
_BYTES_PER_GIB = 1024**3


@dataclass(frozen=True)
class GPURequirement:
    """Require a CUDA GPU with optional name and memory constraints.

    Args:
        name: Case-insensitive substring of the device name, or None for any CUDA GPU.
        min_memory_gib: Minimum visible GPU memory in GiB. Defaults to zero.
    """
    name: str | None = None
    min_memory_gib: float = 0.0

    def __post_init__(self) -> None:
        """Validate the hardware constraints before accessing a device."""
        if self.name is not None and not self.name.strip():
            raise ValueError("GPU name must be nonempty, or None for any CUDA GPU.")
        if not math.isfinite(self.min_memory_gib) or self.min_memory_gib < 0:
            raise ValueError("min_memory_gib must be finite and nonnegative.")


class GPUInfo(TypedDict):
    """GPU metadata recorded with a runtime session."""

    name: str
    memory_gib: float
    compute_capability: list[int]
    linalg_backend: str | None
    torch: str
    cuda: str | None
    cuda_operation_check: str


@dataclass(frozen=True)
class TorchContext:
    """The selected PyTorch device and its optional CUDA metadata."""

    device: "torch.device"
    gpu: GPUInfo | None
    linalg_fallback: str | None = None


def _cuda_operation_check(
    torch: ModuleType, device: "torch.device", solve_shapes: Iterable[CudaSolveShape]
) -> None:
    """Exercise convolution, batched multiplication, solve and backward on CUDA.

    The caller's random number generator state is left unchanged.

    Args:
        torch: PyTorch module loaded by device setup.
        device: CUDA device to exercise.
        solve_shapes: Batch sizes and square matrix sizes to exercise.
    """
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))), torch.enable_grad():
        torch.manual_seed(0)
        image = torch.randn(2, 4, 8, 8, device=device, requires_grad=True)
        weights = torch.randn(4, 4, 1, 1, device=device, requires_grad=True)
        convolution = torch.nn.functional.conv2d(image, weights).square().mean()
        convolution.backward()
        torch.cuda.synchronize(device)
        convolution_values = (convolution, image.grad, weights.grad)
        if not all(bool(torch.isfinite(value).all()) for value in convolution_values):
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
                raise RuntimeError(
                    f"CUDA solve failed for batch size {batch_size}, matrix size {size}."
                ) from exc


def configure_torch(
    requirement: GPURequirement | None = None,
    *,
    check_cuda: bool = False,
    allow_tf32: bool = False,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    cuda_solve_shapes: Iterable[CudaSolveShape] = DEFAULT_CUDA_SOLVE_SHAPES,
    previous_context: TorchContext | None = None,
) -> TorchContext:
    """Select CUDA, MPS, or CPU and configure PyTorch for the selected device.

    Args:
        requirement: Optional CUDA hardware constraints. Supplying one also runs preflight.
        check_cuda: Run forward and backward checks when CUDA is selected. Defaults to false.
        allow_tf32: Allow TF32 for CUDA matrix products and convolutions. Defaults to false.
        cpu_threads: Maximum CPU threads, capped by host capacity. Defaults to four.
        cuda_solve_shapes: Positive batch and matrix sizes to check. Defaults to two 8x8 matrices.
        previous_context: Earlier setup in this session, used to retain its solver fallback.
    """
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    elif device.type == "cpu":
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError(f"cpu_threads must be a positive integer, got {cpu_threads!r}.")
        torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
    if requirement is not None and device.type != "cuda":
        raise RuntimeError("CUDA is unavailable but a GPU is required. Select a GPU runtime "
                           "with a compatible CUDA-enabled PyTorch image.")
    gpu = None
    fallback = None
    if device.type == "cuda":
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        capability = torch.cuda.get_device_capability(index)
        memory_gib = properties.total_memory / _BYTES_PER_GIB
        if requirement is not None:
            expected_name = requirement.name
            name_matches = (
                expected_name is None or expected_name.casefold() in properties.name.casefold()
            )
            if not name_matches:
                raise RuntimeError(
                    f"Expected {requirement.name}, but this runtime has {properties.name}."
                )
            if memory_gib < requirement.min_memory_gib:
                raise RuntimeError(f"{properties.name} exposes {memory_gib:.1f} GiB; "
                                   f"at least {requirement.min_memory_gib:g} GiB is required.")
        preferred_linalg = getattr(torch.backends.cuda, "preferred_linalg_library", None)
        linalg_backend = preferred_linalg().name.lower() if preferred_linalg is not None else None
        affected_build = (
            capability == _TURING_CAPABILITY and torch.__version__ == _AFFECTED_TORCH_BUILD
        )
        if linalg_backend == "cusolver" and previous_context is not None:
            # A provider may check a small probe first and the real batch shapes later.
            fallback = previous_context.linalg_fallback
        run_preflight = requirement is not None or check_cuda
        if run_preflight:
            shapes = tuple(cuda_solve_shapes)
            for shape in shapes:
                if len(shape) != 2 or any(isinstance(value, bool) or not isinstance(value, Integral)
                                          or value < 1 for value in shape):
                    raise ValueError(f"CUDA solve shape must contain two positive integers: {shape}")
            if linalg_backend != "cusolver":
                fallback = linalg_backend
            if affected_build:
                # On this T4 wheel the default and MAGMA kernels are already known to fail.
                fallback = None
            try:
                if preferred_linalg is not None:
                    try:
                        linalg_backend = "cusolver"
                        linalg_backend = preferred_linalg(linalg_backend).name.lower()
                        _cuda_operation_check(torch, device, shapes)
                    except RuntimeError as candidate_error:
                        if fallback is None:
                            raise
                        linalg_backend = fallback
                        try:
                            linalg_backend = preferred_linalg(fallback).name.lower()
                            _cuda_operation_check(torch, device, shapes)
                        except RuntimeError as fallback_error:
                            raise RuntimeError(f"cuSOLVER failed: {candidate_error}. "
                                               f"Fallback {fallback} failed: {fallback_error}") from fallback_error
                else:
                    _cuda_operation_check(torch, device, shapes)
            except RuntimeError as exc:
                raise RuntimeError(f"CUDA operation check failed on {properties.name} with "
                                   f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, and "
                                   f"linear algebra preference {linalg_backend or 'unavailable'}. "
                                   f"{exc}") from exc
        elif preferred_linalg is not None and linalg_backend == "default" and affected_build:
            linalg_backend = preferred_linalg("cusolver").name.lower()
        gpu = GPUInfo(
            name=properties.name,
            memory_gib=round(memory_gib, 2),
            compute_capability=list(capability),
            linalg_backend=linalg_backend,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            cuda_operation_check="passed" if run_preflight else "not_requested",
        )
    return TorchContext(device, gpu, fallback)
