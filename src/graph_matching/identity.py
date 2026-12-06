"""Experiment identity: fingerprints of code, configuration, data, and runtime.

A training run is identified by hashing its model, loss, optimizer, data, and
settings. These definitions keep the names and source they had in the research
notebook, so identities of runs started there are unchanged. Source filenames
and memory addresses never enter an identity.
"""
import ast
import dis
import functools
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import textwrap
import types
import weakref

import networkx as nx
import numpy as np
import pynauty
import scipy
import torch
from torch import nn


def _data_fingerprint(train_pools, validation_cases):
    """Bind a resumed run to the same training order and frozen validation inputs."""
    digest = hashlib.sha256()

    def add(record, metadata, arrays):
        digest.update(json.dumps([record[key] for key in metadata]).encode())
        for key in arrays:
            array = np.ascontiguousarray(record[key])
            digest.update(f"{key}:{array.shape}:{array.dtype}".encode())
            digest.update(array.tobytes())

    for n in sorted(train_pools):
        for record in train_pools[n]:
            add(record, ("graph_id", "family", "unique"), ("raw", "adj"))
    for case in validation_cases:
        add(case, ("case_id", "family", "unique"), ("A", "B", "A_raw", "B_raw", "P", "T0"))
    return digest.hexdigest()


_LIBRARY_ROOTS = {"torch", "numpy", "scipy", "networkx", "pandas", "pynauty", "IPython"}


# Attributes that nn.Module.__init__ sets on every module, "training" among them; a
# model's fingerprint leaves them out.
_MODULE_INTERNALS = set(nn.Module().__dict__)


def _library_identity(module_name):
    root = module_name.split(".")[0]
    if root in sys.stdlib_module_names or root == "builtins":
        return root, sys.version.split()[0]
    module = sys.modules.get(root)
    version = getattr(module, "__version__", None)
    if version is None:
        try:
            version = importlib.metadata.version(root)
        except importlib.metadata.PackageNotFoundError:
            version = None
    return root, str(version)


def _public_library_module(module, name, value):
    """The shortest parent of `module` that exposes `value` under `name`, such as
    "scipy.optimize" for `scipy.optimize._lsap.linear_sum_assignment`.

    Libraries move objects between internal modules across versions while keeping the
    public path. Only modules that are already imported are searched; `module` itself is
    returned when no parent exposes `value`.

    Args:
        module: The object's `__module__`.
        name: The object's qualified name within that module.
        value: The object.
    """
    parts = module.split(".")
    for end in range(1, len(parts)):
        found = sys.modules.get(".".join(parts[:end]))
        for attribute in name.split("."):
            found = getattr(found, attribute, None)
        if found is value:
            return ".".join(parts[:end])
    return module


def _fingerprint(*objects, portable=False, model_class=None, public_library_paths=False):
    """Hash code, configuration, and tensor values without executing user code.

    Python functions include referenced globals, defaults and closures. Unsupported
    opaque objects raise an error rather than risk reusing an unrelated checkpoint.

    Args:
        objects: The code, configuration and values to identify.
        portable: Identify functions by their source and libraries by name only, so the
            fingerprint is the same on every machine and Python version.
        model_class: Class to identify the first object by, for a checkpoint written before
            a model stopped storing its flow path.
        public_library_paths: Identify a library object by the public module that exposes
            it rather than the internal module that defines it, so a library version that
            moves it internally gives the same fingerprint.
    """
    active = set()

    def library_key(module_name):
        if portable:
            return module_name.split(".")[0]
        return _library_identity(module_name)

    def source_key(function):
        if not portable:
            return encode(function.__code__)
        # Omit bytecode, source locations, and empty AST fields added by newer Python versions.
        def syntax(node):
            if isinstance(node, ast.AST):
                return [type(node).__name__, [
                    [name, syntax(value)] for name, value in ast.iter_fields(node)
                    if value is not None and value != []
                ]]
            if isinstance(node, list):
                return [syntax(value) for value in node]
            return encode(node)

        try:
            source = inspect.getsource(function)
        except (OSError, TypeError) as exc:
            raise ValueError(f"Define {function.__qualname__} in a notebook cell or Python file "
                             "so its source can be fingerprinted for transfer.") from exc
        return syntax(ast.parse(textwrap.dedent(source)))

    def tensor_key(value):
        if value.layout != torch.strided:
            raise TypeError("Experiment identification requires dense initial tensors.")
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return [str(value.dtype), list(value.shape), hashlib.sha256(data.tobytes()).hexdigest()]

    def code_references(code, namespace):
        """Global names a code object and its nested code load, and the attributes they read
        from project modules.

        Args:
            code: Code object of a function.
            namespace: The function's globals, which resolve module names.

        Returns:
            The set of global names, and the attribute values keyed by "module.attribute".
        """
        names, attributes = set(), {}
        instructions = list(dis.get_instructions(code))
        for i, instruction in enumerate(instructions):
            if instruction.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
                continue
            names.add(instruction.argval)
            module = namespace.get(instruction.argval)
            if i + 1 == len(instructions) or not isinstance(module, types.ModuleType):
                continue
            root = module.__name__.split(".")[0]
            if root in _LIBRARY_ROOTS or root in sys.stdlib_module_names:
                continue
            next_instruction = instructions[i + 1]
            if next_instruction.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                name = next_instruction.argval
                if name in vars(module):
                    attributes[f"{instruction.argval}.{name}"] = vars(module)[name]
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                nested_names, nested_attributes = code_references(constant, namespace)
                names |= nested_names
                attributes.update(nested_attributes)
        return names, attributes

    def encode(value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, np.generic):
            return [str(value.dtype), encode(value.item())]
        if isinstance(value, (bytes, bytearray)):
            return ["bytes", bytes(value).hex()]
        if value is Ellipsis or value is NotImplemented:
            return ["constant", repr(value)]
        if isinstance(value, complex):
            return ["complex", value.real, value.imag]
        if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format, Path, np.dtype)):
            return [type(value).__name__, str(value)]
        if isinstance(value, range):
            return ["range", value.start, value.stop, value.step]
        if isinstance(value, slice):
            return ["slice", encode(value.start), encode(value.stop), encode(value.step)]
        if torch.is_tensor(value):
            return ["tensor", *tensor_key(value), bool(value.requires_grad)]
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object arrays cannot identify an experiment.")
            return ["array", str(value.dtype), list(value.shape),
                    hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()]
        if isinstance(value, types.ModuleType):
            root = value.__name__.split(".")[0]
            identity = library_key(value.__name__)
            if root in _LIBRARY_ROOTS or root in sys.stdlib_module_names or root == "builtins":
                return ["module", value.__name__, identity]
            source = getattr(value, "__file__", None)
            if source and Path(source).is_file():
                with Path(source).open("rb") as handle:
                    return ["module", value.__name__, identity, hashlib.file_digest(handle, "sha256").hexdigest()]
            if _library_identity(value.__name__)[1] != "None":
                return ["module", value.__name__, identity]
            raise TypeError(f"Cannot identify external module {value.__name__!r}.")
        if isinstance(value, np.ufunc):
            return ["numpy.ufunc", value.__name__, library_key("numpy") if portable else np.__version__]
        if isinstance(value, weakref.ReferenceType):
            return ["weakref", encode(value())]
        if isinstance(value, np.random.Generator):
            return ["numpy_generator", encode(value.bit_generator.state)]
        if isinstance(value, torch.Generator):
            return ["torch_generator", str(value.device), encode(value.get_state())]

        key = id(value)
        if key in active:
            return ["recursive", getattr(value, "__qualname__", type(value).__qualname__)]
        active.add(key)
        try:
            if isinstance(value, (tuple, list, torch.Size)):
                return [type(value).__name__, [encode(v) for v in value]]
            if isinstance(value, (set, frozenset)):
                return [type(value).__name__, sorted((encode(v) for v in value),
                                                     key=lambda v: json.dumps(v, sort_keys=True))]
            if isinstance(value, dict):
                return ["dict", [[encode(k), encode(v)] for k, v in value.items()]]
            if isinstance(value, types.CodeType):
                return ["code", value.co_code.hex(), encode(value.co_consts),
                        list(value.co_names), list(value.co_varnames), list(value.co_freevars),
                        list(value.co_cellvars), value.co_argcount, value.co_posonlyargcount,
                        value.co_kwonlyargcount, value.co_flags,
                        getattr(value, "co_exceptiontable", b"").hex()]
            if isinstance(value, functools.partial):
                return ["partial", encode(value.func), encode(value.args), encode(value.keywords)]
            if isinstance(value, (staticmethod, classmethod)):
                return [type(value).__name__, encode(value.__func__)]
            if isinstance(value, property):
                return ["property", encode(value.fget), encode(value.fset), encode(value.fdel)]
            if isinstance(value, types.MethodType):
                return ["method", encode(value.__func__), encode(value.__self__)]
            if isinstance(value, nn.Module):
                attributes = {k: v for k, v in vars(value).items()
                              if k not in _MODULE_INTERNALS}
                hooks = {k: v for k, v in vars(value).items() if "hook" in k and v}
                # A checkpoint written before a model stopped storing its flow path is verified
                # against the class it was fingerprinted with (`model_class`).
                cls = model_class if model_class is not None and value is objects[0] else type(value)
                return ["model", encode(cls), encode(attributes), encode(hooks),
                        encode(list(value._parameters.items())),
                        encode(list(value._buffers.items())),
                        encode(list(value._modules.items())),
                        encode(value._non_persistent_buffers_set)]

            module = getattr(value, "__module__", None)
            name = getattr(value, "__qualname__", getattr(value, "__name__", None))
            root = module.split(".")[0] if module else None
            if module and name and (root in _LIBRARY_ROOTS or root in sys.stdlib_module_names
                                    or root == "builtins"):
                # Python 3.13 moved the public Path class into an internal module.
                if portable and root == "pathlib":
                    module = root
                if public_library_paths:
                    module = _public_library_module(module, name, value)
                return ["library", module, name, library_key(module)]
            if isinstance(value, types.FunctionType):
                names, attributes = code_references(value.__code__, value.__globals__)
                dependencies = {name: value.__globals__[name] for name in sorted(names)
                                if name in value.__globals__}
                return ["function", value.__qualname__, source_key(value),
                        encode(value.__defaults__), encode(value.__kwdefaults__),
                        encode(tuple(cell.cell_contents for cell in value.__closure__ or ())),
                        encode(dependencies), encode(attributes)]
            if isinstance(value, type):
                ignored = {"__dict__", "__weakref__", "__doc__", "__module__", "__annotations__"}
                if portable:
                    # Python 3.13 adds class metadata derived from source; methods carry the logic.
                    ignored.update({"__firstlineno__", "__static_attributes__"})
                attributes = {k: v for k, v in vars(value).items()
                              if k not in ignored}
                return ["class", value.__qualname__, encode(value.__bases__), encode(attributes)]
            if isinstance(value, (types.BuiltinFunctionType, types.BuiltinMethodType)) and name and module:
                if public_library_paths:
                    module = _public_library_module(module, name, value)
                return ["builtin", module, name, library_key(module)]
            if hasattr(value, "__dict__"):
                return ["object", encode(type(value)), encode(vars(value))]
            raise TypeError(f"Cannot identify experiment value of type {type(value).__name__}.")
        finally:
            active.remove(key)

    encoded = json.dumps(encode(objects), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _optimizer_fingerprint(optimizer, model, *, portable=False):
    names = {id(parameter): name for name, parameter in model.named_parameters()}

    def options(values):
        settings = {key: value for key, value in values.items() if key != "params"}
        if portable:
            # Kernel selection can vary by device. A missing legacy Adam flag means False.
            settings.pop("foreach", None)
            settings.pop("fused", None)
            if settings.get("decoupled_weight_decay") is False:
                settings.pop("decoupled_weight_decay")
        return dict(sorted(settings.items())) if portable else settings

    groups = []
    for group in optimizer.param_groups:
        settings = options(group)
        settings["params"] = [names[id(parameter)] for parameter in group["params"]]
        groups.append(settings)
    if optimizer.state:
        raise ValueError("Pass a fresh optimizer to fit; its state is restored from a matching checkpoint.")
    return _fingerprint(type(optimizer), options(optimizer.defaults), groups, portable=portable)


def _backend_identity(device):
    """Record the runtime used for training or evaluation."""
    return dict(device=device.type, torch=str(torch.__version__), numpy=np.__version__,
                scipy=scipy.__version__, networkx=nx.__version__, pynauty=pynauty.__version__,
                python=sys.version.split()[0],
                deterministic=torch.are_deterministic_algorithms_enabled(),
                matmul_precision=torch.get_float32_matmul_precision(),
                cuda_devices=torch.cuda.device_count() if device.type == "cuda" else 0,
                cuda_tf32=torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None,
                cudnn_tf32=torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None,
                cudnn_deterministic=torch.backends.cudnn.deterministic if device.type == "cuda" else None,
                cudnn_benchmark=torch.backends.cudnn.benchmark if device.type == "cuda" else None)
