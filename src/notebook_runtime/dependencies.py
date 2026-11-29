"""Explicit dependency setup; importing the library never invokes pip."""
import importlib.metadata
import importlib.util
import subprocess
import sys
from typing import Mapping


def ensure_dependencies(packages: Mapping[str, str], *,
                        minimum_major_versions: Mapping[str, int] | None = None,
                        upgrade_companions: Mapping[str, Mapping[str, str]] | None = None,
                        protected_packages: tuple[str, ...] = ()) -> None:
    """Install missing modules, optionally upgrading a specified major-version floor.

    packages maps import names to pip requirements. Versions of already present
    modules are otherwise preserved. upgrade_companions allows binary packages
    to cross an ABI boundary together. protected_packages must come from the
    host image: this function will never install or upgrade them explicitly.
    """
    requirements = {}
    for module, requirement in packages.items():
        if importlib.util.find_spec(module) is None:
            if module in protected_packages:
                raise RuntimeError(f"{module} must be supplied by the provider image. "
                                   "For Runpod, choose an official CUDA-enabled PyTorch template.")
            requirements[module] = requirement
    upgraded_modules = set()
    for module, minimum in (minimum_major_versions or {}).items():
        if module not in packages:
            raise ValueError(f"A pip requirement is needed for {module}.")
        if importlib.util.find_spec(module) is None:
            continue
        version = importlib.metadata.version(module)
        if int(version.split(".")[0]) < minimum:
            if module in protected_packages:
                raise RuntimeError(f"Update the provider image to obtain a compatible {module}.")
            requirements[module] = packages[module]
            companions = (upgrade_companions or {}).get(module, {})
            if set(companions) & set(protected_packages):
                raise ValueError("Upgrade companions cannot include provider-managed packages.")
            requirements.update(companions)
            upgraded_modules.update((module, *companions))
    loaded = sorted(upgraded_modules.intersection(sys.modules))
    if requirements:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                                   *dict.fromkeys(requirements.values())])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Scientific dependency installation failed. If notebook Internet "
                               "is disabled, enable it or supply compatible dependency wheels. "
                               "The provider library itself installs offline.") from exc
    if loaded:
        raise RuntimeError("Upgraded already imported dependencies (" + ", ".join(loaded) +
                           "). Restart the kernel and rerun setup.")
