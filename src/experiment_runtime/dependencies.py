"""Explicit dependency setup; importing the library never invokes pip."""
import importlib.metadata
import importlib.util
import re
import subprocess
import sys
from typing import Mapping

_RELEASE_MAJOR = re.compile(r"(?:[0-9]+!)?([0-9]+)")


def _installed_major(module: str) -> int:
    """Read the major release number from the installed distribution metadata."""
    try:
        version = importlib.metadata.version(module)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Cannot read the installed version for {module}.") from exc
    match = _RELEASE_MAJOR.match(version)
    if match is None:
        raise ValueError(f"Cannot read a major version for {module} from {version!r}.")
    return int(match[1])


def ensure_dependencies(
    packages: Mapping[str, str],
    *,
    minimum_major_versions: Mapping[str, int] | None = None,
    upgrade_companions: Mapping[str, Mapping[str, str]] | None = None,
    protected_packages: tuple[str, ...] = (),
) -> None:
    """Install missing modules and apply explicit major-version floors.

    Args:
        packages: Map from Python import names to pip requirements.
        minimum_major_versions: Optional nonnegative major version floors by import name.
        upgrade_companions: Related requirements to install together when applying a floor.
        protected_packages: Imports that must come from the provider image.
    """
    floors = minimum_major_versions or {}
    for module, minimum in floors.items():
        if module not in packages:
            raise ValueError(f"A pip requirement is needed for {module}.")
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise ValueError(f"The minimum major version for {module} must be a nonnegative int.")

    requirements: dict[str, str] = {}
    missing: set[str] = set()
    for module, requirement in packages.items():
        if importlib.util.find_spec(module) is None:
            if module in protected_packages:
                raise RuntimeError(f"{module} must be supplied by the provider image.")
            missing.add(module)
            requirements[module] = requirement
    upgraded_modules: set[str] = set()
    for module, minimum in floors.items():
        if module not in missing and _installed_major(module) >= minimum:
            continue
        if module in protected_packages:
            raise RuntimeError(f"Update the provider image to obtain a compatible {module}.")
        companions = (upgrade_companions or {}).get(module, {})
        if companions.keys() & set(protected_packages):
            raise ValueError("Upgrade companions cannot include provider-managed packages.")
        requirements.update(companions)
        requirements[module] = packages[module]
        if module not in missing or companions:
            upgraded_modules.update((module, *companions))
    loaded = sorted(upgraded_modules.intersection(sys.modules))
    if requirements:
        command = [sys.executable, "-m", "pip", "install", "--quiet"]
        # pip can accept an already installed package when a requirement is unpinned.
        if upgraded_modules:
            command.append("--upgrade")
        try:
            subprocess.check_call([*command, *dict.fromkeys(requirements.values())])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Scientific dependency installation failed. Check package index "
                               "access or supply compatible dependency wheels.") from exc
        for module, minimum in floors.items():
            if module in requirements and _installed_major(module) < minimum:
                raise RuntimeError(
                    f"Installed {module} is below the required major version {minimum}. "
                    f"Check the pip requirement {requirements[module]!r}."
                )
    if loaded:
        raise RuntimeError("Upgraded already imported dependencies (" + ", ".join(loaded) +
                           "). Restart the kernel and rerun setup.")
