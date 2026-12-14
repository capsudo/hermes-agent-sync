"""Keep plugin build tooling compatible with the inspected native PM workspace."""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
# Installed Hermes 0.22.2 (d923a5eb) pins this in core build/dev requirements.
NATIVE_SETUPTOOLS_VERSION = "83.0.0"


@pytest.mark.parametrize("section", ["build", "dev"])
def test_setuptools_bounds_accept_verified_native_core_pin(section):
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    requirements = (
        metadata["build-system"]["requires"]
        if section == "build"
        else metadata["project"]["optional-dependencies"]["dev"]
    )
    setuptools = [Requirement(value) for value in requirements if value.startswith("setuptools")]
    assert len(setuptools) == 1
    assert NATIVE_SETUPTOOLS_VERSION in setuptools[0].specifier, (
        f"{section}: {setuptools[0]} conflicts with verified Hermes core pin "
        f"setuptools=={NATIVE_SETUPTOOLS_VERSION}"
    )
