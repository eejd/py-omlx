# SPDX-License-Identifier: Apache-2.0
"""Lookup of the running MLX's headers for wheel and system installs."""

import pytest

from omlx.utils import mlx_headers

VERSION = """#define MLX_VERSION_MAJOR {}
#define MLX_VERSION_MINOR {}
#define MLX_VERSION_PATCH {}
"""


@pytest.fixture
def mlx_at(monkeypatch, tmp_path):
    package = tmp_path / "prefix" / "lib" / "python" / "site-packages" / "mlx"
    package.mkdir(parents=True)

    def headers(include, version="0.32.5"):
        (include / "mlx").mkdir(parents=True)
        (include / "mlx" / "version.h").write_text(VERSION.format(*version.split(".")))
        return include

    class FakeMlx:
        __file__ = str(package / "core.so")
        __version__ = "0.32.5"

    monkeypatch.setattr(mlx_headers, "mx", FakeMlx)
    mlx_headers.mlx_include_dir.cache_clear()
    yield FakeMlx, package, tmp_path / "prefix" / "include", headers
    mlx_headers.mlx_include_dir.cache_clear()


def test_wheel_headers_win_over_the_prefix(mlx_at):
    _, package, prefix_include, headers = mlx_at
    headers(prefix_include)
    wheel = headers(package / "include")
    assert mlx_headers.mlx_include_dir() == wheel


@pytest.mark.parametrize("running", ["0.32.5", "0.32.5.dev20261201+abc"])
def test_prefix_headers_of_the_running_version_are_found(mlx_at, running):
    fake, _, prefix_include, headers = mlx_at
    fake.__version__ = running
    headers(prefix_include)
    assert mlx_headers.mlx_include_dir() == prefix_include


def test_prefix_headers_of_another_version_are_refused(mlx_at):
    _, _, prefix_include, headers = mlx_at
    headers(prefix_include, "0.32.4")
    assert mlx_headers.mlx_include_dir() is None


def test_no_headers(mlx_at):
    assert mlx_headers.mlx_include_dir() is None


def test_packed_linear_stays_off_without_headers(monkeypatch):
    """Packing swaps the layers before it compiles the kernels."""
    from types import SimpleNamespace

    from omlx.custom_kernels import nax
    from omlx.patches import qwen35_packed_linear as packed

    language = type("LanguageModel", (), {"__module__": "mlx_vlm.models.qwen3_5"})()
    model = SimpleNamespace(language_model=language)
    monkeypatch.setattr(nax, "is_nax_available", lambda: True)
    monkeypatch.setattr(packed, "mlx_include_dir", lambda: "/headers")
    assert packed.enabled(model)
    monkeypatch.setattr(packed, "mlx_include_dir", lambda: None)
    assert not packed.enabled(model)
