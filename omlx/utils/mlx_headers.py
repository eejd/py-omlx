# SPDX-License-Identifier: Apache-2.0
"""Find the Metal and C++ headers of the running MLX."""

from __future__ import annotations

import functools
import re
from pathlib import Path

import mlx.core as mx


@functools.lru_cache(maxsize=1)
def mlx_include_dir() -> Path | None:
    """Directory that holds ``mlx/``, or None.

    The wheel ships its headers inside the package. A package manager installs
    them once under its prefix (``<prefix>/include/mlx``), which is a parent of
    the package; those are used only if they are the running version's, since
    kernels built from other headers may compile and be wrong.
    """
    package = Path(mx.__file__).parent
    if (package / "include" / "mlx").is_dir():
        return package / "include"
    for parent in package.parents:
        include = parent / "include"
        if _header_version(include) == mx.__version__.split(".dev")[0]:
            return include
    return None


def _header_version(include: Path) -> str | None:
    try:
        text = (include / "mlx" / "version.h").read_text()
    except OSError:
        return None
    parts = re.findall(r"#define MLX_VERSION_(?:MAJOR|MINOR|PATCH) (\d+)", text)
    return ".".join(parts) if len(parts) == 3 else None
