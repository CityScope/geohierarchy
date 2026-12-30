"""Cache folders for downloads and results that are slow to make, of geohierarchy and of any program or package that uses it.

Where a cache folder is, the first that applies:

1. an explicit ``cache_dir`` argument, used as given,
2. the folder set for one package: ``set_cache_root(path, package="mypackage")``,
3. the folder set for all: ``set_cache_root(path)``,
4. the environment variable of the package: ``<PACKAGE>_CACHE_DIR`` (``GEOHIERARCHY_CACHE_DIR``, ``MYPACKAGE_CACHE_DIR``),
5. the environment variable ``GEOHIERARCHY_CACHE_ROOT``, for all,
6. a temporary folder: ``<tempdir>/geohierarchy-cache``.

The shared root (3, 5, 6) holds one sub-folder per package; a folder of one package (2, 4) is used whole. Folders set in the program are exported to the
environment variable, so the processes it starts use them too. Nothing is written to the working directory.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional, Union

CACHE_ENV_VAR = "GEOHIERARCHY_CACHE_ROOT"

_root: Optional[Path] = None
_package_roots: dict = {}   # environment variable name -> folder set in the program for that package
_used: set = set()   # namespaces asked for in this process (tells which datasets a program needs)


def set_cache_root(path: Union[str, Path], package: Optional[str] = None) -> Path:
    """Use ``path`` as the cache folder of every package (``package=None``) or of one package, in this process and the processes it starts.

    Args:
        path: The folder (created when it is first written to).
        package: Name of one package, in lower case; ``None`` for the root shared by all.

    Returns:
        The resolved folder.
    """
    global _root
    path = Path(path).expanduser().resolve()
    if package is None:
        _root = path
        os.environ[CACHE_ENV_VAR] = str(path)
    else:
        var = f"{package.upper()}_CACHE_DIR"
        _package_roots[var] = path
        os.environ[var] = str(path)
    return path


def cache_root() -> Path:
    """The shared cache root: :func:`set_cache_root`, else ``$GEOHIERARCHY_CACHE_ROOT``, else ``<tempdir>/geohierarchy-cache`` (the folder is not created)."""
    if _root is not None:
        return _root
    env = os.environ.get(CACHE_ENV_VAR)
    return Path(env).expanduser() if env else Path(tempfile.gettempdir()) / "geohierarchy-cache"


def get_cache_dir(namespace: str = "", cache_dir: Optional[Union[str, Path]] = None, create: bool = True) -> Path:
    """A cache folder: ``cache_dir`` as given, else ``<cache root>/<namespace>``.

    Args:
        namespace: Sub-folder of the root (may contain ``/``), e.g. ``"rasters"`` or ``"mypackage/spain"``. Ignored when ``cache_dir`` is given.
        cache_dir: Explicit folder (highest priority).
        create: Create the folder (and its parents) if missing.

    Returns:
        The folder.
    """
    path = Path(cache_dir) if cache_dir else (cache_root() / namespace if namespace else cache_root())
    if not cache_dir and namespace:
        _used.add(namespace)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def package_cache_dir(prefix: str, env_var: str, namespace: str = "", cache_dir: Optional[Union[str, Path]] = None, create: bool = True) -> Path:
    """A package's cache folder, by the order in the module description.

    Args:
        prefix: The package's folder in the shared root (``"mypackage"``; ``""`` for data shared by packages, named by ``namespace``).
        env_var: The package's own variable, e.g. ``"MYPACKAGE_CACHE_DIR"``.
        namespace: Sub-folder (may contain ``/``).
        cache_dir: Explicit folder (highest priority).
        create: Create the folder (and parents) if missing.

    Returns:
        The folder.
    """
    if cache_dir:
        return get_cache_dir("", cache_dir, create)
    own = _package_roots.get(env_var)
    if own is None and _root is None and os.environ.get(env_var):
        own = Path(os.environ[env_var]).expanduser()
    if own is None:
        return get_cache_dir("/".join(p for p in (prefix, namespace) if p), None, create)
    path = own / namespace if namespace else own
    _used.add("/".join(p for p in (prefix, namespace) if p))
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def used_namespaces() -> set:
    """The namespaces (sub-folders of the cache root) asked for through :func:`get_cache_dir` in this process."""
    return set(_used)
