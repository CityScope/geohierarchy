"""One cache folder for every package of the family (geohierarchy, pycensus, pygtfshandler, urbanaccessanalyzer, transitlos, pygeofeatures).

Nothing is written to a default place inside a project. Where a package looks, in order (the first that applies):

1. an explicit ``cache_dir`` / ``folder`` argument of the function,
2. the folder set in the program for that package alone (``set_cache_root(path, package="pycensus")``; each package exposes it as its own ``set_cache_dir``),
3. the folder set in the program for all the packages (``set_cache_root(path)``; a study does this once at start from its own configuration),
4. the package's own environment variable: ``GEOHIERARCHY_CACHE_DIR``, ``PYCENSUS_CACHE_DIR`` (also holds ``worldpop/``), ``PYGTFSHANDLER_CACHE_DIR``,
   ``TRANSITLOS_CACHE_DIR`` (also holds ``osm/``), ``URBANACCESSANALYZER_CACHE_DIR``, ``PYGEOFEATURES_CACHE_DIR``,
5. the environment variable ``PTLOS_CACHE_DIR`` (all the packages),
6. a temporary folder: ``<tempdir>/ptlos-cache``.

Settings made in the program are also exported to the matching environment variable, so the processes a program starts use the same folders. A package's own
folder (2, 4) is that package's whole folder; the shared root (3, 5, 6) holds a sub-folder per package.

Every package keeps its files in sub-folders (namespaces) of the root, so a shared root holds ``pycensus/``, ``worldpop/``, ``gba/``, ``osm/``, ``gtfs/`` ...
side by side and a file downloaded by one package is found by the others. An explicit ``cache_dir`` argument of a function always wins and is used as given.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional, Union

CACHE_ENV_VAR = "PTLOS_CACHE_DIR"

PACKAGE_ENV_VARS = {
    "geohierarchy": "GEOHIERARCHY_CACHE_DIR",
    "pycensus": "PYCENSUS_CACHE_DIR",
    "pygtfshandler": "PYGTFSHANDLER_CACHE_DIR",
    "transitlos": "TRANSITLOS_CACHE_DIR",
    "urbanaccessanalyzer": "URBANACCESSANALYZER_CACHE_DIR",
    "pygeofeatures": "PYGEOFEATURES_CACHE_DIR",
}

_root: Optional[Path] = None
_package_roots: dict = {}   # environment variable name -> folder set in the program for that package
_used: set = set()   # namespaces asked for in this process (a study reads them to record which datasets it needs)


def set_cache_root(path: Union[str, Path], package: Optional[str] = None) -> Path:
    """Use ``path`` as the cache folder of every package (``package=None``) or of one package, in this process and the processes it starts.

    Args:
        path: The folder (created when it is first written to).
        package: ``"geohierarchy"``, ``"pycensus"``, ``"pygtfshandler"``, ``"transitlos"``, ``"urbanaccessanalyzer"`` or ``"pygeofeatures"``; ``None`` for the root shared by all.

    Returns:
        The resolved folder.
    """
    global _root
    path = Path(path).expanduser().resolve()
    if package is None:
        _root = path
        os.environ[CACHE_ENV_VAR] = str(path)
    else:
        var = PACKAGE_ENV_VARS[package]
        _package_roots[var] = path
        os.environ[var] = str(path)
    return path


def cache_root() -> Path:
    """The shared cache root: :func:`set_cache_root`, else ``$PTLOS_CACHE_DIR``, else ``<tempdir>/ptlos-cache`` (the folder is not created)."""
    if _root is not None:
        return _root
    env = os.environ.get(CACHE_ENV_VAR)
    return Path(env).expanduser() if env else Path(tempfile.gettempdir()) / "ptlos-cache"


def get_cache_dir(namespace: str = "", cache_dir: Optional[Union[str, Path]] = None, create: bool = True) -> Path:
    """A cache folder: ``cache_dir`` as given, else ``<cache root>/<namespace>``.

    Args:
        namespace: Sub-folder of the root (may contain ``/``), e.g. ``"worldpop"`` or ``"pycensus/spain"``. Ignored when ``cache_dir`` is given.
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
        prefix: The package's folder in the shared root (``"pycensus"``; ``""`` for shared data such as ``"worldpop"``, passed as the namespace).
        env_var: The package's own variable, e.g. ``"PYCENSUS_CACHE_DIR"``.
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
