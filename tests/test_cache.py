"""The shared cache root: explicit folder > set in the program > environment variable > temporary folder."""
import geohierarchy.cache as gc


def test_cache_root_resolution(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "_root", None)
    monkeypatch.delenv(gc.CACHE_ENV_VAR, raising=False)
    assert gc.get_cache_dir("worldpop", create=False).parts[-2:] == ("ptlos-cache", "worldpop")   # temporary folder
    monkeypatch.setenv(gc.CACHE_ENV_VAR, str(tmp_path / "env"))
    assert gc.get_cache_dir("a/b", create=False) == tmp_path / "env" / "a" / "b"
    gc.set_cache_root(tmp_path / "set")
    assert gc.get_cache_dir("a", create=False) == (tmp_path / "set").resolve() / "a"
    import os
    assert os.environ[gc.CACHE_ENV_VAR] == str((tmp_path / "set").resolve())   # child processes use it too
    assert gc.get_cache_dir("a", tmp_path / "x", create=False) == tmp_path / "x"   # explicit folder wins and gets no namespace
    d = gc.get_cache_dir("new/ns")
    assert d.is_dir()


def test_package_priority(tmp_path, monkeypatch):
    import geohierarchy.cache as c
    monkeypatch.setattr(c, "_root", None)
    monkeypatch.setattr(c, "_package_roots", {})
    monkeypatch.delenv("PYCENSUS_CACHE_DIR", raising=False)
    monkeypatch.delenv("PTLOS_CACHE_DIR", raising=False)
    f = lambda **k: c.package_cache_dir("pycensus", "PYCENSUS_CACHE_DIR", "usa", create=False, **k)
    monkeypatch.setenv("PTLOS_CACHE_DIR", str(tmp_path / "e_all"))
    assert f() == tmp_path / "e_all" / "pycensus" / "usa"
    monkeypatch.setenv("PYCENSUS_CACHE_DIR", str(tmp_path / "e_own"))
    assert f() == tmp_path / "e_own" / "usa"
    monkeypatch.setattr(c, "_root", (tmp_path / "root").resolve())   # set in the program beats the variables
    assert f() == (tmp_path / "root").resolve() / "pycensus" / "usa"
    monkeypatch.setitem(c._package_roots, "PYCENSUS_CACHE_DIR", (tmp_path / "own").resolve())
    assert f() == (tmp_path / "own").resolve() / "usa"
    assert c.package_cache_dir("", "PYCENSUS_CACHE_DIR", "worldpop", create=False) == (tmp_path / "own").resolve() / "worldpop"
    assert f(cache_dir=tmp_path / "x") == tmp_path / "x"
