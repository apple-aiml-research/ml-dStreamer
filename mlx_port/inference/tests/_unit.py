#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Small test helpers on top of the standard library's unittest.

The test modules are written as plain functions with decorators, and this module turns them
into unittest cases:

  @fixture(scope=..., params=..., autouse=...)   named fixtures, injected by argument name;
                                                 "session" ones are built once and cached,
                                                 generator fixtures run their teardown after
                                                 the test, a fixture with params multiplies
                                                 every test that uses it
  @mark.parametrize("a,b", [...])                one case per value (stacked = cartesian product)
  raises(Exc), approx(x, rel=..), skip(msg), fail(msg), importorskip(name)
  built-in fixtures: tmp_path (fresh temp dir), monkeypatch (.setattr, undone after the
  test), capsys (.readouterr().out/.err of what the test printed), request (.param of the
  fixture being built)

Each test module ends with `load_tests = load_tests_for(__name__)`; shared fixtures live in
_fixtures.py. Run with:

    PYTHONPATH=. python -m unittest discover -s mlx_port/inference/tests -t . -p "test_*.py"
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import itertools
import math
import pathlib
import sys
import tempfile
import types
import unittest

SkipTest = unittest.SkipTest


def skip(msg: str = ""):
    raise unittest.SkipTest(msg)


def fail(msg: str = ""):
    raise AssertionError(msg)


def importorskip(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise unittest.SkipTest(f"{name} unavailable: {e}") from e


@contextlib.contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"did not raise {getattr(exc, '__name__', exc)}")


class approx:
    """Scalar comparison with a relative (default 1e-6) and absolute (default 1e-12) tolerance."""

    def __init__(self, expected, rel=None, abs=None):
        self.expected, self.rel, self.abs = float(expected), rel, abs

    def __eq__(self, other):
        rel = 1e-6 if self.rel is None else self.rel
        tol = max(rel * math.fabs(self.expected), 1e-12 if self.abs is None else self.abs)
        return math.fabs(float(other) - self.expected) <= tol

    def __repr__(self):
        return f"approx({self.expected})"


def fixture(fn=None, *, scope="function", params=None, autouse=False):
    def wrap(f):
        f._fixture = {"scope": scope, "params": params, "autouse": autouse}
        return f
    return wrap(fn) if fn is not None else wrap


def parametrize(argnames, argvalues):
    names = [n.strip() for n in argnames.split(",")] if isinstance(argnames, str) else list(argnames)

    def wrap(f):
        f.__dict__.setdefault("_params", []).insert(0, (names, list(argvalues)))
        return f
    return wrap


mark = types.SimpleNamespace(parametrize=parametrize)


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, value):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def undo(self):
        for obj, name, old in reversed(self._undo):
            setattr(obj, name, old)
        self._undo.clear()


class _Capture:
    """Redirects stdout/stderr for the test; readouterr() returns what was written since the
    last call."""

    def __init__(self, stack):
        self._out, self._err = io.StringIO(), io.StringIO()
        stack.enter_context(contextlib.redirect_stdout(self._out))
        stack.enter_context(contextlib.redirect_stderr(self._err))

    def readouterr(self):
        res = types.SimpleNamespace(out=self._out.getvalue(), err=self._err.getvalue())
        for buf in (self._out, self._err):
            buf.seek(0)
            buf.truncate()
        return res


_SESSION: dict = {}


def _fixtures_of(mod) -> dict:
    found = {}
    for src in (importlib.import_module(__package__ + "._fixtures"), mod):
        found.update({n: f for n, f in vars(src).items() if callable(f) and hasattr(f, "_fixture")})
    return found


def _args(fn) -> list[str]:
    return list(inspect.signature(fn).parameters)


def _param_fixtures(names, fixtures, seen=None) -> list[str]:
    """Parametrized fixtures reachable from `names`, in a stable order."""
    seen = set() if seen is None else seen
    out = []
    for n in names:
        if n in seen or n not in fixtures:
            continue
        seen.add(n)
        f = fixtures[n]
        out += _param_fixtures(_args(f), fixtures, seen)
        if f._fixture["params"]:
            out.append(n)
    return out


class _Ctx:
    def __init__(self, fixtures, fparams, stack):
        self.fixtures, self.fparams, self.stack = fixtures, fparams, stack
        self.values: dict = {}

    def get(self, name, _for=None):
        if name == "tmp_path":
            return pathlib.Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        if name == "monkeypatch":
            mp = _MonkeyPatch()
            self.stack.callback(mp.undo)
            return mp
        if name == "capsys":
            return _Capture(self.stack)
        if name == "request":
            return types.SimpleNamespace(param=self.fparams.get(_for))
        if name in self.values:
            return self.values[name]
        f = self.fixtures[name]
        scope = f._fixture["scope"]
        key = (name, tuple((p, self.fparams[p]) for p in _param_fixtures([name], self.fixtures)))
        if scope == "session" and key in _SESSION:
            v = _SESSION[key]
            if isinstance(v, unittest.SkipTest):
                raise v
            return v
        try:
            kwargs = {a: self.get(a, _for=name) for a in _args(f)}
            if inspect.isgeneratorfunction(f):
                gen = f(**kwargs)
                v = next(gen)
                self.stack.callback(lambda g=gen: next(g, None))
            else:
                v = f(**kwargs)
        except unittest.SkipTest as e:
            if scope == "session":
                _SESSION[key] = e
            raise
        if scope == "session":
            _SESSION[key] = v
        self.values[name] = v
        return v


def _case_id(names, values) -> str:
    return "-".join(str(v) for v in values)


def load_tests_for(modname: str):
    """A unittest load_tests() that turns the module's test_* functions into test cases."""

    def load_tests(loader, standard_tests, pattern):
        mod = sys.modules[modname]
        fixtures = _fixtures_of(mod)
        autouse = [n for n, f in fixtures.items() if f._fixture["autouse"] and n in vars(mod)]
        cls = type(modname.rsplit(".", 1)[-1], (unittest.TestCase,), {"__module__": modname})
        tests = [f for n, f in vars(mod).items() if n.startswith("test_") and inspect.isfunction(f)
                 and f.__module__ == modname]
        for fn in tests:
            groups = getattr(fn, "_params", [])
            pnames = [n for names, _ in groups for n in names]
            pf = _param_fixtures(autouse + [a for a in _args(fn) if a not in pnames], fixtures)
            axes = [[(names, v if len(names) > 1 else (v,)) for v in vals] for names, vals in groups]
            axes += [[([p], (v,)) for v in fixtures[p]._fixture["params"]] for p in pf]
            for combo in itertools.product(*axes) if axes else [()]:
                case, fparams, ids = {}, {}, []
                for names, values in combo:
                    target = fparams if names[0] in pf else case
                    target.update(zip(names, values))
                    ids.append(_case_id(names, values))

                def method(self, fn=fn, case=case, fparams=fparams):
                    with contextlib.ExitStack() as stack:
                        ctx = _Ctx(fixtures, fparams, stack)
                        for a in autouse:
                            ctx.get(a)
                        kwargs = {a: case[a] if a in case else ctx.get(a) for a in _args(fn)}
                        fn(**kwargs)

                name = fn.__name__ + (f"[{','.join(ids)}]" if ids else "")
                setattr(cls, name, method)
        return loader.loadTestsFromTestCase(cls)

    return load_tests
