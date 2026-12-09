"""Observation-only execution, graph grammar, and model complexity."""

import os

from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys
import warnings
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import make_interp_spline
from .smoothing import estimate_sigma, spline_axis

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path.cwd()
from .builder import Graph, render, operations, canonical
from .deduplicate import Analyzer
from .profile_rules import Profile

from .config import SETTINGS


def read(path):
    path = Path(path)
    if path.suffix == ".gz":
        import gzip

        with gzip.open(path, "rt", encoding="utf8") as file:
            return json.load(file)
    return json.loads(path.read_text(encoding="utf8"))


def initial_graph(case):
    """Read a runtime graph produced from the caller's declaration."""
    if not case.get("graph_path"):
        raise ValueError("Initialize the generic grammar before preparing numerical data")
    return read(case["graph_path"])


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")

    def convert(z):
        if isinstance(z, np.generic):
            return z.item()
        raise TypeError(type(z).__name__)

    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=convert),
        encoding="utf-8",
    )
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Data:

    def __init__(self, case, path_override=None, split_name=None):
        self.case = case
        self.split_name = split_name or 'unspecified'
        self.fields = case["fields"]
        self.coordinates = case["coordinates"]
        self.d = len(self.coordinates)
        if split_name:
            declared = path_override or case.get(f'{split_name}_npz')
        else:
            declared = path_override or case.get('data_path')
        if not declared:
            raise ValueError(f'Missing observation path for {self.split_name} split')
        path = Path(declared)
        if not path.is_absolute():
            path = WORKSPACE / path
        self.observation_sha256 = sha(path)
        expected_hash = case.get(f'{self.split_name}_sha256') if split_name else case.get('data_sha256')
        if expected_hash and sha(path) != expected_hash:
            raise ValueError("Observation hash changed")
        if path.suffix == ".mat":
            z = loadmat(path, variable_names=[*self.coordinates, "t", *self.fields])
        else:
            with np.load(path) as file:
                if set(file.files) != {*self.coordinates, "t", *self.fields}:
                    raise ValueError("Observation-only file required")
                z = {k: file[k].copy() for k in file.files}
        self.axes = [np.asarray(z[c]).ravel() for c in self.coordinates]
        self.t = np.asarray(z["t"]).ravel()
        self.full = {f: np.asarray(z[f], dtype=float) for f in self.fields}
        self.smoothing_audit = {}
        for field, observed in self.full.items():
            configured = case.get('noise_sigma', SETTINGS.get('noise_sigma', 'auto'))
            sigma = min(estimate_sigma(observed, axis) for axis in range(observed.ndim)) if configured == 'auto' else float(configured)
            value = observed.copy()
            if sigma > 0:
                for axis, grid in enumerate([*self.axes, self.t]):
                    value = spline_axis(grid, value, axis, sigma=sigma)
            self.full[field] = value
            self.smoothing_audit[field] = dict(sigma=sigma, degree=5, s_rule='n*sigma**2', interpolating=sigma==0)
        self.shape = next(iter(self.full.values())).shape
        assert self.shape == tuple((len(a) for a in self.axes)) + (len(self.t),)
        for a in self.axes:
            assert len(a) >= 6 and np.all(np.diff(a) > 0) and np.allclose(np.diff(a), np.diff(a)[0])
        self.idx = np.arange(len(self.t))
        self.values = self.full
        counts = [int(SETTINGS.get('windows_1d', 40))] if self.d == 1 else [4] * self.d
        self.phis = []
        for coord, count in zip(self.axes, counts):
            width = max(2 * (coord[-1] - coord[0]) / count, 6*(coord[1]-coord[0]))
            phi = np.zeros((len(coord), count))
            for j in range(count):
                center = coord[0] + (j + 0.5) * (coord[-1] - coord[0]) / count
                mask = np.abs(coord - center) < width / 2
                phi[mask, j] = np.sin(np.pi * (coord[mask] - center + width / 2) / width) ** 4
            self.phis.append(phi * (coord[1] - coord[0]))
        self.window_shape = tuple(counts)
        ft = {f: spline_axis(self.t, v, self.d, derivative=1) for f, v in self.full.items()}
        self.yfull = {f: self.window(v).ravel() for f, v in ft.items()}
        self.y = self.yfull
        self.scale = {f: float(np.mean(v * v)) + 1e-30 for f, v in self.y.items()}
        self.language = Graph(self.fields, self.coordinates).language
        self.profile = Profile(self.fields, self.coordinates)
        self.rawcache = OrderedDict()
        self.rawbytes = 0
        self.feature_cache = OrderedDict()
        self.featurebytes = 0
        self.fit_calls = 0
        self.feature_calls = 0
        self.fit_nfev = 0

    def window(self, a):
        value = a
        for axis, phi in enumerate(self.phis):
            value = np.moveaxis(np.tensordot(phi.T, value, axes=(1, axis)), 0, axis)
        return value

    @lru_cache(maxsize=65536)
    def parsed(self, text):
        return self.profile.validate(self.language.parse(text))

    @lru_cache(maxsize=65536)
    def params(self, e):
        if e.op == "Parameter":
            return frozenset([e.value])
        return frozenset().union(*(self.params(a) for a in e.args))

    def raw(self, e, p, full=False, memo=None):
        if memo is None:
            memo = {}
        if e in memo:
            return memo[e]
        independent = not self.params(e)
        cachekey = (e, full)
        if independent and cachekey in self.rawcache:
            self.rawcache.move_to_end(cachekey)
            return self.rawcache[cachekey]
        shape = self.shape
        op = e.op
        if op == "Field":
            out = (self.full if full else self.values)[e.value]
        elif op == "Coordinate":
            axis = self.d if e.value == "t" else self.coordinates.index(e.value)
            arr = (self.t if full else self.t[self.idx]) if axis == self.d else self.axes[axis]
            dims = [1] * (self.d + 1)
            dims[axis] = len(arr)
            out = arr.reshape(dims)
        elif op == "Parameter":
            out = p[e.value]
        elif op == "Constant":
            out = float(e.value)
        else:
            a = [self.raw(c, p, full, memo) for c in e.args]
            if op == "Add":
                out = a[0] + a[1]
            elif op == "Subtract":
                out = a[0] - a[1]
            elif op == "Multiply":
                out = a[0] * a[1]
            elif op == "Divide":
                out = a[0] / a[1]
            elif op == "Power":
                out = np.power(a[0], a[1])
            elif op == "Negate":
                out = -a[0]
            elif op == "PD":
                out = np.broadcast_to(a[0], shape)
                for axis, n in enumerate(e.value):
                    if n:
                        out = make_interp_spline(self.axes[axis], out, k=5, axis=axis)(
                            self.axes[axis], nu=n
                        )
            else:
                fn = {
                    "Exp": np.exp,
                    "Log": np.log,
                    "Sin": np.sin,
                    "Cos": np.cos,
                    "Tan": np.tan,
                    "ArcSin": np.arcsin,
                    "ArcCos": np.arccos,
                    "ArcTan": np.arctan,
                    "Sinh": np.sinh,
                    "Cosh": np.cosh,
                    "Tanh": np.tanh,
                    "ArcSinh": np.arcsinh,
                    "ArcCosh": np.arccosh,
                    "ArcTanh": np.arctanh,
                    "Sqrt": np.sqrt,
                    "CubeRoot": np.cbrt,
                    "Abs": np.abs,
                    "Sinc": lambda z: np.sinc(z / np.pi),
                }[op]
                out = fn(a[0])
        memo[e] = out
        if (
            independent
            and isinstance(out, np.ndarray)
            and (out.size > 1)
            and (op not in {"Field", "Coordinate"})
        ):
            self.rawcache[cachekey] = out
            self.rawbytes += out.nbytes
            while self.rawbytes > 64 * 1024**2 and self.rawcache:
                _, old = self.rawcache.popitem(last=False)
                self.rawbytes -= old.nbytes
        return out

    def feature(self, node, params, full=False):
        self.feature_calls += 1
        key = (node["expr"], tuple(map(float, params)), full)
        if key in self.feature_cache:
            self.feature_cache.move_to_end(key)
            return self.feature_cache[key]
        e = self.parsed(node["expr"])
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            out = np.broadcast_to(self.raw(e, dict(zip(node["params"], params)), full), self.shape)
        if not np.isfinite(out).all():
            raise ValueError("Feature outside finite execution domain")
        vec = self.window(out).ravel()
        if not np.isfinite(vec).all():
            raise ValueError("Nonfinite window feature")
        self.feature_cache[key] = vec
        self.featurebytes += vec.nbytes
        while self.featurebytes > 32 * 1024**2 and self.feature_cache:
            _, old = self.feature_cache.popitem(last=False)
            self.featurebytes -= old.nbytes
        return vec


def opcost(z, in_add=False):
    if z.is_Atom:
        return 0
    if z.func.__name__.startswith("PD_"):
        directions = sum((int(n) > 0 for n in z.func.__name__[3:].split("_")))
        return 2 * directions + opcost(z.args[0])
    if z.is_Add:
        return len(z.args) - 1 + sum((opcost(a, True) for a in z.args))
    if z.is_Mul:
        return len(z.args) - 1 - int(in_add and z.args[0] == -1) + sum((opcost(a) for a in z.args))
    if z.is_Pow:
        return 2 + sum((opcost(a) for a in z.args))
    return 1 + sum((opcost(a) for a in z.args))


def complexity(nodes, registry, shared=False):
    cost = 0
    parameters = set()
    for i, n in enumerate(nodes):
        z = registry.info(n["id"]).value
        if not n.get("fixed_coefficient", False):
            _, z = z.as_independent(*registry.analyzer.physical, as_Add=False)
            cost += 1 + int(z != 1)
        cost += opcost(z)
        for p in z.free_symbols - registry.analyzer.physical:
            parameters.add(str(p) if shared else (i, str(p)))
    return max(1, cost + len(parameters) + max(0, len(nodes) - 1))
