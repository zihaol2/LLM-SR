"""Observed trajectories with time last; no problem registry or reference laws."""
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Mapping
import re
import numpy as np


def _array(value):
    result = np.array(value, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Observed trajectories must contain only finite numbers")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Trajectory:
    """Time samples and anonymous observations on a Cartesian spatial grid.

    Fields are named ``u0``, ``u1``, ...; spatial coordinates are named
    ``x``, ``y``, ``z`` in that order. An ODE has no spatial coordinates.
    A field has shape ``(nx, ..., nt)`` for a PDE or ``(nt,)`` for an ODE.
    At least six samples on every axis support fifth-degree spline derivatives.
    """

    t: np.ndarray
    fields: Mapping[str, np.ndarray]
    coordinates: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        t = _array(self.t)
        if t.ndim != 1 or len(t) < 6 or not np.all(np.diff(t) > 0):
            raise ValueError("t must be one-dimensional, strictly increasing, with >=6 samples")
        if not self.fields or any(not re.fullmatch(r"u\d+", name) for name in self.fields):
            raise ValueError("Supply anonymous fields named u0, u1, ...")
        if set(self.fields) != {f"u{i}" for i in range(len(self.fields))}:
            raise ValueError("Field indices must start at zero and be contiguous")
        if len(self.coordinates) > 3 or set(self.coordinates) != set(("x", "y", "z")[:len(self.coordinates)]):
            raise ValueError("Use zero to three spatial coordinates named x, y, z")
        coordinates = {name: _array(self.coordinates[name]) for name in ("x", "y", "z") if name in self.coordinates}
        for name, axis in coordinates.items():
            if (axis.ndim != 1 or len(axis) < 6 or not np.all(np.diff(axis) > 0)
                    or not np.allclose(np.diff(axis), np.diff(axis)[0])):
                raise ValueError(f"{name} must be an increasing uniform grid with >=6 samples")
        shape = tuple(len(axis) for axis in coordinates.values()) + (len(t),)
        fields = {f"u{i}": _array(self.fields[f"u{i}"]) for i in range(len(self.fields))}
        if any(value.shape != shape for value in fields.values()):
            raise ValueError(f"Every field must have shape {shape}, with time last")
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "coordinates", coordinates)

    @classmethod
    def from_npz(cls, path):
        """Load only t, anonymous fields, and coordinate vectors; no object arrays."""
        with np.load(Path(path), allow_pickle=False) as data:
            names = set(data.files)
            if "t" not in names or any(not (name == "t" or name in ("x", "y", "z") or re.fullmatch(r"u\d+", name)) for name in names):
                raise ValueError("NPZ must contain only observations and their axes")
            return cls(data["t"], {name: data[name] for name in names if re.fullmatch(r"u\d+", name)},
                       {name: data[name] for name in ("x", "y", "z") if name in names})

    def _save(self, path):
        np.savez(path, t=self.t, **self.coordinates, **self.fields)


def validate_pair(train, val):
    if not isinstance(train, Trajectory) or not isinstance(val, Trajectory):
        raise TypeError("train and val must be separate Trajectory objects")
    if list(train.fields) != list(val.fields) or list(train.coordinates) != list(val.coordinates):
        raise ValueError("Train and Val must declare the same fields and coordinates")
    for name in train.coordinates:
        if not np.array_equal(train.coordinates[name], val.coordinates[name]):
            raise ValueError("Train and Val must use the same spatial grid")
    distances = []
    for name in train.fields:
        a, b = train.fields[name][..., 0].ravel(), val.fields[name][..., 0].ravel()
        distances.append(np.linalg.norm(a-b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-30))
    if max(distances) <= 1e-6:
        raise ValueError("Train and Val must have distinguishable initial conditions")
