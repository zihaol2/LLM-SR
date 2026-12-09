"""Observation-only noise estimation and axiswise quintic smoothing."""
import math
import numpy as np
from scipy.interpolate import UnivariateSpline, make_interp_spline


def estimate_sigma(values, axis, relative_floor=1e-3):
    if values.shape[axis] < 7:
        return 0.0
    differences = np.diff(values, n=6, axis=axis)
    median = float(np.median(differences))
    sigma = float(np.median(np.abs(differences-median)) / (0.67448975*math.sqrt(924)))
    signal = float(np.std(values))
    return sigma if sigma > relative_floor*max(signal, 1e-30) else 0.0


def spline_axis(axis_values, values, axis, sigma=0.0, derivative=0):
    """s=n*sigma²; exactly interpolating when sigma=0. Degree is five."""
    n = len(axis_values)
    if n < 6:
        raise ValueError('Quintic spline requires at least six observations per axis')
    if sigma == 0:
        return make_interp_spline(axis_values, values, k=5, axis=axis)(axis_values, nu=derivative)
    moved = np.moveaxis(values, axis, 0)
    matrix = moved.reshape(n, -1)
    result = np.empty_like(matrix)
    for column in range(matrix.shape[1]):
        spline = UnivariateSpline(axis_values, matrix[:, column], k=5, s=n*sigma*sigma)
        result[:, column] = spline(axis_values, nu=derivative)
    return np.moveaxis(result.reshape(moved.shape), 0, axis)
