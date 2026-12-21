"""Block-start calibration of base-pair weights for active foraging."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
from pathlib import Path
import warnings

import numpy as np


def _target(p, floor):
    """Minimize KL(target || p) subject to the forced presentation floors."""
    # Fix bins that cannot be reduced further, then share the remaining mass
    # in the original proportions. Clipping followed by normalizing all bins
    # would incorrectly reduce some probabilities below their floors.
    scale = 1.0
    while True:
        fixed = p * scale <= floor
        if fixed.all():
            return floor.copy()
        new_scale = (1.0 - floor[fixed].sum()) / p[~fixed].sum()
        if new_scale >= scale - 1e-15:
            return np.maximum(new_scale * p, floor)
        scale = new_scale


@lru_cache(maxsize=2)
def _integration_nodes(order):
    return np.polynomial.laguerre.laggauss(order)


def _more_than_two(w, r, count):
    """Inclusions and collision probabilities for larger choice arrays.

    Successive weighted draws have the order of independent exponential
    clocks with rates w. At time t, after factoring out exp(-t), an earlier
    arrival contributes exp(w*t)-1. Integrate the probabilities of at most
    count-1 earlier arrivals with Gauss-Laguerre quadrature. Prefix/suffix
    products exclude each possible first draw without enumerating arrays.
    """
    # Concentrated maps give longer waiting times for the last few draws.
    top_mass = np.partition(w, 1 - count)[1 - count:].sum()
    t, weights = _integration_nodes(32 if top_mass < 0.65 else 96)
    odds = np.expm1(t[:, None] * w)

    def prefixes(x, rates):
        # Coefficient k counts k earlier arrivals. The marked coefficients
        # also select one arriving reference, weighted by its forcing rate.
        def before(values):
            result = np.empty_like(values)
            result[:, 0] = 0
            np.cumsum(values[:, :-1], axis=1, out=result[:, 1:])
            return result

        terms = [np.ones_like(x)]
        marked = [before(terms[0] * rates)]
        for k in range(1, count):
            terms.append(before(x * terms[-1]))
            if k < count - 1:
                marked.append(before(rates * terms[-1] + x * marked[-1]))
        return terms, marked

    left, left_ref = prefixes(odds, w * r)
    right, right_ref = prefixes(odds[:, ::-1], (w * r)[::-1])
    included = collision = suffix = suffix_ref = 0
    for k in range(count):
        suffix = suffix + right[k][:, ::-1]
        included = included + left[count - 1 - k] * suffix
        if k < count - 1:
            suffix_ref = suffix_ref + right_ref[k][:, ::-1]
            j = count - 2 - k
            collision = collision + left_ref[j] * suffix + left[j] * suffix_ref
    # After first draw i, the remaining clocks have total rate 1-w_i.
    def integrate(values):
        return np.einsum("t,ti->i", weights, values)

    return w * integrate(included), integrate(collision * (1 + odds))


def expected_frequencies(w, r, ref_prob, num_afc):
    """Expected share of all displayed slots for each shape-major base pair.

    r is the distribution over a whole reference permutation. ref_prob is
    the probability of replacing the first option on each attempt.
    """
    if num_afc == 1:
        return (1 - ref_prob) * w + ref_prob * r
    support = np.count_nonzero(w)
    if support < num_afc:
        # The worker falls back to independent draws with replacement.
        # replace_first moves the displaced draw into the first collision.
        absent = (1 - w) ** (num_afc - 1)
        return w + ref_prob / num_afc * (r * absent - w * (r @ absent))
    if support == num_afc:
        # Every supported pair occurs exactly once before substitution.
        outside = r * (w == 0)
        return ((w > 0) + ref_prob * (outside - w * outside.sum())) / num_afc
    if num_afc == 2:
        # Exact O(number of pairs) calculation for the ephys configuration.
        odds = w / (1 - w)
        included = w * (1 + odds.sum() - odds)
        collision = (w @ r - w * r) / (1 - w)
    else:
        included, collision = _more_than_two(w, r, num_afc)

    # Replacement changes the set only when the reference was absent.
    # Conditional on i drawn first, the reference was either i, one of
    # the later draws (collision), or absent, in which case i is removed.
    added = r * (1 - included)
    removed = w * (1 - r - collision)
    return (included + ref_prob * (added - removed)) / num_afc


def correct_frequencies(p, r, ref_prob, num_afc):
    """Find worker weights whose displayed frequencies match the KL target."""
    forced = ref_prob / num_afc
    if forced == 1:
        return p.copy(), r.copy()
    floor = forced * r
    target = _target(p, floor)
    desired = target - floor
    w = desired / (1 - forced)
    distinct = np.count_nonzero(p) >= num_afc
    # The independent-draw solution is already close on a 36 x 36 grid.
    # Correct the small residual due to exclusions and collision swaps.
    best = None
    best_error = np.inf
    for _ in range(64):
        # Do not cause the worker to start drawing duplicate options.
        if distinct and np.count_nonzero(w) < num_afc:
            break
        w /= w.sum()
        actual = expected_frequencies(w, r, ref_prob, num_afc)
        if not np.isclose(actual.sum(), 1, rtol=0, atol=1e-9):
            break
        residual = target - actual
        if np.max(np.abs(residual)) < 1e-12:
            return w, actual
        error = np.abs(residual).sum()
        if error < best_error:
            best, best_error = (w, actual), error
        # Scale the ordinary contribution only. This keeps positive weights
        # positive even when a pair is well above its target.
        ordinary = actual - floor
        w = w * np.divide(desired, ordinary, out=np.ones_like(w), where=ordinary > 0)
    # On a small or concentrated grid, sampling distinct pairs can make even
    # the floor-adjusted target impossible (e.g. three choices from three pairs).
    uncorrected = expected_frequencies(p, r, ref_prob, num_afc)
    if abs(uncorrected.sum() - 1) < 1e-9 and (
            best is None or np.abs(uncorrected - p).sum() < np.abs(best[1] - p).sum()):
        best = p.copy(), uncorrected
    if best is None:
        raise ValueError("Unable to estimate display probabilities for this frequency map")
    warnings.warn("The reference frequency target was not reached. Using the closest sampled weights.",
                  RuntimeWarning)
    return best


def frequency_correction(path: Path, rows, *, definition_id, n_shapes, n_colors,
                         ref_prob, num_afc, cached=None):
    """Read the selected map once. Validate cached weights against actual inputs."""
    data = path.read_bytes()
    inputs = dict(definition_id=definition_id, frequency_sha256=hashlib.sha256(data).hexdigest(),
                  n_shapes=n_shapes, n_colors=n_colors, ref_prob=ref_prob, num_afc=num_afc)
    if cached and cached.get("inputs") == inputs:
        return {**cached, "source_frequency_file": str(path)}

    p = np.loadtxt(io.BytesIO(data), skiprows=1, delimiter=",", usecols=0, ndmin=1)
    if len(p) != n_shapes * n_colors or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f"Invalid frequency space for {n_shapes} shapes and {n_colors} colors: {path}")
    if not 1 <= num_afc <= len(p):
        raise ValueError("num_afc must be between 1 and the number of base pairs")
    if p.sum() == 0:
        p.fill(1.0)
    p /= p.sum()
    indices = [row["shape_index"] * n_colors + row["color_index"] for row in rows]
    r = np.bincount(indices, minlength=len(p)) / len(rows)
    w, expected = correct_frequencies(p, r, ref_prob, num_afc)
    return dict(inputs=inputs, source_frequency_file=str(path),
                corrected_probabilities=w.tolist(), expected_probabilities=expected.tolist(),
                total_variation_distance=float(np.abs(expected - p).sum() / 2))
