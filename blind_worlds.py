"""Examiner-only Box2D generator. Noise and observation cutoffs belong to the harness."""
import ctypes as ct

import numpy as np

from worlds import F, I, lib

TRAIN_FAMILIES = ("damper", "delay", "decay")
EVAL_ONLY_FAMILIES = ("long", "coupled", "nonlinear")
_FAMILIES = TRAIN_FAMILIES + EVAL_ONLY_FAMILIES
_IMPACTS = 24

lib.hs_blind.argtypes = [ct.c_int, ct.c_int, I, F, F, F]
lib.hs_blind.restype = ct.c_int


def generate(seed, n, family):
    """Return clean [launch, 24 impact readings] and aggregate numerical checks.

    Parameters stay private. The audit measures pre-edit Box2D errors and drift
    in the tangential energy budget including hidden storage and modeled losses.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 100000:
        raise ValueError("n must be an integer in [1, 100000]")
    if not isinstance(family, str) or family not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}")
    n = int(n)
    rng = np.random.default_rng(seed)
    # Each parameter row holds launch, c, three frequencies or phase gain,
    # and three amplitude retention factors. Unused entries have safe defaults.
    params = np.zeros((n, 8), np.float32)
    params[:, 0] = rng.uniform(.6, 1.6, n) * rng.choice([-1, 1], n)
    params[:, 1] = rng.uniform(.35, .85, n)
    params[:, 5:] = 1
    size = np.zeros(n, np.int32)
    if family in ("delay", "decay", "long"):
        lo = 5 if family == "long" else 1
        size[:] = rng.integers(lo, lo + 4, n)
        if family == "decay":
            params[:, 5] = rng.uniform(.62, .91, n)
    elif family == "coupled":
        size[:] = rng.integers(2, 4, n)
        params[:, 2:5] = rng.uniform([.26, .97, 1.82], [.65, 1.43, 2.4], (n, 3))
        params[:, 5:] = rng.uniform(.94, .99, (n, 3))
    elif family == "nonlinear":
        size[:] = 1
        params[:, 2] = rng.uniform(.35, .8, n)

    clean = np.empty((n, _IMPACTS + 1), np.float32)
    diag = np.zeros(3, np.float32)
    code = lib.hs_blind(n, _FAMILIES.index(family), size, params, clean, diag)
    if code:
        raise RuntimeError(("hs_blind", family, code, diag.tolist()))
    if not np.isfinite(clean).all() or not np.isfinite(diag).all():
        raise ValueError("Nonfinite simulation output")
    if np.any(np.abs(clean) > np.abs(clean[:, :1]) + 1e-4) or diag.max() > 1e-4:
        raise RuntimeError(("Simulation drift exceeded tolerance", family, diag.tolist()))
    return clean, dict(impacts=n * _IMPACTS, max_normal_error=float(diag[0]),
                       max_tangent_error=float(diag[1]), max_energy_balance_error=float(diag[2]))

