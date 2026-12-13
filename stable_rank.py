"""Noise-aware Hankel order estimation and ESPRIT forecasting.

Assume a short sum of distinct, non-growing exponential modes observed with
independent additive sensor errors. The noise scale is supplied externally
in velocity units. Order means observable linear dimension minus one, and
is identifiable here only up to eight. Weak modes can fall below threshold.
"""
import numpy as np


def _fit(modes, obs):
    """Estimate amplitudes on the prefix and evaluate the same modes ahead."""
    basis = modes[:, None, :] ** np.arange(25)[None, :, None]
    amp = np.linalg.pinv(basis[:, :19], rcond=1e-6) @ obs[:, :, None]
    fitted = (basis @ amp).real[:, :, 0]
    rss = np.square(fitted[:, :19] - obs).sum(axis=1)
    return fitted[:, 19:], rss


def forecast(prefix, sd):
    """Return hidden order [N] and predicted velocities [N,6] from u_0..u_18."""
    y = np.asarray(prefix, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 19 or not np.isfinite(y).all():
        raise ValueError("Expected finite prefix [N,19]")
    sd = float(sd)
    if not np.isfinite(sd) or sd < 0:
        raise ValueError("Expected a finite nonnegative noise standard deviation")

    # Retaining u_0 in the Hankel matrix avoids noisy division. For u_0 != 0
    # the clean rank is one plus that of the normalized Schur complement.
    h = np.lib.stride_tricks.sliding_window_view(y, 10, axis=1)
    u, singular, _ = np.linalg.svd(h)
    # A 10x10 Hankel matrix from 19 independent standard Gaussian draws has
    # empirical 99.9th percentile operator norm about 9.6. Round up to 10.
    # The relative floor suppresses float32 roundoff on clean trajectories.
    cutoff = np.maximum(10 * sd, 1e-6 * singular[:, :1])
    # The shifted subspaces have only nine rows. Keep one visible mode.
    dim = (singular > cutoff).sum(axis=1).clip(1, 9)

    pred = np.empty((len(y), 6))
    for d in np.unique(dim):
        mask = dim == d
        subspace = u[mask, :, :d]
        shift = np.linalg.pinv(subspace[:, :-1], rcond=1e-6) @ subspace[:, 1:]
        poles = np.linalg.eigvals(shift)
        poles /= np.maximum(1.0, np.abs(poles))
        stable, rss = _fit(poles, y[mask])
        periodic, rss_unit = _fit(np.exp(1j * np.angle(poles)), y[mask])

        # BIC-style comparison using known Gaussian variance. Conjugate
        # pairs share one radius. This is a selection heuristic since the
        # frequencies are subspace estimates, not maximum-likelihood fits.
        radii = (poles.imag >= 0).sum(axis=1)
        prefer_unit = rss_unit <= rss + sd**2 * np.log(19) * radii
        pred[mask] = np.where(prefer_unit[:, None], periodic, stable)
    return dim - 1, pred
