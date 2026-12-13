"""Label-free subspace baseline for short, uniformly spaced scalar observations.

Assumes a sum of distinct non-growing modes with independent additive
sensor noise of known scale. The returned order is an observable linear
dimension less one, limited by prefix length, signal strength and mode
separation. It does not count the physical degrees of freedom.
"""
import numpy as np


def _fit(poles, obs, sd, unit):
    """Fit amplitudes analytically and refine conjugate frequencies."""
    length = obs.shape[1]
    time = np.arange(25)[None, :, None]
    if unit:
        poles = np.exp(1j * np.angle(poles))
    # Refine near the ESPRIT frequencies without changing real poles.
    can_rotate = np.abs(poles.imag) > 1e-10
    iterations = 2 if can_rotate.any() else 0
    best = np.full(len(obs), np.inf)
    pred = np.zeros((len(obs), 6))
    for step in range(iterations + 1):
        basis = poles[:, None, :] ** time
        design = basis[:, :length]
        inv = np.linalg.pinv(design, rcond=1e-6)
        amp = inv @ obs[:, :, None]
        fit = (basis @ amp).real[:, :, 0]
        err = obs - fit[:, :length]
        rss = (err**2).sum(axis=1)
        better = rss < best
        best[better] = rss[better]
        pred[better] = fit[better, 19:25]
        if step == iterations:
            break
        # Project the phase derivatives off the fitted amplitudes. The
        # derivatives for conjugate poles are opposite, so the two angles
        # move symmetrically in this regularized Gauss-Newton update.
        jac = -time[:, :length] * (design * amp.swapaxes(1, 2)).imag
        jac *= can_rotate[:, None, :]
        jac -= (design @ (inv @ jac)).real
        jt = jac.swapaxes(1, 2)
        gram = jt @ jac
        floor = 1e-12 * np.max(gram, axis=(1, 2), keepdims=True)
        ridge = ((length * max(sd, 1e-8))**2 + floor) * np.eye(poles.shape[1])
        delta = np.linalg.solve(gram + ridge, jt @ err[:, :, None])[:, :, 0]
        poles = poles * np.exp(1j * np.clip(delta, -0.5/length, 0.5/length))
    return pred, best


def forecast(prefix, sd):
    """Use columns 0..L-1 to predict 19..24. Return predictions, extra order."""
    y = np.asarray(prefix, dtype=np.float64)
    sd = float(sd)
    if (y.ndim != 2 or not 5 <= y.shape[1] <= 19 or not np.isfinite(y).all()
            or not np.isfinite(sd) or sd < 0):
        raise ValueError("Expected finite prefix [N,5..19] and nonnegative sensor sd")
    length = y.shape[1]
    # A tall or square Hankel matrix uses each measurement without padding.
    hankel = np.lib.stride_tricks.sliding_window_view(y, (length + 1)//2, axis=1)
    u, s, _ = np.linalg.svd(hankel, full_matrices=False)
    # Empirical noise-only Hankel norm threshold for iid Gaussian errors.
    # The relative floor also protects exact or quantized inputs.
    cutoff = np.maximum(2.3 * np.sqrt(length) * sd, 1e-6 * s[:, :1])
    dim = (s > cutoff).sum(axis=1).clip(1, length//2)
    prediction = np.empty((len(y), 6))
    for d in np.unique(dim):
        rows = dim == d
        sub = u[rows, :, :d]
        shift = np.linalg.pinv(sub[:, :-1], rcond=1e-6) @ sub[:, 1:]
        poles = np.linalg.eigvals(shift)
        poles /= np.maximum(1, np.abs(poles))
        free, rss = _fit(poles, y[rows], sd, unit=False)
        fixed, rss_unit = _fit(poles, y[rows], sd, unit=True)
        # Known-variance BIC-style penalty for each freely estimated radius.
        # This is approximate because ESPRIT is a subspace estimator.
        radii = (poles.imag >= 0).sum(axis=1)
        use_unit = rss_unit <= rss + radii * sd**2 * np.log(length)
        predicted = np.where(use_unit[:, None], fixed, free)
        # Stop near-coincident modes with cancelling coefficients from
        # producing very large extrapolations after an uninformative prefix.
        envelope = 3 * (np.max(np.abs(y[rows]), axis=1, keepdims=True) + sd)
        prediction[rows] = np.clip(predicted, -envelope, envelope)
    return prediction, dim - 1
