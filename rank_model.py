"""Clean, per-trajectory realization and forecasting baseline.

For C_t = u_t / u_0 the 9 by 9 defect is the Schur complement of C_0
in the 10 by 10 Hankel matrix. Its rank estimates the *observable* order
minus one for this linear, initially empty delay family. It cannot reveal
unexcited modes or identify a unique physical mechanism. The absolute
threshold is fixed for clean observations, with no noise calibration.
"""
import numpy as np

TOL = 1e-3


def _forecast(prefix):
    """Accept only u_0 through u_18. Fit each row independently."""
    u = np.asarray(prefix, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 19 or np.any(u[:, 0] == 0):
        raise ValueError("Expected 19 observations per row and nonzero u_0")
    c = u / u[:, :1]
    i = np.arange(1, 10)
    defect = c[:, i[:, None] + i] - c[:, i, None] * c[:, None, i]
    singular = np.linalg.svd(defect, compute_uv=False)
    rank = (singular > TOL).sum(axis=1)
    # Restart the first-impact ratio forecast at the same observed endpoint.
    ratio = u[:, -1:] * c[:, 1:2] ** np.arange(1, 7)
    history = np.empty((len(u), 25))
    history[:, :19] = u
    for row, r in enumerate(rank):
        d = int(r) + 1
        windows = np.lib.stride_tricks.sliding_window_view(u[row], d + 1)
        # No intercept. For rank 9 this returns the minimum-norm solution.
        coef = np.linalg.lstsq(windows[:, :-1], windows[:, -1], rcond=None)[0]
        for t in range(19, 25):
            history[row, t] = history[row, t-d:t] @ coef
    return rank, history[:, 19:], ratio


def evaluate(raw):
    """Score six recursive predictions in original velocity units squared."""
    trace = np.asarray(raw["trace"], dtype=np.float64)
    if (trace.ndim != 2 or trace.shape[1] != 25 or not len(trace)
            or not np.isfinite(trace).all()):
        raise ValueError("Expected finite, nonempty trace [N,25]")
    rank, ar, ratio = _forecast(trace[:, :19])
    k = np.asarray(raw["k"])
    if k.shape != rank.shape:
        raise ValueError("Expected one k per trace")
    target = trace[:, 19:]
    ar_mse = np.mean((ar - target)**2, axis=1)
    ratio_mse = np.mean((ratio - target)**2, axis=1)

    def summary(mask):
        return {
            "n": int(mask.sum()),
            "order_accuracy": float(np.mean(rank[mask] == k[mask])),
            "blind_ar_mse": float(ar_mse[mask].mean()),
            "blind_ratio_mse": float(ratio_mse[mask].mean()),
        }

    damper, hidden = k == 0, k > 0
    fp = int(np.count_nonzero(rank[damper]))
    return {
        "observed_impacts": 18,
        "forecast_impacts": 6,
        "absolute_svd_tolerance": TOL,
        **summary(np.ones(len(k), dtype=bool)),
        "hidden_order_accuracy": summary(hidden)["order_accuracy"] if hidden.any() else None,
        "damper_false_positives": fp,
        "damper_false_positive_rate": fp / int(damper.sum()) if damper.any() else None,
        "by_k": {str(int(j)): summary(k == j) for j in np.unique(k)},
    }
