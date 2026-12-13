"""Blind three-rail baseline, with column velocity maps in a common screen frame.

The trace screen assumes three linear reflections. Its fixed threshold is a
diagnostic, not a confidence bound or a test of arbitrary physical laws.
"""
import numpy as np

TRACE_LIMIT = 0.05
PAIR_TOL = 0.02
MIN_SV_RATIO = 1e-6


def _auc(score, positive):
    """Probability that a positive outranks a negative, splitting ties."""
    n_pos = int(positive.sum())
    n_neg = len(score) - n_pos
    if not n_pos or not n_neg:
        return None
    _, group = np.unique(score, return_inverse=True)
    neg = np.bincount(group[~positive], minlength=int(group.max()) + 1)
    below = neg.cumsum() - 0.5 * neg
    return float(below[group[positive]].mean() / n_neg)


def _metric_checks(r):
    # For an involution R, R.T G R = G iff G R is symmetric. Each rail
    # contributes one constraint on (G11, sqrt(2) G12, G22).
    root2 = np.sqrt(2.0)
    rows = np.stack((r[..., 0, 1], (r[..., 1, 1] - r[..., 0, 0]) / root2,
                     -r[..., 1, 0]), axis=-1)
    rows /= np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-15)
    singular = np.linalg.svd(rows, compute_uv=False)
    # Each adjacent pair (AB, BC, CA) determines a metric up to scale
    # if its rows are independent. Recheck actual invariance under noise.
    coeff = np.cross(rows, np.roll(rows, -1, axis=1))
    scale = np.linalg.norm(coeff, axis=-1)
    coeff /= np.maximum(scale[..., None], 1e-15)
    x, y, z = np.moveaxis(coeff, -1, 0)
    definite = (scale > MIN_SV_RATIO) & (x * z - 0.5 * y**2 > 1e-8)
    g = np.stack((x, y / root2, y / root2, z), axis=-1).reshape(r.shape)
    g *= np.where(x < 0, -1.0, 1.0)[..., None, None]

    def error(m):
        return np.linalg.norm(m.swapaxes(-2, -1) @ g @ m - g, axis=(-2, -1))

    residual = np.maximum(error(r), error(np.roll(r, -1, axis=1)))
    passing = definite & (residual <= PAIR_TOL)
    return {
        "pair_relative_residual_limit": PAIR_TOL,
        "pair_spd_fraction": float(definite.mean()),
        "all_pairs_pass_fraction": float(passing.all(axis=1).mean()),
        "worst_pair_residual_median": float(np.median(residual.max(axis=1))),
        "constraint_min_sv_median": float(np.median(singular[:, -1])),
    }


def evaluate(raw):
    """Summarize held-out [episode,rail,shot,xy] observations as plain JSON.

    Accuracy and AUROC use only episodes with three identifiable maps.
    Non-finite or rank-deficient inputs abstain. Missing rates are None.
    """
    v, w = (np.asarray(raw[key], dtype=np.float64) for key in ("before", "after"))
    labels = np.asarray(raw["incompatible"])
    if v.ndim != 4 or v.shape[1] != 3 or v.shape[-1] != 2 or w.shape != v.shape:
        raise ValueError("expected matching before/after arrays of shape [N,3,m,2]")
    if labels.shape != (len(v),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("incompatible must contain one binary label per episode")

    valid = (np.isfinite(v) & np.isfinite(w)).all(axis=(1, 2, 3))
    if v.shape[2] < 2:
        valid[:] = False
    elif valid.any():
        sv = np.linalg.svd(v[valid], compute_uv=False)
        valid[valid] = (sv[..., 1] > MIN_SV_RATIO * sv[..., 0]).all(axis=1)
    out = {
        "episodes": len(v), "evaluated": int(valid.sum()),
        "abstained": int((~valid).sum()), "trace_threshold": TRACE_LIMIT,
        "auroc": None, "accuracy": None, "tpr": None, "fpr": None,
    }
    if not valid.any():
        return out
    v, w = v[valid], w[valid]
    rt = np.linalg.pinv(v, rcond=MIN_SV_RATIO) @ w
    r = rt.swapaxes(-2, -1)
    score = np.abs(np.trace(r[:, 0] @ r[:, 1] @ r[:, 2], axis1=1, axis2=2))
    predicted = score > TRACE_LIMIT
    out.update(_metric_checks(r))
    fit = np.linalg.norm(v @ rt - w, axis=(-2, -1))
    fit /= np.maximum(np.linalg.norm(w, axis=(-2, -1)), 1e-15)
    out["relative_fit_rmse_median"] = float(np.median(fit))
    out["involution_error_median"] = float(np.median(
        np.linalg.norm(r @ r - np.eye(2), axis=(-2, -1))))

    # Labels enter the evaluation only after fitting and making decisions.
    pos = labels[valid].astype(bool)
    out["auroc"] = _auc(score, pos)
    out["accuracy"] = float((predicted == pos).mean())
    for name, mask, rate in (("compatible", ~pos, "fpr"), ("incompatible", pos, "tpr")):
        out[name + "_n"] = int(mask.sum())
        if mask.any():
            out[rate] = float(predicted[mask].mean())
            out[name + "_trace_median"] = float(np.median(score[mask]))
    return out
