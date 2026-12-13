"""Sequence baselines for the hidden-store experiment. Inputs are velocities only.

Rows 2i and 2i+1 are the reset damper and hidden-store twin respectively.
The first echo is hit k+1. Delay labels never enter a network or the optimizer.
Errors are MSE in original velocity units, pooled over the indicated targets.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Predictor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.body = nn.GRU(1, 32, batch_first=True)
            self.readout = nn.Linear(32, 1)
        elif kind == "mlp":
            # Parameter count close to the GRU. Each time point is independent.
            self.body = nn.Sequential(nn.Linear(1, 56), nn.SiLU(),
                                      nn.Linear(56, 56), nn.SiLU(), nn.Linear(56, 1))
        else:
            raise ValueError(kind)

    def forward(self, x, state=None):
        if self.kind == "gru":
            h, state = self.body(x, state)
            return self.readout(h), state
        return self.body(x), None


def _read(raw):
    v = np.asarray(raw["trace"], dtype=np.float32)
    k = np.asarray(raw["k"], dtype=np.int64)
    if v.ndim != 2 or len(v) < 2 or len(v) % 2 or k.shape != (len(v),):
        raise ValueError("Expected trace [2*pairs, T+1] and k [2*pairs]")
    if not np.isfinite(v).all() or (k[::2] != 0).any():
        raise ValueError("Expected finite traces with dampers in even rows")
    if (k[1::2] < 1).any() or (k[1::2] >= v.shape[1] - 1).any():
        raise ValueError("Each odd row must include a first echo at k+1")
    return v, k


def _mse(error, mask):
    if not mask.any():
        return None
    return float(np.mean(np.square(error[mask], dtype=np.float64)))


def _score(pred, data, k, seen, warm):
    # Column j predicts hit j+1. Warm is the last observed hit, not a row label.
    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape != data[:, warm + 1:].shape or not np.isfinite(pred).all():
        raise ValueError("Invalid forecast")
    error = pred - data[:, warm + 1:]
    hits = np.arange(warm + 1, data.shape[1])[None, :]
    pair_k = k[1::2, None]
    echo = hits == pair_k + 1
    after = hits > pair_k + 1
    unseen = ~np.isin(pair_k, seen)
    result = {
        "warm_hits": warm,
        "overall_mse": float(np.mean(error ** 2)),
        "hidden_mse": float(np.mean(error[1::2] ** 2)),
        "damper_mse": float(np.mean(error[::2] ** 2)),
        "hidden_before_echo_mse": _mse(error[1::2], hits <= pair_k),
        "hidden_first_echo_mse": _mse(error[1::2], echo),
        "damper_at_twin_echo_mse": _mse(error[::2], echo),
        "hidden_after_echo_mse": _mse(error[1::2], after),
        "damper_after_twin_echo_mse": _mse(error[::2], after),
        "hidden_after_echo_seen_delay_mse": _mse(error[1::2], after & ~unseen),
        "hidden_after_echo_new_delay_mse": _mse(error[1::2], after & unseen),
        "hidden_after_echo_targets": int(after.sum()),
        "hidden_after_echo_new_delay_targets": int((after & unseen).sum()),
    }
    if echo.any():
        result["max_abs_twin_prediction_gap_at_echo"] = float(
            np.abs(pred[1::2] - pred[::2])[echo].max())
    return result


@torch.no_grad()
def _predict(net, v, warm):
    if warm == 0:  # True velocity is supplied again before each forecast.
        return net(v[:, :-1])[0]
    # Encode all observed frames once. After that the model feeds itself.
    out, state = net(v[:, :warm + 1])
    seq = [out[:, -1:]]
    for _ in range(v.shape[1] - 2 - warm):
        next_v, state = net(seq[-1], state)
        seq.append(next_v)
    return torch.cat(seq, dim=1)


def _ratio(v, warm, prior):
    # Estimate the damping coefficient from the first observed hit only.
    c = np.divide(v[:, 1], v[:, 0], out=np.zeros(len(v), dtype=np.float64),
                  where=np.abs(v[:, 0]) > 1e-8).clip(-1, 1)[:, None]
    if warm == 0:
        out = c * v[:, :-1]
        out[:, 0] = prior * v[:, 0]  # No observed hit available yet.
        return out
    return v[:, warm:warm + 1] * c ** np.arange(1, v.shape[1] - warm)


def train_evaluate(train, dev, *, seed, device, epochs, outdir):
    """Train for fixed epochs. No checkpoint selection or tuning on dev."""
    seed, epochs = int(seed), int(epochs)
    if epochs < 1:
        raise ValueError("epochs must be positive")
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    train_v, train_k = _read(train)
    dev_v, dev_k = _read(dev)
    seen = np.unique(train_k[1::2])
    scale = max(float(np.sqrt(np.mean(train_v ** 2, dtype=np.float64))), 1e-6)
    train_x = torch.as_tensor(train_v / scale, device=device).unsqueeze(-1)
    dev_x = torch.as_tensor(dev_v / scale, device=device).unsqueeze(-1)
    prefix = np.arange(dev_v.shape[1])[None, :] <= dev_k[1::2, None]
    diff = dev_v[1::2].astype(np.float64) - dev_v[::2]
    prefix_gap = float(np.abs(diff[prefix]).max())
    first_diff = diff[np.arange(len(diff)), dev_k[1::2] + 1]
    summary = {
        "seed": seed, "epochs": epochs, "device": str(device), "train_rms": scale,
        "train_delays": seen.tolist(), "dev_delays": np.unique(dev_k[1::2]).tolist(),
        "dev_pairs": len(diff), "dev_max_abs_prefix_gap": prefix_gap,
        # A predictor fed identical inputs cannot beat the pair midpoint in MSE.
        "matched_first_echo_mse_floor": (float(np.mean(first_diff ** 2) / 4)
                                          if prefix_gap == 0 else None),
        "models": {},
    }
    modes = {"teacher_forced": 0, "rollout_after_1": 1,
             "rollout_after_half": (dev_v.shape[1] - 1) // 2,
             "rollout_last_six": dev_v.shape[1] - 7}
    # Estimate one train-only least-squares coefficient to forecast hit 1.
    v0 = train_v[:, 0].astype(np.float64)
    prior = float((v0 @ train_v[:, 1]) / max(v0 @ v0, 1e-12))
    ratio = {"first_hit_coefficient": prior}
    for mode, warm in modes.items():
        prediction = _ratio(dev_v, warm, prior)
        ratio[mode] = _score(prediction, dev_v, dev_k, seen, warm)
    summary["models"]["first_ratio"] = ratio

    for kind in ("mlp", "gru"):
        torch.manual_seed(seed)
        order_rng = torch.Generator().manual_seed(seed + 1)
        net = Predictor(kind).to(device)
        optim = torch.optim.Adam(net.parameters(), lr=0.003)
        stats = {"parameters": sum(p.numel() for p in net.parameters())}
        for epoch in range(1, epochs + 1):
            net.train()
            total = torch.zeros((), device=device)
            order = torch.randperm(len(train_x), generator=order_rng).to(device)
            for ids in order.split(256):
                batch = train_x.index_select(0, ids)
                optim.zero_grad(set_to_none=True)
                predicted, _ = net(batch[:, :-1])
                loss = (predicted - batch[:, 1:]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optim.step()
                total += loss.detach() * len(ids)
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                mse = float(total.item() * scale ** 2 / len(train_x))
                if not np.isfinite(mse):
                    raise FloatingPointError(f"{kind} loss diverged")
                print(f"seed={seed} {kind} epoch={epoch}/{epochs} train_mse={mse:.6g}",
                      flush=True)
                stats["last_epoch_train_mse"] = mse
        net.eval()
        for mode, warm in modes.items():
            pred = _predict(net, dev_x, warm).squeeze(-1).cpu().numpy() * scale
            stats[mode] = _score(pred, dev_v, dev_k, seen, warm)
        path = outdir / f"{kind}-{seed}.pt"
        torch.save({"kind": kind, "scale": scale, "seed": seed, "epochs": epochs,
                    "state_dict": net.state_dict()}, path)
        stats["checkpoint"] = path.name
        summary["models"][kind] = stats
    return summary
