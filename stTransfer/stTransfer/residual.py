"""Correct teacher probabilities using unlabeled neighbors in a single section."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import softmax
from torch import nn


def _neighbor_means(prob, xy, sizes):
    n = len(prob)
    # Remove self by index, including when two cells have the same location.
    indices = cKDTree(xy).query(xy, k=max(sizes) + 1, workers=3)[1]
    own = indices == np.arange(n)[:, None]
    order = np.argsort(own, axis=1, kind="stable")
    indices = np.take_along_axis(indices, order, axis=1)
    for k in sizes:
        weights = csr_matrix(
            (np.full(n * k, 1 / k, dtype=np.float32),
             indices[:, :k].ravel(), np.arange(n + 1) * k),
            shape=(n, n),
        )
        yield weights @ prob


def _predict_local(prob, xy, mean, seed):
    neighborhoods = _neighbor_means(prob, xy, (8, 32, 128))
    features = torch.tensor(np.hstack([np.sqrt(v) for v in neighborhoods]))
    targets = torch.tensor(prob)
    folds = np.random.default_rng(seed).permutation(len(prob)) % 3
    local = np.zeros_like(prob)
    base = torch.tensor(np.log(mean))
    for fold in range(3):
        # Each prediction comes from a network fitted on the other two folds.
        torch.random.default_generator.manual_seed(seed + fold)
        train = torch.tensor(folds != fold)
        model = nn.Sequential(
            nn.Linear(features.shape[1], 48), nn.SiLU(), nn.Linear(48, prob.shape[1])
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.01)
        x, y = features[train], targets[train]
        for _ in range(60):
            log_q = (base + model(x)).log_softmax(1)
            loss = -(y * log_q).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            local[folds == fold] = (base + model(features[~train])).softmax(1).numpy()
    return local


def spatial_refine(prob, xy, strength=None, lock=None, seed=42, method="graph"):
    """Return corrected N x C probabilities for one section in original row order.

    prob contains teacher probabilities, xy contains matching planar positions.
    Use graph for a fitted correction or prior128 for a fixed neighborhood rule.
    Cells whose top probability reaches lock keep their entire probability vector.
    """
    p = np.ascontiguousarray(prob, dtype=np.float32)
    xy = np.asarray(xy, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("Expected a matrix of class probabilities with at least two columns")
    if xy.shape != (len(p), 2) or not np.isfinite(xy).all():
        raise ValueError("Expected one finite XY pair per probability row")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(
        p.sum(1), 1, atol=1e-5, rtol=0
    ):
        raise ValueError("Each row must contain nonnegative probabilities summing to 1")
    if method not in ("graph", "prior128"):
        raise ValueError("method must be 'graph' or 'prior128'")
    if strength is None:
        strength = 1.0 if method == "graph" else 1.5
    if lock is None:
        lock = 0.9 if method == "graph" else 0.8
    if not 0 <= lock <= 1 or not np.isfinite(strength) or strength < 0:
        raise ValueError("Use lock in [0, 1] and a finite nonnegative strength")
    if strength == 0:
        return p.copy()
    if len(p) <= 128:
        raise ValueError("Spatial correction requires at least 129 cells per section")
    mean = p.mean(0, keepdims=True).clip(1e-7)
    if method == "prior128":
        local = next(_neighbor_means(p, xy, (128,)))
        ratio = (local / mean + 0.5) / 1.5
    else:
        threads = torch.get_num_threads()
        try:
            with torch.random.fork_rng(devices=[]), torch.enable_grad():
                torch.set_num_threads(1)
                local = _predict_local(p, xy, mean, seed)
        finally:
            torch.set_num_threads(threads)
        ratio = local.clip(1e-8) / mean
    delta = np.log(ratio).clip(-2, 2)
    q = softmax(np.log(np.maximum(p, 1e-12)) + strength * delta, axis=1)
    stay = p.max(1) >= lock
    q[stay] = p[stay]
    if not np.isfinite(q).all():
        raise FloatingPointError("Spatial correction produced nonfinite probabilities")
    return q
