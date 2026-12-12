"""Small, validation-only calibration utilities for TomatoCare."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split


def stratified_split(labels, strata, seed: int = 42, fit_fraction: float = 0.5):
    labels = np.asarray(labels)
    strata = np.asarray(strata, dtype=str)
    if len(labels) != len(strata) or len(labels) < 2:
        raise ValueError("labels and strata must have equal length >= 2")
    indices = np.arange(len(labels))
    fit, analysis = train_test_split(
        indices, test_size=1-fit_fraction, random_state=seed, stratify=strata
    )
    return fit, analysis


def fit_temperature(logits, labels):
    x = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_t.detach().exp().clamp(min=1e-4, max=1e4))


def fit_platt(logits, labels):
    """Fit logistic slope and intercept on binary class-1 minus class-0 logits."""
    x = torch.as_tensor(logits, dtype=torch.float64)
    x = (x[:, 1] - x[:, 0]).reshape(-1, 1)
    y = torch.as_tensor(labels, dtype=torch.float64)
    weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    optimizer = torch.optim.LBFGS([weight, bias], lr=0.1, max_iter=100,
                                  line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits((x @ weight + bias).reshape(-1), y)
        loss.backward()
        return loss
    optimizer.step(closure)
    return {"slope": float(weight.detach()), "intercept": float(bias.detach())}


def transform_binary(logits, method, parameters):
    x = torch.as_tensor(logits, dtype=torch.float64)
    difference = x[:, 1] - x[:, 0]
    if method == "temperature":
        score = difference / parameters["temperature"]
    elif method == "platt":
        score = difference * parameters["slope"] + parameters["intercept"]
    else:
        raise ValueError(method)
    p1 = torch.sigmoid(score)
    return torch.stack((1-p1, p1), dim=1).numpy()


def transform_multiclass(logits, temperature):
    return torch.softmax(torch.as_tensor(logits, dtype=torch.float64) / temperature, dim=1).numpy()


def calibration_metrics(probabilities, labels, bins: int = 15):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    clipped = np.clip(p, 1e-15, 1.0)
    nll = float(-np.log(clipped[np.arange(len(y)), y]).mean())
    one_hot = np.eye(p.shape[1])[y]
    brier = float(np.square(p-one_hot).sum(axis=1).mean())
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins+1)
    ece = 0.0
    reliability = []
    for i in range(bins):
        mask = (confidence >= edges[i]) & ((confidence < edges[i+1]) if i < bins-1 else (confidence <= edges[i+1]))
        count = int(mask.sum())
        acc = float(correct[mask].mean()) if count else None
        conf = float(confidence[mask].mean()) if count else None
        if count:
            ece += count / len(y) * abs(acc-conf)
        reliability.append({"bin_low": float(edges[i]), "bin_high": float(edges[i+1]),
                            "count": count, "mean_confidence": conf, "accuracy": acc})
    return {"nll": nll, "brier_score": brier, "ece": float(ece),
            "ece_definition": f"top-label ECE, {bins} equal-width bins on [0,1], weighted by bin support",
            "reliability_bins": reliability}


def deterministic_top_k(scores, identifiers, count):
    """Return exact top-k indices, breaking equal-score ties by identifier.

    Scores sort descending; identifiers sort ascending as strings. This makes
    requested coverage exact even when several rows share the boundary score.
    """
    scores = np.asarray(scores, dtype=float)
    identifiers = np.asarray(identifiers, dtype=str)
    if scores.ndim != 1 or len(scores) != len(identifiers):
        raise ValueError("scores and identifiers must be equal-length vectors")
    if not 0 <= count <= len(scores):
        raise ValueError("count must be between zero and the number of scores")
    order = np.lexsort((identifiers, -scores))
    return order[:count]
