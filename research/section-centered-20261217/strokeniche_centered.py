"""Research inference for complete sections using frozen logistic models."""
import json
from pathlib import Path
import numpy as np


def predict(expression, genes, sections, adjacency, model_file):
    """Return core, peri and remote probabilities in that order.

    Expression must use the training log normalisation and contain complete
    sections. Adjacency must be the archived directed 12-neighbour operator.
    """
    model = json.loads(Path(model_file).read_text(encoding="utf-8"))
    x = np.asarray(expression, dtype=float)
    sections = np.asarray(sections)
    if list(genes) != model["genes"] or x.shape != (len(sections), len(genes)):
        raise ValueError("Expression shape or gene order differs from the model")
    if not np.isfinite(x).all():
        raise ValueError("Expression must be finite")
    if adjacency.shape != (len(x), len(x)):
        raise ValueError("Adjacency shape differs from expression")
    rows, cols = adjacency.nonzero()
    if np.any(sections[rows] != sections[cols]) or np.any(rows == cols):
        raise ValueError("Neighbours must be other spots in the same section")
    if not np.allclose(np.asarray(adjacency.sum(axis=1)).ravel(), 1):
        raise ValueError("Adjacency rows must sum to one")
    z = x.copy()
    for section in np.unique(sections):
        mask = sections == section
        z[mask] -= z[mask].mean(axis=0)
    z = (z - np.asarray(model["mean"])) / np.asarray(model["scale"])
    features = np.column_stack((z, adjacency @ z)) / np.sqrt(2.)
    logits = features @ np.asarray(model["coef"]).T + np.asarray(model["intercept"])
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)
