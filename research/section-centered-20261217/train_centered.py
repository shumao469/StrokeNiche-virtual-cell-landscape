"""Fit a research model on complete sections. Inputs are local research assets."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--atlas", required=True, help="NPZ with expression, gene_symbols, cell_ids, sections")
    p.add_argument("--labels", required=True, help="NPZ with ids and y in atlas order")
    p.add_argument("--edges", required=True, help="CSV with receiver_obs_name, sender_obs_name, weight")
    p.add_argument("--held-out", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    atlas = np.load(a.atlas, allow_pickle=False)
    labels = np.load(a.labels, allow_pickle=False)
    ids, sections = atlas["cell_ids"], atlas["sections"]
    x, genes, y = atlas["expression"], atlas["gene_symbols"], labels["y"]
    if not np.array_equal(ids, labels["ids"]):
        raise ValueError("Label IDs must match atlas order")
    edges = pd.read_csv(a.edges, float_precision="round_trip")
    index = pd.Index(ids)
    r, c = index.get_indexer(edges.receiver_obs_name), index.get_indexer(edges.sender_obs_name)
    if min(r.min(), c.min()) < 0 or np.any(sections[r] != sections[c]):
        raise ValueError("Invalid edges")
    graph = sparse.csr_matrix((edges.weight, (r, c)), shape=(len(x), len(x)))
    if not np.all(np.diff(graph.indptr) == 12) or not np.allclose(graph.data, 1 / 12):
        raise ValueError("Expected the archived 12-neighbour operator")
    x = x.copy()
    for sec in np.unique(sections):
        m = sections == sec
        x[m] -= x[m].mean(axis=0)
    available = sections != a.held_out
    groups = np.unique(sections[available])
    if len(groups) < 2 or not np.any(~available):
        raise ValueError("At least two training sections and a held-out section are required")

    def fit(train, C):
        scaler = StandardScaler().fit(x[train])
        z = scaler.transform(x)
        design = np.column_stack((z, graph @ z)) / np.sqrt(2.)
        counts = np.bincount(y[train], minlength=3)
        if np.any(counts == 0):
            raise ValueError("All three classes are required in each training fold")
        weights = dict(enumerate(np.sqrt(train.sum() / (3 * counts))))
        model = LogisticRegression(C=C, class_weight=weights, solver="lbfgs",
                                   max_iter=3000, tol=1e-8, random_state=20260912)
        model.fit(design[train], y[train])
        return scaler, model, design

    scores = []
    for C in [.01, .1, 1., 10.]:
        losses = []
        for sec in groups:
            train, valid = available & (sections != sec), sections == sec
            _, model, design = fit(train, C)
            losses.append(log_loss(y[valid], model.predict_proba(design[valid]), labels=[0, 1, 2]))
        scores.append((float(np.mean(losses)), C))
    _, C = min(scores)
    scaler, model, _ = fit(available, C)
    result = dict(genes=genes.tolist(), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                  coef=model.coef_.tolist(), intercept=model.intercept_.tolist(),
                  section_held_out=a.held_out)
    Path(a.output).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
