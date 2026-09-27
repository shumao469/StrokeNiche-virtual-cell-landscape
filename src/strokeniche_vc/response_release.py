"""Read frozen response evidence and validate baseline uploads."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .population_response import ContextResponse

TASKS = {
    'Microglial stimulation': ('stimulation', 'donor', 'GSE186301', 4),
    'PBMC IFN-beta response': ('pbmc', 'donor', 'GSE96583', 8),
    'Microglial CRISPRi': ('microglia', 'target', 'GSE178317', 29),
}
METRICS = {
    'Response-mean MSE': 'delta_mse',
    'Response-change cosine': 'delta_cosine',
    'Normalised energy distance': 'energy_distance',
    'Negative prediction fraction': 'negative_prediction_fraction',
}


def load_evidence(root, task):
    prefix, unit, _, _ = TASKS[task]
    summary = pd.read_csv(Path(root) / f'{prefix}_method_summary.csv')
    detail = pd.read_csv(Path(root) / f'{prefix}_{unit}_metrics.csv')
    if prefix == 'pbmc':
        detail = detail.rename(columns={'heldout_donor': 'donor'})
    return summary, detail, unit


def load_model(root, donor):
    root = Path(root)
    metadata = json.loads((root / 'manifest.json').read_text())
    entry = next(x for x in metadata['models'] if x['held_out_donor'] == donor)
    model = ContextResponse.load(root / entry['file'])
    pars = entry['parameters']
    if model.rho != pars['rho'] or model.penalty != pars['penalty'] or model.enabled != pars['enabled']:
        raise ValueError('Model and selected parameters disagree.')
    return model, pars


def parse_baseline_csv(raw, genes):
    if len(raw) > 25_000_000:
        raise ValueError('Upload must be at most 25 MB.')
    text = raw.decode('utf-8-sig')
    header = next(csv.reader(io.StringIO(text)), [])
    if len(header) != len(set(header)):
        raise ValueError('Duplicate column names are not allowed.')
    required = {'cell_id', *genes}
    if set(header) != required:
        raise ValueError(f'Expected cell_id and exactly the selected {len(genes)} genes. Missing: {len(required-set(header))}; extra: {len(set(header)-required)}.')
    table = pd.read_csv(io.StringIO(text), dtype={'cell_id': str})
    if not 2 <= len(table) <= 5000:
        raise ValueError('Provide 2 to 5,000 baseline cells.')
    if table.cell_id.isna().any() or table.cell_id.duplicated().any():
        raise ValueError('Unique non-missing cell identifiers are required.')
    x = table[list(genes)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Expression must be finite and non-negative.')
    return x, table.cell_id.to_numpy()
