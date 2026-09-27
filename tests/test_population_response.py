import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strokeniche_vc.population_response import ContextResponse, simplex_columns
from strokeniche_vc.response_release import TASKS, METRICS, load_evidence, load_model, parse_baseline_csv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'assets/response_release'


def test_projection_preserves_mean_and_nonnegativity():
    x = np.random.default_rng(11).normal(size=(13, 7))
    means = np.arange(7)/4
    y = simplex_columns(x, means)
    assert (y >= 0).all()
    np.testing.assert_allclose(y.mean(0), means, atol=1e-12)


def test_frozen_models_roundtrip_and_contract(tmp_path):
    manifest = json.loads((DATA/'manifest.json').read_text())
    for record in manifest['models']:
        model, pars = load_model(DATA, record['held_out_donor'])
        x = np.repeat(model.centres[:1], 3, axis=0)
        ids = ['a', 'b', 'c']
        y = model.predict(x, model.genes, ids, model.conditions[0], amplitude=pars['amplitude'], shape=pars['shape'], normalisation=model.normalisation)
        np.testing.assert_allclose(y.mean(0), model.predicted_mean(x.mean(0), model.conditions[0], pars['amplitude']), atol=1e-12)
        np.testing.assert_array_equal(x, model.predict(x, model.genes, ids, '__no_intervention__', normalisation=model.normalisation))
        for kw in [dict(species='mouse'), dict(input_role='treated'), dict(normalisation='counts')]:
            with pytest.raises(ValueError):
                model.predict(x, model.genes, ids, model.conditions[0], **({'normalisation':model.normalisation} | kw))
        with pytest.raises(ValueError):
            model.predict(x, model.genes[::-1], ids, model.conditions[0], normalisation=model.normalisation)
        with pytest.raises(ValueError):
            model.predict(x, model.genes, ids, 'unknown', normalisation=model.normalisation)
        path = tmp_path/'model.npz'
        model.save(path)
        loaded = ContextResponse.load(path)
        np.testing.assert_allclose(y, loaded.predict(x, model.genes, ids, model.conditions[0], amplitude=pars['amplitude'], shape=pars['shape'], normalisation=model.normalisation))


@pytest.mark.parametrize('task', list(TASKS))
def test_evidence_reconciles_at_correct_unit(task):
    summary, rows, unit = load_evidence(DATA, task)
    assert rows[unit].nunique() == TASKS[task][3]
    assert not rows.duplicated([unit, 'method']).any()
    actual = rows.groupby('method')[list(METRICS.values())].mean().sort_index()
    expected = summary.set_index('method')[list(METRICS.values())].sort_index()
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_uploaded_baselines():
    genes = np.array(['A', 'B'])
    x, ids = parse_baseline_csv(b'cell_id,B,A\n001,1,2\n002,3,4\n', genes)
    assert ids.tolist() == ['001', '002']
    np.testing.assert_array_equal(x, [[2,1],[4,3]])
    for text in ['cell_id,A,A\na,1,2\nb,3,4', 'cell_id,A,B\na,-1,2\nb,3,4',
                 'cell_id,A,B\na,1,2\na,3,4', 'cell_id,A,C\na,1,2\nb,3,4']:
        with pytest.raises(ValueError):
            parse_baseline_csv(text.encode(), genes)


def test_all_gene_rows_present():
    df = pd.read_csv(DATA/'gene_predictions.csv.gz')
    assert len(df) == 14000
    assert set(df.groupby(['donor','condition']).size()) == {500}
    metrics = pd.read_csv(DATA/'stimulation_donor_condition_metrics.csv')
    truth = metrics.loc[metrics.method == 'condition_interaction'].set_index(['donor','condition']).delta_mse.sort_index()
    actual = df.assign(error=(df.predicted_delta-df.observed_delta)**2).groupby(['donor','condition']).error.mean().sort_index()
    np.testing.assert_allclose(actual, truth, atol=1e-10)
