from pathlib import Path
import pytest

pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_evidence_filters_and_reset():
    at = AppTest.from_file(str(ROOT/'app/pages/1_Response_evidence.py'), default_timeout=45).run()
    assert not at.exception
    box = next(b for b in at.selectbox if b.label == 'Response task')
    for task in ['PBMC IFN-beta response', 'Microglial CRISPRi', 'Microglial stimulation']:
        box.select(task)
        at.run()
        assert not at.exception
        unit = next(b for b in at.selectbox if b.label in ['Donor view', 'Target view'])
        unit.select(unit.options[1]); at.run()
        assert not at.exception
        unit.select('All'); at.run()
        assert not at.exception
    for metric in ['Normalised energy distance', 'Response-change cosine', 'Negative prediction fraction']:
        next(b for b in at.selectbox if b.label == 'Evaluation endpoint').select(metric)
        at.run()
        assert not at.exception


def test_live_predictor_models_and_upload_empty_state():
    at = AppTest.from_file(str(ROOT/'app/pages/2_Baseline_response_predictor.py'), default_timeout=45).run()
    assert not at.exception
    modelbox = next(b for b in at.selectbox if b.label == 'Frozen model (held-out donor)')
    for donor in modelbox.options:
        modelbox.select(donor); at.run()
        assert not at.exception
        assert len(at.dataframe[0].value) == 500
    next(b for b in at.radio if b.label == 'Baseline input').set_value('Upload baseline cells')
    at.run()
    assert not at.exception
    assert not at.dataframe
