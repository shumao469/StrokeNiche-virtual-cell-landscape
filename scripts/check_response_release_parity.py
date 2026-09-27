"""Compare released inference against every frozen stimulation prediction."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from strokeniche_vc.response_release import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1]/'assets/response_release'
    models = json.loads((data/'manifest.json').read_text())['models']
    max_error = 0.
    count = 0
    for record in models:
        donor = record['held_out_donor']
        model, pars = load_model(data, donor)
        with np.load(args.project/f'12_response_stage7/inputs/{donor}/query.npz') as q:
            # The implementation receives only baseline fields. Outcomes are loaded
            # separately for verification after prediction, not passed to predict.
            for condition in model.conditions:
                prediction = model.predict(q['X'], q['gene_ids'], q['cell_ids'], condition,
                    amplitude=pars['amplitude'], shape=pars['shape'], normalisation=str(q['normalisation']))
                with np.load(args.project/f'12_response_stage7/classical/{donor}/predictions_condition_interaction.npz') as frozen:
                    error = float(np.max(np.abs(prediction-frozen[condition])))
                max_error = max(max_error, error)
                count += 1
                if error > 1e-10:
                    raise AssertionError((donor, condition, error))
    print(json.dumps(dict(prediction_groups=count, max_absolute_error=max_error, passed=True)))


if __name__ == '__main__':
    main()
