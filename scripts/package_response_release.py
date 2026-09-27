"""Package a bounded, public-data-derived response release from frozen outputs.

No fitting, source mutation, raw cells or manuscript upload occurs here.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--repository', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project.resolve()
    dest = args.repository / 'assets' / 'response_release'
    dest.mkdir(parents=True, exist_ok=True)
    records = []

    def copy(relative, target):
        src = root / relative
        out = dest / target
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        records.append(dict(source=relative.replace('\\', '/'), file=target,
                            sha256=hashlib.sha256(out.read_bytes()).hexdigest()))

    for table in ['method_summary', 'donor_metrics', 'donor_condition_metrics', 'paired_comparisons', 'budget_effect_summary']:
        copy(f'14_response_stage9/reports/{table}.csv', f'stimulation_{table}.csv')
    for task, unit in [('pbmc', 'donor'), ('microglia', 'target')]:
        for table in ['method_summary', f'{unit}_metrics']:
            copy(f'11_response_stage6/reports/{task}_{table}.csv', f'{task}_{table}.csv')
    models = []
    classical = root / '12_response_stage7/classical'
    for directory in sorted(classical.iterdir()):
        model = directory / 'condition_interaction.npz'
        if not model.is_file():
            continue
        name = directory.name
        copy(model.relative_to(root).as_posix(), f'models/{name}.npz')
        pars = json.loads((directory / 'selected_parameters.json').read_text())['condition_interaction']
        models.append(dict(held_out_donor=name, file=f'models/{name}.npz', parameters=pars))
    library = root / '15_Figure_Library_20260926'
    frames = []
    for i in range(1, 8):
        path = next((library / '03_Plot_Data').glob(f'E{i:02d}_*.csv'))
        frames.append(pd.read_csv(path))
        records.append(dict(source=path.relative_to(root).as_posix(), derived_file='gene_predictions.csv.gz',
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.concat(frames, ignore_index=True).to_csv(dest / 'gene_predictions.csv.gz', index=False,
                                                compression={'method': 'gzip', 'mtime': 0})
    catalogue = pd.read_csv(library / 'Figure_catalog.csv')
    catalogue.to_csv(dest / 'figure_catalogue.csv', index=False)
    for fid in ['X03', 'R13', 'C01', 'E12', 'A04', 'B13', 'G13']:
        row = catalogue.loc[catalogue.id == fid].iloc[0]
        for ext in ['pdf', 'png', 'svg']:
            copy('15_Figure_Library_20260926/' + row[ext].replace('\\', '/'), f'gallery/{fid}.{ext}')
    metadata = dict(version='0.4.0', frozen_date='2026-09-26', packaged_date='2026-09-27',
                    models=models, source_files=records,
                    gene_prediction_sha256=hashlib.sha256((dest/'gene_predictions.csv.gz').read_bytes()).hexdigest(),
                    raw_individual_cells_included=False,
                    accessions=['GSE186301', 'GSE96583', 'GSE178317'],
                    model_scope='Known-condition human population response; not a spatial response model',
                    aggregation='Seeds within donor-condition; conditions within donor; donors equally weighted. CRISPRi uses targets, not donors.')
    (dest / 'manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(dict(models=len(models), gene_rows=sum(map(len, frames)), files=len(records))))


if __name__ == '__main__':
    main()
