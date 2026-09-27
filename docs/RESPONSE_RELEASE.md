# Response release and reproducibility

The 0.4.0 update adds a portable inference/fit implementation, four selected
checkpoints, frozen aggregate and gene-level outputs, source hashes, tests and
two pages to the existing Streamlit application. It preserves the previous core
pipeline, operator APIs, provenance scripts and synthetic gene/drug-proxy explorer.

## Contents

- `src/strokeniche_vc/population_response.py`: context model and nonnegative projection.
- `src/strokeniche_vc/response_release.py`: source reading and baseline CSV validation.
- `assets/response_release/manifest.json`: source-relative paths and SHA-256 records.
- `assets/response_release/models/`: four public-data-derived models, without raw cells.
- `assets/response_release/*metrics.csv`: test-unit and summary values for three tasks.
- `assets/response_release/gene_predictions.csv.gz`: 14,000 stimulation gene changes.
- `assets/response_release/gallery/`: seven previously generated vector figures.
- `assets/response_release/figure_catalogue.csv`: catalogue of all 314 local assets;
  only the seven selected gallery sets are included in this Git release.

These are a bounded release of inference and frozen evidence. The full upstream
raw-data acquisition and all frontier training environments are not reproduced by
the app. Full computational archives remain separate; an archive DOI must be
added before submission if it is used in Data/Code Availability. Do not label the
Git repository alone a complete raw-data or manuscript source-data deposit.

## Run and test

```bash
python -m venv .venv
python -m pip install -e ".[visualizer,test]"
python -m pytest -q
python -m streamlit run app/perturbation_explorer.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Activate the created environment first, or use its Python executable explicitly.
The Windows launcher prefers `.venv/Scripts/python.exe`. Streamlit discovers the
two added pages under `app/pages/`. The original explorer still accepts its two
precomputed CSV inputs, but the new evidence page and reference demonstration do
not need them.

To reproduce packaging from an existing frozen development archive:

```bash
python scripts/package_response_release.py --project /path/to/StrokeNiche_NBE_20260926
```

Packaging reads a declared list of result files and copies the selected models;
it does not retrain or modify the original results. The source hashes distinguish
file identity from analytical verification. Tests reconcile summaries with their
unit-level rows, gene errors with donor-condition MSE, input contracts, nonnegative
projection, model serialisation and Streamlit filters.

## Public access

Repository: https://github.com/shumao469/StrokeNiche-virtual-cell-landscape

No hosted Streamlit URL is configured. Localhost links work only on the computer
running Streamlit. GitHub publication updates the app source and assets, not a
separate cloud deployment. Avoid publishing manuscripts, private paths, credentials
or unpublished individual-level datasets with this software release.
