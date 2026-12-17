# StrokeNiche research models · 2026-12-17

This directory contains exploratory results for a section-centred spatial logistic classifier. The three JSON files hold the source-fold models used in the December 17 development screen. Each model holds out the section named in its filename during training.

## Run the frozen classifier

Install Python 3, NumPy and SciPy. Import `predict` from `strokeniche_centered.py` and supply the log-normalised expression matrix, the ordered gene names, section identifiers, a section-isolated directed 12-neighbour row-normalised adjacency matrix, and a model JSON path. The function returns probabilities in core-like, peri-like and remote-like order. Each input must contain complete sections. Use the exact gene order stored in the model. For numerical edits, retain the original section means when transforming edited values. The provided prediction function centres each input independently, so use it for unedited classification and adapt the transformation explicitly for edit replay.

## Evaluation

The source screen used D1, D3 and D7, with one animal per section and stage. Each fold selected regularisation on the other two sections. External scores use the mean of the three source-fold probabilities on five injured animals in GSE254161. The cohort had been examined previously. Labels are expression-defined operational states. This work provides exploratory evidence and does not establish independent pathology validation.

The 54-gene centred spatial model achieved source macro F1 0.72161 and external macro F1 0.74254. The matched centred expression-only model achieved 0.70276 and 0.71450 respectively. The candidate was selected after inspecting development comparisons. The prespecified gated neural model failed the full screen. Class-specific recall can decrease. See the CSV tables and design for all comparisons.

## Response and gene editing

The development screen also found lower mean MSE for PBMC and CRISPRi after baseline shrinkage, with increases for the primary microglial stimulation candidate. The released response predictor remains unchanged. Matched gene-set analyses are exploratory and reflect numerical model sensitivity. Their within-model multiple-testing correction does not cover model selection.

## Reproducibility

The frozen inference implementation was checked against all three held-out source predictions with maximum absolute discrepancy zero. Model training requires the source expression, operational labels, adjacency and fold definitions described in the study. The original data remain subject to their respective access and licensing terms. The model files are derived research assets. The existing desktop release and its default models remain unchanged.
