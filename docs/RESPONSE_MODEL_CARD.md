# StrokeNiche Response model card

Release 0.4.0, 27 September 2026. Frozen numerical results: 26 September 2026.

## Purpose and relationship to the spatial model

StrokeNiche Response predicts a population's expression after a **known** stimulus
from its baseline expression. It was fitted to measured response data. The original
StrokeNiche spatial encoder, numerical programme edits and knowledge-conditioned
latent scenarios remain separate components with separate endpoints. Population
context in this response module is not a tissue neighbourhood or spatial graph.

The released inference checkpoints cover human iPSC-derived microglial stimulation
in GSE186301. Each checkpoint excludes one of four donors and uses the exact
500-gene panel selected from its training controls. Seven conditions encode
stimulus and sampling time together. They do not support arbitrary drug input,
unseen perturbation targets, mouse tissue projection or clinical efficacy claims.

## Model

Let $x_i\in\mathbb R_+^p$ be log-normalised baseline expression and $\bar x$ its
population mean. For training group $j$, $t_j$ is its known condition. The
condition anchor $\bar\delta_t$ is the equal-group mean response-minus-control
change, and $c_t$ is the corresponding baseline centre. Standardised baseline
context uses a training-derived scale $s$:

$$z_j=\operatorname{clip}((\bar x_j-c_{t_j})/s,-5,5). \tag{1}$$

Residual responses are centred within condition. Equal-sample weights form the
diagonal matrix $W$. A shared linear kernel plus condition-specific interaction
is fitted by weighted ridge regression:

$$K_{ij}=\frac{z_i^\top z_j}{p}\bigl[1+\rho\,\mathbf1(t_i=t_j)\bigr],\qquad
A=(K+\lambda W^{-1})^{-1}R. \tag{2}$$

Here $R$ contains centred response residuals; $\lambda>0$ controls regularisation,
and $\rho\geq0$ controls the condition-specific correction. For query condition
$t$, $k_t$ is the kernel vector against training contexts. The predicted mean is

$$\widehat\mu_t=\bigl[\bar x+\alpha(\bar\delta_t+k_t^\top A)\bigr]_+. \tag{3}$$

The amplitude $\alpha$, context settings and distribution-shape option are selected
using only inner training-donor splits. The split-control alternative constructs
context from one identity-hashed control half and response residuals relative to
the other, then swaps the halves. It is a control for shared-control sampling
dependence, not a causal identification procedure.

For each gene, centred baseline variation (optionally rescaled using training
variance ratios) is projected onto a non-negative simplex:

$$\widehat Y_{\cdot g}=\arg\min_{u\geq0,\,\mathbf1^\top u=n\widehat\mu_{tg}}
\|u-Z_{\cdot g}\|_2^2. \tag{4}$$

This guarantees non-negative expression and the fitted population mean. It does
not identify a true cell-to-cell correspondence. The explicit no-intervention
operator returns the input unchanged. Nonnegative projection, partial pooling and
kernel ridge are established tools; the contribution being evaluated is their
baseline-conditioned response design and documented biomedical use, not invention
of these mathematical components.

## Evidence

| Task | Evaluation unit | Condition-interaction MSE | Task mean-shift MSE | Interpretation |
|---|---|---:|---:|---|
| GSE186301 stimulation | 4 held-out donors, 7 known conditions | 0.049794 | 0.051986 | 4.22% lower mean error; 17 configurations retained |
| GSE96583 IFN-beta | 8 held-out donors | 0.039727 | 0.040859 | 2.77% lower than cell-type mean shift; ridge and PrePR-CT have lower MSE |
| GSE178317 CRISPRi | 29 targets, guide-transfer directions | 0.016794 | 0.017536 | 4.23% lower than target mean shift; small gain over calibrated transport |

The stimulation model's energy distance is 0.070443 versus 0.072292 for the
condition mean. Its MSE is 2.20% lower than calibrated mean-anchored transport
(0.050913). Effects vary among donors. PBMC shows a trade-off: PrePR-CT has better
mean-response MSE but higher energy distance; ridge has lower error on both of
these aggregate endpoints. CRISPRi target counts are not independent donor counts.

State and PrePR-CT comparisons are compact author-architecture adaptations to the
same task. Stimulation training budgets were selected from 300–2,400 steps within
training donors and evaluated with three seeds. These results do not represent
the best possible pretrained or fully tuned versions of those model families.
The later budget evaluation used donors already analysed during development.

## Input contract and deployment

Required inputs are baseline control expression, exact fitted genes, unique cell
identifiers, one known condition, human species and the recorded normalisation.
For GSE186301 this is `log1p_cp10000_deposited_protein_coding`: normalise using all
deposited protein-coding counts before selecting the fitted genes. Normalising
only the 500-gene subset is not equivalent. Input validation can check format and
values; it cannot independently establish a sample's experimental provenance.

Four frozen checkpoints, selected parameters and hashes accompany this release.
The app demonstration uses a training baseline centroid and is labelled as such;
the evidence page contains the separate held-out predictions. Uploaded baselines
are processed in memory. Do not use sensitive data on an unapproved public host.

## References and task context

- [GSE186301](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186301)
- [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583)
- [GSE178317](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178317)
- [State](https://doi.org/10.1016/j.cell.2026.07.052)
- [PrePR-CT](https://www.nature.com/articles/s42256-026-01202-2)
- [Systema](https://www.nature.com/articles/s41587-025-02777-8)

No calibrated predictive uncertainty, measured ischaemic-tissue intervention
response or prospective experiment-selection benefit has been established by
this release. Those are specific next evaluation targets.
