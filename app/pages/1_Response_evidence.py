"""Frozen measured-response evidence, distinct from the original proxy explorer."""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from strokeniche_vc.response_release import TASKS, METRICS, load_evidence

DATA = ROOT / 'assets/response_release'
st.set_page_config(page_title='StrokeNiche response evidence', layout='wide')
st.title('Measured-response benchmarks')
st.caption('Frozen 26 September 2026 · human public perturbation datasets · population-level predictions')
task = st.selectbox('Response task', list(TASKS))
summary, detail, unit = load_evidence(DATA, task)
prefix, _, accession, count = TASKS[task]
st.markdown(f'[{accession}](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}) · {count} {unit}s · each task retains its own test units and training protocol.')
metric_label = st.selectbox('Evaluation endpoint', list(METRICS))
metric = METRICS[metric_label]
chosen = st.selectbox(f'{unit.title()} view', ['All'] + sorted(detail[unit].astype(str).unique()))
rows = detail.copy() if chosen == 'All' else detail.loc[detail[unit].astype(str) == chosen].copy()
means = rows.groupby('method', as_index=False)[metric].mean().sort_values(metric, ascending=metric != 'delta_cosine')
fig = go.Figure()
fig.add_trace(go.Scatter(x=rows[metric], y=rows.method, mode='markers', name=f'{unit.title()} value',
                        marker=dict(color='#A5B0BC', size=7, opacity=.65), text=rows[unit],
                        hovertemplate='%{y}<br>%{text}<br>%{x:.6f}<extra></extra>'))
fig.add_trace(go.Scatter(x=means[metric], y=means.method, mode='markers', name='Equal-unit mean',
                        marker=dict(color='#176B87', size=10, symbol='diamond'),
                        hovertemplate='%{y}<br>%{x:.6f}<extra></extra>'))
fig.update_layout(template='plotly_white', height=max(480, 31*len(means)), font=dict(family='Arial'),
                  xaxis_title=metric_label, yaxis=dict(categoryorder='array', categoryarray=means.method.tolist(), autorange='reversed'),
                  margin=dict(l=10, r=25, t=40, b=35), legend=dict(orientation='h', y=1.09))
st.plotly_chart(fig, width='stretch')
st.caption('Points are test-unit values, not confidence intervals. Neural methods labelled State and PrePR-CT are compact task-adapted implementations; inner-budget variants use training-step selection within the training donors.')
with st.expander('Metric definitions and aggregation'):
    st.write('MSE compares predicted and observed population-mean expression changes across the fold-specific 500 genes. Cosine measures agreement of change vectors. Energy distance is the normalised energy V-statistic on identical ID-selected cell subsets (at most 128 per population). Negative fraction reports unconstrained outputs without post-hoc clipping. Lower is better except for cosine. Neural seed metrics are averaged within donor-condition, followed by equal condition and donor weights. CRISPRi averages guide-transfer directions within target; targets are not biological donor replicates.')
    st.write('Stimulation uses known stimulus/time conditions with baseline 0 h; response includes stimulus and time. PBMC uses known IFN-beta at 6 h within cell type. CRISPRi transfers between guides for known targets. Datasets are refitted separately, not frozen-weight cross-study transfer.')
st.dataframe(means, hide_index=True, width='stretch')
st.download_button('Download displayed unit-level values', rows.to_csv(index=False), f'{prefix}_{chosen}_{metric}.csv', 'text/csv')

st.subheader('Gene-level observed and predicted changes')
st.caption('GSE186301 · condition-interaction model · all 500 genes per held-out donor; fold-specific gene panels differ.')
genes = pd.read_csv(DATA / 'gene_predictions.csv.gz')
col1, col2 = st.columns(2)
with col1:
    donor = st.selectbox('Gene-view donor', sorted(genes.donor.unique()))
with col2:
    condition = st.selectbox('Stimulus and sampling time', sorted(genes.condition.unique()))
g = genes.loc[(genes.donor == donor) & (genes.condition == condition)].copy()
lo = min(g.observed_delta.min(), g.predicted_delta.min())
hi = max(g.observed_delta.max(), g.predicted_delta.max())
gf = go.Figure(go.Scatter(x=g.observed_delta, y=g.predicted_delta, mode='markers', text=g.gene,
                          marker=dict(size=6, color='#176B87', opacity=.65),
                          hovertemplate='%{text}<br>Observed %{x:.4f}<br>Predicted %{y:.4f}<extra></extra>'))
gf.add_shape(type='line', x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color='#9BA4AD', dash='dash'))
gf.update_layout(template='plotly_white', xaxis_title='Observed expression change', yaxis_title='Predicted expression change',
                 height=450, font=dict(family='Arial'), xaxis=dict(range=[lo, hi]), yaxis=dict(range=[lo, hi]))
st.plotly_chart(gf, width='stretch')
st.download_button('Download displayed gene changes', g.to_csv(index=False), f'{donor}_{condition}_gene_changes.csv', 'text/csv')
st.subheader('Publication figure previews')
gallery = {'Response architecture':'X03', 'Stimulation benchmark':'R13', 'Condition-specific errors':'C01',
           'Paired error differences':'E12', 'Observed spatial markers':'A04', 'PBMC benchmark':'B13', 'CRISPRi benchmark':'G13'}
view = st.selectbox('Figure preview', list(gallery))
fid = gallery[view]
st.image(str(DATA / 'gallery' / f'{fid}.png'), width='stretch')
st.download_button('Download editable PDF', (DATA/'gallery'/f'{fid}.pdf').read_bytes(), f'{fid}.pdf', 'application/pdf')
st.download_button('Download editable SVG', (DATA/'gallery'/f'{fid}.svg').read_bytes(), f'{fid}.svg', 'image/svg+xml')
st.caption('The spatial marker atlas is observational mouse tissue. Human response predictions are not overlaid on these mouse spots.')
