"""Live inference with frozen population-context models; no outcomes required."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from strokeniche_vc.response_release import load_model, parse_baseline_csv

DATA = ROOT / 'assets/response_release'
st.set_page_config(page_title='StrokeNiche baseline response predictor', layout='wide')
st.title('Baseline-conditioned response prediction')
st.write('Run a frozen GSE186301 model using baseline expression and one of its seven known stimulus/time conditions. No post-treatment expression is an input.')
manifest = json.loads((DATA/'manifest.json').read_text())
donor = st.selectbox('Frozen model (held-out donor)', [m['held_out_donor'] for m in manifest['models']])
model, pars = load_model(DATA, donor)
condition = st.selectbox('Known condition', list(model.conditions))
mode = st.radio('Baseline input', ['Training-reference centroid demonstration', 'Upload baseline cells'])
st.caption('Human microglial expression; log1p of counts per 10,000 using the deposited protein-coding matrix before selecting the exact 500 genes. A checkpoint excludes the donor named above; it is not a model fitted on all four donors.')
st.download_button('Download required gene order', pd.DataFrame({'gene':model.genes}).to_csv(index=False), f'{donor}_genes.csv', 'text/csv')
if mode == 'Training-reference centroid demonstration':
    x = model.centres[list(model.conditions).index(condition)][None, :].copy()
    ids = np.array(['training_reference_centroid'])
    st.info('This live calculation uses the training baseline centroid as one reference row. It is not a new biological sample and does not reproduce the held-out benchmark. Use the Response evidence page for observed-versus-predicted test results.')
else:
    st.write('CSV: cell_id plus exactly the model genes (columns can be reordered); 2–5,000 baseline cells. Baseline identity and normalisation must be verified by the researcher.')
    st.warning('For sensitive study data, run locally under institutional governance. This interface makes no external model/API request, but a hosted Streamlit server receives uploaded data.')
    uploaded = st.file_uploader('Baseline expression CSV', type=['csv'])
    confirmed = st.checkbox('I confirm these are human baseline control cells with the specified normalisation.')
    if uploaded is None or not confirmed:
        st.stop()
    try:
        x, ids = parse_baseline_csv(uploaded.getvalue(), model.genes)
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
        st.stop()
prediction = model.predict(x, model.genes, ids, condition, amplitude=pars['amplitude'], shape=pars['shape'], normalisation=model.normalisation)
table = pd.DataFrame({'gene':model.genes, 'baseline_mean':x.mean(0), 'predicted_mean':prediction.mean(0)})
table['predicted_change'] = table.predicted_mean-table.baseline_mean
table = table.sort_values('predicted_change', key=abs, ascending=False)
st.subheader('Predicted population-mean changes')
top = table.head(20).iloc[::-1]
fig = go.Figure(go.Bar(x=top.predicted_change, y=top.gene, orientation='h',
                       marker_color=['#176B87' if v >= 0 else '#B26D45' for v in top.predicted_change]))
fig.update_layout(template='plotly_white', height=560, font=dict(family='Arial'),
                  xaxis_title='Predicted change in log-normalised expression', margin=dict(l=20,r=25,t=20,b=45))
st.plotly_chart(fig, width='stretch')
st.dataframe(table, hide_index=True, width='stretch')
st.download_button('Download all predicted gene means', table.to_csv(index=False), f'{donor}_{condition}_predicted_means.csv', 'text/csv')
with st.expander('Model settings and supported use'):
    st.json(pars)
    st.write('Condition-specific mean response plus baseline-context kernel correction; non-negative projection preserves the predicted gene-wise mean. Context denotes a baseline population, not spatial adjacency. Generated rows describe a predicted population distribution, not paired trajectories of individual cells. Unknown genes, drugs, conditions and cross-species inputs require a separately trained model. Research use only.')
