# AI Data Analysis Agent

A Streamlit app for questionnaire data analysis and PLS-SEM
(SmartPLS-style) modelling: data quality, reliability, measurement and
structural models, higher-order constructs, bootstrapping and mediation.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. On share.streamlit.io choose **Create app → Deploy a public app from GitHub**.
3. Repository: this repo; **Branch**: the branch you want to publish
   (usually `main`); **Main file path**: `app.py`.
4. Python 3.11 or newer.

Every push to the selected branch redeploys the app automatically.

## Statistical engine

All PLS-SEM estimation lives in `utils/pls_core.py`:

- PLS-SEM algorithm with the path weighting scheme, Mode A/B
- bootstrapping of the complete model (paths, specific indirect and
  total effects, loadings and weights)
- disjoint two-stage approach for higher-order constructs
- reverse-coding helpers and a feedback-loop check

Tests: `python -m unittest discover -s tests`.
