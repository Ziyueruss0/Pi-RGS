# Pi-RGS core

Core logic of *Pi-RGS: Physics-Informed Robust Gated Residual Stacking for Ultra-Short-Term
Photovoltaic Power Forecasting*, in one file: `pi_rgs_core.py`.

It contains the benefit-aware release gate, the execution layer (EMA, rolling-quantile
threshold, dwell time) and the conformal intervals (2D Mondrian with fallback, ACI). It takes
an anchor forecast and a residual correction from any forecaster.

```bash
pip install numpy pandas scikit-learn
python pi_rgs_core.py      # short check on random numbers
```

The key hyperparameters are listed in Table 2 of the paper, and the complete settings in Table S10
of the Supplementary Material. The datasets are public; their links are given in the Data
availability statement.
