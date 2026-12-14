# Model Card Evaluation Dashboard

An interactive Streamlit dashboard comparing two class-weighted classifiers on the real **UCI Bank Marketing** dataset.

## Why this dataset?
The task is to predict whether a customer subscribes to a term deposit (`y=yes`). The positive class is a minority (roughly 11–12%), so a model can achieve apparently strong accuracy while missing many actual subscribers. This makes precision, recall, F1 and ROC-AUC more informative than accuracy alone.

**Source:** UCI Machine Learning Repository, Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing

## Features
- Downloads and caches the real dataset on first run.
- Stratified 75/25 train/test split.
- Preprocessing for numeric and categorical columns, fitted only on training data through a pipeline.
- Logistic Regression (`class_weight="balanced"`).
- Random Forest (`class_weight="balanced_subsample"`).
- Precision, recall, F1-score, ROC-AUC and accuracy.
- Confusion-matrix heatmaps, overlaid ROC curves and a metrics table.
- Model-card details, business interpretation and CSV export.

## Run locally (Windows PowerShell)
1. Install Python 3.10 or newer.
2. Extract the ZIP and open PowerShell in the project folder.
3. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

6. Streamlit prints a local URL, usually **http://localhost:8501**. Open it in your browser. The first run needs internet access to download the UCI data; later runs use the cached CSV in `data/`.

## Run on Google Colab
Upload/extract the project ZIP in Colab, change into the project folder, then run:

```python
!pip install -r requirements.txt
!streamlit run app.py &
```

For a public URL in Colab, use a tunnel service such as Cloudflare Tunnel or ngrok and follow its current setup instructions. Do not expose a dashboard containing private data without authentication.

## Project structure

```text
model-card-evaluation-dashboard/
├── app.py                 # Streamlit user interface
├── requirements.txt
├── README.md
├── src/
│   ├── data.py            # UCI download, split and preprocessing
│   └── evaluation.py      # Model training and metrics
├── tests/
│   └── test_evaluation.py
└── data/                  # Created automatically; dataset is cached here
```

## How to interpret the models
- Higher recall means fewer actual subscribers are missed, but can increase false positives.
- Higher precision means fewer customers predicted as subscribers are actually non-subscribers.
- F1 balances precision and recall.
- ROC-AUC compares ranking quality across classification thresholds; it does not select the operating threshold.

Choose based on campaign economics. If missing a likely subscriber is more expensive, prioritize recall; if contacting uninterested customers is expensive, prioritize precision. Review the confusion matrix and tune the decision threshold on validation data before production use.

## Notes / limitations
- This is an educational holdout evaluation, not a deployment-ready model.
- The default classification threshold is used; no threshold optimization is performed.
- The data is historical and may contain temporal or campaign-specific bias. Validate on newer data and monitor drift before any real use.
- ROC-AUC is calculated from predicted probabilities, not hard labels.
