# CausalTwin: AI that discovers WHY a system is failing

A **Causal Digital Twin**. It ingests sensor and event data, discovers the cause-and-effect structure of a system, separates correlation from intervention-based causality, simulates what-if changes, and recommends the **smallest intervention** that brings failure risk under a target, with confidence and explanation.

**Live demo (Streamlit):** https://casual-twin.streamlit.app
**Live demo (Render, backup):** https://casual-twin.onrender.com
**Source:** https://github.com/BALMEETCHADHA/CASUAL-TWIN

> The free Render instance sleeps when idle. The first visit can take about a minute to wake up, and the first analysis another 30-60 seconds.
> The Streamlit app may also sleep after a few days without visitors. If it shows a "get this app back up" button, click it and wait about a minute.

---

## The problem

Most ML models predict *what* will happen but not *why*. A model can say "casing temperature is correlated with failure", but that does not mean cooling the casing prevents failure. In manufacturing, energy, cloud and logistics, acting on correlations leads to costly, wrong fixes.

CausalTwin answers the question operators actually have: **"Which change would really prevent the failure, and by how much?"**

---

## What it does

| Stage | What happens | Where |
|---|---|---|
| 1. Ingest | Merges heterogeneous time-series and event data | `causaltwin/core.py` |
| 2. Discover | PC causal discovery on sliding windows gives a **dynamic causal graph** with a stability score per edge and drift detection | `causaltwin/core.py` |
| 3. Model | Fits a structural model on the discovered graph | `causaltwin/core.py` |
| 4. Simulate | **What-if simulator**: counterfactual risk after changing any variable, compared with a naive ML model | `app.py`, `ui.py` |
| 5. Recommend | Searches the controllable levers for the **cheapest change** that reaches a target risk | `causaltwin/core.py` |
| 6. Explain | Bootstrap confidence intervals, edge stability and the causal path behind each recommendation | `app.py` |

If a target cannot be reached, the engine does not fail silently. It reports the closest achievable risk and suggests a realistic target.

---

## Datasets

- **AI4I 2020 Predictive Maintenance** (UCI, CC BY 4.0): 10,000 real CNC machine records. It is the default dataset, in `data/ai4i2020.csv`. Levers: rpm, torque, tool wear (tool replacement).
- **Simulated plant**: a pump, coolant and motor-temperature system with a known causal structure and a mid-stream regime change. It is used to measure causal accuracy against ground truth and to demonstrate drift detection.
- **Upload your own**: any CSV in the AI4I column format can be uploaded in the sidebar. Large files are sampled so the pipeline stays fast.

`make_dataset.py` generates synthetic AI4I-format files of any size for testing. Synthetic files are for testing only and are not real machine data.

---

## Results

### Real data (AI4I 2020, held-out 20% test set)

| Metric | Result |
|---|---|
| Accuracy | 99.30% (always predicting "no failure" gives 96.60%) |
| Precision | 96.55% |
| Recall | 82.35% (56 of 68 failures caught) |
| F1 | 88.89% |
| ROC-AUC | 0.984 |
| PR-AUC | 0.906 |

Accuracy alone is misleading on imbalanced data, so use recall, precision and ROC-AUC. Some AI4I failures are random by design, so no model catches all of them.

**Causal graph:** rpm, torque, tool wear, air temperature, process temperature and machine type all link to failure, with air temperature linking to process temperature. Edge stability is 100%, except machine type at 90%.

**Recommendation (target risk 22%):** rpm +8%, torque -12%, tool wear -4% lowers the mean risk of at-risk units from 75.3% to 21.9%. The 90% confidence interval of the reduction is 46-56 points. A 10% target is not reachable with these three levers (closest achievable is about 20%), and the app says so.

### Simulated plant (ground truth known)

- Edge discovery: 100% precision, 91% recall.
- What-if error: 4.6x lower than a naive ML model.
- A spurious sensor (casing temperature) is correctly shown to have no effect on failure, while the naive model suggests it matters.
- The hidden lever (pump speed, acting through coolant flow) is found, while the naive model misses it.
- The injected regime change (`load → coolant_flow`) is detected automatically as drift.

Run `python evaluate.py` to reproduce all of these. The report is saved to `outputs/evaluation_report.txt`.

---

## Run locally (Windows, VS Code)

1. Install Python 3.11 or 3.12 from python.org. Tick **Add python.exe to PATH**.
2. Install VS Code and its Python extension.
3. Clone or unzip the project and open the folder that contains `app.py`.
4. In a terminal:

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python get_data.py              # only if data/ai4i2020.csv is missing
streamlit run app.py            # opens http://localhost:8501
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use Command Prompt.

Other commands:

```bash
python test_causaltwin.py       # automated checks
python evaluate.py              # accuracy and causal-quality report
python run_demo.py --data ai4i  # command-line demo (also: --data plant)
```

---

## Deploy

### Streamlit Community Cloud
1. Push the repo to GitHub (public).
2. Go to share.streamlit.io, sign in with GitHub and click **Create app**.
3. Choose the repo, branch `main`, main file `app.py`, and Python 3.11 or 3.12.
4. Click **Deploy**.

### Render (used for the live demo)
1. Push the repo to GitHub.
2. On render.com choose **New → Web Service** and select the repo.
3. Settings:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - Instance type: Free
   - Environment variable: `PYTHON_VERSION` = `3.12.3`
4. Click **Create Web Service**.

The free tier has 512 MB of RAM. For large uploads (50k+ rows), run the app locally.

---

## Project structure

```
CASUAL-TWIN/
├── app.py                  # Streamlit dashboard (4 tabs)
├── ui.py                   # Theme, KPI cards, gauges, Plotly charts
├── causaltwin/             # Engine: discovery, twin, simulator, recommender, AI4I adapter
├── data/ai4i2020.csv       # Real AI4I 2020 dataset
├── .streamlit/config.toml  # Theme
├── get_data.py             # Downloads the real dataset
├── make_dataset.py         # Generates synthetic AI4I-format test data
├── run_demo.py             # Command-line demo
├── evaluate.py             # Accuracy and causal-quality report
├── test_causaltwin.py      # Automated tests
├── PROJECT_EXPLAINED.md    # Plain-language explanation
└── requirements.txt
```

---

## Dashboard tabs

1. **Overview**: record count, failure rate, causal links found, current risk gauge.
2. **Causal graph**: interactive graph (arrow thickness is edge confidence, blue nodes are controllable levers, red is failure), an edge-stability table and a drift heatmap.
3. **What-if simulator**: change any variable and compare the causal twin with naive ML. A positive bar means risk goes down.
4. **Recommendation**: set a target risk and click **Find smallest intervention** to get the recommended action, before/after risk, a 90% confidence interval and the causal explanation.

---

## Limitations

- **Real data has no ground-truth interventions.** Effects on AI4I are model-based estimates that should be confirmed by a pilot or A/B test. Causal accuracy is verified on the simulated plant.
- **AI4I is not a time series.** Drift detection is demonstrated on the plant simulator.
- **Linear structural model** with no hidden confounders.
- **"Current failure risk" is the mean risk of units in the danger zone**, not the overall failure rate.
- Temperature changes in percent are large on the Kelvin scale (5% is about 15 K), so those what-if bars are indicative only.

## Next steps

Nonlinear structural models, hidden-confounder handling, streaming ingestion, and live deployment on plant or cloud telemetry (for example, the Azure Predictive Maintenance dataset).

## Market need

Unplanned downtime is very costly in manufacturing, energy, data centers and logistics. Existing tools raise alerts but leave root-cause analysis manual. CausalTwin offers explainable, actionable decisions for plant and reliability managers, IT operations teams and equipment makers, and could be sold as per-asset SaaS.

## License and data credit

Code: MIT (add a `LICENSE` file if you want this to apply).
Dataset: AI4I 2020 Predictive Maintenance, UCI Machine Learning Repository, CC BY 4.0.
