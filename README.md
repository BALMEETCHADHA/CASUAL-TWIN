# CausalTwin — AI that discovers WHY a system is failing

A causal digital twin: ingests sensor/event data, discovers cause→effect links (dynamic causal graph),
separates correlation from intervention, simulates what-if changes, recommends the smallest fix, and
explains its confidence.

## RUN IT (Windows, VS Code) — from scratch
1. **Extract** this zip (right-click > Extract All). Never run from inside the zip.
2. Install **Python 3.11/3.12** from python.org — tick **"Add python.exe to PATH"**. Check: `python --version`.
3. Install **VS Code** + the **Python** extension. **File > Open Folder** > this project folder (the one containing `app.py`).
4. **Terminal > New Terminal**, then:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python get_data.py
```
(PowerShell "scripts disabled" error: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use a Command Prompt terminal.
Mac/Linux: `source .venv/bin/activate`. If `python` is not found try `py`.)
`get_data.py` downloads the REAL AI4I 2020 dataset to `data/ai4i2020.csv`. If it fails, download `ai4i2020.csv` from
https://archive.ics.uci.edu/dataset/601 and save it in `data/` with that exact name.
5. Run, in this order:
```
python test_causaltwin.py        # automated checks (all must PASS)
python evaluate.py               # accuracy report -> outputs/evaluation_report.txt
python run_demo.py --data ai4i   # command-line demo
streamlit run app.py             # dashboard at http://localhost:8501
```
Without the real CSV everything still runs on a clearly-labelled synthetic stand-in.

## More data to test with
`data/samples/` has 9 ready-made AI4I-format CSVs (tiny 40 rows ... 100,000 rows). In the dashboard choose
"AI4I 2020", then upload one in the sidebar. They are synthetic (not real machine data).

## Layout
```
app.py, ui.py          Streamlit dashboard + styling/Plotly charts
run_demo.py            CLI demo           evaluate.py   accuracy report
test_causaltwin.py     automated tests    get_data.py   downloads real data
causaltwin/core.py     engine (discovery, twin, simulator, recommender, confidence)
causaltwin/ai4i.py     AI4I adapter       causaltwin/plant.py   simulated plant with known truth
data/                  dataset (+ samples/)       .streamlit/config.toml   theme
PROJECT_EXPLAINED.md   meaning, market need, viva Q&A
```

## Accuracy — how to report it
`evaluate.py` gives (A) prediction quality on a held-out 20% test set (accuracy, precision, recall, F1, ROC-AUC) and
(B) causal quality vs known ground truth (edge precision/recall, what-if error vs naive ML, recommendation validity).
Accuracy alone is misleading with ~3-5% failures — quote recall and ROC-AUC too. Causal accuracy can only be scored on
synthetic/simulated data; on real AI4I there are no ground-truth interventions.

## Deploy
Push to GitHub, then share.streamlit.io > New app > repo, branch `main`, file `app.py`.

## Limitations
Linear structural equations for process variables; PC assumes no hidden confounders; AI4I is i.i.d. (drift is shown on
the plant simulator); on real data effects are model-based estimates, not proofs.
