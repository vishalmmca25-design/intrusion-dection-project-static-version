# FlowGuard — CICIDS2017 Network Intrusion Detector

A full-stack demo: a Python/scikit-learn model trained on CICIDS2017 flow
data, a **FastAPI** backend that serves predictions (with auto-generated
Swagger docs at `/docs`), and a React frontend with four views: a single-flow
inspector, batch CSV upload, a prediction history log, and a model-insights
dashboard (metrics, confusion matrix, feature importances).

```
cicids-ids/
├── backend/
│   ├── features.py             # shared feature schema (24 CICIDS2017 columns)
│   ├── generate_sample_data.py # synthetic stand-in dataset (used if data/ is empty)
│   ├── train_model.py          # trains + evaluates + saves the model
│   ├── app.py                  # FastAPI app: predict, batch, csv upload, insights, history
│   ├── requirements.txt
│   ├── data/                   # put the real CICIDS2017 CSVs here (see data/README.md)
│   └── model/                  # created by train_model.py (model.pkl, scaler.pkl, metadata.json)
└── frontend/
    ├── src/
    │   ├── App.jsx              # tabbed layout: Flow Inspector / Batch / History / Insights
    │   ├── api.js
    │   └── components/          # FlowForm, VerdictPanel, FlowTrace, BatchUpload, HistoryPanel, InsightsPanel
    └── package.json
```

## 1. Get the real dataset (recommended)

This repo ships with a synthetic data generator so you can run the whole
pipeline immediately, but a model trained on synthetic data isn't something
you should trust. For a real model:

1. Download the CICIDS2017 CSVs ("MachineLearningCSV.zip") from
   https://www.unb.ca/cic/datasets/ids-2017.html
2. Unzip and drop the 8 CSV files into `backend/data/`
3. Re-run `python train_model.py` — it will use the real files automatically.

See `backend/data/README.md` for details.

## 2. Backend setup

```bash
cd backend
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt

python train_model.py     # trains the model, prints metrics, saves to ./model/
python app.py              # starts the FastAPI server on http://localhost:5000
```

(`python app.py` runs uvicorn with `--reload` under the hood. You can also
run `uvicorn app:app --reload --port 5000` directly.)

Quick sanity check:

```bash
curl http://localhost:5000/api/health
```

Interactive API docs (try every endpoint from the browser, including file
upload): **http://localhost:5000/docs**

### API endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | Model status + evaluation metrics |
| GET | `/api/features` | Feature schema (labels, units, example values) |
| GET | `/api/samples` | Example benign + attack flow payloads |
| POST | `/api/predict` | Score a single flow (`{"features": {...}}`) |
| POST | `/api/predict/batch` | Score a JSON array of flows |
| POST | `/api/predict/csv` | Score a CSV file of flows (multipart upload) |
| GET | `/api/insights` | Feature importances + confusion matrix |
| GET | `/api/history` | Last 50 predictions this server session |
| DELETE | `/api/history` | Clear the history log |

## 3. Frontend setup

In a second terminal:

```bash
cd frontend
npm install
npm run dev                # starts on http://localhost:5173
```

The dev server proxies `/api/*` to `http://127.0.0.1:5000` (see
`vite.config.js`), so just open http://localhost:5173 — no CORS setup
needed in dev (the FastAPI backend also allows all origins by default, so
it works even without the proxy).

Four tabs:
- **Flow Inspector** — fill in one flow's stats (or load a benign/attack
  sample) and get an instant verdict with a confidence breakdown.
- **Batch Upload** — drag in a CSV of many flows and get a per-row verdict
  table plus an intrusion/normal summary.
- **History** — every prediction made this server session (manual, batch,
  or CSV), newest first.
- **Model Insights** — held-out test accuracy/precision/recall/F1/ROC-AUC,
  a confusion matrix, and the top predictive features.

For a production build: `npm run build` outputs static files to
`frontend/dist/` that you can serve from any static host — just make sure
`/api` is proxied (nginx, etc.) to wherever `app.py` is deployed, or update
`src/api.js`'s `BASE` constant to point at your API's full URL.

## How the model works

- **Task**: binary classification — `BENIGN` vs `ATTACK` (all CICIDS2017
  attack labels — DoS, DDoS, PortScan, Brute Force, Web Attack, Bot,
  Infiltration — are collapsed into one `ATTACK` class for this demo).
- **Features**: 24 flow-level statistics (timing, packet volume, packet
  size, byte/packet rates, TCP flag counts) selected from CICIDS2017's ~80
  CICFlowMeter columns — enough to be a genuinely usable web form while
  still capturing most of the signal. Edit `backend/features.py` to change
  the feature set (e.g. to use the full column list); `train_model.py` and
  `app.py` both read from that one file.
- **Model**: `RandomForestClassifier(n_estimators=200, class_weight="balanced")`
  with a `StandardScaler` on the inputs. Simple, fast to train, and
  reasonably robust to CICIDS2017's class imbalance (~80% benign traffic).
- **Extending to multiclass**: the label collapsing happens in one line in
  `train_model.py` (`df["is_attack"] = ...`). Swap that for the raw `Label`
  column and change the classifier's target to get attack-type
  classification instead of just binary detection.

## Notes & limitations

- The bundled synthetic dataset exists only so the pipeline runs without a
  6GB download — it is *not* a substitute for the real CICIDS2017 data, and
  a model trained on it will look unrealistically perfect (see the 100%
  metrics on first run). Train on the real CSVs before trusting any output.
- This is a demo/teaching project, not a production IDS. Real intrusion
  detection needs live packet capture (e.g. CICFlowMeter or Zeek) to
  compute these flow features from actual traffic, continuous retraining,
  and much more validation than a single held-out split.
