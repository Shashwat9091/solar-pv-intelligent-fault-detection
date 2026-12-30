# Intelligent Solar PV Fault Detection & Diagnostics

A Python-based analytics prototype for detecting underperformance and abnormal behavior in photovoltaic systems from time-series telemetry. It combines physics-informed feature engineering, statistical detection, unsupervised machine learning, event tracking, performance evaluation and a Streamlit dashboard.

**Demonstration scope:** This repository candidate runs entirely on generated synthetic telemetry and a fictional demonstration asset registry. No original SCADA records, site drawings, credentials or live connections are needed. It is a monitoring research prototype, not a plant-control system, and has not been validated on an operating facility.

## Features

- Data-quality checks, short-gap imputation and Hampel filtering.
- Rating-normalized power, robust fleet reference and rolling features.
- Threshold detection, persistence-based non-parametric dynamic fault detection (NPDFD), CUSUM and Isolation Forest risk scoring.
- Event classification and lifecycle tracking.
- Performance indicators including specific yield, availability, estimated energy loss, fault duration, MTBF and MTTR.
- K-Means, DBSCAN and SHAP-based model explanations.
- Six interactive dashboard views for overview, string health, event timeline, energy loss, KPIs and maintenance prioritization.

## Architecture

```mermaid
flowchart TD
    A[Synthetic PV telemetry] --> B[Data quality and cleaning]
    B --> C[Normalized features and fleet comparison]
    C --> D[Statistical and ML fault detectors]
    D --> E[Alarm aggregation and event tracking]
    E --> F[Performance evaluation]
    D --> G[Clustering and explainability]
    F --> H[Streamlit dashboard]
    G --> H
```

## Repository structure

```text
dashboard/           Streamlit application and six views
pipeline/            Synthetic generator and end-to-end runner
pv_unified_engine/   Cleaning, features and detector aggregation
pv_events/           Event classification and lifecycle management
pv_evaluation/       Fault tracking and performance indicators
pv_ml/               Clustering, feature matrices and explanations
tests/               Smoke and output checks
string_schedule.csv  Fictional demonstration registry
requirements.txt     Tested Python dependencies
```

## Run the synthetic demonstration

From the repository root, using Python 3.13:

```bash
python -m venv .venv
```

Activate the environment on Windows with `.\.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python pipeline/run_pipeline.py
python -m streamlit run dashboard/app.py
```

The runner generates a deterministic default synthetic day with 721 polling cycles, writes fresh CSV/Parquet/JSON outputs under `pipeline/output/`, and makes those outputs available in the dashboard. Generated results are intentionally ignored by Git.

## Validation and limitations

After regenerating pipeline outputs, run:

```bash
python -m unittest discover -s tests -v
```

A successful run demonstrates that the software pipeline and dashboard operate on synthetic telemetry. It does **not** establish accuracy, precision, recall, reliability in the field, compliance certification, or suitability for automatic control. The simplified simulator is not a calibrated physical plant model. Detector thresholds and event deduplication require further validation; the fixed CUSUM baseline can create alarms during normal irradiance transitions. Isolation Forest training samples are filtered for data quality, not guaranteed healthy operation. Clustering labels and maintenance suggestions are heuristic and require engineering review.

The prepared demo was verified locally on Python 3.13.2: the default run completed with **721 cycles**, **7,210 decision rows** and **102 event records**. All three automated smoke test cases passed, including all six dashboard pages. The event-record count is not a count of independently confirmed faults: the simulation deliberately injects only six scenarios and repeated detections are possible.

## Attribution and release scope

This portfolio demonstration is based on a collaboratively developed research internship prototype. Credit is due to the original project team. The demonstration uses synthetic data and generic asset labels; it does not include the original SCADA records or internal facility documentation. No open-source software license is granted.
