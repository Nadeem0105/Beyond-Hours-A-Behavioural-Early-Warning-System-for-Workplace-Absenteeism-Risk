# Beyond Hours — A Behavioural Early Warning System for Workplace Absenteeism Risk

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-f7931e?logo=scikit-learn)](https://scikit-learn.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-frontend-black?logo=next.js)](https://nextjs.org)

> **Research Question:** Can machine learning reliably classify employees into Low, Medium, or High absenteeism risk tiers — and which behavioral, systemic, and demographic factors most strongly predict extreme absenteeism?

---

## Project Overview

This project reframes the [UCI Absenteeism at Work dataset](https://archive.ics.uci.edu/ml/datasets/Absenteeism+at+work) as a **3-class risk classification task**:

| Risk Tier | Absenteeism Hours | Count | % of Dataset |
|-----------|-------------------|-------|--------------|
| Low       | 0 – 3 hrs         | 401   | 54.2%        |
| Medium    | 3 – 8 hrs         | 276   | 37.3%        |
| High      | > 8 hrs           | 63    | 8.5%         |

---

## Key Results

| Model               | Accuracy | Macro F1 |
|---------------------|----------|----------|
| Logistic Regression | ~0.62    | ~0.44    |
| Decision Tree       | ~0.67    | ~0.54    |
| **Random Forest**   | **~0.70**| **~0.58**|

- **Top Predictive Feature:** `Reason for Absence — Medical Consultation` (RF importance: 0.112)
- **Engineered features** (`Commute Burden Index`, `Workload Pressure`) both appear in the Top 10 most important features, validating the feature engineering step.
- **Statistical significance:** Paired t-test (RF vs DT) confirms the improvement is statistically significant (p < 0.05).

---

## Repository Structure

```
Beyond-Hours/
├── Beyond_Hours.ipynb          # Main notebook — full ML pipeline + 6 post-baseline tasks
├── Absenteeism_at_work.csv     # UCI dataset (raw)
├── Project_Proposal.md         # Project proposal document
├── Project_Workflow.md         # Step-by-step workflow notes
├── poster_visuals/             # A3-poster-ready plots (300 DPI)
│   ├── 01_risk_tier_distribution.png
│   ├── 05_histogram_absenteeism_cutoffs.png
│   ├── 08_correlation_heatmap.png
│   ├── 09_shap_summary.png
│   └── 10_feature_importances_clean.png
├── backend/                    # FastAPI inference server
│   └── main.py
└── frontend/                   # Next.js prediction UI
    └── src/
```

---

## Notebook Structure (`Beyond_Hours.ipynb`)

| Step | Description |
|------|-------------|
| 1 | Data loading & sanity checks |
| 2 | Target engineering — binning hours into risk tiers |
| 3 | ICD-10 reason grouping into 4 categories |
| 4 | Exploratory Data Analysis (7 plots) |
| 5 | Feature engineering (Commute Burden Index, Workload Pressure) |
| 6 | Preprocessing pipeline (OneHotEncoder + StandardScaler, leakage-safe) |
| 7 | Baseline models — LR, DT, RF |
| 8 | Feature importance analysis |
| 9 | Cross-validation (K-Fold vs LOOCV) |
| 10 | Pipeline with engineered features |
| 11 | Final model & project conclusion |
| Post-Baseline | Task 1: K-Fold vs LOOCV · Task 2: Class Imbalance · Task 3: Hyperparameter Tuning · Task 4: SHAP · Task 5: Error Analysis · Task 6: Statistical Significance |

---

## Setup & Running Locally

### 1. Clone the repository
```bash
git clone https://github.com/Nadeem0105/Beyond-Hours-A-Behavioural-Early-Warning-System-for-Workplace-Absenteeism-Risk.git
cd Beyond-Hours-A-Behavioural-Early-Warning-System-for-Workplace-Absenteeism-Risk
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### 3. Run the notebook
Open `Beyond_Hours.ipynb` in Jupyter and run all cells sequentially.

### 4. Start the backend (FastAPI)
```bash
python -m uvicorn backend.main:app --reload
# Runs at http://localhost:8000
```

### 5. Start the frontend (Next.js)
```bash
cd frontend
npm install
npm run dev
# Runs at http://localhost:3000
```

---

## Tech Stack

- **Data & ML:** Python, pandas, scikit-learn, SHAP
- **Visualization:** matplotlib, seaborn
- **Backend:** FastAPI, uvicorn
- **Frontend:** Next.js (TypeScript)
- **Notebook:** Jupyter

---

## Dataset

**Source:** [UCI Machine Learning Repository — Absenteeism at Work](https://archive.ics.uci.edu/ml/datasets/Absenteeism+at+work)  
**Records:** 740 · **Features:** 20 raw + 2 engineered  
**Target:** 3-class risk tier (Low / Medium / High)
