# AI Hiring Prediction System — NIELIT (Final UI)

A local-only end-to-end **Data Curation + Machine Learning** project for the NIELIT **Data Curation Using Python** course.

## Final UI changes

The interface follows the supplied reference more closely:
- graphite gray outer workspace
- charcoal dashboard panels
- neutral gray sidebar and active navigation state
- larger, more readable typography
- no icons beside sidebar navigation options
- no “ACTIVE (LOCAL) • MODEL READY” header chip
- Dark / Light theme selector in the sidebar
- blue Logistic Regression accents
- gold Random Forest / best-model accents
- green Hire prediction state
- rounded cards, audit panels, workflow and data tables

## Folder structure

```text
AI_Hiring_Prediction_NIELIT_FINAL/
├── app.py
├── requirements.txt
├── README.md
├── run_project.bat
├── run_project.ps1
└── data/
    └── resume_dataset.csv
```

## Run on Windows

### Easiest method

1. Extract the ZIP.
2. Open the folder in VS Code.
3. Double-click `run_project.bat`.
4. Wait for installation to finish.
5. Open `http://localhost:8501` if the browser does not open automatically.

### Manual VS Code method

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If you do not want to activate the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Main functionality

### Executive Talent Overview
- Total resumes
- Candidates hired
- Success rate
- Projects completed
- Hiring distribution by role
- Candidate education snapshot
- System/data snapshot

### Talent Data Pipeline & Cleaning
- Raw vs curated data
- Missing-value audit
- Duplicate audit
- Text normalization
- Categorical standardization
- Numeric conversion and validation
- Feature engineering
- Curated CSV download

### Model Performance Auditing
- Logistic Regression
- Random Forest
- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix
- Classification report
- Feature engineering audit
- Target-leakage audit

### Candidate Inference Engine
- Candidate ID
- Experience
- Skills
- Education
- Job role
- Certifications
- Salary expectation
- Projects
- Hire/Reject prediction
- Model probability/confidence

### Dataset Explorer
- Filter by decision
- Filter by job role
- Filter by education
- Inspect records
- Download filtered CSV

### Project Information
- Objective
- Technology stack
- ML feature design
- Local architecture

## ML pipeline

Target: `Recruiter Decision`

- Hire = 1
- Reject = 0

Features used:
- Skills → TF-IDF
- Experience → numeric
- Education → one-hot
- Job Role → one-hot
- Salary Expectation → numeric
- Projects Count → numeric
- Skills Count → engineered
- Certifications Count → engineered

Models:
- Logistic Regression
- Random Forest

The application selects the model with the highest F1 score on a stratified 20% hold-out test set.

### Leakage audit

`AI Score (0-100)` is intentionally excluded from training because it may encode the recruiter outcome and create target leakage. `Resume_ID` and `Name` are also excluded because they are identifiers rather than predictive features.

## Local-only architecture

```text
CSV → Data Curation → Feature Engineering → Model Training → Local Inference
                                                     ↓
                                           http://localhost:8501
```

No cloud deployment, database, API key or external hosting is required.

## Important academic note

This is an educational hiring-prediction demonstration. A real recruitment system requires fairness evaluation, privacy protection, explainability, human review and legal/compliance checks.
