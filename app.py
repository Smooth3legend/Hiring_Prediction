
from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import pdfplumber
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False


# ============================================================
# AI HIRING PREDICTION SYSTEM
# NIELIT - Data Curation Using Python
# Local-only Streamlit application
# ============================================================

st.set_page_config(
    page_title="AI Hiring Prediction System",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "resume_dataset.csv"

# Theme state: the UI defaults to the reference dark theme.
if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "Dark"
ui_theme = st.session_state.ui_theme
IS_DARK = ui_theme == "Dark"
CHART_BG = "#191c23" if IS_DARK else "#f5f6f8"
CHART_TEXT = "#d9dee6" if IS_DARK else "#303640"
CHART_MUTED = "#9da4af" if IS_DARK else "#69727f"
CHART_GRID = "#444a56" if IS_DARK else "#d3d7de"


# ============================================================
# DARK PRODUCT UI
# ============================================================

st.markdown(
    """
<style>
/* ---------- Global ---------- */
:root {
    --bg: #191c23;
    --panel: #191c23;
    --panel-2: #292d36;
    --panel-3: #2a2e37;
    --border: #444a56;
    --text: #f5f7fb;
    --muted: #9ba2af;
    --blue: #9ecfff;
    --yellow: #f2cf70;
    --green: #46ef78;
    --purple: #8f7cff;
}
html, body, [class*="css"] {
    font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont,
                 "Segoe UI", sans-serif;
}
.stApp {
    background: #444a56;
    color: var(--text);
}
.block-container {
    max-width: 1600px;
    padding: 18px 28px 34px 20px;
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background:#292d36;
    border-right: 1px solid #2c3442;
    min-width: 220px;
}
section[data-testid="stSidebar"] > div {
    padding: 22px 14px 18px 14px;
}
.side-brand {
    display:flex;
    align-items:center;
    gap:10px;
    margin: 3px 7px 24px;
}
.side-logo {
    width:34px;
    height:34px;
    border:1px solid #59616e;
    border-radius:8px;
    display:flex;
    align-items:center;
    justify-content:center;
    color:#e1e5ea;
    background:#343943;
    font-size:14px;
    font-weight:800;
}
.side-title {
    color:#f7f8fb;
    font-size:13px;
    line-height:1.15;
    font-weight:800;
}
.side-sub {
    color:#78859a;
    font-size:10px;
    margin-top:5px;
    letter-spacing:1px;
}
.side-caption {
    color:#68758a;
    font-size:8px;
    text-transform:uppercase;
    letter-spacing:1.6px;
    font-weight:700;
    margin: 16px 8px 8px;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 5px;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius:7px;
    padding:8px 8px;
    color:#9ba8bb !important;
    font-size:11px;
    font-weight:600;
    transition: all .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:#202838;
    color:#fff !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background:#444a56;
    color:#fff !important;
    box-shadow:none;
}
.side-status {
    margin-top:24px;
    padding:11px;
    border:1px solid #2c3748;
    border-radius:9px;
    background:#171e29;
}
.status-line {
    display:flex;
    align-items:center;
    gap:7px;
    font-size:9px;
    color:#8e9bad;
    margin:5px 0;
}
.dot-green { width:6px;height:6px;border-radius:50%;background:#46ef78;display:inline-block; }
.dot-blue { width:6px;height:6px;border-radius:50%;background:#8dbef4;display:inline-block; }

/* ---------- Page ---------- */
.page-top {
    display:flex;
    justify-content:space-between;
    align-items:flex-start;
    margin: 3px 0 14px;
}
.page-title {
    font-size:28px;
    line-height:1.12;
    font-weight:800;
    letter-spacing:-.4px;
    color:#f6f7fb;
}
.page-subtitle {
    margin-top:5px;
    color:#a1a7b1;
    font-size:13px;
}
.page-chip {
    border:1px solid #30394a;
    background:#171d27;
    color:#9ba8ba;
    padding:7px 10px;
    border-radius:7px;
    font-size:9px;
}

/* ---------- Cards ---------- */
.card {
    background:#191c23;
    border:1px solid #444a56;
    border-radius:10px;
    box-shadow:0 12px 28px rgba(0,0,0,.10);
}
.card-pad { padding:14px 15px; }
.card-title {
    color:#f0f3f8;
    font-size:14px;
    font-weight:800;
    letter-spacing:.1px;
}
.card-sub {
    color:#9da4af;
    font-size:12px;
    margin-top:4px;
}
.kpi {
    padding:13px 15px 11px;
    min-height:82px;
}
.kpi-label {
    color:#a5abb5;
    font-size:12px;
    text-transform:uppercase;
    letter-spacing:.7px;
}
.kpi-value {
    color:#f4f6fa;
    font-size:28px;
    line-height:1.05;
    font-weight:800;
    margin-top:7px;
}
.kpi-foot {
    color:#728095;
    font-size:10px;
    margin-top:5px;
}
.panel-gap { margin-top:12px; }

/* ---------- Tables ---------- */
div[data-testid="stDataFrame"] {
    border:1px solid #30394a;
    border-radius:8px;
    overflow:hidden;
}
table { font-size:10px !important; }

/* ---------- Inputs ---------- */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background:#1a1d24 !important;
    color:#e9edf5 !important;
    border:1px solid #414752 !important;
    border-radius:7px !important;
}
div[data-baseweb="select"] > div {
    background:#1a1d24 !important;
    border:1px solid #414752 !important;
    border-radius:7px !important;
}
.stSlider [data-baseweb="slider"] {
    color:#a9cfff !important;
}
.stButton > button {
    border-radius:7px !important;
    border:1px solid #555d69 !important;
    background:#3b404b !important;
    color:white !important;
    font-weight:800 !important;
    font-size:13px !important;
    box-shadow:0 5px 14px rgba(0,0,0,.12);
}
.stDownloadButton > button {
    border-radius:7px !important;
    border:1px solid #4a505c !important;
    background:#2a2e37 !important;
    color:#cdd6e4 !important;
    font-size:12px !important;
}

/* ---------- Pills / tags ---------- */
.pill {
    display:inline-block;
    padding:4px 8px;
    margin:2px 4px 2px 0;
    border:1px solid #3a4558;
    background:#242c39;
    border-radius:999px;
    color:#b9c5d5;
    font-size:11px;
}
.badge-green {
    display:inline-block;
    padding:4px 7px;
    border-radius:999px;
    background:rgba(70,239,120,.10);
    color:#72ef96;
    border:1px solid rgba(70,239,120,.25);
    font-size:10px;
    font-weight:800;
}
.badge-yellow {
    display:inline-block;
    padding:4px 7px;
    border-radius:999px;
    background:rgba(242,207,112,.09);
    color:#f2d277;
    border:1px solid rgba(242,207,112,.24);
    font-size:10px;
    font-weight:800;
}
.badge-blue {
    display:inline-block;
    padding:4px 7px;
    border-radius:999px;
    background:rgba(158,207,255,.09);
    color:#a7d3ff;
    border:1px solid rgba(158,207,255,.22);
    font-size:10px;
    font-weight:800;
}

/* ---------- Workflow ---------- */
.workflow {
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:5px;
    margin-top:15px;
}
.wf-item { flex:1; text-align:center; }
.wf-icon {
    width:38px;height:38px;
    margin:0 auto 6px;
    border-radius:50%;
    border:1px solid #526077;
    background:#202733;
    color:#b8c7db;
    display:flex;align-items:center;justify-content:center;
    font-size:15px;
}
.wf-name { color:#dce2eb;font-size:9px;font-weight:800; }
.wf-arrow { color:#647185;font-size:18px; }

/* ---------- Prediction ---------- */
.pred-card {
    text-align:center;
    padding:24px 18px;
    min-height:370px;
}
.pred-result {
    font-size:36px;
    font-weight:900;
    letter-spacing:-1px;
    margin:18px 0 4px;
}
.pred-hire { color:#43ef77; }
.pred-reject { color:#ff7272; }
.confidence-ring {
    width:132px;height:132px;
    margin:20px auto 12px;
    border-radius:50%;
    display:flex;
    align-items:center;
    justify-content:center;
    position:relative;
}
.ring-inner {
    width:100px;height:100px;
    border-radius:50%;
    background:#1b212c;
    display:flex;align-items:center;justify-content:center;
    color:#eaf0f7;font-size:20px;font-weight:800;
}
.pred-note { color:#7d899b;font-size:9px;line-height:1.5; }

/* ---------- Audit ---------- */
.audit-model {
    padding:16px;
    min-height:188px;
}
.audit-best {
    border-color:#8e7331;
    box-shadow:0 0 0 1px rgba(242,207,112,.18),0 8px 25px rgba(242,207,112,.06);
}
.audit-name {
    color:#e9edf5;font-size:14px;font-weight:800;
}
.audit-best .audit-name { color:#f2d277; }
.audit-metrics {
    display:grid;
    grid-template-columns:repeat(4,1fr);
    gap:8px;
    margin-top:16px;
}
.audit-metric-label { color:#7f8b9e;font-size:8px; }
.audit-metric-value { color:#a9d3ff;font-size:16px;font-weight:800;margin-top:4px; }
.audit-best .audit-metric-value { color:#f2d277; }

/* ---------- Alert ---------- */
.stAlert {
    background:#1a212c !important;
    border:1px solid #344052 !important;
    color:#b9c4d4 !important;
    border-radius:8px !important;
}

/* ---------- Hide streamlit clutter ---------- */
[data-testid="stToolbar"] { visibility:hidden; height:0; }
[data-testid="stDecoration"] { display:none; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# THEME OVERRIDES
# ============================================================
if ui_theme == "Light":
    st.markdown(
        """
        <style>
        .stApp { background:#e7e9ed !important; color:#171a20 !important; }
        .block-container { background:transparent; }
        section[data-testid="stSidebar"] { background:#dfe2e7 !important; border-right:1px solid #c3c7cf !important; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label { color:#4e5662 !important; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#d2d6dd !important; color:#171a20 !important; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#343943 !important; color:#ffffff !important; box-shadow:none !important; }
        .side-title { color:#171a20 !important; }
        .side-sub, .side-caption, .side-foot { color:#68717e !important; }
        .side-logo { background:#cfd3da !important; border-color:#b6bcc6 !important; color:#343943 !important; }
        .page-title { color:#171a20 !important; }
        .page-subtitle { color:#68717e !important; }
        .card { background:#f5f6f8 !important; border-color:#c9cdd4 !important; box-shadow:0 7px 20px rgba(40,45,55,.07) !important; }
        .card-title { color:#171a20 !important; }
        .card-sub, .kpi-label, .kpi-foot { color:#6d7682 !important; }
        .kpi-value { color:#171a20 !important; }
        .wf-icon { background:#e5e7eb !important; border-color:#9ca3af !important; color:#4d5664 !important; }
        .wf-name { color:#333a45 !important; }
        .wf-arrow { color:#7b8491 !important; }
        .pred-note { color:#68717e !important; }
        .audit-name { color:#20242b !important; }
        .audit-metric-label { color:#69727f !important; }
        .stTextInput input, .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] > div { background:#ffffff !important; color:#171a20 !important; border-color:#c5cad2 !important; }
        .stDownloadButton > button { background:#e4e6ea !important; color:#303641 !important; border-color:#bfc4cc !important; }
        .stAlert { background:#f4f5f7 !important; border-color:#c8cdd5 !important; color:#3d4652 !important; }
        .side-foot { border-top:1px solid #c4c8d0; margin-top:18px; padding-top:12px; font-size:9px; line-height:1.4; }
        [data-testid="stDataFrame"] { border-color:#c8cdd5 !important; }
        </style>
        """, unsafe_allow_html=True
    )
else:
    st.markdown(
        """<style>
        .side-foot { border-top:1px solid #343d4c; margin-top:18px; padding-top:12px; color:#737f91; font-size:9px; line-height:1.4; }
        </style>""", unsafe_allow_html=True
    )


# ============================================================
# DATA CURATION
# ============================================================

def normalize_list(value: object) -> str:
    if pd.isna(value):
        return "Not Provided"
    parts = [p.strip() for p in re.split(r"[,;|]", str(value)) if p.strip()]
    return ", ".join(parts) if parts else "Not Provided"


@st.cache_data(show_spinner=False)
def load_and_curate(path: str):
    raw = pd.read_csv(path)
    df = raw.copy()

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    for col in ["Skills", "Education", "Certifications", "Job Role", "Recruiter Decision"]:
        if col in df:
            df[col] = df[col].astype("string").str.strip()

    education_map = {
        "BTech": "B.Tech", "B. Tech": "B.Tech", "b.tech": "B.Tech",
        "MTech": "M.Tech", "M. Tech": "M.Tech", "m.tech": "M.Tech",
        "BSc": "B.Sc", "bsc": "B.Sc",
        "MSc": "M.Sc", "msc": "M.Sc",
    }
    df["Education"] = df["Education"].replace(education_map).fillna("Not Specified")
    df["Job Role"] = df["Job Role"].fillna("Not Specified")
    df["Skills"] = df["Skills"].apply(normalize_list)
    df["Certifications"] = df["Certifications"].apply(normalize_list)

    decision_map = {
        "hire": "Hire", "hired": "Hire", "1": "Hire", "yes": "Hire",
        "reject": "Reject", "rejected": "Reject", "0": "Reject", "no": "Reject",
    }
    df["Recruiter Decision"] = (
        df["Recruiter Decision"].astype(str).str.lower().str.strip().replace(decision_map)
    )

    numeric_cols = [
        "Experience (Years)",
        "Salary Expectation ($)",
        "Projects Count",
        "AI Score (0-100)",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    duplicate_mask = df.duplicated(keep="first")
    duplicates_removed = int(duplicate_mask.sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df["Experience (Years)"] = df["Experience (Years)"].clip(lower=0)
    df["Salary Expectation ($)"] = df["Salary Expectation ($)"].clip(lower=0)
    df["Projects Count"] = df["Projects Count"].clip(lower=0)
    df["AI Score (0-100)"] = df["AI Score (0-100)"].clip(0, 100)

    def count_items(v):
        if str(v) == "Not Provided":
            return 0
        return len([x for x in str(v).split(",") if x.strip()])

    df["Skills Count"] = df["Skills"].apply(count_items)
    df["Certifications Count"] = df["Certifications"].apply(count_items)

    report = {
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "curated_rows": len(df),
        "curated_columns": len(df.columns),
        "missing_cells": int(raw.isna().sum().sum()),
        "cert_missing": int(raw["Certifications"].isna().sum()),
        "duplicates": duplicates_removed,
    }
    return raw, df, report


# ============================================================
# MODEL PIPELINE
# ============================================================

NUMERIC_FEATURES = [
    "Experience (Years)",
    "Salary Expectation ($)",
    "Projects Count",
    "Skills Count",
    "Certifications Count",
]
CATEGORICAL_FEATURES = ["Education", "Job Role"]
MODEL_FEATURES = [
    "Skills",
    "Experience (Years)",
    "Education",
    "Job Role",
    "Salary Expectation ($)",
    "Projects Count",
    "Skills Count",
    "Certifications Count",
]


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("skills_tfidf", TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[\w+#.]+\b",
            ngram_range=(1, 2),
            min_df=1,
        ), "Skills"),
    ])


@st.cache_resource(show_spinner=False)
def train_models(curated_df: pd.DataFrame):
    X = curated_df[MODEL_FEATURES].copy()
    y = curated_df["Recruiter Decision"].map({"Reject": 0, "Hire": 1})

    if y.isna().any():
        raise ValueError("Target column contains values other than Hire/Reject.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    models = {}
    rows = []

    for name, estimator in estimators.items():
        pipe = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)

        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
        })
        models[name] = pipe

    metrics = pd.DataFrame(rows).sort_values(
        "F1 Score", ascending=False
    ).reset_index(drop=True)

    return models, metrics, X_test, y_test


# ============================================================
# CHART HELPERS
# ============================================================

def dark_fig(figsize=(6, 3.2)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(CHART_GRID)
    ax.grid(axis="y", color=CHART_GRID, alpha=.65, linewidth=.7)
    return fig, ax


def style_ax(ax):
    ax.tick_params(colors=CHART_MUTED, labelsize=9)
    ax.xaxis.label.set_color(CHART_MUTED)
    ax.yaxis.label.set_color(CHART_MUTED)
    ax.title.set_color(CHART_TEXT)
    for spine in ax.spines.values():
        spine.set_color(CHART_GRID)


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="card kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-foot">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel_open(title, subtitle=""):
    st.markdown(
        f"""
        <div class="card card-pad">
            <div class="card-title">{title}</div>
            <div class="card-sub">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def panel_close():
    st.markdown("</div>", unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(
        f"""
        <div class="page-top">
            <div>
                <div class="page-title">{title}</div>
                <div class="page-subtitle">{subtitle}</div>
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# LOAD
# ============================================================

try:
    raw_df, df, curation = load_and_curate(str(DATA_PATH))
    models, metrics, X_test, y_test = train_models(df)
except FileNotFoundError:
    st.error(
        "Dataset not found. Put resume_dataset.csv inside the project's data folder."
    )
    st.stop()
except Exception as exc:
    st.error(f"Project initialization failed: {exc}")
    st.stop()

best_model_name = metrics.iloc[0]["Model"]
best_model = models[best_model_name]

hire_count = int((df["Recruiter Decision"] == "Hire").sum())
reject_count = int((df["Recruiter Decision"] == "Reject").sum())
success_rate = hire_count / max(len(df), 1)
total_projects = int(df["Projects Count"].fillna(0).sum())


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="side-logo">AI</div>
            <div>
                <div class="side-title">AI Hiring<br>Prediction System</div>
                <div class="side-sub">NIELIT • DATA CURATION</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Overview",
            "Talent Data Pipeline",
            "Model Performance Audit",
            "Candidate Inference Engine",
            "Dataset Explorer",
            "Project Information",
        ],
        label_visibility="collapsed",
    )

    st.markdown('<div class="side-caption">APPEARANCE</div>', unsafe_allow_html=True)
    theme_choice = st.radio(
        "Theme",
        ["Dark", "Light"],
        index=0 if ui_theme == "Dark" else 1,
        horizontal=True,
        label_visibility="collapsed",
        key="theme_selector",
    )
    if theme_choice != st.session_state.ui_theme:
        st.session_state.ui_theme = theme_choice
        st.rerun()

    st.markdown(
        '<div class="side-foot">NIELIT • DATA CURATION USING PYTHON</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE: EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":
    page_header(
        "Executive Talent Overview",
        "High-level view of the curated candidate pipeline and hiring outcomes",
    )

    cols = st.columns(4)
    with cols[0]:
        metric_card("Total Resumes", f"{len(df):,}", "Curated candidate records")
    with cols[1]:
        metric_card("Candidates Hired", f"{hire_count:,}", "Historical recruiter decisions")
    with cols[2]:
        metric_card("Success Rate", f"{success_rate:.1%}", "Hire / total candidates")
    with cols[3]:
        metric_card("Projects Completed", f"{total_projects:,}", "Total projects in dataset")

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.1, 1.0, .95])

    with c1:
        panel_open("Hiring Distribution by Role", "Hire and reject outcomes across applied job roles")
        role_counts = pd.crosstab(df["Job Role"], df["Recruiter Decision"])
        role_counts = role_counts.sort_values(
            "Hire" if "Hire" in role_counts.columns else role_counts.columns[0],
            ascending=False,
        ).head(8)

        fig, ax = dark_fig((6.0, 3.4))
        x = np.arange(len(role_counts))
        width = .36
        if "Hire" in role_counts:
            ax.bar(x - width/2, role_counts["Hire"], width, label="Hire", color="#9ec9f2")
        if "Reject" in role_counts:
            ax.bar(x + width/2, role_counts["Reject"], width, label="Reject", color="#65d5bb")
        ax.set_xticks(x)
        ax.set_xticklabels(role_counts.index, rotation=30, ha="right")
        ax.set_ylabel("Candidates")
        ax.legend(frameon=False, fontsize=8, labelcolor="#aab5c5")
        style_ax(ax)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        panel_close()

    with c2:
        panel_open("Candidate Hiring Snapshot", "Distribution by education")
        edu_counts = pd.crosstab(df["Education"], df["Recruiter Decision"])
        edu_counts["Total"] = edu_counts.sum(axis=1)
        edu_counts = edu_counts.sort_values("Total", ascending=False).head(6)
        fig, ax = dark_fig((5.3, 3.4))
        vals = edu_counts["Total"].values
        labels = edu_counts.index.astype(str).tolist()
        wedges, texts = ax.pie(
            vals,
            labels=labels,
            startangle=90,
            wedgeprops={"width": .36, "edgecolor": CHART_BG},
            textprops={"color": CHART_MUTED, "fontsize": 9},
        )
        ax.text(0, 0.06, f"{len(df):,}", ha="center", va="center",
                color=CHART_TEXT, fontsize=18, fontweight="800")
        ax.text(0, -0.13, "TOTAL", ha="center", va="center",
                color=CHART_MUTED, fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        panel_close()

    with c3:
        panel_open("Pipeline Visualization", "Local inference environment")
        st.markdown(
            """
            <div style="height:205px;display:flex;align-items:center;justify-content:center;">
                <div style="width:90%;height:140px;border:1px solid #343e50;border-radius:50%;
                position:relative;opacity:.8;background:
                radial-gradient(ellipse at 50% 50%,rgba(117,131,158,.20),transparent 58%),
                linear-gradient(12deg,transparent 48%,#657286 49%,transparent 51%),
                linear-gradient(168deg,transparent 48%,#657286 49%,transparent 51%);">
                    <div style="position:absolute;left:20%;top:28%;width:8px;height:8px;background:#46ef78;border-radius:50%;box-shadow:0 0 16px #46ef78;"></div>
                    <div style="position:absolute;left:52%;top:48%;width:7px;height:7px;background:#9ecfff;border-radius:50%;box-shadow:0 0 16px #9ecfff;"></div>
                    <div style="position:absolute;right:20%;top:36%;width:7px;height:7px;background:#f2cf70;border-radius:50%;box-shadow:0 0 16px #f2cf70;"></div>
                    <div style="position:absolute;bottom:10px;left:0;right:0;text-align:center;color:#6f7d92;font-size:8px;letter-spacing:1.5px;">PIPELINE VISUALIZATION</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        panel_close()

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)
    panel_open("System Snapshot", "Current model and dataset health")
    snapshot = pd.DataFrame({
        "Metric": [
            "Raw records", "Curated records", "Missing cells before curation",
            "Duplicates removed", "Best model", "Best F1 score",
            "Leakage audit", "Inference mode"
        ],
        "Value": [
            f"{len(raw_df):,}", f"{len(df):,}", f"{curation['missing_cells']:,}",
            f"{curation['duplicates']:,}", best_model_name,
            f"{metrics.iloc[0]['F1 Score']:.2%}",
            "AI Score excluded", "Local"
        ],
        "Status": ["OK"] * 8
    })
    st.dataframe(snapshot, use_container_width=True, hide_index=True)
    panel_close()


# ============================================================
# PAGE: TALENT DATA PIPELINE
# ============================================================

elif page == "Talent Data Pipeline":
    page_header(
        "Talent Data Pipeline & Cleaning",
        "Inspect the raw dataset, curated dataset and every curation stage",
    )

    c1, c2 = st.columns(2)

    with c1:
        panel_open("Raw Dataset", "First records before the curation pipeline")
        raw_preview = raw_df.head(7).copy()
        st.dataframe(raw_preview, use_container_width=True, hide_index=True, height=225)
        st.caption(f"Showing 7 of {len(raw_df):,} raw records")
        panel_close()

    with c2:
        panel_open("Curated Dataset", "Cleaned, validated and feature-engineered records")
        curated_preview = df.head(7).copy()
        st.dataframe(curated_preview, use_container_width=True, hide_index=True, height=225)
        st.caption(f"Showing 7 of {len(df):,} curated records")
        panel_close()

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)
    panel_open("Workflow Pipeline", "The data lifecycle used by the application")
    st.markdown(
        """
        <div class="workflow">
            <div class="wf-item"><div class="wf-icon">▤</div><div class="wf-name">1. DATA INGESTION</div></div>
            <div class="wf-arrow">→</div>
            <div class="wf-item"><div class="wf-icon">⌕</div><div class="wf-name">2. DATA CURATION</div></div>
            <div class="wf-arrow">→</div>
            <div class="wf-item"><div class="wf-icon">◌</div><div class="wf-name">3. DATA ANALYSIS</div></div>
            <div class="wf-arrow">→</div>
            <div class="wf-item"><div class="wf-icon">✣</div><div class="wf-name">4. MODEL PREDICTION</div></div>
            <div class="wf-arrow">→</div>
            <div class="wf-item"><div class="wf-icon">•••</div><div class="wf-name">STATUS</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    panel_close()

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)

    tabs = st.tabs([
        "1. Overview", "2. Missing Values", "3. Duplicates",
        "4. Data Cleaning", "5. Feature Engineering"
    ])

    with tabs[0]:
        a, b, c, d = st.columns(4)
        with a: metric_card("Missing Values", f"{curation['missing_cells']:,}", "Before handling")
        with b: metric_card("Duplicates Removed", str(curation["duplicates"]), "Exact duplicate rows")
        with c: metric_card("Columns Processed", str(curation["raw_columns"]), "Source columns")
        with d: metric_card("Final Records", f"{len(df):,}", "After cleaning")

        panel_open("Curation Status", "Every stage completed locally")
        operations = pd.DataFrame({
            "Stage": [
                "Data ingestion", "Missing-value audit", "Duplicate audit",
                "Text normalization", "Categorical standardization",
                "Numeric conversion", "Range validation", "Feature engineering"
            ],
            "Status": ["Completed"] * 8,
            "Result": [
                "CSV loaded", f"{curation['missing_cells']} cells found",
                f"{curation['duplicates']} duplicates removed",
                "Skills & certifications cleaned", "Education / decision normalized",
                "Numeric fields converted", "Invalid negative values prevented",
                "Skills Count / Certifications Count created"
            ]
        })
        st.dataframe(operations, use_container_width=True, hide_index=True)
        panel_close()

    with tabs[1]:
        missing = pd.DataFrame({
            "Column": raw_df.columns,
            "Non-Null Count": [int(raw_df[c].notna().sum()) for c in raw_df.columns],
            "Null Count": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
            "Missing %": [f"{raw_df[c].isna().mean():.2%}" for c in raw_df.columns],
            "Dtype": [str(raw_df[c].dtype) for c in raw_df.columns],
        })
        st.dataframe(missing, use_container_width=True, hide_index=True)

    with tabs[2]:
        duplicate_rows = raw_df[raw_df.duplicated(keep=False)]
        if duplicate_rows.empty:
            st.success("No exact duplicate rows found.")
        else:
            st.warning(f"{curation['duplicates']} duplicate row(s) removed during curation.")
            st.dataframe(duplicate_rows, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.markdown(
            """
            <div class="card card-pad">
            <span class="badge-green">COMPLETED</span>
            <p style="color:#c3ccd9;font-size:11px;margin-top:12px;">
            Column names are standardized, whitespace is removed, list fields are normalized,
            education labels are standardized, recruiter decisions are normalized to Hire/Reject,
            numerical values are converted safely, and impossible negative values are clipped.
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tabs[4]:
        st.dataframe(
            df[[
                "Resume_ID", "Skills", "Skills Count",
                "Certifications", "Certifications Count"
            ]].head(30),
            use_container_width=True,
            hide_index=True,
        )

    st.download_button(
        "Download Curated Dataset",
        df.to_csv(index=False).encode("utf-8"),
        "curated_resume_dataset.csv",
        "text/csv",
    )


# ============================================================
# PAGE: MODEL PERFORMANCE AUDIT
# ============================================================

elif page == "Model Performance Audit":
    page_header(
        "Model Performance Auditing",
        "Compare classifiers and audit the features used for model training",
    )

    model_cols = st.columns(2)
    for idx, model_name in enumerate(["Logistic Regression", "Random Forest"]):
        row = metrics[metrics["Model"] == model_name].iloc[0]
        with model_cols[idx]:
            best_class = "audit-best" if model_name == best_model_name else ""
            badge = '<span class="badge-yellow">BEST MODEL</span>' if model_name == best_model_name else '<span class="badge-blue">BASELINE</span>'
            st.markdown(
                f"""
                <div class="card audit-model {best_class}">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div class="audit-name">{model_name.upper()}</div>
                        {badge}
                    </div>
                    <div class="audit-metrics">
                        <div><div class="audit-metric-label">ACCURACY</div><div class="audit-metric-value">{row['Accuracy']:.1%}</div></div>
                        <div><div class="audit-metric-label">PRECISION</div><div class="audit-metric-value">{row['Precision']:.1%}</div></div>
                        <div><div class="audit-metric-label">RECALL</div><div class="audit-metric-value">{row['Recall']:.1%}</div></div>
                        <div><div class="audit-metric-label">F1 SCORE</div><div class="audit-metric-value">{row['F1 Score']:.2f}</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)

    panel_open("Performance Comparison", "Metrics calculated on a stratified 20% hold-out test set")
    fig, ax = dark_fig((10, 3.2))
    x = np.arange(4)
    width = .34
    names = ["Accuracy", "Precision", "Recall", "F1 Score"]
    lr = metrics[metrics["Model"] == "Logistic Regression"].iloc[0]
    rf = metrics[metrics["Model"] == "Random Forest"].iloc[0]
    ax.plot(x, [lr[n] for n in names], marker="o", linewidth=2, color="#b2cbe6", label="Logistic Regression")
    ax.plot(x, [rf[n] for n in names], marker="o", linewidth=2, color="#e3c45f", label="Random Forest")
    ax.set_xticks(x, names)
    ax.set_ylim(.75, 1.02)
    ax.legend(frameon=False, fontsize=8, labelcolor="#b9c3d1")
    style_ax(ax)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    panel_close()

    panel_open("Feature Engineering Auditing", "Columns intentionally included or excluded from training")
    audit = pd.DataFrame({
        "Feature": [
            "Skills", "Experience (Years)", "Education", "Job Role",
            "Salary Expectation ($)", "Projects Count", "Skills Count",
            "Certifications Count", "Resume_ID", "Name", "AI Score (0-100)"
        ],
        "Action": [
            "Used — TF-IDF", "Used — numeric", "Used — one-hot", "Used — one-hot",
            "Used — numeric", "Used — numeric", "Used — engineered",
            "Used — engineered", "Removed — identifier", "Removed — identifier",
            "Removed — leakage risk"
        ],
        "Reason": [
            "Technical skill text", "Relevant experience", "Categorical qualification",
            "Applied role", "Candidate expectation", "Project volume",
            "Skill breadth", "Certification breadth", "Not predictive by identity",
            "Identifier / privacy consideration",
            "Can encode target decision too directly"
        ]
    })
    st.dataframe(audit, use_container_width=True, hide_index=True)
    panel_close()

    st.markdown(
        """<div class="warning" style="margin-top:12px;">
        <b>Leakage audit:</b> AI Score is retained for analysis but excluded from model training.
        This prevents the model from learning a feature that may already encode the target decision.
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        panel_open("Confusion Matrix", "Best model on the test set")
        pred = best_model.predict(X_test)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        fig, ax = dark_fig((5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Reject", "Hire"])
        ax.set_yticks([0, 1], ["Reject", "Hire"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white", fontsize=14, fontweight="800")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        panel_close()
    with c2:
        panel_open("Classification Report", "Precision, recall and F1 by class")
        report_df = pd.DataFrame(
            classification_report(
                y_test, pred,
                target_names=["Reject", "Hire"],
                output_dict=True
            )
        ).transpose().round(3)
        st.dataframe(report_df, use_container_width=True)
        panel_close()


# ============================================================
# PAGE: CANDIDATE INFERENCE
# ============================================================

elif page == "Candidate Inference Engine":
    page_header(
        "Candidate Inference Engine",
        "Enter candidate information and run the selected model locally",
    )

    left, right = st.columns([1.0, 1.05])

    with left:
        panel_open("Candidate Profile", "Information used by the predictive model")
        candidate_id = st.text_input("Candidate ID", value="CAND-001")

        exp = st.slider(
            "Experience (Years)",
            min_value=0.0,
            max_value=20.0,
            value=3.5,
            step=.5,
        )
        st.caption("0 years  •  Less experienced                    20 years  •  Senior")

        skills_text = st.text_input(
            "Skills (e.g., Python, SQL, ML)",
            value="Python, SQL, Machine Learning, Pandas",
        )

        education_options = sorted(df["Education"].dropna().unique().tolist())
        education = st.selectbox("Education", education_options)

        role_options = sorted(df["Job Role"].dropna().unique().tolist())
        role = st.selectbox("Job Role", role_options)

        certs = st.text_input(
            "Certifications",
            value="AWS, Google Cloud",
        )

        salary = st.number_input(
            "Salary Expectation ($)",
            min_value=0.0,
            max_value=500000.0,
            value=60000.0,
            step=1000.0,
        )

        projects = st.number_input(
            "Projects Completed",
            min_value=0,
            max_value=100,
            value=4,
            step=1,
        )

        details = st.text_area(
            "Details",
            value="Strong technical profile with practical project experience.",
            height=90,
        )

        predict_clicked = st.button(
            "Run Hiring Prediction",
            type="primary",
            use_container_width=True,
        )
        panel_close()

    with right:
        panel_open("Hiring Prediction Results", "Output from the best-performing model")
        if predict_clicked:
            def item_count(value):
                return 0 if not value.strip() else len(
                    [x for x in re.split(r"[,;|]", value) if x.strip()]
                )

            candidate = pd.DataFrame([{
                "Skills": normalize_list(skills_text),
                "Experience (Years)": exp,
                "Education": education,
                "Job Role": role,
                "Salary Expectation ($)": salary,
                "Projects Count": projects,
                "Skills Count": item_count(skills_text),
                "Certifications Count": item_count(certs),
            }])

            prediction = int(best_model.predict(candidate)[0])
            probability = float(best_model.predict_proba(candidate)[0, 1])

            if prediction == 1:
                result_class = "pred-hire"
                result_icon = "✓"
                result_text = "HIRE"
            else:
                result_class = "pred-reject"
                result_icon = "×"
                result_text = "REJECT"

            # Approximate visual confidence ring using conic-gradient.
            angle = max(1, min(359, int(probability * 360)))
            ring_color = "#43ef77" if prediction else "#ff7272"

            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="pred-result {result_class}">
                        {result_icon} {result_text}
                    </div>
                    <div class="confidence-ring"
                         style="background:conic-gradient({ring_color} {angle}deg,#2a313d 0deg);">
                        <div class="ring-inner">{probability:.1%}</div>
                    </div>
                    <div style="color:#dce3ec;font-size:11px;font-weight:800;">
                        PREDICTION CONFIDENCE: {probability:.1%}
                    </div>
                    <div style="margin-top:8px;color:#9ba7b8;font-size:10px;">
                        Using Best Model: <b style="color:#e6ebf2;">{best_model_name}</b>
                    </div>
                    <div class="pred-note" style="margin-top:14px;">
                        Candidate ID: {candidate_id}<br>
                        Role: {role} &nbsp; • &nbsp; Education: {education}<br>
                        Experience: {exp:.1f} years &nbsp; • &nbsp; Projects: {projects}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="pred-card" style="display:flex;align-items:center;justify-content:center;">
                    <div>
                        <div style="font-size:30px;color:#68758a;">◈</div>
                        <div style="color:#d9e0ea;font-size:13px;font-weight:800;margin-top:10px;">
                            Ready for inference
                        </div>
                        <div class="pred-note" style="margin-top:7px;">
                            Complete the candidate profile and run the local prediction engine.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        panel_close()

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)
    panel_open("Inference Notes", "How this prediction should be interpreted")
    st.markdown(
        """
        <span class="badge-blue">LOCAL MODEL</span>
        <span class="badge-green">NO EXTERNAL API</span>
        <span class="badge-yellow">HUMAN REVIEW REQUIRED</span>
        <p style="color:#8c98aa;font-size:9px;margin-top:10px;">
        This is an academic prediction system. The probability is a model estimate,
        not a guaranteed hiring decision. Real recruitment systems require fairness,
        privacy, explainability and human oversight.
        </p>
        """,
        unsafe_allow_html=True,
    )
    panel_close()


# ============================================================
# PAGE: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":
    page_header(
        "Dataset Explorer",
        "Search, filter and inspect the curated resume records",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        decisions = st.multiselect(
            "Decision",
            sorted(df["Recruiter Decision"].unique()),
            default=sorted(df["Recruiter Decision"].unique()),
        )
    with c2:
        roles = st.multiselect(
            "Job Role",
            sorted(df["Job Role"].unique()),
            default=sorted(df["Job Role"].unique()),
        )
    with c3:
        educations = st.multiselect(
            "Education",
            sorted(df["Education"].unique()),
            default=sorted(df["Education"].unique()),
        )

    filtered = df[
        df["Recruiter Decision"].isin(decisions)
        & df["Job Role"].isin(roles)
        & df["Education"].isin(educations)
    ]

    st.markdown(
        f"<span class='badge-blue'>SHOWING {len(filtered):,} OF {len(df):,} RECORDS</span>",
        unsafe_allow_html=True,
    )
    st.dataframe(
        filtered,
        use_container_width=True,
        height=580,
        hide_index=True,
    )

    st.download_button(
        "Download Filtered Data",
        filtered.to_csv(index=False).encode("utf-8"),
        "filtered_resume_dataset.csv",
        "text/csv",
    )


# ============================================================
# PAGE: PROJECT INFORMATION
# ============================================================

else:
    page_header(
        "Project Information",
        "Architecture, methodology and implementation notes",
    )

    c1, c2 = st.columns(2)
    with c1:
        panel_open("Project Objective")
        st.markdown(
            """
            <p style="color:#a9b4c4;font-size:10px;line-height:1.65;">
            Build an AI-assisted hiring prediction system that demonstrates the complete
            lifecycle of data curation, exploratory analysis, feature engineering,
            machine learning, evaluation and local candidate inference.
            </p>
            """,
            unsafe_allow_html=True,
        )
        panel_close()
    with c2:
        panel_open("Technology Stack")
        st.markdown(
            """
            <span class="pill">Python</span>
            <span class="pill">Pandas</span>
            <span class="pill">NumPy</span>
            <span class="pill">Scikit-learn</span>
            <span class="pill">Matplotlib</span>
            <span class="pill">Streamlit</span>
            <span class="pill">PDFPlumber</span>
            """,
            unsafe_allow_html=True,
        )
        panel_close()

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)
    panel_open("Machine Learning Features")
    st.code(
        """Skills                  → TF-IDF
Experience (Years)      → Numeric
Education               → One-Hot Encoding
Job Role                → One-Hot Encoding
Salary Expectation ($)  → Numeric
Projects Count          → Numeric
Skills Count            → Engineered
Certifications Count    → Engineered

Excluded:
Resume_ID              → Identifier
Name                   → Identifier
AI Score (0-100)       → Target leakage risk
""",
        language="text",
    )
    panel_close()

    st.markdown('<div class="panel-gap"></div>', unsafe_allow_html=True)
    panel_open("Local Architecture")
    st.markdown(
        """
        <div style="display:flex;align-items:center;justify-content:center;gap:12px;
        flex-wrap:wrap;padding:18px 4px;">
            <div class="card card-pad" style="min-width:130px;text-align:center;">CSV Dataset</div>
            <div style="color:#69768a;">→</div>
            <div class="card card-pad" style="min-width:130px;text-align:center;">Curation</div>
            <div style="color:#69768a;">→</div>
            <div class="card card-pad" style="min-width:130px;text-align:center;">ML Pipeline</div>
            <div style="color:#69768a;">→</div>
            <div class="card card-pad" style="min-width:130px;text-align:center;">Local Inference</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    panel_close()

    st.markdown(
        """<div class="warning" style="margin-top:12px;">
        <b>Academic safety note:</b> This application is a project demonstration.
        It should not be used as the sole basis for real employment decisions.
        </div>""",
        unsafe_allow_html=True,
    )
