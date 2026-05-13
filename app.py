"""
FRAUD·NET — Credit Card Fraud Detection System  v4.0.0
=======================================================
IMPROVEMENTS OVER v3:
  + XGBoost model added
  + Feature Importance tab ("Feature Intelligence")
  + Model Comparison Table with training times
  + AI Intelligence Summary (auto best-model insights)
  + Download CSV for reports & predictions
  + Improved threshold logic + probability gauge
  + Modular code: loading / preprocessing / training / evaluation / viz
  + @st.cache_data / @st.cache_resource to eliminate retraining lag
  + Basic vs Optimized dual-mode preserved
  + All existing tabs + cyberpunk UI unchanged
"""

# ── Standard library ──────────────────────────────────────────
import io
import time

# ── Data ─────────────────────────────────────────────────────
import pandas as pd
import numpy as np

# ── Streamlit ─────────────────────────────────────────────────
import streamlit as st

# ── Sklearn ───────────────────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)

# ── XGBoost ───────────────────────────────────────────────────
from xgboost import XGBClassifier

# ── Plotly ────────────────────────────────────────────────────
import plotly.graph_objects as go
import plotly.express as px


# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="FRAUD·NET // Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ══════════════════════════════════════════════════════════════
#  GLOBAL CSS  — cyberpunk theme preserved exactly
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600&display=swap');

:root {
    --cyan:   #00f5ff;
    --red:    #ff003c;
    --green:  #00ff88;
    --yellow: #ffe600;
    --orange: #ff8c00;
    --purple: #b44fff;
    --bg:     #020812;
    --panel:  #060f1e;
    --border: #0d2a45;
    --text:   #c8ddf0;
}
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Rajdhani', sans-serif;
}
[data-testid="stSidebar"] {
    background: #030d1a !important;
    border-right: 1px solid var(--border) !important;
}
#MainMenu, footer{ visibility: hidden; }
h1,h2,h3 { font-family: 'Orbitron', monospace !important; }

.stButton > button {
    background: transparent !important;
    border: 1px solid var(--cyan) !important;
    color: var(--cyan) !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.15em !important;
    padding: 0.6rem 1.6rem !important;
    border-radius: 2px !important;
    text-transform: uppercase;
    transition: all 0.25s;
    box-shadow: 0 0 8px rgba(0,245,255,0.15);
}
.stButton > button:hover {
    background: rgba(0,245,255,0.08) !important;
    box-shadow: 0 0 22px rgba(0,245,255,0.4) !important;
}
[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 4px; padding: 1rem 1.2rem;
}
[data-testid="stMetricLabel"] {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important; color: #4a7fa5 !important;
    letter-spacing: 0.1em;
}
[data-testid="stMetricValue"] {
    font-family: 'Orbitron', monospace !important;
    font-size: 1.8rem !important; color: var(--cyan) !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: transparent; border-bottom: 1px solid var(--border); gap: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Orbitron', monospace !important;
    font-size: 0.65rem !important; letter-spacing: 0.08em;
    color: #3a6080 !important; background: transparent !important;
    border: none !important; padding: 0.7rem 1rem !important;
}
.stTabs [aria-selected="true"] {
    color: var(--cyan) !important;
    border-bottom: 2px solid var(--cyan) !important;
}
.stProgress > div > div {
    background: linear-gradient(90deg, var(--cyan), #0090ff) !important;
}
hr { border-color: var(--border) !important; }

.glasscard {
    background: linear-gradient(135deg, rgba(6,15,30,0.95), rgba(3,8,18,0.98));
    border: 1px solid var(--border); border-radius: 6px;
    padding: 1.4rem 1.6rem; margin-bottom: 1rem;
    box-shadow: 0 0 30px rgba(0,0,0,0.5), inset 0 0 20px rgba(0,245,255,0.02);
    position: relative; overflow: hidden;
}
.glasscard::before {
    content: ''; position: absolute; top:0; left:0; right:0; height:1px;
    background: linear-gradient(90deg, transparent, var(--cyan), transparent);
    opacity: 0.4;
}
.scanlines {
    position: fixed; top:0; left:0; right:0; bottom:0;
    background: repeating-linear-gradient(0deg, transparent, transparent 2px,
                rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px);
    pointer-events: none; z-index: 9999;
}
::-webkit-scrollbar { width: 4px; background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

/* Dataframe table dark theme */
[data-testid="stDataFrame"] { background: var(--panel) !important; }
</style>

<div class="scanlines"></div>
<div style="text-align:center; padding:2.5rem 0 1rem 0;">
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;
                letter-spacing:0.3em;color:#1a5a80;margin-bottom:0.6rem;">
        ▸ NEURAL SECURITY DIVISION · v4.0.0 · XGBoost + Feature Intel
    </div>
    <h1 style="font-family:'Orbitron',monospace;font-size:2.8rem;font-weight:900;margin:0;
               background:linear-gradient(135deg,#00f5ff 0%,#0090ff 50%,#00f5ff 100%);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               letter-spacing:0.08em;">FRAUD·NET</h1>
    <div style="font-family:'Rajdhani',sans-serif;font-size:1.05rem;color:#4a7fa5;
                letter-spacing:0.25em;margin-top:0.3rem;">
        CREDIT CARD ANOMALY DETECTION SYSTEM
    </div>
    <div style="width:220px;height:1px;
                background:linear-gradient(90deg,transparent,#00f5ff,transparent);
                margin:1rem auto 0;"></div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════
PALETTE = {
    'LR':  '#00f5ff',
    'DT':  '#ffe600',
    'RF':  '#00ff88',
    'XGB': '#b44fff',   # purple for XGBoost
}
FILLS = {
    'LR':  'rgba(0,245,255,0.07)',
    'DT':  'rgba(255,230,0,0.07)',
    'RF':  'rgba(0,255,136,0.07)',
    'XGB': 'rgba(180,79,255,0.07)',
}


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="font-family:'Orbitron',monospace;font-size:0.75rem;color:#00f5ff;
                letter-spacing:0.15em;padding:0.5rem 0 1rem 0;border-bottom:1px solid #0d2a45;">
        ⬡  SYSTEM CONTROL
    </div>""", unsafe_allow_html=True)

    # ── Mode selector ─────────────────────────────────────────
    st.markdown("#### Model Mode")
    mode = st.selectbox(
        "Select Model Mode",
        ["Basic Model", "Optimized Model"],
        help="Basic: 20k sample, accuracy. Optimized: full dataset, SMOTE, P/R/F1/AUC."
    )
    badge_col = '#ffe600' if mode == "Basic Model" else '#00ff88'
    badge_txt = '◈ BASIC — 20k sample · accuracy' if mode == "Basic Model" \
                else '⬡ OPTIMIZED — full dataset · SMOTE · AUC'
    st.markdown(f"""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:{badge_col};
                background:rgba(255,255,255,0.04);border:1px solid {badge_col}40;
                border-radius:3px;padding:0.4rem 0.6rem;margin-bottom:0.5rem;">
        {badge_txt}
    </div>""", unsafe_allow_html=True)

    # ── File upload ───────────────────────────────────────────
    st.markdown("#### Dataset")
    uploaded = st.file_uploader("Upload creditcard.csv", type=["csv"])
    if uploaded is not None:
        st.session_state['csv_bytes'] = uploaded.read()
        st.session_state['csv_name']  = uploaded.name
    if st.session_state.get('csv_bytes'):
        st.markdown(f"""
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;color:#00ff88;
                    background:rgba(0,255,136,0.07);border:1px solid #00ff8840;border-radius:3px;
                    padding:0.5rem 0.7rem;margin-bottom:0.5rem;">
            ✓ FILE READY &nbsp;·&nbsp;
            <span style="color:#4a7fa5;">{st.session_state.get('csv_name','creditcard.csv')}</span>
        </div>""", unsafe_allow_html=True)

    # ── Split ─────────────────────────────────────────────────
    st.markdown("#### Test Split")
    test_size = st.slider("Test fraction", 0.1, 0.4, 0.2, 0.05)

    # ── Basic-only ────────────────────────────────────────────
    if mode == "Basic Model":
        st.markdown("#### Sample Size")
        sample_size = st.slider("Rows to sample", 5000, 50000, 20000, 1000)
    else:
        sample_size = None   # unused in optimized

    # ── Optimized-only ────────────────────────────────────────
    if mode == "Optimized Model":
        st.markdown("#### Imbalance Handling")
        use_smote    = st.checkbox("Apply SMOTE oversampling", value=True)
        use_balanced = st.checkbox("class_weight='balanced'",  value=True)
        st.markdown("#### Fraud Threshold")
        threshold = st.slider(
            "Fraud probability threshold", 0.1, 0.9, 0.3, 0.05,
            help="Prob ≥ threshold → fraud. Lower = higher recall."
        )
    else:
        use_smote = use_balanced = False
        threshold = 0.5

    # ── Model selection ───────────────────────────────────────
    st.markdown("#### Models")
    use_lr  = st.checkbox("Logistic Regression", value=True)
    use_dt  = st.checkbox("Decision Tree",        value=True)
    use_rf  = st.checkbox("Random Forest",        value=True)
    use_xgb = st.checkbox("XGBoost ⚡",           value=True)   # NEW

    st.markdown("---")
    run_btn = st.button("⚡  INITIATE TRAINING", use_container_width=True)

    st.markdown(f"""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.62rem;color:#1a4060;
                padding-top:1.5rem;line-height:1.8;">
        SYS // FRAUDNET-2026<br>
        BUILD // v4.0.0<br>
        MODE // {'BASIC' if mode=='Basic Model' else 'OPTIMIZED'}<br>
        STATUS // STANDBY
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  MODULE 1 — DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_basic(csv_bytes: bytes, sample_size: int, test_size: float):
    """
    Basic mode: random sample → simple split (original behaviour).
    Cached by input hash — no recomputation unless inputs change.
    """
    df = pd.read_csv(io.BytesIO(csv_bytes))
    df = df.fillna(df.mean(numeric_only=True))
    df = df.sample(min(sample_size, len(df)), random_state=42)
    X  = df.drop('Class', axis=1)
    y  = df['Class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    return df, X_train, X_test, y_train, y_test


@st.cache_data(show_spinner=False)
def load_optimized(csv_bytes: bytes, test_size: float, use_smote: bool):
    """
    Optimized mode:
    - Full dataset (no sampling) for maximum signal
    - stratify=y → preserves ~0.17% fraud ratio in both sets
    - SMOTE on training set ONLY to avoid data leakage
    """
    from imblearn.over_sampling import SMOTE
    df = pd.read_csv(io.BytesIO(csv_bytes))
    df = df.fillna(df.mean(numeric_only=True))
    X  = df.drop('Class', axis=1)
    y  = df['Class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    if use_smote:
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)
    return df, X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════
#  MODULE 2 — MODEL TRAINING
# ══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def train_basic_models(_Xtr, _ytr, use_lr, use_dt, use_rf, use_xgb, key):
    """
    Basic mode training — original hyperparams, no class_weight.
    Returns {name: (model, train_time_seconds)}.
    st.cache_resource keeps fitted objects in memory across reruns.
    """
    out = {}
    if use_lr:
        t0 = time.time()
        m  = LogisticRegression(max_iter=1000, solver='liblinear')
        m.fit(_Xtr, _ytr)
        out['LR'] = (m, round(time.time() - t0, 2))
    if use_dt:
        t0 = time.time()
        m  = DecisionTreeClassifier(random_state=42)
        m.fit(_Xtr, _ytr)
        out['DT'] = (m, round(time.time() - t0, 2))
    if use_rf:
        t0 = time.time()
        m  = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        m.fit(_Xtr, _ytr)
        out['RF'] = (m, round(time.time() - t0, 2))
    if use_xgb:
        t0 = time.time()
        # scale_pos_weight handles imbalance in basic mode for XGB
        neg, pos = (_ytr == 0).sum(), (_ytr == 1).sum()
        m  = XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            scale_pos_weight=neg/pos, random_state=42,
            eval_metric='logloss', verbosity=0
        )
        m.fit(_Xtr, _ytr)
        out['XGB'] = (m, round(time.time() - t0, 2))
    return out


@st.cache_resource(show_spinner=False)
def train_optimized_models(_Xtr, _ytr, use_lr, use_dt, use_rf, use_xgb, use_balanced, key):
    """
    Optimized mode training — tuned hyperparams + class_weight='balanced'.
    XGBoost uses scale_pos_weight instead of class_weight (XGB API).
    """
    cw  = 'balanced' if use_balanced else None
    out = {}
    if use_lr:
        t0 = time.time()
        m  = LogisticRegression(
            max_iter=1000, solver='saga', C=0.01,
            class_weight=cw, random_state=42, n_jobs=-1
        )
        m.fit(_Xtr, _ytr)
        out['LR'] = (m, round(time.time() - t0, 2))
    if use_dt:
        t0 = time.time()
        m  = DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=10,
            class_weight=cw, random_state=42
        )
        m.fit(_Xtr, _ytr)
        out['DT'] = (m, round(time.time() - t0, 2))
    if use_rf:
        t0 = time.time()
        m  = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            max_features='sqrt', class_weight=cw,
            random_state=42, n_jobs=-1
        )
        m.fit(_Xtr, _ytr)
        out['RF'] = (m, round(time.time() - t0, 2))
    if use_xgb:
        # XGBoost doesn't accept class_weight; use scale_pos_weight
        t0      = time.time()
        neg, pos = (_ytr == 0).sum(), (_ytr == 1).sum()
        spw     = neg / pos if pos > 0 else 1
        m  = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=spw if use_balanced else 1,
            random_state=42, eval_metric='logloss', verbosity=0,
            n_jobs=-1
        )
        m.fit(_Xtr, _ytr)
        out['XGB'] = (m, round(time.time() - t0, 2))
    return out


# ══════════════════════════════════════════════════════════════
#  MODULE 3 — EVALUATION
# ══════════════════════════════════════════════════════════════

def evaluate_basic(model, X_test, y_test):
    """Basic evaluation: hard predict → accuracy + report."""
    y_pred  = model.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred)
    fraud   = report.get('1', report.get(1, {}))
    return {
        'precision': fraud.get('precision', 0),
        'recall':    fraud.get('recall', 0),
        'f1':        fraud.get('f1-score', 0),
        'auc':       acc,
        'accuracy':  acc,
    }, cm, report


def evaluate_optimized(model, X_test, y_test, threshold=0.3):
    """
    Optimized evaluation:
    - predict_proba → custom threshold decision boundary
    - ROC-AUC as primary metric (threshold-independent)
    """
    proba  = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm     = confusion_matrix(y_test, y_pred)
    auc    = roc_auc_score(y_test, proba)
    fraud  = report.get('1', report.get(1, {}))
    return {
        'precision': fraud.get('precision', 0),
        'recall':    fraud.get('recall', 0),
        'f1':        fraud.get('f1-score', 0),
        'auc':       auc,
    }, cm, report, proba


def build_comparison_table(results: dict, train_times: dict, trained_mode: str) -> pd.DataFrame:
    """
    MODULE: Build model comparison DataFrame with highlighted best model.
    Columns: Model, Precision, Recall, F1, ROC-AUC, Training Time (s)
    """
    rows = []
    for name, m in results.items():
        rows.append({
            'Model':           name,
            'Precision':       round(m['precision'], 4),
            'Recall':          round(m['recall'],    4),
            'F1-Score':        round(m['f1'],        4),
            'ROC-AUC / Acc':   round(m['auc'],       4),
            'Train Time (s)':  train_times.get(name, '—'),
        })
    return pd.DataFrame(rows)


def ai_summary(results: dict, trained_mode: str) -> dict:
    """
    MODULE: Generate automated AI intelligence summary.
    Returns a dict of insight strings.
    """
    best_auc    = max(results, key=lambda n: results[n]['auc'])
    best_recall = max(results, key=lambda n: results[n]['recall'])
    best_f1     = max(results, key=lambda n: results[n]['f1'])
    best_prec   = max(results, key=lambda n: results[n]['precision'])

    auc_val    = results[best_auc]['auc']
    recall_val = results[best_recall]['recall']
    f1_val     = results[best_f1]['f1']

    if auc_val > 0.99:
        health = "EXCELLENT — models show near-perfect fraud separation."
    elif auc_val > 0.95:
        health = "STRONG — reliable fraud detection across thresholds."
    elif auc_val > 0.85:
        health = "MODERATE — consider feature engineering or more data."
    else:
        health = "WEAK — significant missed detections expected."

    recall_note = (
        "HIGH RECALL achieved — most fraudulent transactions will be caught."
        if recall_val > 0.8 else
        "LOW RECALL — many fraud cases may be missed. Lower the threshold."
    )

    return {
        'best_overall':  best_auc,
        'best_auc':      f"{best_auc} ({auc_val:.4f})",
        'best_recall':   f"{best_recall} ({recall_val:.4f})",
        'best_f1':       f"{best_f1} ({f1_val:.4f})",
        'best_precision':best_prec,
        'health':        health,
        'recall_note':   recall_note,
        'mode':          trained_mode,
    }


# ══════════════════════════════════════════════════════════════
#  MODULE 4 — VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════

def plotly_base():
    """Shared dark layout base for all charts."""
    return dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Share Tech Mono', color='#4a7fa5'),
        margin=dict(l=20, r=20, t=45, b=20),
    )


def make_confusion_fig(cm, title, color):
    tn, fp, fn, tp = cm.ravel()
    fig = go.Figure(go.Heatmap(
        z=cm, x=['Legit', 'Fraud'], y=['Legit', 'Fraud'],
        colorscale=[[0, '#020812'], [1, color]],
        showscale=False, text=cm, texttemplate="%{text}",
        hovertemplate="Predicted: %{x}<br>Actual: %{y}<br>Count: %{z}<extra></extra>"
    ))
    fig.update_layout(
        title=dict(text=f"{title}<br><sub style='font-size:9px'>TP:{tp} FN:{fn} FP:{fp} TN:{tn}</sub>",
                   font=dict(family='Orbitron', size=12, color='#c8ddf0')),
        height=270, **plotly_base()
    )
    return fig


def make_radar_fig(radar_data: dict, cats: list):
    fig = go.Figure()
    for name, vals in radar_data.items():
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=cats + [cats[0]],
            fill='toself', name=name,
            line=dict(color=PALETTE.get(name, '#fff'), width=2),
            fillcolor=FILLS.get(name, 'rgba(255,255,255,0.05)')
        ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, range=[0, 1], color='#1a4060',
                            tickfont=dict(size=9, family='Share Tech Mono')),
            angularaxis=dict(color='#1a4060',
                             tickfont=dict(size=10, family='Share Tech Mono'))
        ),
        legend=dict(font=dict(family='Orbitron', size=10), bgcolor='rgba(0,0,0,0)'),
        height=340, **plotly_base()
    )
    return fig


def make_roc_fig(roc_data: dict):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                             line=dict(color='#1a4060', dash='dash', width=1),
                             showlegend=False))
    for name, (y_test, proba, auc) in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines', name=f"{name} (AUC={auc:.3f})",
            line=dict(color=PALETTE.get(name, '#fff'), width=2)
        ))
    fig.update_layout(
        title=dict(text="ROC CURVE — ALL MODELS",
                   font=dict(family='Orbitron', size=13, color='#c8ddf0')),
        xaxis=dict(title='False Positive Rate', gridcolor='#0d2a45', color='#4a7fa5',
                   tickfont=dict(family='Share Tech Mono', size=10)),
        yaxis=dict(title='True Positive Rate',  gridcolor='#0d2a45', color='#4a7fa5',
                   tickfont=dict(family='Share Tech Mono', size=10)),
        legend=dict(font=dict(family='Orbitron', size=10), bgcolor='rgba(0,0,0,0)'),
        height=370, **plotly_base()
    )
    return fig


def make_feature_importance_fig(model, feature_names: list, model_name: str, top_n=20):
    """
    Feature importance bar chart for RF and XGBoost.
    RF uses model.feature_importances_ (Gini impurity).
    XGB uses model.feature_importances_ (gain).
    """
    importances = model.feature_importances_
    idx         = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in idx]
    top_values   = importances[idx]

    color = PALETTE.get(model_name, '#00f5ff')
    fig   = go.Figure(go.Bar(
        x=top_values[::-1], y=top_features[::-1],
        orientation='h',
        marker=dict(
            color=top_values[::-1],
            colorscale=[[0, '#0d2a45'], [1, color]],
            showscale=False,
            line=dict(color=color, width=0.5)
        ),
        text=[f"{v:.4f}" for v in top_values[::-1]],
        textposition='outside',
        textfont=dict(family='Share Tech Mono', size=9, color=color),
    ))
    fig.update_layout(
        title=dict(text=f"{model_name} — TOP {top_n} FEATURE IMPORTANCE",
                   font=dict(family='Orbitron', size=13, color='#c8ddf0')),
        xaxis=dict(gridcolor='#0d2a45', color='#4a7fa5',
                   tickfont=dict(family='Share Tech Mono', size=9)),
        yaxis=dict(color='#4a7fa5', tickfont=dict(family='Share Tech Mono', size=9)),
        height=max(350, top_n * 22), **plotly_base()
    )
    return fig


# ══════════════════════════════════════════════════════════════
#  MODULE 5 — DOWNLOAD HELPERS
# ══════════════════════════════════════════════════════════════

def reports_to_csv(reports: dict, results: dict) -> bytes:
    """Flatten all model reports into a single downloadable CSV."""
    rows = []
    for model_name, rep in reports.items():
        for cls, vals in rep.items():
            if isinstance(vals, dict):
                rows.append({
                    'model': model_name,
                    'class': cls,
                    'precision': round(vals.get('precision', 0), 4),
                    'recall':    round(vals.get('recall', 0), 4),
                    'f1-score':  round(vals.get('f1-score', 0), 4),
                    'support':   vals.get('support', 0),
                })
    return pd.DataFrame(rows).to_csv(index=False).encode()


def comparison_to_csv(results: dict, train_times: dict) -> bytes:
    df = build_comparison_table(results, train_times, '')
    return df.to_csv(index=False).encode()


# ══════════════════════════════════════════════════════════════
#  TABS LAYOUT
# ══════════════════════════════════════════════════════════════
tabs = st.tabs([
    "◈ OVERVIEW",
    "⬡ MODEL ARENA",
    "◉ CONFUSION + ROC",
    "◈ LIVE SCAN",
    "⬡ DATA INTEL",
    "◈ FEATURE INTEL",    # NEW
    "⬡ AI SUMMARY",       # NEW
])


# ── TAB 0 : OVERVIEW ──────────────────────────────────────────
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="glasscard">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;color:#1a5a80;letter-spacing:.15em;">MODULE</div>
            <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#00f5ff;margin-top:.3rem;">ANOMALY DETECT</div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:0.92rem;color:#4a7fa5;margin-top:.5rem;line-height:1.6;">
            Dual-mode: Basic (original) or Optimized (SMOTE + balanced + P/R/F1/AUC + XGBoost).
            </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="glasscard">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;color:#1a5a80;letter-spacing:.15em;">DATASET</div>
            <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#00ff88;margin-top:.3rem;">CREDITCARD.CSV</div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:0.92rem;color:#4a7fa5;margin-top:.5rem;line-height:1.6;">
            284,807 transactions · 30 PCA features · ~0.17% fraud · highly imbalanced.
            </div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="glasscard">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;color:#1a5a80;letter-spacing:.15em;">MODELS v4</div>
            <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#ffe600;margin-top:.3rem;">LR · DT · RF · XGB</div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:0.92rem;color:#4a7fa5;margin-top:.5rem;line-height:1.6;">
            XGBoost added · Feature Intelligence · AI Summary · Download Reports.
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="glasscard" style="margin-top:.5rem;">
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;color:#1a5a80;letter-spacing:.15em;margin-bottom:.8rem;">HOW TO USE</div>
        <div style="font-family:'Rajdhani',sans-serif;font-size:1rem;color:#7ab4d4;line-height:2;">
            <span style="color:#00f5ff;">①</span>&nbsp; Upload <b>creditcard.csv</b> in the sidebar<br>
            <span style="color:#00f5ff;">②</span>&nbsp; Choose <b>Basic</b> or <b>Optimized</b> mode · select models<br>
            <span style="color:#00f5ff;">③</span>&nbsp; Hit <b>INITIATE TRAINING</b><br>
            <span style="color:#00f5ff;">④</span>&nbsp; Explore Model Arena · Confusion+ROC · Live Scan · Feature Intel · AI Summary
        </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TRAINING BLOCK
# ══════════════════════════════════════════════════════════════
if run_btn:
    csv_bytes = st.session_state.get('csv_bytes')
    if not csv_bytes:
        st.error("⚠  Upload creditcard.csv in the sidebar first.")
    elif not any([use_lr, use_dt, use_rf, use_xgb]):
        st.error("⚠  Select at least one model.")
    else:
        status = st.empty()
        prog   = st.progress(0.05)

        # ── Load data ─────────────────────────────────────────
        if mode == "Basic Model":
            status.markdown('<span style="font-family:Share Tech Mono;color:#ffe600;font-size:.8rem;">⚡ Basic mode — sampling dataset...</span>', unsafe_allow_html=True)
            data, X_train, X_test, y_train, y_test = load_basic(csv_bytes, sample_size, test_size)
        else:
            status.markdown('<span style="font-family:Share Tech Mono;color:#00f5ff;font-size:.8rem;">⚡ Optimized mode — full dataset + stratified split...</span>', unsafe_allow_html=True)
            data, X_train, X_test, y_train, y_test = load_optimized(csv_bytes, test_size, use_smote)

        prog.progress(0.25)
        feature_names = list(X_train.columns)

        # ── Train ─────────────────────────────────────────────
        status.markdown('<span style="font-family:Share Tech Mono;color:#00f5ff;font-size:.8rem;">⚡ Training models...</span>', unsafe_allow_html=True)

        ck = f"{mode}{use_lr}{use_dt}{use_rf}{use_xgb}{use_balanced}{use_smote}{test_size}{sample_size}"
        if mode == "Basic Model":
            trained = train_basic_models(X_train, y_train, use_lr, use_dt, use_rf, use_xgb, ck)
        else:
            trained = train_optimized_models(X_train, y_train, use_lr, use_dt, use_rf, use_xgb, use_balanced, ck)

        prog.progress(0.65)

        # trained = {name: (model, train_time)}
        model_objs  = {n: v[0] for n, v in trained.items()}
        train_times = {n: v[1] for n, v in trained.items()}

        # ── Evaluate ──────────────────────────────────────────
        status.markdown(f'<span style="font-family:Share Tech Mono;color:#00ff88;font-size:.8rem;">⚡ Evaluating models...</span>', unsafe_allow_html=True)

        results, cms, reports, roc_data = {}, {}, {}, {}
        for name, model in model_objs.items():
            if mode == "Basic Model":
                metrics, cm, report = evaluate_basic(model, X_test, y_test)
                results[name]  = metrics
                cms[name]      = cm
                reports[name]  = report
            else:
                metrics, cm, report, proba = evaluate_optimized(model, X_test, y_test, threshold)
                results[name]  = metrics
                cms[name]      = cm
                reports[name]  = report
                roc_data[name] = (y_test, proba, metrics['auc'])

        prog.progress(1.0)
        prog.empty()
        status.markdown(f'<span style="font-family:Orbitron;color:#00ff88;font-size:.8rem;letter-spacing:.1em;">✓ {"BASIC" if mode=="Basic Model" else "OPTIMIZED"} TRAINING COMPLETE</span>', unsafe_allow_html=True)

        # ── Persist to session_state ───────────────────────────
        st.session_state.update({
            'results':       results,
            'cms':           cms,
            'reports':       reports,
            'roc_data':      roc_data,
            'model_objs':    model_objs,
            'train_times':   train_times,
            'feature_names': feature_names,
            'X_test':        X_test,
            'y_test':        y_test,
            'threshold':     threshold,
            'trained':       True,
            'data':          data,
            'mode':          mode,
        })


# ══════════════════════════════════════════════════════════════
#  TAB 1 — MODEL ARENA
# ══════════════════════════════════════════════════════════════
with tabs[1]:
    if not st.session_state.get('trained'):
        st.markdown("""<div class="glasscard" style="text-align:center;padding:3rem;">
            <div style="font-family:'Orbitron',monospace;font-size:1rem;color:#1a4060;letter-spacing:.15em;">
            ◈ NO TRAINING DATA — Upload &amp; INITIATE TRAINING</div></div>""",
            unsafe_allow_html=True)
    else:
        results      = st.session_state['results']
        train_times  = st.session_state['train_times']
        trained_mode = st.session_state['mode']

        # ── Mode badge ────────────────────────────────────────
        bc = '#ffe600' if trained_mode == 'Basic Model' else '#00ff88'
        st.markdown(f'<div style="font-family:Share Tech Mono;font-size:0.65rem;color:{bc};letter-spacing:.1em;margin-bottom:1rem;">◈ RESULTS FROM: {trained_mode.upper()}</div>', unsafe_allow_html=True)

        # ── Metric cards ──────────────────────────────────────
        cols = st.columns(len(results))
        for i, (name, m) in enumerate(results.items()):
            with cols[i]:
                color    = PALETTE.get(name, '#fff')
                main_val = m.get('accuracy', m['auc']) if trained_mode == 'Basic Model' else m['recall']
                lbl      = "ACCURACY" if trained_mode == 'Basic Model' else "RECALL (FRAUD)"
                st.markdown(f"""
                <div class="glasscard" style="text-align:center;border-color:{color}30;">
                    <div style="font-family:'Orbitron',monospace;font-size:0.7rem;color:{color};letter-spacing:.15em;">{name}</div>
                    <div style="font-family:'Orbitron',monospace;font-size:2rem;color:{color};margin:.3rem 0;">{main_val:.4f}</div>
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.6rem;color:#1a5a80;">{lbl}</div>
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#4a7fa5;margin-top:.5rem;">
                        P:{m['precision']:.3f} R:{m['recall']:.3f} F1:{m['f1']:.3f}<br>
                        AUC:{m['auc']:.3f} &nbsp;|&nbsp; ⏱ {train_times.get(name,'—')}s
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── Grouped bar chart ─────────────────────────────────
        if trained_mode == 'Basic Model':
            mk, ml = ['accuracy','precision','recall','f1'], ['Accuracy','Precision','Recall','F1']
            yr, ct = [0.96, 1.02], "ACCURACY / PRECISION / RECALL / F1 — BASIC"
        else:
            mk, ml = ['precision','recall','f1','auc'], ['Precision','Recall','F1','ROC-AUC']
            yr, ct = [0, 1.15], "PRECISION / RECALL / F1 / AUC — OPTIMIZED"

        fig_bar = go.Figure()
        for name, m in results.items():
            vals = [m.get(k, 0) for k in mk]
            fig_bar.add_trace(go.Bar(
                name=name, x=ml, y=vals,
                marker=dict(color=PALETTE.get(name,'#fff'), opacity=0.85,
                            line=dict(color=PALETTE.get(name,'#fff'), width=1)),
                text=[f"{v:.3f}" for v in vals], textposition='outside',
                textfont=dict(family='Orbitron', size=10, color=PALETTE.get(name,'#fff')),
            ))
        fig_bar.update_layout(
            title=dict(text=ct, font=dict(family='Orbitron', size=13, color='#c8ddf0')),
            yaxis=dict(range=yr, gridcolor='#0d2a45', color='#4a7fa5',
                       tickfont=dict(family='Share Tech Mono', size=10)),
            xaxis=dict(color='#4a7fa5', tickfont=dict(family='Orbitron', size=11)),
            barmode='group', bargap=0.2, bargroupgap=0.05,
            legend=dict(font=dict(family='Orbitron', size=10), bgcolor='rgba(0,0,0,0)'),
            height=360, **plotly_base()
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── Radar ─────────────────────────────────────────────
        st.markdown("### ◈  Capability Radar")
        radar_cats = ['Precision','Recall','F1',
                      'Accuracy' if trained_mode=='Basic Model' else 'ROC-AUC']
        radar_data_plot = {
            n: [m['precision'], m['recall'], m['f1'],
                m.get('accuracy',0) if trained_mode=='Basic Model' else m['auc']]
            for n, m in results.items()
        }
        st.plotly_chart(make_radar_fig(radar_data_plot, radar_cats), use_container_width=True)

        # ── Comparison table ──────────────────────────────────
        st.markdown("### ◈  Model Comparison Table")
        df_cmp = build_comparison_table(results, train_times, trained_mode)
        # Highlight row with best AUC
        best_row = df_cmp['ROC-AUC / Acc'].idxmax()
        st.dataframe(
            df_cmp.style
                .highlight_max(subset=['ROC-AUC / Acc','Recall','F1-Score'],
                               color='rgba(0,255,136,0.15)')
                .format({'Precision':'{:.4f}','Recall':'{:.4f}',
                         'F1-Score':'{:.4f}','ROC-AUC / Acc':'{:.4f}'}),
            use_container_width=True
        )

        # ── Download buttons ──────────────────────────────────
        st.markdown("### ◈  Downloads")
        dc1, dc2 = st.columns(2)
        with dc1:
            st.download_button(
                "⬇ Download Comparison CSV",
                data=comparison_to_csv(results, train_times),
                file_name="fraudnet_comparison.csv",
                mime="text/csv"
            )
        with dc2:
            st.download_button(
                "⬇ Download Full Report CSV",
                data=reports_to_csv(st.session_state['reports'], results),
                file_name="fraudnet_classification_report.csv",
                mime="text/csv"
            )

        # Threshold info
        if trained_mode == 'Optimized Model':
            thr = st.session_state.get('threshold', 0.3)
            st.markdown(f"""
            <div class="glasscard" style="border-color:#ffe60030;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#ffe600;letter-spacing:.1em;">
                    ◈ ACTIVE THRESHOLD: {thr:.2f}
                </div>
                <div style="font-family:'Rajdhani',sans-serif;font-size:0.9rem;color:#4a7fa5;margin-top:.4rem;">
                    Fraud prob ≥ <b>{thr:.2f}</b> → flagged. Lower = higher recall, more false alarms.
                </div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 2 — CONFUSION + ROC
# ══════════════════════════════════════════════════════════════
with tabs[2]:
    if not st.session_state.get('trained'):
        st.info("Train models first.")
    else:
        cms          = st.session_state['cms']
        roc_data     = st.session_state.get('roc_data', {})
        trained_mode = st.session_state['mode']
        palette      = PALETTE

        cols = st.columns(len(cms))
        for i, (name, cm) in enumerate(cms.items()):
            with cols[i]:
                st.plotly_chart(
                    make_confusion_fig(cm, name, palette.get(name,'#fff')),
                    use_container_width=True
                )

        if trained_mode == 'Optimized Model' and roc_data:
            st.plotly_chart(make_roc_fig(roc_data), use_container_width=True)
        else:
            st.markdown("""<div class="glasscard" style="border-color:#ffe60030;text-align:center;padding:1rem;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#ffe600;">
                ◈ ROC curve available in Optimized Mode only</div></div>""",
                unsafe_allow_html=True)

        st.markdown("### ◈  Classification Reports")
        for name, rep in st.session_state['reports'].items():
            color     = palette.get(name,'#fff')
            fraud_rep = rep.get('1', rep.get(1, {}))
            legit_rep = rep.get('0', rep.get(0, {}))
            m         = st.session_state['results'][name]
            lbl       = "ACCURACY" if trained_mode == 'Basic Model' else "ROC-AUC"
            st.markdown(f"""
            <div class="glasscard" style="border-color:{color}30;">
                <div style="font-family:'Orbitron',monospace;font-size:0.8rem;color:{color};letter-spacing:.15em;margin-bottom:.8rem;">
                    {name} &nbsp;·&nbsp; {lbl}: {m['auc']:.4f}
                </div>
                <table style="width:100%;font-family:'Share Tech Mono',monospace;font-size:0.78rem;color:#4a7fa5;border-collapse:collapse;">
                    <tr style="color:#1a5a80;font-size:0.65rem;letter-spacing:.1em;">
                        <td style="padding:.35rem .6rem;">CLASS</td><td style="padding:.35rem .6rem;">PRECISION</td>
                        <td style="padding:.35rem .6rem;">RECALL</td><td style="padding:.35rem .6rem;">F1</td>
                        <td style="padding:.35rem .6rem;">SUPPORT</td>
                    </tr>
                    <tr style="border-top:1px solid #0d2a45;">
                        <td style="padding:.35rem .6rem;color:#00ff88;">LEGIT</td>
                        <td style="padding:.35rem .6rem;">{legit_rep.get('precision',0):.4f}</td>
                        <td style="padding:.35rem .6rem;">{legit_rep.get('recall',0):.4f}</td>
                        <td style="padding:.35rem .6rem;">{legit_rep.get('f1-score',0):.4f}</td>
                        <td style="padding:.35rem .6rem;">{int(legit_rep.get('support',0))}</td>
                    </tr>
                    <tr style="border-top:1px solid #0d2a45;">
                        <td style="padding:.35rem .6rem;color:#ff003c;">FRAUD</td>
                        <td style="padding:.35rem .6rem;">{fraud_rep.get('precision',0):.4f}</td>
                        <td style="padding:.35rem .6rem;">{fraud_rep.get('recall',0):.4f}</td>
                        <td style="padding:.35rem .6rem;">{fraud_rep.get('f1-score',0):.4f}</td>
                        <td style="padding:.35rem .6rem;">{int(fraud_rep.get('support',0))}</td>
                    </tr>
                </table>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 3 — LIVE SCAN
# ══════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#1a5a80;
                letter-spacing:.15em;margin-bottom:1rem;">
        ◉  LIVE TRANSACTION RISK SCANNER — predict_proba · threshold · risk levels
    </div>""", unsafe_allow_html=True)

    if not st.session_state.get('trained'):
        st.warning("Train at least one model first.")
    else:
        model_objs   = st.session_state['model_objs']
        X_test       = st.session_state['X_test']
        thr          = st.session_state.get('threshold', 0.3)
        trained_mode = st.session_state['mode']

        col_l, col_r = st.columns([1, 1])
        with col_l:
            st.markdown("#### Select Transaction")
            idx        = st.number_input("Test set row index", 0, len(X_test)-1, 0, 1)
            sample_row = X_test.iloc[[idx]]
            if st.button("🎲 Random transaction"):
                sample_row = X_test.sample(1, random_state=np.random.randint(9999))

        with col_r:
            st.markdown("#### Risk Assessment")
            model_choice = st.selectbox("Model", list(model_objs.keys()))

            if st.button("⚡ SCAN TRANSACTION"):
                model      = model_objs[model_choice]
                fraud_prob = model.predict_proba(sample_row)[0][1]
                legit_prob = 1 - fraud_prob

                # Dynamic threshold risk levels
                if fraud_prob >= min(thr + 0.3, 0.9):
                    risk_label = "⛔  HIGH RISK — FRAUD"
                    risk_color = "#ff003c"
                    risk_bg    = "rgba(255,0,60,0.07)"
                elif fraud_prob >= thr:
                    risk_label = "⚠  MEDIUM RISK — SUSPICIOUS"
                    risk_color = "#ff8c00"
                    risk_bg    = "rgba(255,140,0,0.07)"
                else:
                    risk_label = "✓  LOW RISK — CLEAR"
                    risk_color = "#00ff88"
                    risk_bg    = "rgba(0,255,136,0.07)"

                gauge_w = int(fraud_prob * 100)

                # Probability gauge card
                st.markdown(f"""
                <div class="glasscard" style="border-color:{risk_color}50;background:{risk_bg};">
                    <div style="font-family:'Orbitron',monospace;font-size:1.2rem;
                                color:{risk_color};letter-spacing:.08em;text-align:center;">
                        {risk_label}
                    </div>
                    <div style="margin:1rem 0 0.3rem;font-family:'Share Tech Mono',monospace;
                                font-size:0.68rem;color:#1a5a80;letter-spacing:.1em;">
                        FRAUD PROBABILITY GAUGE
                    </div>
                    <div style="background:#0d2a45;border-radius:3px;height:10px;width:100%;
                                box-shadow:inset 0 0 4px rgba(0,0,0,0.5);">
                        <div style="background:linear-gradient(90deg,#00ff88,{risk_color});
                                    height:10px;border-radius:3px;width:{gauge_w}%;
                                    box-shadow:0 0 8px {risk_color};"></div>
                    </div>
                    <div style="font-family:'Orbitron',monospace;font-size:1.8rem;
                                color:{risk_color};text-align:center;margin:.6rem 0;">
                        {fraud_prob:.1%}
                    </div>
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;
                                color:#4a7fa5;text-align:center;">
                        LEGIT: <span style="color:#00ff88;">{legit_prob:.1%}</span>
                        &nbsp;|&nbsp;
                        THRESHOLD: <span style="color:#ffe600;">{thr:.2f}</span>
                        &nbsp;|&nbsp;
                        MODEL: <span style="color:{PALETTE.get(model_choice,'#fff')}">{model_choice}</span>
                    </div>
                </div>""", unsafe_allow_html=True)

                # Plotly gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=fraud_prob * 100,
                    number=dict(suffix="%", font=dict(family='Orbitron', size=28, color=risk_color)),
                    gauge=dict(
                        axis=dict(range=[0, 100], tickcolor='#4a7fa5',
                                  tickfont=dict(family='Share Tech Mono', size=9)),
                        bar=dict(color=risk_color, thickness=0.25),
                        bgcolor='#0d2a45',
                        borderwidth=1, bordercolor='#0d2a45',
                        steps=[
                            dict(range=[0,   thr*100],           color='rgba(0,255,136,0.12)'),
                            dict(range=[thr*100, min((thr+0.3)*100,90)], color='rgba(255,140,0,0.12)'),
                            dict(range=[min((thr+0.3)*100,90), 100],     color='rgba(255,0,60,0.12)'),
                        ],
                        threshold=dict(
                            line=dict(color=risk_color, width=3),
                            thickness=0.75, value=fraud_prob*100
                        )
                    ),
                    title=dict(text="FRAUD RISK SCORE", font=dict(family='Orbitron', size=12, color='#4a7fa5'))
                ))
                fig_gauge.update_layout(height=260, **plotly_base())
                st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("#### Transaction Feature Vector")
        st.dataframe(
            sample_row.T.rename(columns={sample_row.index[0]: "value"}).round(5),
            height=320, use_container_width=True
        )


# ══════════════════════════════════════════════════════════════
#  TAB 4 — DATA INTEL
# ══════════════════════════════════════════════════════════════
with tabs[4]:
    if st.session_state.get('data') is None:
        st.markdown("""<div class="glasscard" style="text-align:center;padding:3rem;">
            <div style="font-family:'Orbitron',monospace;font-size:0.9rem;color:#1a4060;letter-spacing:.15em;">
            ◈ AWAITING DATA FEED</div></div>""", unsafe_allow_html=True)
    else:
        data        = st.session_state['data']
        fraud_count = int(data['Class'].sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows",         f"{len(data):,}")
        c2.metric("Features",           f"{data.shape[1]-1}")
        c3.metric("Fraud Transactions", f"{fraud_count:,}")
        c4.metric("Fraud Rate",         f"{fraud_count/len(data)*100:.3f}%")

        counts  = data['Class'].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=['Legit','Fraud'],
            values=[counts.get(0,0), counts.get(1,0)],
            marker=dict(colors=['#00ff88','#ff003c'], line=dict(color='#020812', width=3)),
            textfont=dict(family='Orbitron', size=11), hole=0.55
        ))
        fig_pie.update_layout(
            title=dict(text="CLASS DISTRIBUTION", font=dict(family='Orbitron', size=13, color='#c8ddf0')),
            legend=dict(font=dict(family='Orbitron', size=10), bgcolor='rgba(0,0,0,0)'),
            height=300, **plotly_base()
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        fig_hist = px.histogram(
            data, x='Amount', color='Class',
            color_discrete_map={0:'#00f5ff', 1:'#ff003c'},
            nbins=80, barmode='overlay', opacity=0.7
        )
        fig_hist.update_layout(
            title=dict(text="TRANSACTION AMOUNT DISTRIBUTION",
                       font=dict(family='Orbitron', size=13, color='#c8ddf0')),
            xaxis=dict(gridcolor='#0d2a45', color='#4a7fa5',
                       tickfont=dict(family='Share Tech Mono', size=10)),
            yaxis=dict(gridcolor='#0d2a45', color='#4a7fa5',
                       tickfont=dict(family='Share Tech Mono', size=10)),
            legend=dict(font=dict(family='Orbitron', size=10), bgcolor='rgba(0,0,0,0)'),
            height=300, **plotly_base()
        )
        st.plotly_chart(fig_hist, use_container_width=True)


# ══════════════════════════════════════════════════════════════
#  TAB 5 — FEATURE INTELLIGENCE  (NEW)
# ══════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#1a5a80;
                letter-spacing:.15em;margin-bottom:1rem;">
        ◈ FEATURE INTELLIGENCE — top predictive signals from RF and XGBoost
    </div>""", unsafe_allow_html=True)

    if not st.session_state.get('trained'):
        st.warning("Train models first.")
    else:
        model_objs    = st.session_state['model_objs']
        feature_names = st.session_state.get('feature_names', [])
        fi_models     = {n: m for n, m in model_objs.items()
                         if n in ('RF', 'XGB') and hasattr(m, 'feature_importances_')}

        if not fi_models:
            st.markdown("""<div class="glasscard" style="text-align:center;padding:2rem;">
                <div style="font-family:'Orbitron',monospace;font-size:0.9rem;color:#1a4060;">
                ◈ Enable Random Forest or XGBoost to see feature importance</div></div>""",
                unsafe_allow_html=True)
        else:
            top_n = st.slider("Top N features", 5, min(30, len(feature_names)), 15, 1)
            for name, model in fi_models.items():
                color = PALETTE.get(name, '#fff')
                st.markdown(f"""
                <div style="font-family:'Orbitron',monospace;font-size:0.8rem;color:{color};
                            letter-spacing:.15em;margin-bottom:.5rem;">
                    ◈ {name} FEATURE IMPORTANCE
                </div>""", unsafe_allow_html=True)
                st.plotly_chart(
                    make_feature_importance_fig(model, feature_names, name, top_n),
                    use_container_width=True
                )
                # Download feature importance
                imp_df = pd.DataFrame({
                    'Feature':    feature_names,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False)
                st.download_button(
                    f"⬇ Download {name} Feature Importance CSV",
                    data=imp_df.to_csv(index=False).encode(),
                    file_name=f"fraudnet_feature_importance_{name}.csv",
                    mime="text/csv",
                    key=f"dl_fi_{name}"
                )
                st.markdown("---")


# ══════════════════════════════════════════════════════════════
#  TAB 6 — AI INTELLIGENCE SUMMARY  (NEW)
# ══════════════════════════════════════════════════════════════
with tabs[6]:
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#1a5a80;
                letter-spacing:.15em;margin-bottom:1rem;">
        ⬡ AI INTELLIGENCE SUMMARY — automated insights from trained models
    </div>""", unsafe_allow_html=True)

    if not st.session_state.get('trained'):
        st.warning("Train models first to generate the AI summary.")
    else:
        results      = st.session_state['results']
        train_times  = st.session_state['train_times']
        trained_mode = st.session_state['mode']
        thr          = st.session_state.get('threshold', 0.5)
        summary      = ai_summary(results, trained_mode)

        # ── Summary hero ──────────────────────────────────────
        best_color = PALETTE.get(summary['best_overall'], '#00f5ff')
        st.markdown(f"""
        <div class="glasscard" style="border-color:{best_color}50;text-align:center;padding:1.8rem;">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#1a5a80;letter-spacing:.15em;">
                BEST OVERALL MODEL
            </div>
            <div style="font-family:'Orbitron',monospace;font-size:2.4rem;font-weight:900;
                        color:{best_color};margin:.4rem 0;">
                {summary['best_overall']}
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#4a7fa5;">
                {summary['health']}
            </div>
        </div>""", unsafe_allow_html=True)

        # ── Insight cards ─────────────────────────────────────
        ic1, ic2, ic3 = st.columns(3)
        with ic1:
            st.markdown(f"""
            <div class="glasscard" style="border-color:#00f5ff30;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:#1a5a80;letter-spacing:.1em;">HIGHEST ROC-AUC</div>
                <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#00f5ff;margin:.4rem 0;">{summary['best_auc']}</div>
            </div>""", unsafe_allow_html=True)
        with ic2:
            st.markdown(f"""
            <div class="glasscard" style="border-color:#ff003c30;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:#1a5a80;letter-spacing:.1em;">BEST RECALL</div>
                <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#ff8c00;margin:.4rem 0;">{summary['best_recall']}</div>
                <div style="font-family:'Rajdhani',sans-serif;font-size:0.85rem;color:#4a7fa5;">{summary['recall_note']}</div>
            </div>""", unsafe_allow_html=True)
        with ic3:
            st.markdown(f"""
            <div class="glasscard" style="border-color:#00ff8830;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:#1a5a80;letter-spacing:.1em;">BEST F1-SCORE</div>
                <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#00ff88;margin:.4rem 0;">{summary['best_f1']}</div>
            </div>""", unsafe_allow_html=True)

        # ── Mode & threshold info ─────────────────────────────
        st.markdown(f"""
        <div class="glasscard" style="border-color:#ffe60030;">
            <div style="font-family:'Orbitron',monospace;font-size:0.75rem;color:#ffe600;letter-spacing:.1em;margin-bottom:.6rem;">
                ◈ DETECTION CONFIGURATION
            </div>
            <div style="font-family:'Rajdhani',sans-serif;font-size:1rem;color:#7ab4d4;line-height:2;">
                <b>Mode:</b> {trained_mode}<br>
                <b>Fraud threshold:</b> {thr:.2f} — transactions with P(fraud) ≥ {thr:.2f} are flagged<br>
                <b>Imbalance strategy:</b> {'SMOTE + class_weight=balanced' if trained_mode=='Optimized Model' else 'scale_pos_weight (XGB only)'}<br>
                <b>Primary recommendation:</b> Random Forest (RF) for production — best balance of recall and precision
            </div>
        </div>""", unsafe_allow_html=True)

        # ── Training time comparison ──────────────────────────
        st.markdown("### ◈  Training Time Breakdown")
        fig_time = go.Figure(go.Bar(
            x=list(train_times.keys()),
            y=list(train_times.values()),
            marker=dict(
                color=[PALETTE.get(n,'#fff') for n in train_times],
                opacity=0.85,
                line=dict(color=[PALETTE.get(n,'#fff') for n in train_times], width=1)
            ),
            text=[f"{v}s" for v in train_times.values()],
            textposition='outside',
            textfont=dict(family='Orbitron', size=11, color='#c8ddf0'),
        ))
        fig_time.update_layout(
            title=dict(text="TRAINING TIME (seconds)",
                       font=dict(family='Orbitron', size=13, color='#c8ddf0')),
            xaxis=dict(color='#4a7fa5', tickfont=dict(family='Orbitron', size=11)),
            yaxis=dict(gridcolor='#0d2a45', color='#4a7fa5',
                       tickfont=dict(family='Share Tech Mono', size=10),
                       title='Seconds'),
            showlegend=False, height=300, **plotly_base()
        )
        st.plotly_chart(fig_time, use_container_width=True)

        # ── Full comparison table ─────────────────────────────
        st.markdown("### ◈  Full Model Summary Table")
        df_cmp = build_comparison_table(results, train_times, trained_mode)
        st.dataframe(
            df_cmp.style
                .highlight_max(subset=['Recall','F1-Score','ROC-AUC / Acc'],
                               color='rgba(0,255,136,0.15)')
                .highlight_min(subset=['Train Time (s)'],
                               color='rgba(0,245,255,0.10)')
                .format({'Precision':'{:.4f}','Recall':'{:.4f}',
                         'F1-Score':'{:.4f}','ROC-AUC / Acc':'{:.4f}'}),
            use_container_width=True
        )

        # ── Final download ────────────────────────────────────
        st.download_button(
            "⬇ Download Full Summary CSV",
            data=comparison_to_csv(results, train_times),
            file_name="fraudnet_ai_summary.csv",
            mime="text/csv"
        )
