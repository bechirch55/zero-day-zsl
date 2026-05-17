"""
src/app/streamlit_app.py
Phase 5 — Interactive Demo: Zero-Shot Attack Detection

Run with:
    streamlit run src/app/streamlit_app.py

Features:
  • Live ZSL attack detection (manual input or CSV upload)
  • Cosine similarity scores per class (bar chart)
  • Attribute prediction visualisation
  • SHAP waterfall explanation
  • Performance dashboard (metrics, confusion matrix, ROC)
  • Attribute matrix explorer
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ── path setup so we can import from src/ ─────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)

from src.models.attribute_matrix import (
    ATTRIBUTE_NAMES, ATTACK_CLASSES, ATTRIBUTE_MATRIX,
    SEEN_CLASSES, UNSEEN_CLASSES,
)
from src.models.zero_shot    import ZeroShotClassifier
from src.data.preprocessing  import UnifiedPreprocessor
from src.evaluation.metrics  import plot_confusion_matrix, plot_roc_curves, bootstrap_ci

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zero-Day Attack Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR  = os.path.join(ROOT, 'models_saved')
RANDOM_SEED = 42

# ─────────────────────────────────────────────────────────────────
# HELPER — SYNTHETIC DEMO DATA (if no real dataset loaded)
# ─────────────────────────────────────────────────────────────────
@st.cache_data
def get_demo_features():
    """Feature names used by the ZSL model (40 UNSW-NB15 features + engineered)."""
    base = [
        'dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate',
        'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss',
        'sinpkt', 'dinpkt', 'sjit', 'djit', 'swin', 'stcpb',
        'dtcpb', 'dwin', 'tcprtt', 'synack', 'ackdat',
        'smean', 'dmean', 'trans_depth', 'response_body_len',
        'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm',
        'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
        'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd',
        'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports',
        # engineered
        'src_byte_ratio', 'src_pkt_ratio', 'dur_x_rate',
        'avg_bytes_per_spkt', 'avg_bytes_per_dpkt', 'jit_ratio', 'src_load_bps',
        # encoded categoricals
        'proto', 'service', 'state',
    ]
    return base


def generate_synthetic_sample(attack_class: str, n: int = 1, seed: int = 0):
    """Generate plausible synthetic samples per attack class for demo purposes."""
    rng      = np.random.default_rng(seed)
    features = get_demo_features()
    n_feat   = len(features)

    # Base pattern per class
    patterns = {
        'Normal':        dict(rate=(10, 5),    sbytes=(500, 200),  dur=(0.5, 0.3)),
        'DoS':           dict(rate=(500, 100),  sbytes=(100, 50),   dur=(0.01, 0.005)),
        'Fuzzers':       dict(rate=(200, 80),   sbytes=(150, 60),   dur=(0.02, 0.01)),
        'Reconnaissance':dict(rate=(5, 2),      sbytes=(80, 30),    dur=(0.8, 0.4)),
        'Exploits':      dict(rate=(30, 10),    sbytes=(2000, 500), dur=(0.3, 0.1)),
        'Generic':       dict(rate=(300, 100),  sbytes=(200, 80),   dur=(0.03, 0.02)),
        'Backdoors':     dict(rate=(15, 5),     sbytes=(3000, 800), dur=(2.0, 1.0)),
        'Analysis':      dict(rate=(8, 3),      sbytes=(600, 200),  dur=(1.5, 0.5)),
        'Shellcode':     dict(rate=(20, 8),     sbytes=(1500, 400), dur=(0.2, 0.1)),
        'Worms':         dict(rate=(400, 120),  sbytes=(500, 150),  dur=(0.05, 0.02)),
    }
    p = patterns.get(attack_class, patterns['Normal'])

    samples = rng.standard_normal((n, n_feat)) * 0.5
    feat_idx = {f: i for i, f in enumerate(features)}

    if 'rate'   in feat_idx: samples[:, feat_idx['rate']]   = rng.normal(p['rate'][0],   p['rate'][1],   n).clip(0)
    if 'sbytes' in feat_idx: samples[:, feat_idx['sbytes']] = rng.normal(p['sbytes'][0], p['sbytes'][1], n).clip(0)
    if 'dur'    in feat_idx: samples[:, feat_idx['dur']]    = rng.normal(p['dur'][0],    p['dur'][1],    n).clip(0)

    return pd.DataFrame(samples, columns=features)


# ─────────────────────────────────────────────────────────────────
# MODEL LOADING (with fallback to demo model)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ZSL model…")
def load_model():
    zsl_path   = os.path.join(MODELS_DIR, 'zsl_model.joblib')
    feat_path  = os.path.join(MODELS_DIR, 'feature_cols.joblib')

    if os.path.exists(zsl_path) and os.path.exists(feat_path):
        zsl_model   = ZeroShotClassifier.load(zsl_path)
        feat_cols   = joblib.load(feat_path)
        return zsl_model, feat_cols, False   # False = not demo mode

    # ── Demo mode: train a tiny model on synthetic data ──────────
    # (st.toast removed — cannot call UI elements inside @st.cache_resource)
    feat_cols = get_demo_features()

    # Build synthetic training set (seen classes only)
    dfs = [generate_synthetic_sample(cls, n=300, seed=i)
           for i, cls in enumerate(SEEN_CLASSES)]
    labels = np.concatenate([[cls] * 300 for cls in SEEN_CLASSES])
    X_demo = np.vstack([df.values for df in dfs])

    from sklearn.preprocessing import StandardScaler
    scaler  = StandardScaler()
    X_scaled= scaler.fit_transform(X_demo)

    zsl_model = ZeroShotClassifier(
        attribute_matrix=ATTRIBUTE_MATRIX,
        attack_classes=ATTACK_CLASSES,
        attribute_names=ATTRIBUTE_NAMES,
        n_estimators=100, max_depth=10,
        random_state=RANDOM_SEED,
    )
    zsl_model.fit(X_scaled, labels)
    zsl_model._demo_scaler = scaler
    return zsl_model, feat_cols, True   # True = demo mode


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/shield.png", width=60)
    st.title("🛡️ ZSL Attack Detector")
    st.caption("Zero-Shot Learning for Zero-Day Network Attack Detection")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🔍 ZSL Detection", "📊 Performance Dashboard",
         "🧬 Attribute Matrix", "💡 Explainability"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Dataset:** UNSW-NB15")
    st.markdown("**Model:** ZSL via Attribute Embedding")
    st.markdown(f"**Seen classes:** {len(SEEN_CLASSES)}")
    st.markdown(f"**Unseen (zero-day):** {len(UNSEEN_CLASSES)}")
    st.divider()
    gamma = st.slider("GZSL Calibration γ", 0.0, 1.0, 0.5, 0.05,
                      help="Penalty on seen-class scores in GZSL mode. Higher = favour unseen classes.")

zsl_model, feat_cols, demo_mode = load_model()
if demo_mode:
    st.warning("⚠️ **Demo Mode**: No pre-trained model found. Using synthetic data. "
               "Run `notebooks/03_modeling.py` to train and save the real model.")

# ─────────────────────────────────────────────────────────────────
# PAGE 1 — ZSL DETECTION
# ─────────────────────────────────────────────────────────────────
if page == "🔍 ZSL Detection":
    st.title("🔍 Zero-Shot Attack Detection")
    st.markdown(
        "Classify network traffic samples — including attack types **never seen during training**."
    )

    tab_manual, tab_csv, tab_sim = st.tabs(
        ["✏️ Manual Input", "📁 Upload CSV", "🎲 Simulation"]
    )

    # ── Manual Input ──────────────────────────────────────────────
    with tab_manual:
        st.subheader("Enter Network Flow Features")
        col1, col2, col3 = st.columns(3)

        with col1:
            dur    = st.number_input("Duration (s)",        0.0,   100.0,   0.5,   step=0.01)
            spkts  = st.number_input("Src Packets",         0.0, 10000.0,  10.0,   step=1.0)
            dpkts  = st.number_input("Dst Packets",         0.0, 10000.0,   8.0,   step=1.0)
            sbytes = st.number_input("Src Bytes",           0.0,  1e6,    500.0,   step=1.0)
        with col2:
            dbytes = st.number_input("Dst Bytes",           0.0,  1e6,    300.0,   step=1.0)
            rate   = st.number_input("Rate (pkts/s)",       0.0,  1e5,     20.0,   step=0.1)
            sttl   = st.number_input("Src TTL",             0.0,  255.0,   64.0,   step=1.0)
            dttl   = st.number_input("Dst TTL",             0.0,  255.0,   52.0,   step=1.0)
        with col3:
            sjit   = st.number_input("Src Jitter (ms)",     0.0,  1e4,      2.5,   step=0.1)
            djit   = st.number_input("Dst Jitter (ms)",     0.0,  1e4,      1.8,   step=0.1)
            smean  = st.number_input("Src Mean Pkt Size",   0.0,  1e5,     50.0,   step=1.0)
            dmean  = st.number_input("Dst Mean Pkt Size",   0.0,  1e5,     40.0,   step=1.0)

        mode = st.radio(
            "Classification mode",
            ["ZSL — Seen classes only", "ZSL — Unseen (zero-day) only", "GZSL — All classes"],
            horizontal=True,
        )

        if st.button("🔍 Classify Sample", type="primary"):
            # Build feature vector
            eps  = 1e-9
            total_bytes = sbytes + dbytes
            total_pkts  = spkts + dpkts
            row = {f: 0.0 for f in feat_cols}
            row.update({
                'dur': dur, 'spkts': spkts, 'dpkts': dpkts,
                'sbytes': sbytes, 'dbytes': dbytes, 'rate': rate,
                'sttl': sttl, 'dttl': dttl, 'sjit': sjit, 'djit': djit,
                'smean': smean, 'dmean': dmean,
                'src_byte_ratio':    sbytes / (total_bytes + eps),
                'src_pkt_ratio':     spkts  / (total_pkts  + eps),
                'dur_x_rate':        dur * rate,
                'avg_bytes_per_spkt': sbytes / (spkts + eps),
                'avg_bytes_per_dpkt': dbytes / (dpkts + eps),
                'jit_ratio':         sjit / (djit + eps),
                'src_load_bps':      sbytes / (dur + eps),
            })
            X_in = np.array([[row.get(f, 0.0) for f in feat_cols]])

            if demo_mode and hasattr(zsl_model, '_demo_scaler'):
                X_in = zsl_model._demo_scaler.transform(X_in)

            if "Seen" in mode:
                cands = SEEN_CLASSES
            elif "Unseen" in mode:
                cands = UNSEEN_CLASSES
            else:
                cands = None

            if cands is not None:
                labels, confs, sim_matrix, pred_attrs = zsl_model.predict_with_confidence(X_in, cands)
                pred_label = labels[0]
                conf       = confs[0]
                sims_1d    = sim_matrix[0]
                cls_list   = cands
            else:
                pred_label = zsl_model.gzsl_predict(X_in, SEEN_CLASSES, UNSEEN_CLASSES, gamma=gamma)[0]
                pred_attrs = zsl_model.predict_attributes(X_in)
                sims_1d = None
                cls_list = SEEN_CLASSES + UNSEEN_CLASSES
                conf = None

            st.divider()
            col_res1, col_res2 = st.columns([1, 2])

            is_zero_day = pred_label in UNSEEN_CLASSES
            with col_res1:
                status_color = "red" if is_zero_day else ("orange" if pred_label != "Normal" else "green")
                st.metric("Predicted Class", pred_label)
                if conf is not None:
                    st.metric("Confidence (cosine sim)", f"{conf:.4f}")
                if is_zero_day:
                    st.error("⚠️ ZERO-DAY attack pattern detected!")
                elif pred_label != "Normal":
                    st.warning(f"🚨 Known attack: **{pred_label}**")
                else:
                    st.success("✅ Normal traffic")

            with col_res2:
                # Predicted attribute vector
                attr_vals = pred_attrs[0]
                attr_df   = pd.DataFrame({
                    'Attribute':  ATTRIBUTE_NAMES,
                    'Predicted':  attr_vals.round(3),
                    'True (prototype)': ATTRIBUTE_MATRIX[
                        ATTACK_CLASSES.index(pred_label) if pred_label in ATTACK_CLASSES else 0
                    ].tolist(),
                })
                st.dataframe(attr_df, width='stretch', height=250)

            # Similarity bar chart
            if sims_1d is not None:
                fig, ax = plt.subplots(figsize=(9, 4))
                colors  = ['tomato' if c == pred_label else 'steelblue' for c in cls_list]
                ax.bar(cls_list, sims_1d, color=colors, edgecolor='white')
                ax.set_ylabel("Cosine Similarity")
                ax.set_title("Class Similarity Scores")
                ax.tick_params(axis='x', rotation=30)
                st.pyplot(fig, width='stretch')

    # ── CSV Upload ────────────────────────────────────────────────
    with tab_csv:
        st.subheader("Upload a CSV of Network Flows")
        st.info(f"CSV must contain these columns (or a subset): **{', '.join(feat_cols[:10])}…**")
        uploaded = st.file_uploader("Choose a CSV file", type="csv")

        if uploaded:
            df_up = pd.read_csv(uploaded)
            st.write(f"Loaded {len(df_up):,} rows × {df_up.shape[1]} cols")

            # Align columns
            available = [c for c in feat_cols if c in df_up.columns]
            missing   = [c for c in feat_cols if c not in df_up.columns]
            X_up      = np.zeros((len(df_up), len(feat_cols)))
            for i, f in enumerate(feat_cols):
                if f in df_up.columns:
                    X_up[:, i] = pd.to_numeric(df_up[f], errors='coerce').fillna(0).values

            if missing:
                st.warning(f"Missing {len(missing)} features — padded with 0.")

            if demo_mode and hasattr(zsl_model, '_demo_scaler'):
                X_up = zsl_model._demo_scaler.transform(X_up)

            mode_csv = st.radio("Mode", ["GZSL (All classes)", "Seen only", "Unseen only"],
                                horizontal=True, key='csv_mode')

            if st.button("🔍 Classify All Rows", type="primary"):
                if mode_csv == "GZSL (All classes)":
                    preds = zsl_model.gzsl_predict(X_up, SEEN_CLASSES, UNSEEN_CLASSES, gamma=gamma)
                elif mode_csv == "Seen only":
                    preds = zsl_model.predict(X_up, SEEN_CLASSES)
                else:
                    preds = zsl_model.predict(X_up, UNSEEN_CLASSES)

                df_up['predicted_class'] = preds
                df_up['is_zero_day']     = [p in UNSEEN_CLASSES for p in preds]

                st.success("Classification complete!")
                st.dataframe(df_up[['predicted_class', 'is_zero_day'] + available[:5]].head(50),
                             width='stretch')

                # Distribution
                fig, ax = plt.subplots(figsize=(10, 4))
                pd.Series(preds).value_counts().plot(kind='bar', ax=ax, color='teal')
                ax.set_title("Predicted Class Distribution")
                ax.tick_params(axis='x', rotation=30)
                st.pyplot(fig, width='stretch')

                # Download
                csv_out = df_up.to_csv(index=False)
                st.download_button("⬇️ Download predictions", csv_out, "predictions.csv", "text/csv")

    # ── Simulation ────────────────────────────────────────────────
    with tab_sim:
        st.subheader("Simulate Traffic Samples")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            sim_class  = st.selectbox("True attack class", ATTACK_CLASSES)
            n_sim      = st.slider("Number of samples", 1, 200, 20)
        with col_s2:
            sim_mode   = st.radio("ZSL mode", ["GZSL", "Seen only", "Unseen only"],
                                  horizontal=True, key='sim_mode')

        if st.button("▶️ Run Simulation", type="primary"):
            X_sim = generate_synthetic_sample(sim_class, n=n_sim, seed=RANDOM_SEED).values
            if demo_mode and hasattr(zsl_model, '_demo_scaler'):
                X_sim = zsl_model._demo_scaler.transform(X_sim)

            if sim_mode == "GZSL":
                preds_sim = zsl_model.gzsl_predict(X_sim, SEEN_CLASSES, UNSEEN_CLASSES, gamma=gamma)
                cands_sim = SEEN_CLASSES + UNSEEN_CLASSES
            elif sim_mode == "Seen only":
                preds_sim = zsl_model.predict(X_sim, SEEN_CLASSES)
                cands_sim = SEEN_CLASSES
            else:
                preds_sim = zsl_model.predict(X_sim, UNSEEN_CLASSES)
                cands_sim = UNSEEN_CLASSES

            acc_sim = (preds_sim == sim_class).mean()
            col_r1, col_r2 = st.columns(2)
            col_r1.metric("True Class",       sim_class)
            col_r2.metric("Detection Accuracy", f"{acc_sim:.1%}")

            fig, ax = plt.subplots(figsize=(10, 4))
            pd.Series(preds_sim).value_counts().plot(kind='bar', ax=ax,
                                                      color=['tomato' if c == sim_class else 'steelblue'
                                                             for c in pd.Series(preds_sim).value_counts().index])
            ax.set_title(f"Predictions for True Class = {sim_class}")
            ax.set_xlabel("Predicted Class"); ax.set_ylabel("Count")
            ax.tick_params(axis='x', rotation=30)
            st.pyplot(fig, width='stretch')


# ─────────────────────────────────────────────────────────────────
# PAGE 2 — PERFORMANCE DASHBOARD
# ─────────────────────────────────────────────────────────────────
elif page == "📊 Performance Dashboard":
    st.title("📊 Performance Dashboard")

    st.subheader("Target Objectives")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ZSL Seen Acc",   "---", "Target: >92%")
    col2.metric("ZSL Unseen Acc", "---", "Target: >75%")
    col3.metric("C-V Stability",  "---", "5-fold")
    col4.metric("GZSL H-mean",    "---", "Seen×Unseen")

    st.info(
        "💡 Performance metrics are populated after running `notebooks/03_modeling.py`. "
        "Pre-trained model metrics will appear here automatically."
    )

    st.subheader("Attribute Matrix — ZSL Ground Truth Prototypes")
    attr_df = pd.DataFrame(ATTRIBUTE_MATRIX, index=ATTACK_CLASSES, columns=ATTRIBUTE_NAMES)

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(attr_df, annot=True, fmt='.0f', cmap='YlOrRd',
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Attribute Value'})
    ax.set_title("Semantic Attribute Matrix — Class Prototypes", fontsize=13, fontweight='bold')
    ax.set_xlabel("Attribute")
    ax.set_ylabel("Attack Class")
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    plt.tight_layout()
    st.pyplot(fig, width='stretch')

    st.subheader("Seen vs Unseen Class Split")
    split_df = pd.DataFrame({
        'Class':     ATTACK_CLASSES,
        'Split':     ['Seen' if c in SEEN_CLASSES else 'Unseen (zero-day)' for c in ATTACK_CLASSES],
    })
    st.dataframe(split_df, width='stretch', hide_index=True)


# ─────────────────────────────────────────────────────────────────
# PAGE 3 — ATTRIBUTE MATRIX EXPLORER
# ─────────────────────────────────────────────────────────────────
elif page == "🧬 Attribute Matrix":
    st.title("🧬 Semantic Attribute Space Explorer")

    st.markdown("""
    The ZSL model uses a **semantic attribute matrix** as a bridge between seen and unseen classes.
    Each attack class is described by a set of **binary behavioural attributes**.
    During inference, the model predicts the attribute vector of a new sample,
    then finds the nearest class prototype using cosine similarity.
    """)

    attr_df = pd.DataFrame(ATTRIBUTE_MATRIX, index=ATTACK_CLASSES, columns=ATTRIBUTE_NAMES)

    col_sel = st.selectbox("Highlight class", ATTACK_CLASSES)
    st.divider()

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # Full heatmap
    sns.heatmap(attr_df, annot=True, fmt='.0f', cmap='Blues',
                linewidths=0.5, ax=axes[0])
    axes[0].set_title("Full Attribute Matrix", fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45, labelsize=9)

    # Selected class bar chart
    row = attr_df.loc[col_sel]
    colors = ['tomato' if v == 1 else 'lightgray' for v in row.values]
    axes[1].bar(ATTRIBUTE_NAMES, row.values, color=colors, edgecolor='white')
    axes[1].set_ylim(0, 1.3)
    axes[1].set_title(f"Attribute Profile: {col_sel}", fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45, labelsize=9)
    axes[1].set_ylabel("Attribute Value (binary)")

    split_label = "🔵 Seen" if col_sel in SEEN_CLASSES else "🔴 Unseen (zero-day)"
    axes[1].set_xlabel(f"Class type: {split_label}", fontsize=11)

    plt.tight_layout()
    st.pyplot(fig, width='stretch')

    st.subheader("Cosine Similarity Between Class Prototypes")
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    sim_matrix = cos_sim(ATTRIBUTE_MATRIX)
    sim_df     = pd.DataFrame(sim_matrix, index=ATTACK_CLASSES, columns=ATTACK_CLASSES)

    fig2, ax2 = plt.subplots(figsize=(11, 8))
    sns.heatmap(sim_df, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, vmin=0, vmax=1, ax=ax2)
    ax2.set_title("Cosine Similarity Between Class Attribute Prototypes", fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig2, width='stretch')

    st.info(
        "💡 High similarity between an unseen class and a seen class improves ZSL transfer. "
        "Very similar classes (e.g. Shellcode ≈ Exploits) may be confused at inference time."
    )


# ─────────────────────────────────────────────────────────────────
# PAGE 4 — EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────
elif page == "💡 Explainability":
    st.title("💡 Model Explainability")

    st.markdown("""
    We use **SHAP (SHapley Additive exPlanations)** to explain which network features
    most influence the prediction of each **semantic attribute**.

    The ZSL pipeline has two stages:
    1. **Attribute Predictor** — maps raw features → attribute scores (explained here)
    2. **Nearest-Prototype Classifier** — finds nearest class by cosine similarity
    """)

    attr_choice = st.selectbox("Select attribute to explain", ATTRIBUTE_NAMES)
    attr_idx    = ATTRIBUTE_NAMES.index(attr_choice)

    if zsl_model.predictor_ is not None:
        try:
            import shap

            estimator = zsl_model.predictor_.estimators_[attr_idx]

            # Generate synthetic samples for explanation
            n_explain = 200
            X_explain_dfs = [
                generate_synthetic_sample(cls, n=n_explain // len(SEEN_CLASSES), seed=i)
                for i, cls in enumerate(SEEN_CLASSES)
            ]
            X_explain = np.vstack([df.values for df in X_explain_dfs])

            if demo_mode and hasattr(zsl_model, '_demo_scaler'):
                X_explain = zsl_model._demo_scaler.transform(X_explain)
            elif len(feat_cols) == X_explain.shape[1]:
                pass  # already shaped correctly

            with st.spinner("Computing SHAP values…"):
                explainer  = shap.TreeExplainer(estimator)
                shap_vals  = explainer.shap_values(X_explain[:100])

            st.subheader(f"SHAP Summary — Attribute: **{attr_choice}**")
            fig, ax = plt.subplots(figsize=(11, 6))
            shap.summary_plot(shap_vals, X_explain[:100],
                              feature_names=feat_cols,
                              max_display=15, show=False)
            plt.title(f'SHAP Summary Plot — {attr_choice}', fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig, width='stretch')

            st.subheader("SHAP Waterfall — Single Prediction")
            sample_idx = st.slider("Sample index", 0, 99, 0)
            # expected_value can be an array for multi-output RF — force scalar
            base_val = explainer.expected_value
            if hasattr(base_val, '__len__'):
                base_val = float(base_val.flat[0])
            else:
                base_val = float(base_val)
            shap_exp   = shap.Explanation(
                values=shap_vals[sample_idx],
                base_values=base_val,
                data=X_explain[sample_idx],
                feature_names=feat_cols,
            )
            fig2, ax2 = plt.subplots(figsize=(11, 6))
            shap.waterfall_plot(shap_exp, max_display=12, show=False)
            plt.title(f'SHAP Waterfall — Sample #{sample_idx}, Attribute: {attr_choice}',
                      fontsize=11, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig2, width='stretch')

        except ImportError:
            st.error("SHAP is not installed. Run: `pip install shap`")
    else:
        st.warning("Model not fitted yet. Run `notebooks/03_modeling.py` first.")

    st.divider()
    st.subheader("ZSL Prediction Flow")
    st.markdown("""
    ```
    Network flow features
           │
           ▼
    ┌─────────────────────────────────────┐
    │  Attribute Predictor (RF Regressor) │  ← SHAP explains this step
    │  Maps 47 features → 10 attributes   │
    └─────────────────────────────────────┘
           │  predicted attribute vector (10-dim)
           ▼
    ┌─────────────────────────────────────┐
    │  Cosine Similarity to all classes   │
    │  (seen + unseen in GZSL mode)       │
    └─────────────────────────────────────┘
           │  similarity scores
           ▼
       Predicted class (nearest prototype)
    ```
    """)
