import time
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Real-Time Digital Payment Security & Loss Mitigation",
    layout="wide",
)


def generate_demo_data(n_samples=3000, seed=42):
    rng = np.random.default_rng(seed)
    n_accounts = 300

    sender = rng.integers(0, n_accounts, size=n_samples)
    receiver = rng.integers(0, n_accounts, size=n_samples)
    amount = rng.exponential(scale=5000, size=n_samples).round(2)
    tx_count_1h = rng.poisson(lam=2, size=n_samples)
    is_new_receiver = rng.binomial(1, 0.3, size=n_samples)
    hour = rng.integers(0, 24, size=n_samples)

    risk_signal = (
        0.00025 * amount
        + 0.45 * tx_count_1h
        + 1.1 * is_new_receiver
        + 0.8 * ((hour < 5) | (hour > 22)).astype(float)
        + rng.normal(0, 0.8, size=n_samples)
    )
    is_fraud = (risk_signal > 3.2).astype(int)

    return pd.DataFrame({
        "sender_id": sender,
        "receiver_id": receiver,
        "amount": amount,
        "tx_count_1h": tx_count_1h,
        "is_new_receiver": is_new_receiver,
        "hour": hour,
        "is_fraud": is_fraud,
    }), n_accounts


def compute_graph_mule_scores(df, n_accounts):
    """Lightweight GraphSAGE-style neighborhood aggregation (no PyG wheel issues)."""
    node_amt = np.zeros(n_accounts, dtype=np.float64)
    node_cnt = np.zeros(n_accounts, dtype=np.float64)
    node_fraud = np.zeros(n_accounts, dtype=np.float64)
    neighbors = {i: set() for i in range(n_accounts)}

    for row in df.itertuples(index=False):
        s, r, amt, fraud = int(row.sender_id), int(row.receiver_id), float(row.amount), int(row.is_fraud)
        node_amt[r] += amt
        node_cnt[r] += 1.0
        node_fraud[r] += fraud
        neighbors[s].add(r)
        neighbors[r].add(s)

    base_risk = np.clip(node_fraud / np.maximum(node_cnt, 1.0), 0.0, 1.0)
    agg_scores = np.zeros(n_accounts, dtype=np.float64)

    for i in range(n_accounts):
        nbrs = list(neighbors[i])
        if nbrs:
            nbr_mean = np.mean(base_risk[nbrs])
            agg_scores[i] = 0.6 * base_risk[i] + 0.4 * nbr_mean
        else:
            agg_scores[i] = base_risk[i]

    return agg_scores


def eml_decision(fraud_prob, amount, otp_limit=250.0, hold_limit=1500.0, block_limit=4000.0):
    expected_loss = float(fraud_prob) * float(amount)
    if expected_loss >= block_limit:
        action = "BLOCK"
    elif expected_loss >= hold_limit:
        action = "HOLD_FOR_REVIEW"
    elif expected_loss >= otp_limit:
        action = "STEP_UP_OTP"
    else:
        action = "APPROVE"
    return action, round(expected_loss, 2)


@st.cache_resource
def train_system():
    df, n_accounts = generate_demo_data()
    mule_scores = compute_graph_mule_scores(df, n_accounts)
    df["graph_mule_score"] = df["receiver_id"].map(lambda r: mule_scores[int(r)])

    feature_cols = ["amount", "tx_count_1h", "is_new_receiver", "hour", "graph_mule_score"]
    X = df[feature_cols]
    y = df["is_fraud"]
    weights = 1.0 + (df["amount"] / df["amount"].mean())

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        X, y, weights, test_size=0.25, random_state=42, stratify=y
    )

    xgb_model = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(X_train, y_train, sample_weight=w_train)

    probs = xgb_model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
    }
    return xgb_model, mule_scores, metrics


xgb_model, mule_scores, metrics = train_system()

st.title("Real-Time Digital Payment Security and Loss Mitigation System")
st.caption("Cost-Sensitive XGBoost + GraphSAGE-style Mule Scoring + Expected Monetary Loss (EML)")

c1, c2, c3 = st.columns(3)
c1.metric("ROC-AUC", metrics["roc_auc"])
c2.metric("Precision", metrics["precision"])
c3.metric("Recall", metrics["recall"])

st.subheader("Score a Live Transaction")
col1, col2, col3 = st.columns(3)
sender_id = col1.number_input("Sender ID", min_value=0, max_value=9999, value=12)
receiver_id = col2.number_input("Receiver ID", min_value=0, max_value=9999, value=45)
amount = col3.number_input("Amount (INR)", min_value=1.0, value=12500.0, step=100.0)

col4, col5, col6 = st.columns(3)
tx_count_1h = col4.number_input("Tx Count (Last 1h)", min_value=0, max_value=100, value=5)
is_new_receiver = col5.selectbox("New Receiver?", options=[0, 1], index=1)
hour = col6.slider("Hour of Day", min_value=0, max_value=23, value=2)

if st.button("Evaluate Transaction", type="primary"):
    start = time.perf_counter()
    mule_score = float(mule_scores[int(receiver_id)]) if 0 <= int(receiver_id) < len(mule_scores) else 0.5
    features = np.array([[amount, tx_count_1h, is_new_receiver, hour, mule_score]])
    prob = float(xgb_model.predict_proba(features)[0, 1])
    action, expected_loss = eml_decision(prob, amount)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    st.success(f"Action: **{action}**")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Fraud Probability", f"{prob:.4f}")
    r2.metric("Mule Score", f"{mule_score:.4f}")
    r3.metric("Expected Loss (INR)", f"{expected_loss:,.2f}")
    r4.metric("Latency (ms)", latency_ms)
