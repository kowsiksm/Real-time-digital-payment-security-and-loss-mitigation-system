import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from xgboost import XGBClassifier


# ---------------------------------------------------------
# 1. Pre-payment Demo Dataset (No post-transaction leakage)
# ---------------------------------------------------------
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

    df = pd.DataFrame({
        "sender_id": sender,
        "receiver_id": receiver,
        "amount": amount,
        "tx_count_1h": tx_count_1h,
        "is_new_receiver": is_new_receiver,
        "hour": hour,
        "is_fraud": is_fraud,
    })
    return df, n_accounts


# ---------------------------------------------------------
# 2. Algorithm 2: GraphSAGE (Mule-account risk scoring)
# ---------------------------------------------------------
class MuleGraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=16):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return torch.sigmoid(x).squeeze(-1)


def build_graph_features(df, n_accounts):
    node_feats = np.zeros((n_accounts, 4), dtype=np.float32)
    node_labels = np.zeros(n_accounts, dtype=np.float32)

    for _, row in df.iterrows():
        s, r = int(row["sender_id"]), int(row["receiver_id"])
        amt = float(row["amount"])
        node_feats[s, 0] += amt
        node_feats[r, 1] += amt
        node_feats[s, 2] += 1
        node_feats[r, 3] += 1
        if row["is_fraud"] == 1:
            node_labels[r] = 1.0

    node_feats = (node_feats - node_feats.mean(axis=0)) / (node_feats.std(axis=0) + 1e-6)
    edge_index = torch.tensor(
        [df["sender_id"].values, df["receiver_id"].values], dtype=torch.long
    )
    return Data(
        x=torch.tensor(node_feats, dtype=torch.float),
        edge_index=edge_index,
        y=torch.tensor(node_labels, dtype=torch.float),
    )


def train_graphsage(data, epochs=60):
    model = MuleGraphSAGE(in_channels=data.x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.binary_cross_entropy(out, data.y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        scores = model(data.x, data.edge_index).numpy()
    return model, scores


# ---------------------------------------------------------
# 3. Algorithm 3: Expected Monetary Loss (EML) Decision
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# 4. Training & Evaluation Pipeline
# ---------------------------------------------------------
def train_system():
    df, n_accounts = generate_demo_data()
    graph_data = build_graph_features(df, n_accounts)

    sage_model, mule_scores = train_graphsage(graph_data)
    df["graph_mule_score"] = df["receiver_id"].apply(lambda r: mule_scores[int(r)])

    feature_cols = ["amount", "tx_count_1h", "is_new_receiver", "hour", "graph_mule_score"]
    X = df[feature_cols]
    y = df["is_fraud"]
    weights = 1.0 + (df["amount"] / df["amount"].mean())

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        X, y, weights, test_size=0.25, random_state=42, stratify=y
    )

    # Algorithm 1: Cost-Sensitive XGBoost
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

    print("=== Evaluation Metrics ===")
    print(f"ROC-AUC   : {roc_auc_score(y_test, probs):.4f}")
    print(f"Precision : {precision_score(y_test, preds, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_test, preds, zero_division=0):.4f}")

    joblib.dump(xgb_model, "xgb_fraud_model.pkl")
    torch.save(sage_model.state_dict(), "graphsage_model.pt")
    joblib.dump(mule_scores, "mule_scores.pkl")
    return xgb_model, mule_scores


# ---------------------------------------------------------
# 5. Real-Time FastAPI Service
# ---------------------------------------------------------
app = FastAPI(title="Real-Time Digital Payment Security System")
xgb_model = None
mule_scores = None


class Transaction(BaseModel):
    sender_id: int
    receiver_id: int
    amount: float
    tx_count_1h: int
    is_new_receiver: int
    hour: int


@app.on_event("startup")
def load_artifacts():
    global xgb_model, mule_scores
    try:
        xgb_model = joblib.load("xgb_fraud_model.pkl")
        mule_scores = joblib.load("mule_scores.pkl")
    except FileNotFoundError:
        xgb_model, mule_scores = train_system()


@app.post("/score")
def score_transaction(tx: Transaction):
    start = time.perf_counter()
    mule_score = float(mule_scores[tx.receiver_id]) if 0 <= tx.receiver_id < len(mule_scores) else 0.5
    features = np.array([[tx.amount, tx.tx_count_1h, tx.is_new_receiver, tx.hour, mule_score]])
    prob = float(xgb_model.predict_proba(features)[0, 1])
    action, expected_loss = eml_decision(prob, tx.amount)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "fraud_probability": round(prob, 4),
        "graph_mule_score": round(mule_score, 4),
        "expected_loss_inr": expected_loss,
        "action": action,
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    train_system()
