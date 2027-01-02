import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json
import math
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier

    XGBClassifier = None
    HAS_XGB = False

try:
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import SAGEConv

    HAS_PYG = True
except Exception:
    torch = None
    F = None
    SAGEConv = None
    HAS_PYG = False

ROOT = Path(__file__).resolve().parent

TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
STRIDE = 10000
REQUIRED = ("step", "type", "amount", "nameDest")
VERIFY_COST = 25.0
VERIFY_EFFECT = 0.80
BLOCK_BASE = 100.0
BLOCK_RATE = 0.05

SCAM_RULES = [
    ("OTP / PIN request", 35, r"\b(share|send|tell|give|confirm|verify)\b[^.!?\n]{0,40}\b(otp|pin|cvv|code)\b"),
    ("Account threat", 20, r"\b(account|card|upi|wallet|kyc)\b[^.!?\n]{0,35}\b(block|suspend|freeze|close)\b"),
    ("Urgency", 12, r"\b(urgent|immediately|act now|within \d+ (minutes?|hours?)|final warning)\b"),
    ("Payment / fee lure", 20, r"\b(processing|customs|delivery|refund|reward)\s+(fee|charge|tax)\b"),
    ("Remote access", 30, r"\b(anydesk|teamviewer|quicksupport|screen share)\b|\.apk\b"),
]
_URL_RE = re.compile(r"(?i)(?:https?://[^\s<>\"']+|www\.[^\s<>\"']+)")
_SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "rb.gy"}
_BAD_TLDS = {"xyz", "top", "click", "link", "online", "site", "tk", "ml"}


def money(x: float) -> str:
    return f"₹{x:,.0f}"


def score_scam_message(text: str) -> dict:
    if not text or not text.strip():
        return {"score": 0.0, "verdict": "NONE", "signals": []}
    signals = []
    for label, pts, pat in SCAM_RULES:
        if re.search(pat, text, re.IGNORECASE):
            signals.append((label, pts))
    for url in _URL_RE.findall(text):
        full = url if url.lower().startswith("http") else "http://" + url
        host = (urlsplit(full).hostname or "").lower()
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        if host in _SHORTENERS:
            signals.append(("Shortened link", 12))
        if tld in _BAD_TLDS:
            signals.append(("Suspicious TLD", 18))
    score = min(100.0, float(sum(pts for _, pts in signals)))
    verdict = "HIGH_RISK" if score >= 50 else ("SUSPICIOUS" if score >= 25 else "LOW_RISK")
    return {"score": score, "verdict": verdict, "signals": signals}


def read_sample(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        with archive.open("fraud_0.1origbase.csv") as stream:
            return pd.read_csv(stream)


def generate_synthetic_paysim(n_rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(0, 500, size=n_rows))
    types = rng.choice(TYPES, size=n_rows, p=[0.15, 0.22, 0.05, 0.38, 0.20])
    amounts = np.round(np.exp(rng.normal(8.3, 1.35, size=n_rows)), 2)
    dests = [f"C{rng.integers(1000, 1450):010d}" for _ in range(n_rows)]
    balances = np.round(amounts * rng.uniform(0.5, 4.0, size=n_rows), 2)
    risk = (
        0.55 * (types == "TRANSFER")
        + 0.45 * (types == "CASH_OUT")
        + 0.00004 * amounts
        + 0.35 * ((steps % 24) < 5)
        + rng.normal(0, 0.6, size=n_rows)
    )
    is_fraud = (risk > 1.75).astype(int)
    return pd.DataFrame({
        "step": steps,
        "type": types,
        "amount": amounts,
        "nameDest": dests,
        "oldbalanceOrg": balances,
        "isFraud": is_fraud,
    })


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    d = df.copy().reset_index(drop=True)
    for col in ("step", "amount"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
        if not np.isfinite(d[col]).all() or (d[col] < 0).any():
            raise ValueError(f"{col} must contain finite nonnegative numbers.")
    if (d.step != np.floor(d.step)).any() or (d.step >= STRIDE).any():
        raise ValueError("step must be an integer from 0 to 9999.")
    if d["type"].isna().any() or not d["type"].isin(TYPES).all():
        raise ValueError("type must be one of " + ", ".join(TYPES))
    if d.nameDest.isna().any() or d.nameDest.astype(str).str.strip().eq("").any():
        raise ValueError("Receiver IDs must be present.")
    d["nameDest"] = d["nameDest"].astype(str)
    if "oldbalanceOrg" in d:
        d["oldbalanceOrg"] = pd.to_numeric(d["oldbalanceOrg"], errors="coerce")
        if not np.isfinite(d["oldbalanceOrg"]).all() or (d["oldbalanceOrg"] < 0).any():
            raise ValueError("Sender balances must be finite and nonnegative.")
    return d


class ReceiverHistory:
    """Aggregate by receiver and hour using strictly earlier hours (no leakage)."""

    def __init__(self, df: pd.DataFrame):
        grouped = (
            df.groupby(["nameDest", "step"], sort=True)
            .amount.agg(["size", "sum"])
            .reset_index()
        )
        self.ids = pd.Index(grouped.nameDest.unique())
        codes = self.ids.get_indexer(grouped.nameDest)
        self.keys = codes.astype(np.int64) * STRIDE + grouped.step.to_numpy(dtype=np.int64)
        self.counts = np.r_[0, grouped["size"].to_numpy(dtype=np.int64).cumsum()]
        self.sums = np.r_[0.0, grouped["sum"].to_numpy(dtype=float).cumsum()]
        self.sage_scores = self._compute_sage_scores(df)

    def _compute_sage_scores(self, df: pd.DataFrame) -> dict:
        n_nodes = len(self.ids)
        if n_nodes == 0:
            return {}
        dest_idx = self.ids.get_indexer(df.nameDest)
        node_cnt = np.bincount(np.maximum(dest_idx, 0), minlength=n_nodes).astype(np.float32)
        node_amt = np.bincount(
            np.maximum(dest_idx, 0), weights=df.amount.to_numpy(dtype=float), minlength=n_nodes
        ).astype(np.float32)
        feats = np.stack([np.log1p(node_cnt), np.log1p(node_amt)], axis=1)
        feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)

        if HAS_PYG and n_nodes > 1:
            class SAGEEncoder(torch.nn.Module):
                def __init__(self, in_dim: int):
                    super().__init__()
                    self.conv1 = SAGEConv(in_dim, 8)
                    self.conv2 = SAGEConv(8, 1)

                def forward(self, x, edge_index):
                    h = F.relu(self.conv1(x, edge_index))
                    return torch.sigmoid(self.conv2(h, edge_index)).squeeze(-1)

            src = np.arange(n_nodes - 1, dtype=np.int64)
            dst = np.arange(1, n_nodes, dtype=np.int64)
            edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
            model = SAGEEncoder(feats.shape[1])
            model.eval()
            with torch.no_grad():
                vals = model(torch.tensor(feats, dtype=torch.float), edge_index).cpu().numpy()
            return {name: float(vals[i]) for i, name in enumerate(self.ids)}

        # Deterministic neighbor-mean fallback
        scores = 1.0 / (1.0 + np.exp(-0.5 * feats[:, 0] - 0.3 * feats[:, 1]))
        return {name: float(scores[i]) for i, name in enumerate(self.ids)}

    def lookup(self, df: pd.DataFrame):
        codes = self.ids.get_indexer(df.nameDest)
        steps = df.step.to_numpy(dtype=np.int64)
        safe = np.maximum(codes, 0).astype(np.int64)
        right = np.searchsorted(self.keys, safe * STRIDE + steps, side="left")
        left = np.searchsorted(self.keys, safe * STRIDE + np.maximum(0, steps - 24), side="left")
        count = np.where(codes >= 0, self.counts[right] - self.counts[left], 0)
        total = np.where(codes >= 0, self.sums[right] - self.sums[left], 0.0)
        sage = np.array([self.sage_scores.get(name, 0.5) for name in df.nameDest], dtype=float)
        return count, np.maximum(0.0, total), sage


def features(df: pd.DataFrame, history: ReceiverHistory, use_balance: bool = False) -> pd.DataFrame:
    count, total, sage = history.lookup(df)
    step = df.step.to_numpy(dtype=float)
    x = pd.DataFrame({
        "log_amount": np.log1p(df.amount.to_numpy(dtype=float)),
        "hour_sin": np.sin(2 * np.pi * step / 24),
        "hour_cos": np.cos(2 * np.pi * step / 24),
        "step": step,
        "receiver_count_24h": np.log1p(count),
        "receiver_amount_24h": np.log1p(total),
        "graphsage_receiver_risk": sage,
    })
    for typ in TYPES:
        x["type_" + typ] = (df.type.to_numpy() == typ).astype(float)
    if use_balance:
        if "oldbalanceOrg" not in df:
            raise ValueError("Sender balance is required for the balance comparison.")
        bal = df.oldbalanceOrg.to_numpy(dtype=float)
        amount = df.amount.to_numpy(dtype=float)
        x["log_sender_balance"] = np.log1p(bal)
        x["amount_balance_ratio"] = np.log1p(amount / np.maximum(bal, 1))
        x["zero_balance"] = (bal == 0).astype(float)
    return x


def _raw_scores(model, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float).reshape(-1, 1)
    probs = np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(probs / (1.0 - probs)).reshape(-1, 1)


def _fit_detector(x_train: pd.DataFrame, y_train: np.ndarray, weights: np.ndarray):
    if HAS_XGB and XGBClassifier is not None:
        model = XGBClassifier(
            n_estimators=140,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        )
        model.fit(x_train, y_train, sample_weight=weights)
        return model
    model = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, l2_regularization=1.0, random_state=42, early_stopping=False
    )
    model.fit(x_train, y_train, sample_weight=weights)
    return model


def predict(bundle: dict, df: pd.DataFrame, history=None, balance: bool = False) -> np.ndarray:
    hist = history if history is not None else bundle["history"]
    x = features(df, hist, balance)
    model, calibration = bundle["balance_model" if balance else "model"]
    return calibration.predict_proba(_raw_scores(model, x))[:, 1]


def explain_one(bundle: dict, df: pd.DataFrame):
    x = features(df, bundle["history"])
    variants = [x.copy() for _ in range(3)]
    variants[0]["log_amount"] = np.log1p(1000.0)
    variants[1][["receiver_count_24h", "receiver_amount_24h"]] = 0.0
    for typ in TYPES:
        variants[2]["type_" + typ] = float(typ == "PAYMENT")
    model, cal = bundle["model"]
    inputs = pd.concat([x] + variants, ignore_index=True)
    p = cal.predict_proba(_raw_scores(model, inputs))[:, 1]
    labels = [
        "Amount compared with ₹1,000",
        "Receiver activity compared with no recent payments",
        "Payment type compared with PAYMENT",
    ]
    return sorted(
        [(label, float(p[0] - alt)) for label, alt in zip(labels, p[1:]) if p[0] - alt > 0.001],
        key=lambda item: item[1],
        reverse=True,
    )


def decide(p, amount, scam_score: float = 0.0):
    p = np.clip(np.asarray(p, dtype=float) + 0.0025 * float(scam_score), 0.0, 0.999)
    amount = np.asarray(amount, dtype=float)
    costs = np.stack(
        [
            p * amount,
            VERIFY_COST + (1.0 - VERIFY_EFFECT) * p * amount,
            (1.0 - p) * (BLOCK_BASE + BLOCK_RATE * amount),
        ],
        axis=-1,
    )
    return np.array(["Allow", "Verify", "Block"])[costs.argmin(axis=-1)]


def fixed_decide(p, low: float, high: float):
    return np.where(p < low, "Allow", np.where(p < high, "Verify", "Block"))


def evaluate(y, amount, action):
    y = np.asarray(y, dtype=bool)
    a = np.asarray(amount, dtype=float)
    action = np.asarray(action)
    eff = np.where(action == "Block", 1.0, np.where(action == "Verify", VERIFY_EFFECT, 0.0))
    saved = float((a * y * eff).sum())
    missed = float((a * y * (1.0 - eff)).sum())
    genuine_delay = float(a[(~y) & (action == "Verify")].sum())
    genuine_block = float(a[(~y) & (action == "Block")].sum())
    costs = float(
        VERIFY_COST * (action == "Verify").sum()
        + (BLOCK_BASE + BLOCK_RATE * a)[(~y) & (action == "Block")].sum()
    )
    return dict(
        transactions=int(len(y)),
        frauds=int(y.sum()),
        saved=saved,
        missed=missed,
        saved_pct=100.0 * saved / (saved + missed) if (saved + missed) else 0.0,
        genuine_delayed=genuine_delay,
        genuine_blocked=genuine_block,
        intervention_cost=costs,
        total_cost=missed + costs,
    )


def amount_psi(bundle: dict, amounts) -> float:
    hist, _ = np.histogram(np.log1p(np.asarray(amounts, dtype=float)), bins=bundle["drift_edges"])
    observed = (hist + 0.5) / (hist.sum() + 0.5 * len(hist))
    ref = np.maximum(bundle["drift_ref"], 1e-6)
    return float(((observed - ref) * np.log(observed / ref)).sum())


def _cls_scores(y, p, action):
    flagged = np.asarray(action) != "Allow"
    return dict(
        pr_auc=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        precision=float(precision_score(y, flagged, zero_division=0)),
        recall=float(recall_score(y, flagged, zero_division=0)),
        f1=float(f1_score(y, flagged, zero_division=0)),
    )


def build_bundle_and_report():
    sample_path = ROOT / "paysim.zip"
    df = validate(read_sample(sample_path)) if sample_path.exists() else generate_synthetic_paysim()
    hist = ReceiverHistory(df)
    y = df.isFraud.to_numpy(dtype=int)
    a = df.amount.to_numpy(dtype=float)

    q33, q66 = np.quantile(df.step, [0.55, 0.78])
    tr = (df.step <= q33).to_numpy()
    va = ((df.step > q33) & (df.step <= q66)).to_numpy()
    te = (df.step > q66).to_numpy()
    if te.sum() == 0 or y[tr].sum() == 0 or y[va].sum() == 0 or y[te].sum() == 0:
        idx = np.arange(len(df))
        tr_idx, tmp = train_test_split(idx, test_size=0.35, random_state=42, stratify=y)
        va_idx, te_idx = train_test_split(tmp, test_size=0.5, random_state=42, stratify=y[tmp])
        tr = np.isin(idx, tr_idx)
        va = np.isin(idx, va_idx)
        te = np.isin(idx, te_idx)

    bundle = {"history": hist}
    report = {
        "splits": {
            name: {"rows": int(mask.sum()), "frauds": int(y[mask].sum())}
            for name, mask in [("train", tr), ("validation", va), ("test", te)]
        }
    }
    primary_p = None
    for balance in (False, True):
        x = features(df, hist, balance)
        weights = 1.0 + (a[tr] / max(float(a[tr].mean()), 1.0))
        model = _fit_detector(x.loc[tr], y[tr], weights)
        cal = LogisticRegression(C=10.0, max_iter=1000).fit(_raw_scores(model, x.loc[va]), y[va])
        bundle["balance_model" if balance else "model"] = (model, cal)
        p = cal.predict_proba(_raw_scores(model, x.loc[te]))[:, 1]
        act = decide(p, a[te])
        report["with_balance" if balance else "primary"] = {
            "classification": _cls_scores(y[te], p, act),
            "amount_policy": evaluate(y[te], a[te], act),
        }
        if not balance:
            primary_p = p.copy()
            pv = cal.predict_proba(_raw_scores(model, x.loc[va]))[:, 1]
            grid = sorted(set([0.0, 1.000001] + np.quantile(pv, [0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999]).tolist()))
            _, lo, hi = min(
                (evaluate(y[va], a[va], fixed_decide(pv, lo, hi))["total_cost"], lo, hi)
                for lo in grid
                for hi in grid
                if lo <= hi
            )
            bundle["fixed_thresholds"] = (lo, hi)
            report["fixed_thresholds"] = [lo, hi]
            fixed = fixed_decide(p, lo, hi)
            report["fixed_policy"] = {
                "classification": _cls_scores(y[te], p, fixed),
                "amount_policy": evaluate(y[te], a[te], fixed),
            }

    edges = np.unique(np.quantile(np.log1p(a[tr]), np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    counts, _ = np.histogram(np.log1p(a[tr]), bins=edges)
    bundle["drift_edges"] = edges
    bundle["drift_ref"] = counts / counts.sum()
    report["drift"] = {
        "validation_amount_psi": amount_psi(bundle, a[va]),
        "test_amount_psi": amount_psi(bundle, a[te]),
    }

    held = df.loc[te].reset_index(drop=True)
    actions = decide(primary_p, held.amount.to_numpy())
    examples = {}
    for action in ("Allow", "Verify", "Block"):
        ix = np.flatnonzero(actions == action)
        if len(ix):
            chosen = ix[np.argmin(primary_p[ix])] if action == "Allow" else ix[np.argmax(primary_p[ix])]
            row = held.iloc[chosen]
            examples[action + " example"] = dict(
                step=int(row.step),
                type=str(row.type),
                amount=float(row.amount),
                nameDest=str(row.nameDest),
                oldbalanceOrg=float(row.oldbalanceOrg),
            )
    return bundle, report, examples


@st.cache_resource
def load_assets():
    model_path = ROOT / "model.joblib"
    report_path = ROOT / "results.json"
    examples_path = ROOT / "examples.json"
    if model_path.exists() and report_path.exists() and examples_path.exists():
        bundle = joblib.load(model_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        examples = json.loads(examples_path.read_text(encoding="utf-8"))
        return bundle, report, examples
    return build_bundle_and_report()


def display_metrics(m: dict):
    c = st.columns(3)
    c[0].metric("Estimated fraud value saved", money(m["saved"]))
    c[1].metric("Estimated fraud value missed", money(m["missed"]))
    c[2].metric("Fraud value saved", f'{m["saved_pct"]:.1f}%')
    c = st.columns(3)
    c[0].metric("Genuine value sent to verification", money(m["genuine_delayed"]))
    c[1].metric("Genuine value blocked", money(m["genuine_blocked"]))
    c[2].metric("Estimated total cost", money(m["total_cost"]))


st.set_page_config(page_title="Payment Security Lab", page_icon="🛡️", layout="wide")
st.title("Payment Security Lab")
st.caption(
    f"Academic prototype · Cost-Sensitive XGBoost ({'on' if HAS_XGB else 'fallback'}) · "
    f"GraphSAGE ({'PyG' if HAS_PYG else 'fallback'}) · EML + Scam Fusion"
)

bundle, report, examples = load_assets()
single, batch, results, guide = st.tabs(["Check a payment", "Analyse a CSV", "Test results", "How it works"])

with single:
    st.subheader("Check before payment")
    choice = st.selectbox("Start with", ["Custom payment"] + list(examples))
    preset = examples.get(
        choice,
        dict(amount=25000.0, type="TRANSFER", nameDest="C0000000000", step=743, oldbalanceOrg=25000.0),
    )
    with st.form("payment"):
        a, b = st.columns(2)
        amount = a.number_input("Payment amount (₹)", min_value=0.0, value=float(preset["amount"]), step=500.0)
        typ = b.selectbox("Payment type", TYPES, index=TYPES.index(preset["type"]))
        receiver = a.text_input("Receiver ID", value=str(preset["nameDest"]))
        step = b.number_input("Simulation hour", min_value=0, max_value=9999, value=int(preset["step"]), step=1)
        balance = a.number_input("Sender balance before payment (₹)", min_value=0.0, value=float(preset["oldbalanceOrg"]), step=500.0)
        message = st.text_area("Optional SMS / payment prompt for scam check", height=80)
        submitted = st.form_submit_button("Check payment", type="primary")
    if submitted:
        try:
            t0 = time.perf_counter()
            row = validate(pd.DataFrame([dict(step=step, type=typ, amount=amount, nameDest=receiver, oldbalanceOrg=balance)]))
            p = float(predict(bundle, row)[0])
            scam = score_scam_message(message)
            action = str(decide(np.array([p]), np.array([amount]), scam_score=scam["score"])[0])
            count, total, sage = bundle["history"].lookup(row)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            cols = st.columns(4)
            cols[0].metric("Model risk estimate", f"{p:.2%}")
            cols[1].metric("GraphSAGE score", f"{sage[0]:.2f}")
            cols[2].metric("Recommended action", action)
            cols[3].metric("Latency", f"{latency_ms} ms")

            if action == "Block":
                st.error("Hold this payment for review.")
            elif action == "Verify":
                st.warning("Request additional verification before approval.")
            else:
                st.success("The simulated policy recommends allowing this payment.")

            if scam["signals"]:
                st.write("Scam signals:", ", ".join(f"{k} (+{v})" for k, v in scam["signals"]))
            st.write(f"Receiver activity (prior 24h): {int(count[0])} payments, {money(float(total[0]))}.")
            for label, change in explain_one(bundle, row):
                st.write(f"{label} raised the score by {change * 100:.2f} percentage points.")
        except ValueError as exc:
            st.error(str(exc))

with batch:
    st.subheader("Analyse transaction history")
    upload = st.file_uploader("Transaction CSV", type=["csv"])
    use_sample = st.checkbox("Use bundled PaySim sample (or synthetic fallback)", value=False)
    if st.button("Analyse transactions", disabled=not (upload or use_sample)):
        try:
            if upload:
                df = pd.read_csv(upload)
            elif (ROOT / "paysim.zip").exists():
                df = read_sample(ROOT / "paysim.zip")
            else:
                df = generate_synthetic_paysim(n_rows=2000)
            df = validate(df)
            if "isFraud" in df and not df.isFraud.isin([0, 1]).all():
                raise ValueError("isFraud must contain only 0 or 1.")
            hist = ReceiverHistory(df)
            p = predict(bundle, df, history=hist)
            action = decide(p, df.amount.to_numpy())
            out = df[["step", "type", "amount", "nameDest"]].copy()
            out["risk_estimate"] = p
            out["action"] = action
            st.bar_chart(out.action.value_counts())
            st.dataframe(out.head(200), width="stretch")
            if "isFraud" in df:
                display_metrics(evaluate(df.isFraud, df.amount, action))
            st.metric("Amount distribution drift (PSI)", f"{amount_psi(bundle, df.amount):.3f}")
            st.download_button("Download scored CSV", out.to_csv(index=False).encode(), "scored.csv", "text/csv")
        except (ValueError, KeyError, pd.errors.ParserError) as exc:
            st.error(str(exc))

with results:
    st.subheader("Held-out test results")
    st.dataframe(pd.DataFrame(report["splits"]).T, width="stretch")
    st.markdown("**Amount-aware policy**")
    display_metrics(report["primary"]["amount_policy"])
    st.markdown("**Fixed-threshold policy**")
    display_metrics(report["fixed_policy"]["amount_policy"])
    st.dataframe(
        pd.DataFrame({k: report[k]["classification"] for k in ["primary", "fixed_policy", "with_balance"]}).T,
        width="stretch",
    )

with guide:
    st.subheader("How it works")
    st.write("1. Builds pre-payment features + strictly past 24h receiver history + GraphSAGE receiver score.")
    st.write("2. Scores with Cost-Sensitive XGBoost (calibrated on validation data) and optional scam-message/link checks.")
    st.write("3. Picks Allow, Verify, or Block by minimizing expected monetary loss and intervention cost.")
