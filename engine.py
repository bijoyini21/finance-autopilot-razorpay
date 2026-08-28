import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

EXCEPTIONS = [
    "EXACT_MATCH", "FEE_VARIANCE", "TAX_VARIANCE", "TIMING_VARIANCE",
    "PARTIAL_SETTLEMENT", "DUPLICATE", "MISSING_SETTLEMENT",
    "MISSING_BANK_CREDIT", "AMOUNT_MISMATCH", "REFERENCE_MISMATCH"
]

FEATURES = [
    "amount", "payment_amount", "settlement_amount", "bank_amount",
    "customer_success_rate", "repeat_purchase_count", "refund_delay_days",
    "failed_payment_count", "loyalty_score"
]


def build_dataset(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    amount = np.clip(np.round(np.exp(rng.normal(np.log(2200), 1.05, n)), 2), 100, 100000)
    success = rng.beta(8, 2, n)
    repeats = rng.poisson(3, n)
    refund_delay = rng.integers(0, 8, n)
    failed = rng.poisson(1.2, n)
    loyalty = rng.beta(6, 3, n)
    exc = rng.choice(EXCEPTIONS, n, p=[.60, .07, .05, .06, .04, .035, .04, .035, .045, .025])

    delta = np.zeros(n)
    delta += np.where(exc == "FEE_VARIANCE", -amount * .012, 0)
    delta += np.where(exc == "TAX_VARIANCE", -amount * .003, 0)
    delta += np.where(exc == "PARTIAL_SETTLEMENT", -amount * rng.uniform(.05, .4, n), 0)
    delta += np.where(exc == "AMOUNT_MISMATCH", rng.normal(0, amount * .08, n), 0)
    settlement = np.where(np.isin(exc, ["MISSING_SETTLEMENT", "MISSING_BANK_CREDIT"]), 0, amount + delta)
    bank = np.where(exc == "MISSING_BANK_CREDIT", 0, settlement)

    return pd.DataFrame({
        "case_id": [f"CASE-{100000+i}" for i in range(n)],
        "customer_id": [f"CUST-{x}" for x in rng.integers(1000, 7000, n)],
        "amount": amount,
        "payment_amount": amount,
        "settlement_amount": np.round(settlement, 2),
        "bank_amount": np.round(bank, 2),
        "exception_type": exc,
        "customer_success_rate": success,
        "repeat_purchase_count": repeats,
        "refund_delay_days": refund_delay,
        "failed_payment_count": failed,
        "loyalty_score": loyalty,
    })


def normalize_input(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common CSV column names into the engine schema."""
    out = df.copy()
    aliases = {
        "id": "case_id", "transaction_id": "case_id", "case": "case_id",
        "customer": "customer_id", "customerid": "customer_id",
        "payment": "payment_amount", "payment_amount_inr": "payment_amount",
        "settlement": "settlement_amount", "settlement_amount_inr": "settlement_amount",
        "bank": "bank_amount", "bank_credit": "bank_amount",
        "success_rate": "customer_success_rate", "payment_success_rate": "customer_success_rate",
        "repeats": "repeat_purchase_count", "refund_delay": "refund_delay_days",
        "failed_payments": "failed_payment_count", "loyalty": "loyalty_score",
        "exception": "exception_type",
    }
    rename = {}
    for c in out.columns:
        key = c.strip().lower().replace(" ", "_").replace("-", "_")
        if key in aliases:
            rename[c] = aliases[key]
    out = out.rename(columns=rename)

    if "amount" not in out and "payment_amount" in out:
        out["amount"] = out["payment_amount"]
    for col, default in {
        "case_id": [f"IMPORTED-{i:06d}" for i in range(len(out))],
        "customer_id": [f"IMPORTED-CUST-{i:06d}" for i in range(len(out))],
        "payment_amount": out.get("amount", 0),
        "settlement_amount": out.get("amount", 0),
        "bank_amount": out.get("settlement_amount", out.get("amount", 0)),
        "customer_success_rate": 0.8,
        "repeat_purchase_count": 2,
        "refund_delay_days": 1,
        "failed_payment_count": 0,
        "loyalty_score": 0.7,
    }.items():
        if col not in out:
            out[col] = default

    numeric = [c for c in FEATURES if c in out]
    for c in numeric:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0)
    if "customer_success_rate" in out and out["customer_success_rate"].max() > 1:
        out["customer_success_rate"] = out["customer_success_rate"] / 100
    if "loyalty_score" in out and out["loyalty_score"].max() > 1:
        out["loyalty_score"] = out["loyalty_score"] / 100
    if "exception_type" not in out:
        out["exception_type"] = "UNKNOWN"
    out["exception_type"] = out["exception_type"].fillna("UNKNOWN").astype(str).str.upper()
    return out


def train_model(df):
    model = RandomForestClassifier(
        n_estimators=150, max_depth=10, random_state=7,
        class_weight="balanced_subsample"
    )
    labels = (df.exception_type == "EXACT_MATCH").astype(int)
    model.fit(df[FEATURES], labels)
    return model, FEATURES


def score(df, model, features=FEATURES):
    out = df.copy()
    payment = out.payment_amount.clip(lower=1)
    sg = (out.payment_amount - out.settlement_amount).abs() / payment
    bg = (out.settlement_amount - out.bank_amount).abs() / payment
    evidence = 1 - np.clip((sg + bg) * 4, 0, 1)
    model_prob = model.predict_proba(out[features])[:, 1]
    conf = .75 * evidence + .25 * model_prob

    safe = out.exception_type.isin(
        ["EXACT_MATCH", "FEE_VARIANCE", "TAX_VARIANCE", "TIMING_VARIANCE"]
    ) & (sg <= np.where(out.exception_type == "EXACT_MATCH", .002, .02)) \
      & (bg <= np.where(out.exception_type == "EXACT_MATCH", .002, .02))
    conf = np.where(safe & (out.exception_type == "EXACT_MATCH"), np.maximum(conf, .995), conf)
    conf = np.where(safe & out.exception_type.isin(["FEE_VARIANCE", "TAX_VARIANCE", "TIMING_VARIANCE"]), np.maximum(conf, .965), conf)
    out["confidence"] = np.clip(conf, 0, 1)

    payment_failure = np.clip(out.failed_payment_count / 4, 0, 1)
    refund_friction = np.clip(out.refund_delay_days / 7, 0, 1)
    low_success = 1 - out.customer_success_rate.clip(0, 1)
    low_loyalty = 1 - out.loyalty_score.clip(0, 1)
    repetition = np.clip(out.repeat_purchase_count / 8, 0, 1)
    risk = .30*low_success + .25*payment_failure + .20*refund_friction + .15*low_loyalty + .10*repetition
    risk += np.where(out.exception_type.isin(["MISSING_SETTLEMENT", "MISSING_BANK_CREDIT", "PARTIAL_SETTLEMENT", "AMOUNT_MISMATCH"]), .12, 0)
    risk += np.where(out.refund_delay_days >= 5, .10, 0)
    out["customer_risk"] = np.clip(risk, 0, 1)

    out["customer_impact_score"] = np.clip(
        0.65 * out.customer_risk + 0.35 * (1 - out.confidence), 0, 1
    )
    out["retention_action"] = np.select(
        [out.customer_impact_score >= .70, out.customer_impact_score >= .50],
        ["PRIORITY_RECOVERY_AND_PROACTIVE_SUPPORT", "PROACTIVE_STATUS_UPDATE"],
        default="NO_SPECIAL_INTERVENTION"
    )
    out["settlement_variance"] = (out.payment_amount - out.settlement_amount).round(2)
    out["bank_variance"] = (out.settlement_amount - out.bank_amount).round(2)
    return out


def action(row):
    if row.exception_type == "EXACT_MATCH" and row.confidence >= .99:
        return "AUTO_CLOSE"
    if row.exception_type in ["FEE_VARIANCE", "TAX_VARIANCE", "TIMING_VARIANCE"] and row.confidence >= .95:
        return "AUTO_RESOLVE"
    if getattr(row, "customer_impact_score", 0) >= .70:
        return "RETENTION_PRIORITY"
    return "HUMAN_REVIEW"


def add_actions(df):
    out = df.copy()
    out["action"] = out.apply(action, axis=1)
    return out


def metrics(df):
    auto = df.action.isin(["AUTO_CLOSE", "AUTO_RESOLVE"]).sum()
    priority = (df.customer_impact_score >= .70).sum()
    risk = (df.customer_impact_score >= .50).sum()
    return {
        "auto_rate": auto / max(len(df), 1),
        "match_rate": (df.exception_type == "EXACT_MATCH").mean(),
        "human_queue": int(len(df) - auto),
        "risk_count": int(risk),
        "priority_count": int(priority),
        "auto_count": int(auto),
    }


def explain(r):
    return [
        f"Finance classification: {str(r.exception_type).replace('_', ' ').title()}.",
        f"Payment ₹{r.payment_amount:,.0f}; settlement ₹{r.settlement_amount:,.0f}; bank credit ₹{r.bank_amount:,.0f}.",
        f"Settlement variance: ₹{r.settlement_variance:,.0f}; bank variance: ₹{r.bank_variance:,.0f}.",
        f"Finance confidence: {r.confidence*100:.1f}%.",
        f"Customer has {int(r.repeat_purchase_count)} repeat purchases and {r.customer_success_rate*100:.0f}% historical payment success.",
        f"Customer-impact score: {r.customer_impact_score*100:.1f}%.",
        f"Recommended retention action: {str(r.retention_action).replace('_', ' ').lower()}.",
    ]
