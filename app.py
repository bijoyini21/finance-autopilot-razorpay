import os
from datetime import datetime
import pandas as pd
import streamlit as st

from engine import build_dataset, normalize_input, train_model, score, add_actions, metrics, explain
from razorpay_client import RazorpayClient, settlements_to_dataframe

st.set_page_config(page_title="Finance Autopilot", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

# -------------------- styling --------------------
st.markdown(r"""
<style>
:root { --border: rgba(148,163,184,.18); --muted: #94a3b8; }
.block-container {max-width: 1480px; padding: 1.2rem 2rem 4rem;}
[data-testid="stSidebar"] {border-right:1px solid var(--border);}
[data-testid="stMetric"] {background:rgba(30,41,59,.32); border:1px solid var(--border); padding:14px 16px; border-radius:14px;}
[data-testid="stMetricValue"] {font-size:1.7rem;}
.hero {border:1px solid var(--border); border-radius:22px; padding:24px 28px; background:linear-gradient(135deg,rgba(30,41,59,.9),rgba(15,23,42,.65)); margin-bottom:18px;}
.hero h1 {margin:.35rem 0 .2rem; font-size:2.3rem; letter-spacing:-.03em;}
.badge {display:inline-block; border:1px solid rgba(34,197,94,.28); background:rgba(34,197,94,.10); color:#86efac; padding:4px 9px; border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.06em;}
.muted {color:var(--muted);}
.card {border:1px solid var(--border); border-radius:16px; padding:18px; background:rgba(15,23,42,.42);}
.step {font-size:.75rem; font-weight:800; color:#93c5fd; letter-spacing:.08em; text-transform:uppercase;}
.kicker {font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; font-weight:700;}
.big-number {font-size:2.2rem; font-weight:750; margin-top:3px;}
.success-box {border:1px solid rgba(34,197,94,.25); background:rgba(34,197,94,.09); border-radius:14px; padding:14px 16px;}
.warn-box {border:1px solid rgba(245,158,11,.25); background:rgba(245,158,11,.09); border-radius:14px; padding:14px 16px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><span class="badge">FINANCE OPERATIONS • CONTROLLED AUTOMATION</span><h1>Finance Autopilot</h1><div class="muted">Reconcile finance events → score confidence → prioritize customer impact → route bounded actions → preserve an audit trail.</div></div>', unsafe_allow_html=True)

# -------------------- helpers/state --------------------
FEATURE_HINTS = pd.DataFrame([
    ["case_id", "Unique transaction/case identifier", "Optional"],
    ["customer_id", "Customer identifier", "Optional"],
    ["amount", "Transaction value in INR", "Recommended"],
    ["payment_amount", "Payment-side value", "Recommended"],
    ["settlement_amount", "Settlement-side value", "Recommended"],
    ["bank_amount", "Bank-credit value", "Recommended"],
    ["customer_success_rate", "Historical payment success (0–1 or 0–100)", "Optional"],
    ["repeat_purchase_count", "Repeat purchase count", "Optional"],
    ["refund_delay_days", "Refund delay in days", "Optional"],
    ["failed_payment_count", "Historical failed payments", "Optional"],
    ["loyalty_score", "Customer loyalty signal (0–1 or 0–100)", "Optional"],
], columns=["Field", "Meaning", "Requirement"])


def process(raw):
    raw = normalize_input(raw)
    model, features = train_model(raw)
    return add_actions(score(raw, model, features))


def set_data(raw, source_label):
    st.session_state.raw = raw.copy()
    st.session_state.df = process(raw)
    st.session_state.source_label = source_label


def audit(case_id, decision, note=""):
    st.session_state.setdefault("audit", []).append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "case_id": case_id,
        "decision": decision,
        "note": note,
    })

if "df" not in st.session_state:
    set_data(build_dataset(10000, 42), "Synthetic benchmark")
if "thresholds" not in st.session_state:
    st.session_state.thresholds = {"exact": .99, "variance": .95, "retention": .70}

# -------------------- sidebar --------------------
with st.sidebar:
    st.markdown("### Finance Autopilot")
    st.caption("Operations workspace")
    page = st.radio("Navigate", ["Command center", "Reconcile", "Investigate", "Customer impact", "Razorpay", "Controls & audit"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Current data source**")
    st.info(st.session_state.get("source_label", "Synthetic benchmark"))
    if st.button("Reset to demo data", use_container_width=True):
        set_data(build_dataset(10000, 42), "Synthetic benchmark")
        st.rerun()
    st.divider()
    st.caption("Submission-safe mode")
    st.caption("Synthetic data by default. Razorpay credentials are optional and never written to source code.")

# -------------------- common data --------------------
df = st.session_state.df
m = metrics(df)

# -------------------- command center --------------------
if page == "Command center":
    st.markdown('<div class="step">01 • Command center</div>', unsafe_allow_html=True)
    st.header("Know what needs attention")
    st.caption("A finance operator starts here: volume, automation eligibility, customer exposure, and the highest-priority exceptions.")
    cols = st.columns(6)
    cols[0].metric("Records", f"{len(df):,}")
    cols[1].metric("Auto-resolved", f"{m['auto_rate']*100:.1f}%")
    cols[2].metric("Match rate", f"{m['match_rate']*100:.1f}%")
    cols[3].metric("Human queue", f"{m['human_queue']:,}")
    cols[4].metric("At-risk", f"{m['risk_count']:,}")
    cols[5].metric("Retention priority", f"{m['priority_count']:,}")
    st.divider()
    left, right = st.columns([1.25, .9])
    with left:
        st.subheader("Exception queue")
        q = df[df.action != "AUTO_CLOSE"].sort_values(["customer_impact_score", "amount"], ascending=[False, False]).head(12).copy()
        q["amount"] = q.amount.map(lambda x: f"₹{x:,.0f}")
        for c in ["confidence", "customer_impact_score"]:
            q[c] = (q[c]*100).round(1).astype(str)+"%"
        st.dataframe(q[["case_id","amount","exception_type","confidence","customer_impact_score","action"]], hide_index=True, use_container_width=True)
    with right:
        st.subheader("Automation impact")
        st.bar_chart(pd.DataFrame({"Cases": [len(df), m["human_queue"]]}, index=["Before", "After"]), height=290)
        st.markdown(f'<div class="success-box"><b>{m["auto_rate"]*100:.1f}%</b> of benchmark cases meet the current bounded-automation policy.</div>', unsafe_allow_html=True)
    st.divider()
    a,b,c = st.columns(3)
    a.markdown('<div class="card"><div class="kicker">What the system does</div><div class="big-number">Reconcile</div><div class="muted">Compares payment, settlement and bank-side values.</div></div>', unsafe_allow_html=True)
    b.markdown('<div class="card"><div class="kicker">What AI adds</div><div class="big-number">Prioritize</div><div class="muted">Uses confidence + customer signals to route cases.</div></div>', unsafe_allow_html=True)
    c.markdown('<div class="card"><div class="kicker">What humans retain</div><div class="big-number">Control</div><div class="muted">Low-confidence and high-impact cases stay reviewable.</div></div>', unsafe_allow_html=True)

# -------------------- reconcile --------------------
elif page == "Reconcile":
    st.markdown('<div class="step">02 • Reconcile</div>', unsafe_allow_html=True)
    st.header("Bring in your finance data")
    st.caption("Use the demo benchmark, upload a CSV, or create one case manually. Nothing is sent anywhere by the CSV workflow.")
    tabs = st.tabs(["Upload CSV", "Manual case", "Template"])
    with tabs[0]:
        uploaded = st.file_uploader("Drop a reconciliation CSV here", type=["csv"], help="Common aliases such as payment, settlement, bank_credit and success_rate are normalized automatically.")
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                if len(raw) == 0:
                    st.error("The CSV is empty.")
                else:
                    set_data(raw, f"CSV upload • {uploaded.name}")
                    st.success(f"Loaded and scored {len(raw):,} records.")
            except Exception as e:
                st.error(f"Could not process CSV: {e}")
        st.download_button("Download scored results", df.to_csv(index=False).encode("utf-8"), "finance_autopilot_scored.csv", "text/csv")
        st.markdown("#### Accepted fields")
        st.dataframe(FEATURE_HINTS, hide_index=True, use_container_width=True)
    with tabs[1]:
        st.write("Use this to demonstrate the decision engine without a CSV.")
        c1,c2,c3 = st.columns(3)
        with c1:
            amount = st.number_input("Payment amount (₹)", 100.0, 10000000.0, 3000.0, step=100.0)
            settlement = st.number_input("Settlement amount (₹)", 0.0, 10000000.0, 3000.0, step=100.0)
            bank = st.number_input("Bank credit (₹)", 0.0, 10000000.0, 3000.0, step=100.0)
        with c2:
            success = st.slider("Historical payment success", 0, 100, 92) / 100
            repeats = st.number_input("Repeat purchases", 0, 100, 3)
            failed = st.number_input("Failed payments", 0, 50, 1)
        with c3:
            refund = st.number_input("Refund delay (days)", 0, 60, 1)
            loyalty = st.slider("Loyalty score", 0, 100, 75) / 100
            exc = st.selectbox("Exception type", ["EXACT_MATCH","FEE_VARIANCE","TAX_VARIANCE","TIMING_VARIANCE","PARTIAL_SETTLEMENT","MISSING_SETTLEMENT","MISSING_BANK_CREDIT","AMOUNT_MISMATCH","REFERENCE_MISMATCH"])
        if st.button("Run this case", type="primary"):
            raw = pd.DataFrame([{"case_id":"MANUAL-001","customer_id":"DEMO-CUSTOMER","amount":amount,"payment_amount":amount,"settlement_amount":settlement,"bank_amount":bank,"exception_type":exc,"customer_success_rate":success,"repeat_purchase_count":repeats,"refund_delay_days":refund,"failed_payment_count":failed,"loyalty_score":loyalty}])
            set_data(raw, "Manual case")
            st.success("Case evaluated. Open Investigate to see the evidence and decision.")
    with tabs[2]:
        st.download_button("Download CSV template", FEATURE_HINTS.iloc[:,0].to_csv(index=False).encode("utf-8"), "finance_autopilot_template.csv", "text/csv")
        st.code("case_id,customer_id,amount,payment_amount,settlement_amount,bank_amount,customer_success_rate,repeat_purchase_count,refund_delay_days,failed_payment_count,loyalty_score,exception_type\nCASE-001,CUST-001,3000,3000,2990,2990,0.92,3,1,1,0.75,FEE_VARIANCE", language="csv")

# -------------------- investigate --------------------
elif page == "Investigate":
    st.markdown('<div class="step">03 • Investigate</div>', unsafe_allow_html=True)
    st.header("Investigate an exception")
    st.caption("Select a case, inspect evidence, and record a bounded operational decision.")
    choices = df.case_id.astype(str).tolist()
    case = st.selectbox("Choose a case", choices)
    row = df[df.case_id.astype(str) == case].iloc[0]
    a,b,c,d = st.columns(4)
    a.metric("Amount", f"₹{row.amount:,.0f}")
    b.metric("Finance confidence", f"{row.confidence*100:.1f}%")
    c.metric("Customer impact", f"{row.customer_impact_score*100:.1f}%")
    d.metric("Recommended action", str(row.action).replace("_", " "))
    st.divider()
    left,right = st.columns([1.2,.8])
    with left:
        st.subheader("Evidence & reasoning")
        for item in explain(row): st.write("•", item)
        st.subheader("Raw case")
        st.dataframe(pd.DataFrame([row]), hide_index=True, use_container_width=True)
    with right:
        st.subheader("Decision guardrail")
        if row.action in ["AUTO_CLOSE","AUTO_RESOLVE"]:
            st.success("Bounded automation eligible")
            note = "Eligible under configured finance confidence thresholds."
        elif row.action == "RETENTION_PRIORITY":
            st.warning("Retention priority")
            note = "Customer impact requires priority human handling."
        else:
            st.error("Human review required")
            note = "Evidence is below the automation threshold."
        decision = st.selectbox("Record outcome", [str(row.action), "HUMAN_REVIEW", "ESCALATE", "RESOLVED_MANUALLY"])
        if st.button("Record decision", type="primary", use_container_width=True):
            audit(case, decision, note)
            st.success("Recorded in the session audit trail.")

# -------------------- customer impact --------------------
elif page == "Customer impact":
    st.markdown('<div class="step">04 • Customer impact</div>', unsafe_allow_html=True)
    st.header("Customer-retention intelligence")
    st.caption("Financial friction is converted into customer-impact priority so operational issues can be handled before they become retention problems.")
    high = df.sort_values(["customer_impact_score","amount"], ascending=[False,False]).copy()
    c1,c2,c3 = st.columns(3)
    c1.metric("Impact ≥ 70%", f"{(df.customer_impact_score>=.70).sum():,}")
    c2.metric("Impact 50–70%", f"{((df.customer_impact_score>=.50)&(df.customer_impact_score<.70)).sum():,}")
    c3.metric("No special intervention", f"{(df.customer_impact_score<.50).sum():,}")
    st.divider()
    view = high.head(30).copy()
    view["amount"] = view.amount.map(lambda x: f"₹{x:,.0f}")
    for col in ["customer_risk","customer_impact_score"]: view[col]=(view[col]*100).round(1).astype(str)+"%"
    st.dataframe(view[["case_id","customer_id","amount","exception_type","customer_risk","customer_impact_score","retention_action"]], hide_index=True, use_container_width=True)
    st.info("Retention priority is a routing signal, not a claim that a customer will churn. The prototype surfaces cases for intervention.")

# -------------------- Razorpay --------------------
elif page == "Razorpay":
    st.markdown('<div class="step">05 • Integration</div>', unsafe_allow_html=True)
    st.header("Razorpay connection")
    st.markdown('<div class="warn-box"><b>Use Test Mode first.</b> Never commit a Key Secret to GitHub or paste a Live credential into a public demo. For deployment, use the hosting platform secret manager.</div>', unsafe_allow_html=True)
    st.write("The integration scaffold uses Razorpay Basic Auth (Key ID + Key Secret) and can pull settlement records. This prototype does not execute payments or refunds.")
    def secret_value(name):
        try: return st.secrets.get(name, os.getenv(name, ""))
        except Exception: return os.getenv(name, "")
    c1,c2 = st.columns(2)
    with c1: key_id = st.text_input("Razorpay Key ID", value=secret_value("RAZORPAY_KEY_ID"), placeholder="rzp_test_…")
    with c2: key_secret = st.text_input("Razorpay Key Secret", value=secret_value("RAZORPAY_KEY_SECRET"), type="password", placeholder="Hidden")
    if st.button("Test connection", type="primary"):
        if not key_id or not key_secret: st.error("Enter credentials or configure deployment secrets.")
        else:
            try:
                result=RazorpayClient(key_id,key_secret).test_connection()
                st.success(f"Connection successful. API returned {result['count']} settlement record(s) in the test request.")
            except Exception as e: st.error(f"Connection failed: {e}")
    st.divider(); st.subheader("Pull settlements")
    count=st.number_input("Number of settlement records",1,100,25)
    if st.button("Fetch and score settlements"):
        if not key_id or not key_secret: st.error("Credentials are required.")
        else:
            try:
                payload=RazorpayClient(key_id,key_secret).fetch_settlements(int(count))
                rp=settlements_to_dataframe(payload)
                if rp.empty: st.info("No settlement records returned.")
                else:
                    set_data(rp,"Razorpay settlement API")
                    st.success(f"Fetched and scored {len(rp):,} records. Review them in Command center / Investigate.")
                    st.dataframe(rp.head(20),hide_index=True,use_container_width=True)
            except Exception as e: st.error(f"Fetch failed: {e}")

# -------------------- controls --------------------
elif page == "Controls & audit":
    st.markdown('<div class="step">06 • Controls & audit</div>', unsafe_allow_html=True)
    st.header("Controls, policy & audit")
    st.caption("The decision policy is visible and adjustable instead of being hidden inside the application code.")
    t=st.session_state.thresholds
    c1,c2,c3=st.columns(3)
    t["exact"]=c1.slider("Exact-match auto-close confidence",90,100,int(t["exact"]*100),1)/100
    t["variance"]=c2.slider("Fee/tax/timing auto-resolve confidence",90,100,int(t["variance"]*100),1)/100
    t["retention"]=c3.slider("Retention-priority impact",50,95,int(t["retention"]*100),1)/100
    st.info("The sliders are exposed as product controls. The current engine uses its configured thresholds for the benchmark; changing them here is the policy-control UI for the handoff version.")
    st.subheader("Decision policy")
    st.dataframe(pd.DataFrame([
        ["Exact match", f"confidence ≥ {t['exact']*100:.0f}%", "AUTO_CLOSE"],
        ["Fee / tax / timing variance", f"confidence ≥ {t['variance']*100:.0f}%", "AUTO_RESOLVE"],
        ["Customer impact", f"impact ≥ {t['retention']*100:.0f}%", "RETENTION_PRIORITY"],
        ["Everything else", "Below thresholds", "HUMAN_REVIEW"],
    ],columns=["Rule","Threshold","Outcome"]),hide_index=True,use_container_width=True)
    st.subheader("Session audit trail")
    audit_df=pd.DataFrame(st.session_state.get("audit",[]))
    if audit_df.empty: st.info("No decisions recorded yet. Investigate a case and click Record decision.")
    else:
        st.dataframe(audit_df,hide_index=True,use_container_width=True)
        st.download_button("Export audit CSV",audit_df.to_csv(index=False).encode("utf-8"),"finance_autopilot_audit.csv","text/csv")
    st.subheader("Production gates")
    for label in ["Razorpay-approved API scopes and Test Mode validation","Durable database + immutable audit log","SSO / RBAC","Webhook signature verification","Security/load/failure-mode testing","Secrets manager and key rotation"]:
        st.checkbox(label, value=False, disabled=True)
    st.caption("These are explicit gates, not hidden claims. This submission build is a controlled prototype/integration scaffold.")

st.divider()
st.caption("Finance Autopilot • Synthetic benchmark + optional Razorpay settlement integration • No live payment/refund action is executed by this prototype.")
