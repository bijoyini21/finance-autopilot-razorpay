# Finance Autopilot

A submission-ready Streamlit prototype for finance exception reconciliation and customer-impact prioritization.

## What it demonstrates
- Synthetic 10,000-case benchmark
- CSV ingestion with column normalization
- Manual single-case simulation
- Deterministic reconciliation evidence + Random Forest confidence signal
- Bounded automation routing: AUTO_CLOSE / AUTO_RESOLVE / HUMAN_REVIEW
- Customer-impact and retention-priority routing
- Exception investigation workspace
- Session audit trail + CSV export
- Optional Razorpay Test Mode settlement API scaffold
- Explicit production-readiness gates

## Run locally (Windows)
```bat
cd /d "C:\path\to\finance_autopilot_v2"
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Razorpay Test Mode
Set `RAZORPAY_KEY_ID` and `RAZORPAY_KEY_SECRET` in `.streamlit/secrets.toml` or enter them temporarily in the Razorpay page. Do not commit secrets.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `engine.py`, `razorpay_client.py`, `requirements.txt`, `.streamlit/config.toml`, `.streamlit/secrets.toml.example`, and `README.md`.
2. Do NOT upload `.streamlit/secrets.toml`.
3. In Streamlit Community Cloud, create a new app from the repository and set the entrypoint to `app.py`.
4. Add the Razorpay test credentials in the app's Secrets settings if API testing is required.
5. Open the generated HTTPS app URL and use Demo mode for the presentation.

## Important scope statement
This is a controlled prototype/integration scaffold. It does not execute live payments, refunds, or production finance actions. Production use requires approved API scopes, durable storage, RBAC/SSO, webhook verification, security testing, monitoring, and operational approval.
