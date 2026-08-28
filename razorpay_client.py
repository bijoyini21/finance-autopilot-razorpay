from __future__ import annotations
import requests

BASE_URL = "https://api.razorpay.com/v1"

class RazorpayClient:
    def __init__(self, key_id: str, key_secret: str, timeout: int = 20):
        self.key_id = key_id.strip()
        self.key_secret = key_secret.strip()
        self.timeout = timeout

    def _get(self, path: str, params=None):
        r = requests.get(
            f"{BASE_URL}{path}",
            auth=(self.key_id, self.key_secret),
            params=params,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def test_connection(self):
        data = self._get("/settlements/", {"count": 1})
        return {"ok": True, "count": data.get("count", 0), "items": data.get("items", [])}

    def fetch_settlements(self, count=100, skip=0):
        return self._get("/settlements/", {"count": min(max(count, 1), 100), "skip": max(skip, 0)})

    def fetch_recon(self, year: int, month: int, day: int | None = None, count=1000, skip=0):
        params = {"year": year, "month": month, "count": min(max(count, 1), 1000), "skip": max(skip, 0)}
        if day:
            params["day"] = day
        return self._get("/settlements/recon/combined", params)


def settlements_to_dataframe(payload):
    import pandas as pd
    items = payload.get("items", []) if isinstance(payload, dict) else []
    if not items:
        return pd.DataFrame()
    rows = []
    for x in items:
        rows.append({
            "case_id": x.get("id", ""),
            "customer_id": "RAZORPAY",
            "amount": (x.get("amount") or 0) / 100,
            "payment_amount": (x.get("amount") or 0) / 100,
            "settlement_amount": (x.get("amount") or 0) / 100,
            "bank_amount": (x.get("amount") or 0) / 100,
            "exception_type": "EXACT_MATCH",
            "customer_success_rate": 1.0,
            "repeat_purchase_count": 0,
            "refund_delay_days": 0,
            "failed_payment_count": 0,
            "loyalty_score": 1.0,
            "settlement_status": x.get("status", ""),
            "utr": x.get("utr", ""),
        })
    return pd.DataFrame(rows)
