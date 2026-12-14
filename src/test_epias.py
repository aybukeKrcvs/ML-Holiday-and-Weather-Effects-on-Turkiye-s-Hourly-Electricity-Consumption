"""Quick check before the full download: login + one day of real-time consumption."""
import os

import pandas as pd

import config  # noqa: F401  (loads .env)
from fetch_epias import ENDPOINTS, EpiasClient, iso

client = EpiasClient(os.environ["EPIAS_USERNAME"], os.environ["EPIAS_PASSWORD"])
client.login()
print("Login OK, TGT:", client.tgt[:15], "...")

path, field = ENDPOINTS["realtime_consumption"]
resp = client.post(path, {
    "startDate": iso(pd.Timestamp("2025-01-01 00:00")),
    "endDate": iso(pd.Timestamp("2025-01-01 23:00")),
})
print("Response keys:", list(resp.keys()))
print("Item count:", len(resp["items"]), "(expected 24)")
print(resp["items"][:3])
print("Page info:", resp.get("page"))
