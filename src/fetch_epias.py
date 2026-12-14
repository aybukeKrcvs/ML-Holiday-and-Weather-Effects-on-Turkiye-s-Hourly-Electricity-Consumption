"""Download hourly national consumption (and the official load forecast plan) from the
EPİAŞ Transparency Platform v2 API.

Source: EPİAŞ Şeffaflık Platformu, "Gerçek Zamanlı Tüketim" (data provider TEİAŞ).
Terms: the platform footer states that all content and data may be reproduced and used
provided that the source is cited.

Usage:
    put EPIAS_USERNAME and EPIAS_PASSWORD in ceng463/.env (see .env.example)
    cd src && python fetch_epias.py
"""
import os
import time

import pandas as pd
import requests

from config import END_DATE, RAW_DIR, START_DATE

AUTH_URL = "https://giris.epias.com.tr/cas/v1/tickets"
BASE_URL = "https://seffaflik.epias.com.tr/electricity-service"
ENDPOINTS = {
    # name: (path, value field in each item)
    "realtime_consumption": ("/v1/consumption/data/realtime-consumption", "consumption"),
    "load_estimation_plan": ("/v1/consumption/data/load-estimation-plan", "lep"),
}


class EpiasClient:
    """Handles the TGT ticket. A TGT is valid for about 2 hours, so we renew it on 401."""

    def __init__(self, username: str, password: str):
        self.username = username
        self.password = password
        self.session = requests.Session()
        self.tgt = None

    def login(self) -> None:
        r = self.session.post(
            AUTH_URL,
            data={"username": self.username, "password": self.password},
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "text/plain"},
            timeout=30,
        )
        if r.status_code != 201:
            raise RuntimeError(f"Login failed ({r.status_code}): {r.text[:200]}")
        self.tgt = r.text.strip()

    def post(self, path: str, body: dict, retries: int = 6) -> dict:
        """Retry with growing waits (5, 10, 20, 40, 80 s). Prints the status code of every
        failure so we can see whether it is rate limiting (429) or a server error (5xx)."""
        if self.tgt is None:
            self.login()
        last = None
        for attempt in range(retries):
            try:
                r = self.session.post(
                    BASE_URL + path,
                    json=body,
                    headers={"TGT": self.tgt, "Accept": "application/json"},
                    timeout=90,
                )
            except requests.RequestException as e:  # timeout, connection reset ...
                last = f"{type(e).__name__}: {e}"
            else:
                if r.ok:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code == 401:  # ticket expired, get a new one
                    self.login()
                elif r.status_code < 500 and r.status_code != 429:
                    raise RuntimeError(f"{path} {body} -> {last}")  # 400/403: retrying won't help
            wait = 5 * 2 ** attempt
            print(f"  [retry {attempt + 1}/{retries}] {last} -> waiting {wait} s")
            time.sleep(wait)
        raise RuntimeError(f"Request failed after {retries} attempts: {path} {body} -> {last}")


def iso(ts: pd.Timestamp) -> str:
    """EPİAŞ expects e.g. 2023-01-01T00:00:00+03:00."""
    return ts.strftime("%Y-%m-%dT%H:%M:%S") + "+03:00"


def fetch_range(client: EpiasClient, path: str, start: pd.Timestamp, end: pd.Timestamp) -> list:
    """Fetch [start, end]. If the request keeps failing, split the range in two and try
    the halves, down to single days. One bad day then cannot stop the whole download."""
    try:
        return client.post(path, {"startDate": iso(start), "endDate": iso(end)}).get("items") or []
    except RuntimeError as e:
        if end - start <= pd.Timedelta(hours=23):
            print(f"  [skip] {start:%Y-%m-%d} could not be downloaded: {e}")
            return []
        mid = (start + (end - start) / 2).floor("D")
        if mid <= start:
            mid = start + pd.Timedelta(days=1)
        print(f"  [split] {start:%Y-%m-%d} .. {end:%Y-%m-%d} at {mid:%Y-%m-%d}")
        return (fetch_range(client, path, start, mid - pd.Timedelta(hours=1))
                + fetch_range(client, path, mid, end))


def to_local(dates: pd.Series) -> pd.Series:
    """ISO strings with +03:00 -> naive local time (Türkiye: fixed UTC+03:00 since 2016)."""
    return pd.to_datetime(dates, utc=True).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)


def clip_to_month(df: pd.DataFrame, m_start: pd.Timestamp, m_end: pd.Timestamp) -> pd.DataFrame:
    """Some endpoints return more than asked for. load-estimation-plan, for example, also
    returns the first 23 hours of the next month. Keep only the requested hours, once."""
    if df.empty:
        return df
    t = to_local(df["date"])
    df = df[(t >= m_start) & (t <= m_end)].copy()
    return df.drop_duplicates(subset="date", keep="first")


def fetch_series(client: EpiasClient, name: str) -> pd.DataFrame:
    """Request one month at a time and cache every month as its own CSV. If the script
    stops, running it again skips the months that are already on disk."""
    path, value_field = ENDPOINTS[name]
    cache_dir = RAW_DIR / "epias_cache" / name
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for m_start in pd.date_range(START_DATE, END_DATE, freq="MS"):
        m_end = m_start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
        cache = cache_dir / f"{m_start:%Y-%m}.csv"
        expected = int((m_end - m_start) / pd.Timedelta(hours=1)) + 1

        if cache.exists():
            df = pd.read_csv(cache)
            source = "cached"
        else:
            items = fetch_range(client, path, m_start, m_end)
            raw = pd.DataFrame(items, columns=["date", "time", value_field])
            df = clip_to_month(raw, m_start, m_end)[["date", value_field]]
            if len(raw) != len(df):
                source = f"{len(raw)} returned, {len(raw) - len(df)} outside month or duplicated, removed"
            else:
                source = "downloaded"
            if len(df) == expected:
                df.to_csv(cache, index=False)  # cache only complete months
            time.sleep(1.0)  # be polite to a free public service
        print(f"{name} {m_start:%Y-%m}: {len(df)} rows ({source})")

        if len(df) != expected:
            print(f"[warn] {name} {m_start:%Y-%m}: got {len(df)} rows, expected {expected}")
        if not df.empty:
            frames.append(df[["date", value_field]])

    out = pd.concat(frames, ignore_index=True)
    out["datetime"] = to_local(out["date"])
    out = out.rename(columns={value_field: name})[["datetime", name]]
    out = out.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    return out


def main() -> None:
    user, pw = os.environ.get("EPIAS_USERNAME"), os.environ.get("EPIAS_PASSWORD")
    if not user or not pw:
        raise SystemExit("EPIAS_USERNAME / EPIAS_PASSWORD not found. Create ceng463/.env from .env.example.")
    client = EpiasClient(user, pw)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ENDPOINTS:
        df = fetch_series(client, name)
        df.to_csv(RAW_DIR / f"epias_{name}.csv", index=False)
        print(f"saved {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
