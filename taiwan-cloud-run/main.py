"""Taiwan Cloud Run worker. Cloud Scheduler refreshes the forecast in Firestore."""
import hmac
import json
import os
from datetime import timedelta
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zlib import error as GzipError

from concurrent.futures import ThreadPoolExecutor
from flask import Flask, Response, request
from google.api_core.exceptions import AlreadyExists, PreconditionFailed
from google.cloud import firestore

import forecast_core as fc
from freeway import minute_rows

app = Flask(__name__)
MODEL, CONFIG, STATS, _ = fc.load_bundle(Path(__file__).with_name("model_bundle.json"))
DETECTORS = frozenset(STATS)
WINDOW_MINUTES = 75


def refresh_data(now, old_minutes, load_minute=minute_rows):
    times = [now - timedelta(minutes=offset) for offset in range(2, WINDOW_MINUTES + 2)]

    def fetch(minute):
        key = minute.isoformat(timespec="minutes")
        if key in old_minutes:
            return key, old_minutes[key]
        try:
            return key, load_minute(minute, DETECTORS)
        except (OSError, ValueError, ParseError, GzipError):
            return key, []

    with ThreadPoolExecutor(max_workers=10) as pool:
        minutes = {key: rows for key, rows in pool.map(fetch, times) if rows}
    rows = [row for minute_rows in minutes.values() for row in minute_rows]
    result = fc.predict_all(MODEL, CONFIG, STATS, sorted(DETECTORS), now, rows)
    result["source"] = "高公局 VD"
    return minutes, result


def authorized():
    token = os.environ["FORECAST_TOKEN"]
    return bool(token) and hmac.compare_digest(
        request.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
    )


def state_document():
    return firestore.Client().collection("traffic_forecast").document("latest")


@app.post("/refresh")
def refresh():
    if not authorized():
        return "", 401
    doc = state_document()
    snapshot = doc.get(field_paths=["minutes"])
    old_minutes = json.loads(snapshot.get("minutes")) if snapshot.exists else {}
    minutes, result = refresh_data(fc.taipei_now(), old_minutes)
    if not any(v["preds"] for v in result["vds"]):
        return {"error": "高公局有效資料不足", "minutes": len(minutes)}, 503
    data = {
        "minutes": json.dumps(minutes, ensure_ascii=False, separators=(",", ":")).encode(),
        "forecast": json.dumps(result, ensure_ascii=False).encode(),
    }
    try:
        if snapshot.exists:
            option = firestore.Client.write_option(last_update_time=snapshot.update_time)
            doc.update(data, option=option)
        else:
            doc.create(data)
    except (AlreadyExists, PreconditionFailed):
        return "", 409
    return {"data_until": result["data_until"], "minutes": result["minutes"]}


@app.get("/api/forecast")
def forecast():
    if not authorized():
        return "", 401
    snapshot = state_document().get(field_paths=["forecast"])
    if not snapshot.exists:
        return {"error": "正在等待第一次雲端預報"}, 503
    return Response(snapshot.get("forecast"), mimetype="application/json")
