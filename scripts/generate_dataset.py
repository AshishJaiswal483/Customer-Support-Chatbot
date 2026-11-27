"""Generate 4,500 additional synthetic support rows (total 5,000) across 10 product categories."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT_DIR / "data" / "dataset_cleaned.csv"
OUT_AUG_PATH = ROOT_DIR / "data" / "dataset_augmented_5000.csv"
OUT_RICH_PATH = ROOT_DIR / "data" / "dataset_rich_5000.csv"

CATEGORIES = [
    "Smartphones & Tablets",
    "Laptops & Workstations",
    "Audio & Headphones",
    "Smart Home & IoT",
    "Wearables & Fitness",
    "Gaming Consoles",
    "Cloud & SaaS Subscriptions",
    "Home Appliances",
    "Networking & Routers",
    "Accessories & Peripherals",
]

INTENTS = ["technical", "billing", "product_info", "shipping", "returns", "complaint", "account"]
INTENT_WEIGHTS = [0.21, 0.19, 0.18, 0.16, 0.14, 0.12, 0.10]


def generate(seed: int = 2026073, add_rows: int = 4500) -> None:
    rng = random.Random(seed)
    base_df = pd.read_csv(RAW_PATH)
    rows = base_df.to_dict(orient="records")
    ts = datetime(2026, 1, 1, 9, 0, 0)

    rich_rows = []
    for r in rows:
        ts += timedelta(seconds=rng.randint(12, 59))
        is_anomaly = int(r["response_time_ms"] > 4750 or (r["confidence_score"] < 0.63 and r["escalated"] == 1))
        rich_rows.append(
            {
                **r,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "product_category": rng.choice(CATEGORIES),
                "is_anomaly": is_anomaly,
            }
        )

    for i in range(add_rows):
        session_id = f"S{1001 + (i % 3000):04d}"
        turn_id = rng.randint(1, 10)
        intent = rng.choices(INTENTS, weights=INTENT_WEIGHTS, k=1)[0]
        category = rng.choice(CATEGORIES)
        is_anomaly = int(rng.random() < 0.035)

        confidence = round(rng.uniform(0.60, 0.998), 3)
        response_ms = rng.randint(220, 4850)
        if is_anomaly:
            if rng.random() < 0.5:
                confidence = round(rng.uniform(0.42, 0.59), 3)
            else:
                response_ms = rng.randint(4800, 6500)

        esc_prob = 0.03 + (0.12 if confidence < 0.68 else 0.0) + (0.10 if intent == "complaint" else 0.0) + (0.25 if is_anomaly else 0.0)
        escalated = int(rng.random() < esc_prob)
        sat = max(1, min(5, round(3.2 + (confidence - 0.75) * 3.0 - (0.8 if escalated else 0.0) + rng.uniform(-1.2, 1.2))))

        ts += timedelta(seconds=rng.randint(10, 55))
        rec = {
            "session_id": session_id,
            "turn_id": turn_id,
            "intent": intent,
            "confidence_score": confidence,
            "escalated": escalated,
            "satisfaction_score": sat,
            "response_time_ms": response_ms,
        }
        rows.append(rec)
        rich_rows.append(
            {
                **rec,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "product_category": category,
                "is_anomaly": is_anomaly,
            }
        )

    pd.DataFrame(rows).to_csv(OUT_AUG_PATH, index=False)
    pd.DataFrame(rich_rows).to_csv(OUT_RICH_PATH, index=False)
    print(f"Saved {len(rows)} rows to {OUT_AUG_PATH}")


if __name__ == "__main__":
    generate()
