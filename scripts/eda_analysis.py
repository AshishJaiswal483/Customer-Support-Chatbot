"""Exploratory Data Analysis (EDA) script for dataset.csv with 4+ matplotlib/seaborn visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "dataset.csv"
CLEANED_PATH = ROOT_DIR / "data" / "dataset_cleaned.csv"
FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_eda() -> dict:
    df = pd.read_csv(DATA_PATH)
    df_clean = df.dropna().copy()
    df_clean["turn_id"] = df_clean["turn_id"].astype(int)
    df_clean["escalated"] = df_clean["escalated"].astype(int)
    df_clean["satisfaction_score"] = df_clean["satisfaction_score"].astype(int)
    df_clean["response_time_ms"] = df_clean["response_time_ms"].astype(int)
    df_clean.to_csv(CLEANED_PATH, index=False)

    sns.set_theme(style="darkgrid")

    # 1. Intent Distribution & Escalation Count
    plt.figure(figsize=(10, 5))
    order = df_clean["intent"].value_counts().index
    sns.countplot(data=df_clean, y="intent", hue="escalated", order=order, palette="Set2")
    plt.title("Customer Support Intent Distribution & Escalation Split (n=500)")
    plt.xlabel("Turn Count")
    plt.ylabel("Intent")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "py_intent_distribution.png", dpi=150)
    plt.close()

    # 2. Confidence Score vs Escalation Boxplot
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df_clean, x="intent", y="confidence_score", hue="escalated", palette="coolwarm")
    plt.title("Confidence Score Distribution by Intent and Escalation Status")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "py_confidence_by_intent.png", dpi=150)
    plt.close()

    # 3. Response Time Histogram with Median & P95 Markers
    plt.figure(figsize=(9, 5))
    sns.histplot(df_clean["response_time_ms"], bins=20, kde=True, color="#38bdf8")
    plt.axvline(df_clean["response_time_ms"].median(), color="orange", linestyle="--", label="Median")
    plt.axvline(df_clean["response_time_ms"].quantile(0.95), color="red", linestyle=":", label="P95")
    plt.title("Chatbot Response Time (ms) Distribution")
    plt.xlabel("Response Time (ms)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "py_response_time_hist.png", dpi=150)
    plt.close()

    # 4. Satisfaction Score & Correlation Heatmap
    plt.figure(figsize=(7, 5))
    corr = df_clean[["turn_id", "confidence_score", "escalated", "satisfaction_score", "response_time_ms"]].corr()
    sns.heatmap(corr, annot=True, cmap="vlag", fmt=".3f", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "py_correlation_heatmap.png", dpi=150)
    plt.close()

    summary = {
        "rows": int(len(df_clean)),
        "unique_sessions": int(df_clean["session_id"].nunique()),
        "escalation_rate_pct": round(float(df_clean["escalated"].mean() * 100), 2),
        "mean_confidence": round(float(df_clean["confidence_score"].mean()), 4),
        "mean_satisfaction": round(float(df_clean["satisfaction_score"].mean()), 4),
        "mean_response_time_ms": round(float(df_clean["response_time_ms"].mean()), 2),
    }
    (ROOT_DIR / "reports" / "py_eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_eda(), indent=2))
