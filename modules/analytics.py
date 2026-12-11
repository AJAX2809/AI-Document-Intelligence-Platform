"""
modules/analytics.py
-----------------------
SQLite-backed usage logging + a dashboard data layer (Plotly charts are built
in app.py from the DataFrames this module returns, keeping chart *styling*
in the UI layer and data access here).

WHY sqlite3 (stdlib) instead of a heavier DB: this is a single-user local/
Streamlit-Cloud-instance app with modest logging volume — sqlite needs zero
setup, ships with Python, and is trivially portable as a single file
(data/usage_log.db), which matters for a student deploying this from scratch.
"""

import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st

from config import USAGE_DB_PATH


@st.cache_resource(show_spinner=False)
def _get_conn():
    # WHY cache_resource here: without it, every log_action() call and every
    # dashboard metric fetch reopened the sqlite file from disk and re-ran
    # CREATE TABLE IF NOT EXISTS. Caching the connection means the table
    # check happens once per server process, not once per click.
    conn = sqlite3.connect(USAGE_DB_PATH, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS usage_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action_type TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            doc_id TEXT
        )
        """
    )
    conn.commit()
    return conn


def log_action(action_type: str, doc_id: str | None = None) -> None:
    """
    Call this from app.py after any user action worth tracking, e.g.:
    "document_upload", "question_asked", "summary_generated",
    "quiz_generated", "flashcards_generated", "presentation_generated",
    "translation_used", "export_used".
    """
    conn = _get_conn()
    conn.execute(
        "INSERT INTO usage_log (action_type, timestamp, doc_id) VALUES (?, ?, ?)",
        (action_type, datetime.utcnow().isoformat(), doc_id),
    )
    conn.commit()


def get_summary_metrics() -> dict:
    """Returns counts used for the st.metric cards on the dashboard."""
    conn = _get_conn()
    df = pd.read_sql_query("SELECT * FROM usage_log", conn)

    return {
        "documents_uploaded": int((df["action_type"] == "document_upload").sum()),
        "questions_asked": int((df["action_type"] == "question_asked").sum()),
        "summaries_generated": int((df["action_type"] == "summary_generated").sum()),
        "quizzes_generated": int((df["action_type"] == "quiz_generated").sum()),
        "total_actions": int(len(df)),
    }


def get_activity_over_time() -> pd.DataFrame:
    """Daily action counts, for a time-series Plotly chart."""
    conn = _get_conn()
    df = pd.read_sql_query("SELECT * FROM usage_log", conn)

    if df.empty:
        return pd.DataFrame(columns=["date", "count"])

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    grouped = df.groupby("date").size().reset_index(name="count")
    return grouped


def get_feature_usage() -> pd.DataFrame:
    """Action-type counts, for a 'most-used feature' bar chart."""
    conn = _get_conn()
    df = pd.read_sql_query("SELECT * FROM usage_log", conn)

    if df.empty:
        return pd.DataFrame(columns=["action_type", "count"])

    grouped = df.groupby("action_type").size().reset_index(name="count")
    return grouped.sort_values("count", ascending=False)