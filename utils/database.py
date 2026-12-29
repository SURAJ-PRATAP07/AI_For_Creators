"""SQLite persistence layer for campaign briefs, plans, runs, and co-pilot chat history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.config import DEFAULT_DB_PATH


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS campaign_runs (
                run_id TEXT PRIMARY KEY,
                brief_json TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                trends_json TEXT NOT NULL,
                scored_creators_json TEXT NOT NULL,
                parent_run_id TEXT,
                change_note TEXT,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS copilot_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                action_json TEXT,
                created_at_utc TEXT NOT NULL
            );
            """
        )


def save_campaign_run(
    run_id: str,
    brief_dict: dict[str, Any],
    plan_dict: dict[str, Any],
    trends_dict: dict[str, Any],
    scored_creators_list: list[dict[str, Any]],
    parent_run_id: str | None = None,
    change_note: str = "Initial campaign plan",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Persist a complete campaign planning run snapshot."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO campaign_runs
            (run_id, brief_json, plan_json, trends_json, scored_creators_json, parent_run_id, change_note, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                json.dumps(brief_dict),
                json.dumps(plan_dict),
                json.dumps(trends_dict),
                json.dumps(scored_creators_list),
                parent_run_id,
                change_note,
                created_at,
            ),
        )


def load_latest_run(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Load the most recently saved campaign run, or None if database is empty."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM campaign_runs ORDER BY created_at_utc DESC LIMIT 1"
        ).fetchone()
    if not row:
        return None
    return {
        "run_id": row["run_id"],
        "brief": json.loads(row["brief_json"]),
        "plan": json.loads(row["plan_json"]),
        "trends": json.loads(row["trends_json"]),
        "scored_creators": json.loads(row["scored_creators_json"]),
        "parent_run_id": row["parent_run_id"],
        "change_note": row["change_note"],
        "created_at_utc": row["created_at_utc"],
    }


def list_recent_runs(limit: int = 10, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return lightweight summary list of recent campaign runs."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT run_id, brief_json, plan_json, change_note, created_at_utc "
            "FROM campaign_runs ORDER BY created_at_utc DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        plan = json.loads(row["plan_json"])
        brief = json.loads(row["brief_json"])
        out.append(
            {
                "run_id": row["run_id"],
                "product": brief.get("product", "Campaign"),
                "budget_inr": plan.get("budget_inr", 0),
                "total_spend_inr": plan.get("total_spend_inr", 0),
                "objective": plan.get("objective", "engagement"),
                "change_note": row["change_note"],
                "created_at_utc": row["created_at_utc"],
            }
        )
    return out


def save_copilot_message(
    run_id: str,
    role: str,
    content: str,
    action_dict: dict[str, Any] | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO copilot_messages (run_id, role, content, action_json, created_at_utc) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                run_id,
                role,
                content,
                json.dumps(action_dict) if action_dict else None,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def load_copilot_history(run_id: str, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT role, content, action_json, created_at_utc FROM copilot_messages "
            "WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "action": json.loads(r["action_json"]) if r["action_json"] else None,
            "created_at_utc": r["created_at_utc"],
        }
        for r in rows
    ]
