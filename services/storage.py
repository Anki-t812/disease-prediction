"""SQLite persistence for user accounts, assessment history, timelines, and chat logs."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import hmac
import json
import secrets
import sqlite3

from config import DB_PATH


_INITIALIZED_DBS: set[str] = set()


def _connect(db_path=DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return closing(conn)


def init_db(db_path=DB_PATH):
    """Create tables if they do not already exist (cached per db_path)."""
    key = str(db_path.resolve()) if hasattr(db_path, "resolve") else str(db_path)
    if key in _INITIALIZED_DBS and hasattr(db_path, "exists") and db_path.exists():
        return
    with _connect(db_path) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source_mode TEXT NOT NULL,
                symptoms_json TEXT NOT NULL,
                denied_json TEXT NOT NULL,
                context_json TEXT NOT NULL,
                top_disease TEXT NOT NULL,
                confidence_pct REAL NOT NULL,
                results_json TEXT NOT NULL,
                uncertainty_json TEXT NOT NULL,
                xai_json TEXT NOT NULL,
                recommendations_json TEXT NOT NULL,
                is_emergency INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                language TEXT NOT NULL,
                confirmed_json TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                top_disease TEXT NOT NULL DEFAULT ''
            );
            """
        )
    _INITIALIZED_DBS.add(key)


def _hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
    except ValueError:
        return False
    candidate = _hash_password(password, salt=salt).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected)


def register_user(username: str, password: str, display_name: str = "", db_path=DB_PATH):
    """Create a user account with salted PBKDF2 password hashing."""
    init_db(db_path)
    uname = username.strip().lower()
    if len(uname) < 3 or len(password) < 6:
        raise ValueError("Username must be at least 3 characters and password at least 6 characters.")
    now = datetime.now(timezone.utc).isoformat()
    pw_hash = _hash_password(password)
    try:
        with _connect(db_path) as conn, conn:
            conn.execute(
                "INSERT INTO users (username, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (uname, display_name.strip() or uname, pw_hash, now),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("Username already exists.") from exc
    return {"username": uname, "display_name": display_name.strip() or uname}


def authenticate_user(username: str, password: str, db_path=DB_PATH):
    """Verify credentials and return user dict or None."""
    init_db(db_path)
    uname = username.strip().lower()
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
    if row and _verify_password(password, row["password_hash"]):
        return {"username": row["username"], "display_name": row["display_name"]}
    return None


def save_assessment(
    user_id: str,
    prediction: dict,
    recommendations: dict | None = None,
    safety: dict | None = None,
    source_mode: str = "form",
    db_path=DB_PATH,
) -> int:
    """Persist a symptom assessment and return its record ID."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn, conn:
        cur = conn.execute(
            """
            INSERT INTO assessments (
                user_id, created_at, source_mode, symptoms_json, denied_json,
                context_json, top_disease, confidence_pct, results_json,
                uncertainty_json, xai_json, recommendations_json, is_emergency
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                now,
                source_mode,
                json.dumps(prediction.get("used", [])),
                json.dumps(prediction.get("denied", [])),
                json.dumps(prediction.get("context", {})),
                prediction.get("disease", ""),
                float(prediction.get("confidence", 0.0)),
                json.dumps(prediction.get("results", [])),
                json.dumps(prediction.get("uncertainty", {})),
                json.dumps(prediction.get("explanation", {})),
                json.dumps(recommendations or {}),
                1 if (safety and safety.get("is_emergency")) else 0,
            ),
        )
        return int(cur.lastrowid)


def _decode_assessment(row) -> dict:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "source_mode": row["source_mode"],
        "symptoms": json.loads(row["symptoms_json"]),
        "denied": json.loads(row["denied_json"]),
        "context": json.loads(row["context_json"]),
        "top_disease": row["top_disease"],
        "confidence_pct": row["confidence_pct"],
        "results": json.loads(row["results_json"]),
        "uncertainty": json.loads(row["uncertainty_json"]),
        "xai": json.loads(row["xai_json"]),
        "recommendations": json.loads(row["recommendations_json"]),
        "is_emergency": bool(row["is_emergency"]),
    }


def list_assessments(user_id: str | None = None, limit: int = 50, db_path=DB_PATH) -> list[dict]:
    """Return saved assessments ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if user_id:
            rows = conn.execute(
                "SELECT * FROM assessments WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM assessments ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_decode_assessment(r) for r in rows]


def compare_assessments(
    id_earlier: int,
    id_later: int,
    user_id: str | None = None,
    db_path=DB_PATH,
) -> dict | None:
    """Compare two saved assessments to surface symptom and prediction changes."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if user_id:
            r1 = conn.execute(
                "SELECT * FROM assessments WHERE id = ? AND user_id = ?",
                (id_earlier, user_id),
            ).fetchone()
            r2 = conn.execute(
                "SELECT * FROM assessments WHERE id = ? AND user_id = ?",
                (id_later, user_id),
            ).fetchone()
        else:
            r1 = conn.execute("SELECT * FROM assessments WHERE id = ?", (id_earlier,)).fetchone()
            r2 = conn.execute("SELECT * FROM assessments WHERE id = ?", (id_later,)).fetchone()
    if not r1 or not r2:
        return None
    a1, a2 = _decode_assessment(r1), _decode_assessment(r2)
    s1, s2 = set(a1["symptoms"]), set(a2["symptoms"])
    return {
        "earlier": a1,
        "later": a2,
        "added_symptoms": sorted(s2 - s1),
        "resolved_symptoms": sorted(s1 - s2),
        "persisting_symptoms": sorted(s1 & s2),
        "disease_changed": a1["top_disease"] != a2["top_disease"],
        "confidence_delta": round(a2["confidence_pct"] - a1["confidence_pct"], 1),
    }


def save_chat_session(user_id: str, state, db_path=DB_PATH):
    """Upsert a chatbot conversation transcript."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    top_d = (state.latest_prediction or {}).get("disease", "")
    with _connect(db_path) as conn, conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (
                session_id, user_id, updated_at, language, confirmed_json, messages_json, top_disease
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                language = excluded.language,
                confirmed_json = excluded.confirmed_json,
                messages_json = excluded.messages_json,
                top_disease = excluded.top_disease
            """,
            (
                state.session_id,
                user_id,
                now,
                state.language,
                json.dumps(state.confirmed_symptoms),
                json.dumps(state.messages, ensure_ascii=False),
                top_d,
            ),
        )


def list_chat_sessions(user_id: str | None = None, limit: int = 20, db_path=DB_PATH) -> list[dict]:
    """Return recent saved chat sessions."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if user_id:
            rows = conn.execute(
                "SELECT * FROM chat_sessions WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM chat_sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [
        {
            "session_id": r["session_id"],
            "user_id": r["user_id"],
            "updated_at": r["updated_at"],
            "language": r["language"],
            "confirmed": json.loads(r["confirmed_json"]),
            "messages": json.loads(r["messages_json"]),
            "top_disease": r["top_disease"],
        }
        for r in rows
    ]


def get_analytics_summary(user_id: str | None = None, db_path=DB_PATH) -> dict:
    """Compute real summary statistics from stored assessments and chat sessions."""
    assessments = list_assessments(user_id=user_id, limit=500, db_path=db_path)
    chats = list_chat_sessions(user_id=user_id, limit=500, db_path=db_path)

    symptom_counts = Counter()
    disease_counts = Counter()
    emergency_count = 0
    for a in assessments:
        symptom_counts.update(a["symptoms"])
        if a["top_disease"]:
            disease_counts[a["top_disease"]] += 1
        if a["is_emergency"]:
            emergency_count += 1

    return {
        "total_assessments": len(assessments),
        "total_chat_sessions": len(chats),
        "emergency_flags": emergency_count,
        "top_symptoms": symptom_counts.most_common(10),
        "top_diseases": disease_counts.most_common(10),
        "recent_assessments": assessments[:10],
    }
