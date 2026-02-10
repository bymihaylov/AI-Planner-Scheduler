from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from uuid import UUID, uuid4

from models.schemas import FeedbackEvent, Plan, ScheduleResult, UserProfile


@dataclass
class Storage:
    db_path: str = "planner.db"

    def __post_init__(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS plans (
                    plan_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    json TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schedules (
                    plan_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    json TEXT NOT NULL,
                    FOREIGN KEY(plan_id) REFERENCES plans(plan_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    json TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS profiles (
                    user_id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    json TEXT NOT NULL
                )
            """)
            conn.commit()

    # -----------------
    # Profiles
    # -----------------

    def get_or_create_profile(self, user_id: Optional[UUID] = None) -> UserProfile:
        uid = user_id or uuid4()

        with self._conn() as conn:
            row = conn.execute(
                "SELECT json FROM profiles WHERE user_id = ?",
                (str(uid),),
            ).fetchone()

            if row:
                return UserProfile.model_validate_json(row["json"])

        # Create default profile
        profile = UserProfile(user_id=uid)
        self.save_profile(profile)
        return profile

    def save_profile(self, profile: UserProfile) -> None:
        payload = profile.model_dump_json()
        now = datetime.utcnow().isoformat()

        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO profiles(user_id, updated_at, json)
                VALUES(?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    json=excluded.json
                """,
                (str(profile.user_id), now, payload),
            )
            conn.commit()

    # -----------------
    # Plans
    # -----------------

    def save_plan(self, plan: Plan) -> None:
        payload = plan.model_dump_json()
        goal = plan.goal_text
        created_at = plan.created_at.isoformat()

        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO plans(plan_id, created_at, goal, json)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    goal=excluded.goal,
                    json=excluded.json
                """,
                (str(plan.plan_id), created_at,goal, payload),
            )
            conn.commit()

    def get_plan(self, plan_id: UUID) -> Optional[Plan]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT json FROM plans WHERE plan_id = ?",
                (str(plan_id),),
            ).fetchone()

            if not row:
                return None
            return Plan.model_validate_json(row["json"])

    # -----------------
    # Schedules
    # -----------------

    def save_schedule(self, schedule: ScheduleResult) -> None:
        payload = schedule.model_dump_json()
        now = datetime.utcnow().isoformat()

        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO schedules(plan_id, created_at, json)
                VALUES(?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    json=excluded.json
                """,
                (str(schedule.plan_id), now, payload),
            )
            conn.commit()

    def get_schedule(self, plan_id: UUID) -> Optional[ScheduleResult]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT json FROM schedules WHERE plan_id = ?",
                (str(plan_id),),
            ).fetchone()

            if not row:
                return None
            return ScheduleResult.model_validate_json(row["json"])

    # -----------------
    # Feedback
    # -----------------

    def add_feedback(self, event: FeedbackEvent) -> None:
        payload = event.model_dump_json()
        now = datetime.utcnow().isoformat()
        event_id = str(uuid4())

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO feedback(id, created_at, json) VALUES(?, ?, ?)",
                (event_id, now, payload),
            )
            conn.commit()

    def list_feedback(self, limit: int = 200) -> List[FeedbackEvent]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT json FROM feedback ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [FeedbackEvent.model_validate_json(r["json"]) for r in rows]


storage = Storage(db_path="planner.db")
