from datetime import date, datetime, time
from typing import List, Optional, Dict, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict, conint, confloat


# -----------------------------
# Task related models
# -----------------------------
TaskType = Literal[
    "deep_work",
    "learning",
    "review",
    "light_work",
    "admin",
    "exercise",
]


class Task(BaseModel):
    """Represents an atomic unit of work returned by the planning agent.

    A Task has an estimated duration, difficulty rating, and a type.  It also
    carries free‐form tags that can be used by the evaluator or UI for
    grouping and filtering.  Tasks are immutable once created to avoid
    accidental mutation by callers.
    """

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    title: str = Field(..., min_length=3)
    description: Optional[str] = None

    estimated_minutes: conint(gt=0, le=240)  # cap tasks at 4 hours for sanity
    difficulty: conint(ge=1, le=5)
    type: TaskType
    tags: List[str] = Field(default_factory=list)


class DayPlan(BaseModel):
    """A collection of tasks assigned to a specific date.

    The planning agent produces a list of DayPlans, one per day in the
    requested range.  The `total_minutes` computed property is handy for
    evaluators and schedulers to reason about daily load.
    """

    date: date
    tasks: List[Task]

    @property
    def total_minutes(self) -> int:
        return sum(t.estimated_minutes for t in self.tasks)


class Plan(BaseModel):
    """Represents the structured output of the planning agent.

    A Plan contains a unique identifier, the raw goal text, the planning
    granularity (daily or weekly) and a sequence of day plans spanning the
    requested date range.  Plans are versioned by their `created_at` timestamp
    but are otherwise immutable once saved in the storage layer.
    """

    plan_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=datetime.now)
    goal_text: str
    range: Literal["daily", "weekly"]
    days: List[DayPlan]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "goal_text": "Learn data structures",
                "range": "weekly",
                "days": [],
            }
        }
    )


# -----------------------------
# User profile and feedback models
# -----------------------------


class FocusWindow(BaseModel):
    """Represents a contiguous block of time during which a user prefers to
    schedule cognitively demanding tasks.
    """

    start: time
    end: time


class UserProfile(BaseModel):
    """A lightweight profile capturing learned scheduling preferences.

    The evaluator agent updates these values over time based on user
    performance and feedback.  The defaults are sensible for a typical day
    worker but can be tuned to individual habits.
    """

    user_id: UUID
    preferred_focus_windows: List[FocusWindow] = Field(default_factory=list)
    preferred_session_minutes: conint(ge=15, le=120) = 45
    daily_load_multiplier: confloat(ge=0.5, le=1.2) = 1.0
    deep_work_latest_start: time = time(18, 0)
    min_buffer_minutes: conint(ge=0, le=60) = 10
    last_updated: datetime = Field(default_factory=datetime.now)


class FeedbackEvent(BaseModel):
    """Represents a user's feedback for a specific task on a specific date."""

    task_id: UUID
    date: date
    status: Literal["completed", "missed", "rescheduled", "deleted"]
    reason: Optional[str] = None


# -----------------------------
# Evaluator report models
# -----------------------------


class EvaluationIssue(BaseModel):
    severity: Literal["low", "medium", "high"]
    type: Literal["plan", "schedule", "profile"]
    message: str
    related_task_ids: List[UUID] = Field(default_factory=list)


class EvaluationAdjustments(BaseModel):
    daily_load_multiplier: Optional[confloat(ge=0.5, le=1.2)] = None
    deep_work_latest_start: Optional[time] = None
    min_buffer_minutes: Optional[conint(ge=0, le=60)] = None
    notes: Optional[str] = None


class EvaluationReport(BaseModel):
    evaluated_at: datetime = Field(default_factory=datetime.now)
    plan_score: Optional[conint(ge=0, le=100)] = None
    schedule_score: Optional[conint(ge=0, le=100)] = None
    system_health: conint(ge=0, le=100)
    issues: List[EvaluationIssue] = Field(default_factory=list)
    adjustments: Optional[EvaluationAdjustments] = None


# -----------------------------
# Schedule result models
# -----------------------------


class ScheduledEvent(BaseModel):
    task_id: UUID
    calendar_event_id: str
    start: datetime
    end: datetime


class ScheduleResult(BaseModel):
    plan_id: UUID
    scheduled_events: List[ScheduledEvent]
    unscheduled_tasks: Dict[UUID, str] = Field(default_factory=dict)


# -----------------------------
# API request models
# -----------------------------


class GoalRequest(BaseModel):
    """Request payload for creating a new plan.

    It includes optional scheduling constraints such as start date, number of
    days in the range and maximum minutes per day.  The planning agent uses
    these values to generate an appropriately sized task pool and allocate
    tasks across the date range.
    """

    goal_text: str = Field(..., min_length=5)
    range: Literal["daily", "weekly"] = "weekly"
    start_date: Optional[date] = None
    days: conint(ge=1, le=14) = 7
    max_minutes_per_day: Optional[conint(ge=15, le=480)] = None


class ScheduleRequest(BaseModel):
    """Request payload for scheduling an existing plan."""

    plan_id: UUID


class FeedbackRequest(BaseModel):
    """Request payload for submitting one or more feedback events."""

    events: List[FeedbackEvent]

PreferredWindow = Literal["morning", "afternoon", "evening", "any"]

class TaskSchedulingHint(BaseModel):
    task_id: UUID
    priority: int = Field(..., ge=1, le=100)  # lower = higher priority
    preferred_window: PreferredWindow = "any"

class SchedulingPolicy(BaseModel):
    strategy: Literal["first_fit_with_priorities"] = "first_fit_with_priorities"
    if_no_slot: Literal["move_to_next_day", "skip_task"] = "move_to_next_day"
    hints: List[TaskSchedulingHint]
    notes: Optional[str] = None

class ImprovePlanRequest(BaseModel):
    plan_id: UUID
    target_plan_score: conint(ge=0, le=100) = 85
    max_attempts: conint(ge=1, le=5) = 3
