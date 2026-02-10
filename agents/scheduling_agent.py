"""
Implementation of the SchedulingAgent (Google Calendar enabled).

The SchedulingAgent converts a `Plan` into concrete start/end times for each task.
This version integrates with Google Calendar:

- Fetches existing events for each day (busy intervals)
- Finds the earliest free slot for each task within a work window (default 09:00–18:00)
- Creates a real Google Calendar event for each scheduled task
- Returns a `ScheduleResult` containing real calendar event IDs
"""
from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from typing import List, Tuple, Optional, Dict
from uuid import UUID
from zoneinfo import ZoneInfo

from crewai import LLM, Agent, Crew
from crewai import Task as CrewTask
from pydantic import ValidationError

import config
from models.schemas import Plan, UserProfile, ScheduleResult, ScheduledEvent, SchedulingPolicy, TaskSchedulingHint
from services.calendar_service import calendar_service


def _parse_iso_dt(s: str) -> Optional[datetime]:
    """
    Parse RFC3339/ISO datetime strings from Google Calendar.
    Returns timezone-aware datetime when possible.
    """
    try:
        # Handles '2026-02-10T14:00:00+02:00'
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _merge_intervals(intervals: List[Tuple[datetime, datetime]]) -> List[Tuple[datetime, datetime]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        last_s, last_e = merged[-1]
        if s <= last_e:
            merged[-1] = (last_s, max(last_e, e))
        else:
            merged.append((s, e))
    return merged


def _find_first_fit(
    busy: List[Tuple[datetime, datetime]],
    day_start: datetime,
    day_end: datetime,
    duration: timedelta,
) -> Optional[Tuple[datetime, datetime]]:
    """
    Find earliest (start,end) within [day_start, day_end] not overlapping busy.
    Adds buffer after the task via caller cursor increments.
    """
    candidate = day_start
    busy = _merge_intervals(busy)

    for b_start, b_end in busy:
        # If candidate slot fits before the next busy block
        if candidate + duration <= b_start:
            return candidate, candidate + duration

        # Otherwise move candidate after this busy block if overlapping/inside it
        if candidate < b_end:
            candidate = b_end

        # Early exit if no time left
        if candidate + duration > day_end:
            return None

    # If after last busy interval
    if candidate + duration <= day_end:
        return candidate, candidate + duration

    return None

def _window_bounds(day_date, tz: ZoneInfo, which: str, work_start: int, work_end: int) -> Tuple[datetime, datetime]:
    day_start = datetime.combine(day_date, time(work_start, 0)).replace(tzinfo=tz)
    day_end = datetime.combine(day_date, time(work_end, 0)).replace(tzinfo=tz)
    if which == "morning":
        return day_start, min(day_end, datetime.combine(day_date, time(12, 0)).replace(tzinfo=tz))
    if which == "afternoon":
        return (max(day_start, datetime.combine(day_date, time(12, 0)).replace(tzinfo=tz)),
                min(day_end,datetime.combine(day_date,time(17, 0)).replace(tzinfo=tz)))
    if which == "evening":
        return max(day_start, datetime.combine(day_date, time(17, 0)).replace(tzinfo=tz)), day_end
    return day_start, day_end

"""
SchedulingAgent

LLM role:
- decides task ordering per day
- assigns preferred window per task (morning/afternoon/evening/any)
- chooses fallback rule if a task doesn't fit

Program role:
- reads busy intervals from Google Calendar
- finds free slots deterministically
- creates Google Calendar events and stores real event IDs
"""
class SchedulingAgent:
    def __init__(
        self,
        model: str = config.model,
        base_url: str = config.base_ollama_url,
        temperature: float = config.temperature,
        max_retries: int = config.max_llm_retries,
    ) -> None:
        self.llm = LLM(model=model, base_url=base_url, temperature=temperature)
        self.max_retries = max_retries

        self._scheduler_brain = Agent(
            role="Scheduling Strategist",
            goal="Create an ordering and preferred time windows for tasks to make a realistic schedule.",
            backstory="You are a meticulous calendar planner. You output strict JSON only.",
            llm=self.llm,
            verbose=False,
        )

    def _policy_prompt(self, plan: Plan, profile: UserProfile) -> str:
        # send tasks per day + preferences
        days_payload = []
        for d in plan.days:
            tasks_payload = []
            for t in d.tasks:
                tasks_payload.append({
                    "task_id": str(t.id),
                    "title": t.title,
                    "minutes": t.estimated_minutes,
                    "type": t.type,
                    "difficulty": t.difficulty
                })
            days_payload.append({"date": str(d.date), "tasks": tasks_payload})

        payload = {
            "plan_id": str(plan.plan_id),
            "days": days_payload,
            "profile": {
                "preferred_session_minutes": profile.preferred_session_minutes,
                "deep_work_latest_start": profile.deep_work_latest_start.isoformat(),
                "min_buffer_minutes": profile.min_buffer_minutes,
            },
            "rule": "Return STRICT JSON only. No markdown. No extra keys.",
        }

        return f"""
You must output ONLY valid JSON.

Given this plan/tasks and user preferences, produce a scheduling policy:
- Assign each task a priority (1=highest)
- Assign a preferred_window for each task: "morning"|"afternoon"|"evening"|"any"
- Choose if_no_slot: "move_to_next_day" or "skip_task"

IMPORTANT:
- Include every task_id exactly once in hints.
- Output must match exactly:

{{
  "strategy": "first_fit_with_priorities",
  "if_no_slot": "move_to_next_day" | "skip_task",
  "hints": [
    {{"task_id": "uuid", "priority": 1-100, "preferred_window": "morning|afternoon|evening|any"}}
  ],
  "notes": "optional"
}}

INPUT_JSON:
{json.dumps(payload, ensure_ascii=False)}
""".strip()

    def _repair_prompt(self, bad: str, err: str) -> str:
        return f"""
Output ONLY valid JSON matching the required schema. No markdown.

Error:
{err}

Bad output:
{bad}

Return fixed JSON.
""".strip()

    def _get_policy(self, plan: Plan, profile: UserProfile) -> SchedulingPolicy:
        prompt = self._policy_prompt(plan, profile)
        last_out = ""
        last_err: Exception | None = None

        for attempt in range(self.max_retries + 1):
            crew_task = CrewTask(
                description=prompt if attempt == 0 else self._repair_prompt(last_out, str(last_err)),
                expected_output="Valid JSON only.",
                agent=self._scheduler_brain,
            )
            crew = Crew(agents=[self._scheduler_brain], tasks=[crew_task], verbose=False)
            out = str(crew.kickoff()).strip()
            last_out = out

            try:
                parsed = json.loads(out)
                return SchedulingPolicy.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                continue

        # Fallback: preserve original order, all "any"
        hints = []
        p = 1
        for d in plan.days:
            for t in d.tasks:
                hints.append(TaskSchedulingHint(task_id=t.id, priority=p, preferred_window="any"))
                p += 1
        return SchedulingPolicy(hints=hints, notes="Fallback policy used.")

    def schedule(
        self,
        plan: Plan,
        profile: UserProfile,
        work_start_hour: int = 9,
        work_end_hour: int = 18,
        time_zone: str = "Europe/Sofia",
        create_google_events: bool = True,
    ) -> ScheduleResult:
        tz = ZoneInfo(time_zone)
        buffer_td = timedelta(minutes=profile.min_buffer_minutes)

        policy = self._get_policy(plan, profile)
        # quick lookup: task_id -> (priority, window)
        hint_map: Dict[UUID, TaskSchedulingHint] = {h.task_id: h for h in policy.hints}

        scheduled: List[ScheduledEvent] = []
        unscheduled: Dict[UUID, str] = {}

        # Build a day-index for moving tasks to next day if needed
        day_count = len(plan.days)

        for day_idx, day_plan in enumerate(plan.days):
            if not day_plan.tasks:
                continue

            # gather initial busy from google events in work window
            day_start, day_end = _window_bounds(day_plan.date, tz, "any", work_start_hour, work_end_hour)
            existing = calendar_service.list_events(max_results=50, time_min=day_start, time_max=day_end)

            busy: List[Tuple[datetime, datetime]] = []
            for e in existing:
                s = _parse_iso_dt(e.get("start", ""))
                en = _parse_iso_dt(e.get("end", ""))
                if s and en:
                    busy.append((s.astimezone(tz), en.astimezone(tz)))

            def _default_hint(task_id: UUID) -> TaskSchedulingHint:
                return TaskSchedulingHint(task_id=task_id, priority=100, preferred_window="any")

            # order tasks by LLM priority
            tasks_sorted = sorted(
                day_plan.tasks,
                key=lambda t: hint_map.get(t.id, _default_hint(t.id)).priority
            )

            carry_over: List = []

            for task in tasks_sorted:
                hint = hint_map.get(task.id, _default_hint(task.id))
                duration = timedelta(minutes=task.estimated_minutes)

                # Try preferred window first, then fall back to any
                windows_to_try = [hint.preferred_window, "any"] if hint.preferred_window != "any" else ["any"]

                slot = None
                for w in windows_to_try:
                    ws, we = _window_bounds(day_plan.date, tz, w, work_start_hour, work_end_hour)
                    slot = _find_first_fit(busy, ws, we, duration)
                    if slot:
                        break

                if not slot:
                    if policy.if_no_slot == "move_to_next_day" and day_idx + 1 < day_count:
                        carry_over.append(task)
                        continue
                    unscheduled[task.id] = "No available slot"
                    continue

                start, end = slot

                # Block busy with buffer
                busy.append((start, end + buffer_td))

                # Create event
                cal_id = f"mock-{task.id}"
                if create_google_events:
                    created = calendar_service.create_event(
                        summary=f"[AI Planner] {task.title}",
                        start=start,
                        end=end,
                        description=task.description,
                        metadata={
                            "ai_planner": "true",
                            "plan_id": str(plan.plan_id),
                            "task_id": str(task.id),
                        },
                        time_zone=time_zone,
                    )
                    if not created:
                        unscheduled[str(task.id)] = "Failed to create Google Calendar event"
                        continue
                    cal_id = created.get("id", cal_id)

                scheduled.append(ScheduledEvent(task_id=task.id, calendar_event_id=cal_id, start=start, end=end))

            # Move carry-over tasks to next day by appending them (MVP)
            if carry_over and day_idx + 1 < day_count:
                plan.days[day_idx + 1].tasks.extend(carry_over)

        return ScheduleResult(plan_id=plan.plan_id, scheduled_events=scheduled, unscheduled_tasks=unscheduled)
