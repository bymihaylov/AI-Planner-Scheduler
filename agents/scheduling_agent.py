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

from datetime import datetime, time, timedelta
from typing import List, Tuple, Optional, Dict
from zoneinfo import ZoneInfo

from models.schemas import Plan, UserProfile, ScheduleResult, ScheduledEvent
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
    buffer_td: timedelta,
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


class SchedulingAgent:
    """Assigns concrete times to the tasks in a plan and creates Google events."""

    def schedule(
        self,
        plan: Plan,
        profile: UserProfile,
        start_hour: int = 9,
        end_hour: int = 18,
        time_zone: str = "Europe/Sofia",
        create_google_events: bool = True,
    ) -> ScheduleResult:
        scheduled_events: List[ScheduledEvent] = []
        unscheduled: Dict = {}

        tz = ZoneInfo(time_zone)

        buffer_td = timedelta(minutes=profile.min_buffer_minutes)

        for day_plan in plan.days:
            if not day_plan.tasks:
                continue

            day_start = datetime.combine(day_plan.date, time(hour=start_hour, minute=0)).replace(tzinfo=tz)
            day_end = datetime.combine(day_plan.date, time(hour=end_hour, minute=0)).replace(tzinfo=tz)

            # Pull existing events and convert to busy intervals
            existing = calendar_service.list_events(
                max_results=50,
                time_min=day_start,
                time_max=day_end,
            )

            busy: List[Tuple[datetime, datetime]] = []
            for e in existing:
                s = e.get("start")
                en = e.get("end")
                if not s or not en:
                    continue

                s_dt = _parse_iso_dt(s)
                e_dt = _parse_iso_dt(en)
                if s_dt and e_dt:
                    busy.append((s_dt, e_dt))

            # Schedule tasks with first-fit
            for task in day_plan.tasks:
                if task.estimated_minutes <= 0:
                    continue

                duration = timedelta(minutes=task.estimated_minutes)
                slot = _find_first_fit(busy, day_start, day_end, duration, buffer_td)

                if slot is None:
                    unscheduled[str(task.id)] = "No available slot in work window"
                    continue

                start, end = slot

                # Mark busy with buffer after end (so next task respects buffer)
                busy.append((start, end + buffer_td))

                # Create Google event
                cal_event_id = f"mock-{task.id}"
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
                    cal_event_id = created.get("id", cal_event_id)

                scheduled_events.append(
                    ScheduledEvent(
                        task_id=task.id,
                        calendar_event_id=cal_event_id,
                        start=start,
                        end=end,
                    )
                )

        return ScheduleResult(plan_id=plan.plan_id, scheduled_events=scheduled_events, unscheduled_tasks=unscheduled)