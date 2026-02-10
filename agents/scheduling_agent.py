"""
Implementation of the SchedulingAgent.

The SchedulingAgent converts a `Plan` into a set of concrete start and end
times for each task.  In this MVP implementation the agent simply
schedules tasks sequentially starting at 9AM local time, inserting a
buffer equal to the user's `min_buffer_minutes` preference between tasks.
It does not consult an external calendar service (Google Calendar) but
generates a `ScheduleResult` structure which could later be used to
integrate with such services.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import List
from uuid import uuid4

from models.schemas import (
    Plan,
    UserProfile,
    ScheduleResult,
    ScheduledEvent,
)


class SchedulingAgent:
    """Assigns concrete times to the tasks in a plan."""

    def __init__(self) -> None:
        pass

    def schedule(
        self,
        plan: Plan,
        profile: UserProfile,
        start_hour: int = 9,
    ) -> ScheduleResult:
        """Produce a `ScheduleResult` from a `Plan` and user profile.

        Tasks are scheduled sequentially for each day beginning at the
        specified hour (default 9AM).  A buffer equal to `profile.min_buffer_minutes`
        is inserted between tasks.  Tasks with zero duration are skipped.

        Args:
            plan: The plan whose tasks should be scheduled.
            profile: The current user profile for preferences such as buffers.
            start_hour: The hour at which to start each day's schedule.

        Returns:
            A `ScheduleResult` containing a list of scheduled events.  The
            `calendar_event_id` fields are randomly generated placeholders.
        """
        scheduled_events: List[ScheduledEvent] = []

        for day_plan in plan.days:
            # Skip days with no tasks
            if not day_plan.tasks:
                continue

            current_time = datetime.combine(day_plan.date, time(hour=start_hour, minute=0))
            for task in day_plan.tasks:
                if task.estimated_minutes <= 0:
                    continue
                start = current_time
                end = start + timedelta(minutes=task.estimated_minutes)
                scheduled_events.append(
                    ScheduledEvent(
                        task_id=task.id,
                        calendar_event_id=f"evt-{uuid4()}",
                        start=start,
                        end=end,
                    )
                )
                # advance the current time by task duration plus buffer
                current_time = end + timedelta(minutes=profile.min_buffer_minutes)

        return ScheduleResult(plan_id=plan.plan_id, scheduled_events=scheduled_events)