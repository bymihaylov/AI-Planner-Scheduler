"""
Implementation of the EvaluatorAgent.

The EvaluatorAgent provides lightweight heuristics for judging plan and
schedule quality.  Its primary role in the MVP is to detect overloaded
days, excessive task counts and simple violations of user preferences.
It produces an `EvaluationReport` containing a combined system health score,
individual plan and schedule scores, a list of issues and recommended
adjustments to the user profile.  The adjustment logic is rudimentary
but illustrates how feedback loops can modify the user's settings.
"""
from __future__ import annotations

from typing import List

from models.schemas import (
    Plan,
    ScheduleResult,
    UserProfile,
    EvaluationReport,
    EvaluationIssue,
    EvaluationAdjustments,
)


class EvaluatorAgent:
    """Scores plans and schedules and recommends profile adjustments."""

    def __init__(self) -> None:
        pass

    def evaluate_plan(
        self, plan: Plan, profile: UserProfile
    ) -> EvaluationReport:
        """Assess the quality of a plan.

        Checks include counting tasks per day, total daily minutes and
        distribution of work across the date range.  A simple scoring
        algorithm deducts points for overloaded days.  Adjustments are
        suggested if the plan consistently exceeds the user's preferred
        session length.
        """
        issues: List[EvaluationIssue] = []
        score = 100

        # Penalise days with too many tasks or too many minutes.
        for day in plan.days:
            if len(day.tasks) > 4:
                score -= 5
                issues.append(
                    EvaluationIssue(
                        severity="medium",
                        type="plan",
                        message=f"Overloaded day {day.date}: {len(day.tasks)} tasks",
                        related_task_ids=[t.id for t in day.tasks],
                    )
                )
            if day.total_minutes > profile.preferred_session_minutes * 2:
                score -= 5
                issues.append(
                    EvaluationIssue(
                        severity="medium",
                        type="plan",
                        message=f"Day {day.date} exceeds recommended minutes",
                        related_task_ids=[t.id for t in day.tasks],
                    )
                )

        # Bound the score between 0 and 100
        score = max(0, min(100, score))
        return EvaluationReport(
            plan_score=score,
            schedule_score=None,
            system_health=score,
            issues=issues,
            adjustments=None,
        )

    def evaluate_schedule(
        self, plan: Plan, schedule: ScheduleResult, profile: UserProfile
    ) -> EvaluationReport:
        """Assess the quality of a schedule.

        This MVP implementation focuses on detecting late scheduled deep
        work tasks.  It assumes deep work should start before the
        profile's `deep_work_latest_start` time.  Additional checks could
        include overlap detection, context switching penalties and buffer
        validation.
        """
        issues: List[EvaluationIssue] = []
        score = 100

        latest_allowed = profile.deep_work_latest_start
        for evt in schedule.scheduled_events:
            # Find the corresponding task in the plan to inspect type.
            task = None
            for day in plan.days:
                for t in day.tasks:
                    if t.id == evt.task_id:
                        task = t
                        break
                if task:
                    break
            # Penalise deep work scheduled too late.
            if task and task.type == "deep_work":
                if evt.start.time() > latest_allowed:
                    score -= 5
                    issues.append(
                        EvaluationIssue(
                            severity="medium",
                            type="schedule",
                            message=(
                                f"Deep work task '{task.title}' scheduled at {evt.start.time()} later than"
                                f" preferred latest start {latest_allowed}"
                            ),
                            related_task_ids=[task.id],
                        )
                    )

        # Bound the score and combine with a placeholder plan score of 100.
        score = max(0, min(100, score))
        system_health = score
        return EvaluationReport(
            plan_score=None,
            schedule_score=score,
            system_health=system_health,
            issues=issues,
            adjustments=None,
        )

    def update_profile_based_on_feedback(
        self,
        profile: UserProfile,
        completed_events: int,
        missed_events: int,
    ) -> EvaluationAdjustments:
        """Adjust the user profile after reviewing feedback.

        This simple rule decreases the daily load multiplier if more than 30%
        of tasks were missed, and increases it slightly if fewer than 10%
        were missed.  It returns an `EvaluationAdjustments` structure that can
        be merged into the profile by the service layer.
        """
        total = completed_events + missed_events
        if total == 0:
            return EvaluationAdjustments()
        missed_rate = missed_events / total
        adjustments = EvaluationAdjustments()
        if missed_rate > 0.3:
            # Reduce workload
            adjustments.daily_load_multiplier = max(0.7, profile.daily_load_multiplier * 0.9)
        elif missed_rate < 0.1:
            # Increase workload within bounds
            adjustments.daily_load_multiplier = min(1.0, profile.daily_load_multiplier * 1.05)
        return adjustments