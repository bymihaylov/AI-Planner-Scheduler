from __future__ import annotations

import json
from typing import List, Optional, Dict, Any

from crewai import LLM, Agent, Crew, Task as CrewTask
from pydantic import ValidationError

import config
from models.schemas import (
    Plan,
    ScheduleResult,
    UserProfile,
    EvaluationReport,
    EvaluationIssue,
    EvaluationAdjustments,
)


class EvaluatorAgent:
    """Scores plans/schedules and recommends profile adjustments (LLM + heuristics)."""

    def __init__(
        self,
        model: str = config.model,
        base_url: str = config.base_ollama_url,
        temperature: float = config.temperature,
        max_retries: int = config.max_llm_retries,
        enable_llm: bool = True,
    ) -> None:
        self.enable_llm = enable_llm
        self.max_retries = max_retries

        self.llm = LLM(model=model, base_url=base_url, temperature=temperature)
        self._reviewer = Agent(
            role="Plan & Schedule Evaluator",
            goal="Evaluate plan and schedule quality and output a strict EvaluationReport JSON.",
            backstory="You are strict. You output ONLY valid JSON matching the schema. No markdown.",
            llm=self.llm,
            verbose=False,
        )

    # -----------------------------
    # Heuristic baseline (always valid)
    # -----------------------------

    def _heuristic_plan(self, plan: Plan, profile: UserProfile) -> EvaluationReport:
        issues: List[EvaluationIssue] = []
        score = 100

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

        score = max(0, min(100, score))
        return EvaluationReport(
            plan_score=score,
            schedule_score=None,
            system_health=score,
            issues=issues,
            adjustments=None,
        )

    def _heuristic_schedule(self, plan: Plan, schedule: ScheduleResult, profile: UserProfile) -> EvaluationReport:
        issues: List[EvaluationIssue] = []
        score = 100

        latest_allowed = profile.deep_work_latest_start

        # Task lookup
        task_by_id = {t.id: t for d in plan.days for t in d.tasks}

        for evt in schedule.scheduled_events:
            task = task_by_id.get(evt.task_id)
            if task and task.type == "deep_work":
                if evt.start.time() > latest_allowed:
                    score -= 5
                    issues.append(
                        EvaluationIssue(
                            severity="medium",
                            type="schedule",
                            message=(
                                f"Deep work '{task.title}' starts at {evt.start.time()} "
                                f"after preferred latest start {latest_allowed}"
                            ),
                            related_task_ids=[task.id],
                        )
                    )

        score = max(0, min(100, score))
        return EvaluationReport(
            plan_score=None,
            schedule_score=score,
            system_health=score,
            issues=issues,
            adjustments=None,
        )

    # -----------------------------
    # LLM layer
    # -----------------------------

    def _compact_inputs(
        self,
        plan: Plan,
        schedule: Optional[ScheduleResult],
        profile: UserProfile,
        baseline: EvaluationReport,
    ) -> Dict[str, Any]:
        plan_payload = {
            "plan_id": str(plan.plan_id),
            "goal_text": plan.goal_text,
            "range": plan.range,
            "days": [
                {
                    "date": str(d.date),
                    "tasks": [
                        {
                            "id": str(t.id),
                            "title": t.title,
                            "estimated_minutes": t.estimated_minutes,
                            "difficulty": t.difficulty,
                            "type": t.type,
                        }
                        for t in d.tasks
                    ],
                }
                for d in plan.days
            ],
        }

        schedule_payload = None
        if schedule is not None:
            schedule_payload = {
                "scheduled_events": [
                    {
                        "task_id": str(e.task_id),
                        "start": e.start.isoformat(),
                        "end": e.end.isoformat(),
                    }
                    for e in schedule.scheduled_events
                ],
                "unscheduled_tasks": {str(k): v for k, v in schedule.unscheduled_tasks.items()},
            }

        profile_payload = {
            "preferred_session_minutes": profile.preferred_session_minutes,
            "daily_load_multiplier": profile.daily_load_multiplier,
            "deep_work_latest_start": profile.deep_work_latest_start.isoformat(),
            "min_buffer_minutes": profile.min_buffer_minutes,
        }

        baseline_payload = baseline.model_dump(mode="json")

        return {
            "plan": plan_payload,
            "schedule": schedule_payload,
            "profile": profile_payload,
            "baseline": baseline_payload,
        }

    def _llm_prompt(self, inputs: Dict[str, Any]) -> str:
        return f"""
Return ONLY valid JSON. No markdown. No explanations.

You must output an object matching the EvaluationReport schema:

EvaluationReport fields:
- evaluated_at: ISO datetime string (e.g. "2026-02-10T12:34:56")
- plan_score: integer 0-100 or null
- schedule_score: integer 0-100 or null
- system_health: integer 0-100 (required)
- issues: list of EvaluationIssue
- adjustments: object or null

EvaluationIssue:
- severity: "low"|"medium"|"high"
- type: "plan"|"schedule"|"profile"
- message: string
- related_task_ids: list of UUID strings (only use IDs from the input plan)

EvaluationAdjustments (optional):
- daily_load_multiplier: 0.5-1.2 or null
- deep_work_latest_start: time string "HH:MM:SS" or null
- min_buffer_minutes: 0-60 or null
- notes: string or null

Rules:
- Do NOT invent task IDs.
- Prefer fewer, higher-quality issues.
- If schedule is null: schedule_score must be null and no schedule-specific issues.
- You may refine the baseline issues/messages and propose sensible adjustments.

INPUT_JSON:
{json.dumps(inputs, ensure_ascii=False)}
""".strip()

    def _repair_prompt(self, bad: str, err: str) -> str:
        return f"""
Output ONLY valid JSON matching EvaluationReport schema. No markdown.

Validation error:
{err}

Bad output:
{bad}

Return corrected JSON.
""".strip()

    def _run_llm(self, prompt: str) -> Optional[EvaluationReport]:
        last_out = ""
        last_err: Exception | None = None

        for attempt in range(self.max_retries + 1):
            crew_task = CrewTask(
                description=prompt if attempt == 0 else self._repair_prompt(last_out, str(last_err)),
                expected_output="Valid JSON only.",
                agent=self._reviewer,
            )
            crew = Crew(agents=[self._reviewer], tasks=[crew_task], verbose=False)
            out = str(crew.kickoff()).strip()
            last_out = out

            try:
                parsed = json.loads(out)
                return EvaluationReport.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                continue

        return None

    # -----------------------------
    # Public API
    # -----------------------------

    def evaluate_plan(self, plan: Plan, profile: UserProfile) -> EvaluationReport:
        baseline = self._heuristic_plan(plan, profile)
        if not self.enable_llm:
            return baseline

        inputs = self._compact_inputs(plan, None, profile, baseline)
        report = self._run_llm(self._llm_prompt(inputs))
        return report or baseline

    def evaluate_schedule(self, plan: Plan, schedule: ScheduleResult, profile: UserProfile) -> EvaluationReport:
        baseline = self._heuristic_schedule(plan, schedule, profile)
        if not self.enable_llm:
            return baseline

        inputs = self._compact_inputs(plan, schedule, profile, baseline)
        report = self._run_llm(self._llm_prompt(inputs))
        return report or baseline
