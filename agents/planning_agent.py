"""
Planning Agent (CrewAI + Ollama).

PlanningAgent transforms a high-level user goal into a structured `Plan`
made of `Task` objects distributed across a range of dates.

Architecture:
1) LLM generates a *task pool* (not a schedule) as strict JSON.
2) Deterministic allocator distributes tasks across days using a per-day budget.

LLM backend:
- Uses CrewAI's `LLM` configured for Ollama
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError, conint
from crewai import Agent, Crew, Task as CrewTask, LLM

import config
from models.schemas import (
    Task,
    DayPlan,
    Plan,
    UserProfile,
    GoalRequest,
    TaskType,
)


# ----------------------------
# Strict JSON contract for LLM
# ----------------------------

class LLMTask(BaseModel):
    title: str = Field(..., min_length=3)
    description: Optional[str] = None
    estimated_minutes: conint(gt=0, le=240)
    difficulty: conint(ge=1, le=5)
    type: TaskType
    tags: List[str] = Field(default_factory=list)


class TaskPool(BaseModel):
    tasks: List[LLMTask]


# ----------------------------
# Planning Agent
# ----------------------------

class PlanningAgent:
    """
    CrewAI-powered planner.

    Public API:
      - generate_plan(request, profile) -> Plan

    Internals:
      - _generate_task_pool_llm(...) uses CrewAI to produce TaskPool JSON
      - _allocate_tasks(...) greedily fills days under a daily time budget
    """

    def __init__(
        self,
        model: str = config.model, #qwen3:latest
        base_url: str = config.base_ollama_url,
        temperature: float = config.temperature,
        max_llm_retries: int = config.max_llm_retries,
    ) -> None:
        self.llm = LLM(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )
        self.max_llm_retries = max_llm_retries

        self._task_designer = Agent(
            role="Task Designer",
            goal="Convert a high-level goal into a concise pool of actionable tasks with time estimates.",
            backstory=(
                "You are an expert productivity coach. You produce structured task pools that are "
                "clear, realistic, and easy to schedule. You *strictly follow* JSON output rules."
            ),
            llm=self.llm,
            verbose=False,
        )

    # ----------------------------
    # LLM: goal -> task pool (JSON)
    # ----------------------------

    def _build_task_pool_prompt(self, goal_text: str, profile: UserProfile, max_tasks: int) -> str:
        return f"""
You must output ONLY valid JSON (no markdown, no commentary).

Create a task pool for this goal:
GOAL: {goal_text}

User preferences:
- preferred_session_minutes: {profile.preferred_session_minutes}
- daily_load_multiplier: {profile.daily_load_multiplier}

Requirements:
- Output must be a JSON object with EXACTLY this structure:
{{
  "tasks": [
    {{
      "title": "string",
      "description": "string or null",
      "estimated_minutes": integer (1..120),
      "difficulty": integer (1..5),
      "type": one of ["deep_work","learning","review","light_work","admin","exercise"],
      "tags": ["string", ...]
    }}
  ]
}}

Rules:
- Produce between 6 and {max_tasks} tasks.
- Tasks must be atomic; estimated_minutes <= 240.
- Use a mix of types; not all tasks should be deep_work.
- Avoid vague titles. Start titles with a verb (e.g., Study, Solve, Read, Implement, Review).
- Do NOT include any extra keys.
- Do NOT wrap the JSON in code fences.

Return only JSON.
""".strip()

    def _repair_prompt(self, bad_output: str, error: str) -> str:
        return f"""
You must output ONLY valid JSON (no markdown).

The previous output was invalid for this reason:
{error}

Here is the invalid output:
{bad_output}

Fix it so it matches exactly:
{{
  "tasks": [
    {{
      "title": "string",
      "description": "string or null",
      "estimated_minutes": integer (1..120),
      "difficulty": integer (1..5),
      "type": one of ["deep_work","learning","review","light_work","admin","exercise"],
      "tags": ["string", ...]
    }}
  ]
}}

Return only JSON.
""".strip()

    def _generate_task_pool_llm(self, goal_text: str, profile: UserProfile, max_tasks: int = 10) -> List[Task]:
        prompt = self._build_task_pool_prompt(goal_text, profile, max_tasks=max_tasks)

        last_err = None
        last_out = None

        for attempt in range(self.max_llm_retries + 1):
            crew_task = CrewTask(
                description=prompt if attempt == 0 else self._repair_prompt(last_out or "", str(last_err)),
                expected_output="Valid JSON object matching the specified schema only.",
                agent=self._task_designer,
            )

            crew = Crew(
                agents=[self._task_designer],
                tasks=[crew_task],
                verbose=False,
            )

            raw = crew.kickoff()
            # crew.kickoff() can return str or object; normalize to string
            raw_text = str(raw).strip()
            last_out = raw_text

            try:
                # Some models prepend BOM or stray whitespace; json.loads will handle whitespace.
                parsed = json.loads(raw_text)
                pool = TaskPool.model_validate(parsed)

                # Convert to your internal Task model (adds UUIDs)
                tasks: List[Task] = []
                for t in pool.tasks:
                    tasks.append(
                        Task(
                            title=t.title,
                            description=t.description,
                            estimated_minutes=t.estimated_minutes,
                            difficulty=t.difficulty,
                            type=t.type,
                            tags=t.tags,
                        )
                    )
                return tasks

            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                continue

        # Hard fallback if LLM keeps failing:
        return [
            Task(
                title="Define success criteria",
                description="Write what success looks like and what constraints you have.",
                estimated_minutes=20,
                difficulty=2,
                type="light_work",
                tags=["planning"],
            ),
            Task(
                title="Do a focused learning session",
                description="Learn a core concept related to the goal.",
                estimated_minutes=min(60, profile.preferred_session_minutes),
                difficulty=3,
                type="learning",
                tags=["learning"],
            ),
            Task(
                title="Practice session",
                description="Apply the learned concept with a concrete exercise.",
                estimated_minutes=min(60, profile.preferred_session_minutes),
                difficulty=3,
                type="deep_work",
                tags=["practice"],
            ),
            Task(
                title="Review & notes",
                description="Summarize key points and write next steps.",
                estimated_minutes=20,
                difficulty=2,
                type="review",
                tags=["review"],
            ),
        ]

    # ----------------------------
    # Allocation: task pool -> day plans
    # ----------------------------

    def _allocate_tasks(
        self,
        task_pool: List[Task],
        start_date: date,
        days: int,
        max_minutes_per_day: int,
    ) -> List[DayPlan]:
        remaining = task_pool.copy()
        plans: List[DayPlan] = []
        current_date = start_date

        for _ in range(days):
            day_tasks: List[Task] = []
            minutes_left = max_minutes_per_day
            deep_work_used = 0

            # Greedy fill; at most 1 deep_work/day
            i = 0
            while i < len(remaining):
                t = remaining[i]

                if t.type == "deep_work" and deep_work_used >= 1:
                    i += 1
                    continue

                if t.estimated_minutes <= minutes_left:
                    day_tasks.append(t)
                    minutes_left -= t.estimated_minutes
                    if t.type == "deep_work":
                        deep_work_used += 1
                    remaining.pop(i)
                else:
                    i += 1

            plans.append(DayPlan(date=current_date, tasks=day_tasks))
            current_date += timedelta(days=1)

        return plans

    # ----------------------------
    # Public method
    # ----------------------------

    def generate_plan(self, request: GoalRequest, profile: UserProfile) -> Plan:
        start_date = request.start_date or date.today()
        days = request.days

        base_budget = request.max_minutes_per_day if request.max_minutes_per_day is not None else 120
        effective_budget = int(base_budget * profile.daily_load_multiplier)

        task_pool = self._generate_task_pool_llm(request.goal_text, profile, max_tasks=10)
        day_plans = self._allocate_tasks(task_pool, start_date, days, effective_budget)

        return Plan(goal_text=request.goal_text, range=request.range, days=day_plans)