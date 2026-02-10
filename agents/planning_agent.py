"""
Planning Agent (CrewAI + Ollama).

PlanningAgent transforms a high-level user goal into a structured `Plan`
made of `Task` objects distributed across a range of dates.

Architecture (MVP):
1) LLM generates a *task pool* (not a schedule) as strict JSON.
2) Deterministic allocator distributes tasks across days using a per-day budget.
3) Post-processing safeguards:
   - Fill empty days: if some days have no tasks, LLM generates additional tasks,
     then we assign them to the empty days.
   - Rebalance: if the plan is clearly imbalanced (e.g., overloaded first day and
     empty later days), deterministically redistribute tasks across the horizon.

LLM backend:
- Uses CrewAI's `LLM` configured for Ollama.
- LLM is only responsible for proposing tasks (content generation).
- Program logic enforces constraints (budget, deep_work cap, spreading).
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import List, Optional, Literal, Tuple, Dict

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
# Strict JSON contracts for LLM
# ----------------------------

class LLMTask(BaseModel):
    """A single task proposed by the LLM (no UUID yet)."""
    title: str = Field(..., min_length=3)
    description: Optional[str] = None
    estimated_minutes: conint(gt=0, le=240)
    difficulty: conint(ge=1, le=5)
    type: TaskType
    tags: List[str] = Field(default_factory=list)


class TaskPool(BaseModel):
    """LLM response for initial pool generation."""
    tasks: List[LLMTask]


class NewTasksResponse(BaseModel):
    """LLM response for adding tasks later (e.g., filling empty days)."""
    tasks: List[LLMTask]


# ----------------------------
# Planning Agent
# ----------------------------

class PlanningAgent:
    """
    CrewAI-powered planner.

    Public API:
      - generate_plan(request, profile) -> Plan
      - regenerate_plan(previous_plan, request_goal, days, range_value, instruction) -> Plan

    Internals:
      - _generate_task_pool_llm(...) -> List[Task]
      - _allocate_tasks(...) -> List[DayPlan]
      - _fill_empty_days_if_needed(...) -> List[DayPlan]
      - _rebalance_plan_if_needed(...) -> List[DayPlan]
    """

    def __init__(
        self,
        model: str = config.model,
        base_url: str = config.base_ollama_url,
        temperature: float = config.temperature,
        max_llm_retries: int = config.max_llm_retries,
    ) -> None:
        self.llm = LLM(model=model, base_url=base_url, temperature=temperature)
        self.max_llm_retries = max_llm_retries

        # Produces an initial pool of tasks for a goal
        self._task_designer = Agent(
            role="Task Designer",
            goal="Convert a high-level goal into a concise pool of actionable tasks with time estimates.",
            backstory=(
                "You are an expert productivity coach. You produce structured task pools that are "
                "clear, realistic, and easy to schedule. You strictly follow JSON output rules."
            ),
            llm=self.llm,
            verbose=False,
        )

        # Produces additional tasks later, when the plan is missing coverage
        self._task_filler = Agent(
            role="Task Filler",
            goal="Generate additional tasks to fill empty days in an existing plan.",
            backstory=(
                "You are a pragmatic planner. You create small, actionable tasks that align with the goal "
                "and avoid duplicating existing tasks. You strictly output JSON only."
            ),
            llm=self.llm,
            verbose=False,
        )

    # ----------------------------
    # LLM prompts
    # ----------------------------

    def _build_task_pool_prompt(self, goal_text: str, profile: UserProfile, max_tasks: int) -> str:
        return f"""
You must output ONLY valid JSON (no markdown, no commentary).

Create a task pool for this goal:
GOAL: {goal_text}

User preferences:
- preferred_session_minutes: {profile.preferred_session_minutes}
- daily_load_multiplier: {profile.daily_load_multiplier}

Output schema (exact):
{{
  "tasks": [
    {{
      "title": "string",
      "description": "string or null",
      "estimated_minutes": integer (1..240),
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
- Avoid vague titles. Start titles with a verb (Study, Practice, Review, etc.).
- Do NOT include any extra keys.
- Do NOT wrap JSON in code fences.

Return only JSON.
""".strip()

    def _build_fill_tasks_prompt(
        self,
        goal_text: str,
        profile: UserProfile,
        empty_dates: List[str],
        existing_titles: List[str],
        tasks_needed: int,
    ) -> str:
        """
        Prompt LLM to generate additional tasks to populate empty days.
        Note: The LLM does NOT assign tasks to dates;
        """
        payload = {
            "goal_text": goal_text,
            "empty_dates": empty_dates,
            "tasks_needed": tasks_needed,
            "user_preferences": {
                "preferred_session_minutes": profile.preferred_session_minutes,
                "daily_load_multiplier": profile.daily_load_multiplier,
            },
            "existing_task_titles": existing_titles[:60],
            "rules": [
                "Do NOT repeat existing task titles.",
                "Tasks must be small and actionable (15-90 minutes typical).",
                "Use allowed types only.",
                "Return strict JSON matching the schema exactly.",
            ],
        }

        return f"""
You must output ONLY valid JSON (no markdown, no commentary).

Generate {tasks_needed} NEW tasks for this goal:
GOAL: {goal_text}

These dates currently have no tasks:
{empty_dates}

Output schema (exact):
{{
  "tasks": [
    {{
      "title": "string",
      "description": "string or null",
      "estimated_minutes": integer (1..240),
      "difficulty": integer (1..5),
      "type": one of ["deep_work","learning","review","light_work","admin","exercise"],
      "tags": ["string", ...]
    }}
  ]
}}

Constraints:
- Avoid duplicating any of these existing titles (case-insensitive):
{existing_titles[:30]}

Return only JSON.

INPUT_JSON:
{json.dumps(payload, ensure_ascii=False)}
""".strip()

    def _repair_prompt(self, bad_output: str, error: str, schema_name: str = "TaskPool") -> str:
        return f"""
You must output ONLY valid JSON (no markdown).

The previous output was invalid for this reason:
{error}

Here is the invalid output:
{bad_output}

Fix it so it matches the required schema ({schema_name}) exactly.
Return only JSON.
""".strip()

    # ----------------------------
    # LLM helpers
    # ----------------------------

    def _run_llm_json(self, agent: Agent, prompt: str, schema: BaseModel.__class__) -> Optional[dict]:
        """
        Run an LLM call via CrewAI and validate it against a Pydantic schema.

        Returns parsed dict if valid, otherwise None (after retries).
        """
        last_err: Exception | None = None
        last_out: str = ""

        for attempt in range(self.max_llm_retries + 1):
            crew_task = CrewTask(
                description=prompt if attempt == 0 else self._repair_prompt(last_out, str(last_err), schema_name=schema.__name__),
                expected_output="Valid JSON object matching the specified schema only.",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[crew_task], verbose=False)
            raw_text = str(crew.kickoff()).strip()
            last_out = raw_text

            try:
                parsed = json.loads(raw_text)
                schema.model_validate(parsed)  # validation only
                return parsed
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                continue

        return None

    def _llm_tasks_to_internal(self, llm_tasks: List[LLMTask]) -> List[Task]:
        """Convert LLM tasks (no UUID) into internal Task models (UUID assigned)."""
        return [
            Task(
                title=t.title,
                description=t.description,
                estimated_minutes=t.estimated_minutes,
                difficulty=t.difficulty,
                type=t.type,
                tags=t.tags,
            )
            for t in llm_tasks
        ]

    def _generate_task_pool_llm(self, goal_text: str, profile: UserProfile, max_tasks: int = 10) -> List[Task]:
        """LLM: goal -> Task list. Falls back to a small static pool on repeated failure."""
        prompt = self._build_task_pool_prompt(goal_text, profile, max_tasks=max_tasks)
        parsed = self._run_llm_json(self._task_designer, prompt, TaskPool)

        if parsed:
            pool = TaskPool.model_validate(parsed)
            return self._llm_tasks_to_internal(pool.tasks)

        # Hard fallback if LLM keeps failing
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
        """
        Deterministically allocate tasks across `days` days.

        Heuristics:
        - Greedy fill under a per-day minutes budget.
        - Caps deep_work to at most 1 per day to reduce burnout.
        """
        remaining = task_pool.copy()
        plans: List[DayPlan] = []
        current_date = start_date

        for _ in range(days):
            day_tasks: List[Task] = []
            minutes_left = max_minutes_per_day
            deep_work_used = 0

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
    # Post-processing: fill empty days
    # ----------------------------

    def _fill_empty_days_if_needed(self, goal_text: str, profile: UserProfile, day_plans: List[DayPlan]) -> List[DayPlan]:
        """
        If some days have zero tasks, ask the LLM to generate additional tasks.
        Then assign those tasks to empty days (round-robin).

        This is used to correct cases where the initial task pool/allocator
        front-loads work and leaves later days empty.
        """
        empty = [d for d in day_plans if len(d.tasks) == 0]
        if not empty:
            return day_plans

        empty_dates = [str(d.date) for d in empty]
        existing_titles = [t.title for d in day_plans for t in d.tasks]

        # 1-2 tasks per empty day
        tasks_needed = max(len(empty), min(len(empty) * 2, 10))

        prompt = self._build_fill_tasks_prompt(
            goal_text=goal_text,
            profile=profile,
            empty_dates=empty_dates,
            existing_titles=existing_titles,
            tasks_needed=tasks_needed,
        )

        parsed = self._run_llm_json(self._task_filler, prompt, NewTasksResponse)
        if not parsed:
            return day_plans

        new_tasks_llm = NewTasksResponse.model_validate(parsed).tasks
        new_tasks = self._llm_tasks_to_internal(new_tasks_llm)
        if not new_tasks:
            return day_plans

        # Assign tasks to empty days (at least one per empty day if possible)
        idx = 0
        for d in empty:
            if idx < len(new_tasks):
                d.tasks.append(new_tasks[idx])
                idx += 1
            if idx < len(new_tasks) and len(new_tasks) > len(empty):
                d.tasks.append(new_tasks[idx])
                idx += 1

        return day_plans

    # ----------------------------
    # Post-processing: rebalance
    # ----------------------------

    def _rebalance_needed(self, day_plans: List[DayPlan], max_tasks_per_day: int = 4) -> bool:
        """Detect obvious imbalance (overloaded + empty/near-empty days)."""
        empty_days = sum(1 for d in day_plans if len(d.tasks) == 0)
        overloaded = any(len(d.tasks) > max_tasks_per_day for d in day_plans)
        if overloaded:
            return True
        # If we have empties AND at least one day has multiple tasks, it's likely imbalanced
        if empty_days > 0 and any(len(d.tasks) > 1 for d in day_plans):
            return True
        return False

    def _rebalance_plan_if_needed(
        self,
        day_plans: List[DayPlan],
        max_tasks_per_day: int = 4,
        max_minutes_per_day: Optional[int] = None,
    ) -> List[DayPlan]:
        """
        Deterministically redistribute tasks across days.

        Strategy:
        - Flatten tasks preserving chronological order.
        - Clear all days and refill sequentially, enforcing caps.
        - Keeps tasks visible (any overflow ends up in the last day).
        """
        if not self._rebalance_needed(day_plans, max_tasks_per_day=max_tasks_per_day):
            return day_plans

        # Flatten in chronological order
        pool: List[Task] = []
        for d in day_plans:
            pool.extend(d.tasks)

        # Clear tasks
        for d in day_plans:
            d.tasks.clear()

        # Re-fill day by day under caps
        for d in day_plans:
            minutes_used = 0
            while pool:
                t = pool[0]

                if len(d.tasks) >= max_tasks_per_day:
                    break

                if max_minutes_per_day is not None and minutes_used + t.estimated_minutes > max_minutes_per_day:
                    break

                d.tasks.append(pool.pop(0))
                minutes_used += t.estimated_minutes

        # Overflow: keep remaining tasks visible on last day
        if pool and day_plans:
            day_plans[-1].tasks.extend(pool)

        return day_plans

    # ----------------------------
    # Public methods
    # ----------------------------

    def generate_plan(self, request: GoalRequest, profile: UserProfile) -> Plan:
        """
        End-to-end plan generation.

        Steps:
        1) LLM generates a task pool.
        2) Program allocator distributes tasks into days.
        3) Fill empty days (LLM adds tasks if required).
        4) Rebalance if the distribution still looks imbalanced.
        """
        start_dt = request.start_date or date.today()
        horizon_days = request.days

        base_budget = request.max_minutes_per_day if request.max_minutes_per_day is not None else 120
        effective_budget = int(base_budget * profile.daily_load_multiplier)

        # 1) Create initial pool
        task_pool = self._generate_task_pool_llm(request.goal_text, profile, max_tasks=10)

        # 2) Allocate
        day_plans = self._allocate_tasks(task_pool, start_dt, horizon_days, effective_budget)

        # 3) Fill empty days if needed (LLM adds more tasks)
        day_plans = self._fill_empty_days_if_needed(request.goal_text, profile, day_plans)

        # 4) Rebalance if needed (deterministic)
        day_plans = self._rebalance_plan_if_needed(
            day_plans,
            max_tasks_per_day=4,
            max_minutes_per_day=effective_budget,
        )

        return Plan(goal_text=request.goal_text, range=request.range, days=day_plans)

    def regenerate_plan(
        self,
        previous_plan: Plan,
        request_goal: str,
        days: int,
        range_value: Literal["weekly", "daily"],
        instruction: str,
    ) -> Plan:
        """
        Regenerate a plan using evaluator feedback.

        This uses the same generate_plan pipeline, but injects evaluator notes
        into the goal prompt to guide the LLM toward better task pools.

        The post-processing safeguards (fill + rebalance) are still applied.
        """
        req = GoalRequest(
            goal_text=(
                f"{request_goal}\n\n"
                f"PLANNING_INSTRUCTIONS:\n{instruction}\n\n"
                f"Constraints:\n"
                f"- Use all {days} days.\n"
                f"- Spread tasks more evenly across days.\n"
                f"- Avoid more than 4 tasks/day unless necessary.\n"
            ),
            days=days,
            range=range_value,
            start_date=previous_plan.days[0].date if previous_plan.days else date.today(),
        )

        # MVP note: you probably want stable user_id in real app.
        tmp_profile = UserProfile(user_id=previous_plan.plan_id)
        return self.generate_plan(req, tmp_profile)
