from __future__ import annotations

from fastapi import APIRouter, HTTPException

from agents.scheduling_agent import SchedulingAgent
from agents.evaluator_agent import EvaluatorAgent
from models.schemas import ScheduleRequest
from services.storage import storage

router = APIRouter(tags=["schedule"])
scheduling_agent = SchedulingAgent()
evaluator_agent = EvaluatorAgent()

@router.post("/schedule", response_model=dict)
def schedule_plan(request: ScheduleRequest) -> dict:
    """Schedule an existing plan.

    Looks up the plan by id, schedules it using the scheduling agent and
    produces a separate evaluation of the resulting schedule.  The
    scheduled events are stored in the storage service.

    Args:
        request: Contains the `plan_id` of the plan to schedule.

    Returns:
        A dictionary containing the schedule and its evaluation.
    """
    plan = storage.get_plan(request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    profile = storage.get_or_create_profile(request.plan_id)
    schedule = scheduling_agent.schedule(plan, profile)
    storage.save_schedule(schedule)
    evaluation = evaluator_agent.evaluate_schedule(plan, schedule, profile)
    return {"schedule": schedule, "evaluation": evaluation}