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
    plan = storage.get_plan(request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")

    profile = storage.get_or_create_profile()  # FIXED

    schedule = scheduling_agent.schedule(plan, profile)
    storage.save_schedule(schedule)

    evaluation = evaluator_agent.evaluate_schedule(plan, schedule, profile)
    return {"schedule": schedule, "evaluation": evaluation}
