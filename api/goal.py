from __future__ import annotations

from fastapi import APIRouter, HTTPException

from agents.planning_agent import PlanningAgent
from agents.evaluator_agent import EvaluatorAgent
from models.schemas import GoalRequest,EvaluationReport
from services.storage import storage


router = APIRouter(tags=["goal"])

# Instantiate agents once for the application lifetime
planning_agent = PlanningAgent()
evaluator_agent = EvaluatorAgent()

@router.post("/goal", response_model=dict)
def create_plan(request: GoalRequest) -> dict:
    """Create a new plan from a goal request.

    The planning agent generates a plan which is then evaluated for quality.
    The plan is persisted in the storage service and returned alongside its
    evaluation report.

    Args:
        request: The goal definition and optional constraints.

    Returns:
        A dictionary containing the serialised plan and its evaluation.
    """
    profile = storage.get_or_create_profile()
    plan = planning_agent.generate_plan(request, profile)
    storage.save_plan(plan)
    evaluation: EvaluationReport = evaluator_agent.evaluate_plan(plan, profile)
    return {"plan": plan, "evaluation": evaluation}