from fastapi import APIRouter, HTTPException

from agents.planning_agent import PlanningAgent
from agents.evaluator_agent import EvaluatorAgent
from models.schemas import ImprovePlanRequest, EvaluationReport, Plan
from services.storage import storage

router = APIRouter(tags=["improve"])

planning_agent = PlanningAgent()
evaluator_agent = EvaluatorAgent()

def _build_improvement_instruction(report: EvaluationReport) -> str:
    # Turn issues into a short instruction block for the planner.
    bullets = [f"- {iss.type}: {iss.message}" for iss in report.issues]
    if not bullets:
        return "Improve the plan quality according to typical planning best practices."
    return "Fix these issues:\n" + "\n".join(bullets)

@router.post("/plan/improve", response_model=dict)
def improve_plan(req: ImprovePlanRequest) -> dict:
    plan = storage.get_plan(req.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")

    # Use a stable profile (or fetch by user)
    profile = storage.get_or_create_profile()

    best_plan = plan
    best_report = evaluator_agent.evaluate_plan(best_plan, profile)
    best_score = best_report.plan_score or 0

    attempts = 0
    while attempts < req.max_attempts and best_score < req.target_plan_score:
        attempts += 1

        instruction = _build_improvement_instruction(best_report)

        # The key: ask the planner to regenerate with explicit guidance
        improved_plan = planning_agent.regenerate_plan(
            previous_plan=best_plan,
            request_goal=best_plan.goal_text,
            days=len(best_plan.days),
            range_value=best_plan.range,
            instruction=instruction,
        )

        report = evaluator_agent.evaluate_plan(improved_plan, profile)
        score = report.plan_score or 0

        if score > best_score:
            best_plan, best_report, best_score = improved_plan, report, score

        # early stop if good enough
        if best_score >= req.target_plan_score:
            break

    storage.save_plan(best_plan)

    return {
        "plan": best_plan,
        "evaluation": best_report,
        "attempts": attempts,
        "target": req.target_plan_score,
    }
