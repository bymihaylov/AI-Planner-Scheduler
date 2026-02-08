from __future__ import annotations

from fastapi import APIRouter

from agents.evaluator_agent import EvaluatorAgent
from models.schemas import FeedbackRequest
from services.storage import storage

router = APIRouter(tags=["feedback"])
evaluator_agent = EvaluatorAgent()


@router.post("/feedback", response_model=dict)
def submit_feedback(request: FeedbackRequest) -> dict:
    """Record feedback and adjust the user profile.

    The feedback events are saved to storage.  A simple aggregation of
    completed versus missed tasks is used to adjust the user's daily
    load multiplier.  In a full implementation more sophisticated
    analysis would occur and multiple profile fields could be updated.

    Args:
        request: One or more feedback events.

    Returns:
        A message acknowledging the feedback.
    """
    # Save events
    storage.save_feedback_events(request.events)
    # Aggregate completion/missed counts for load adjustment
    completed = sum(1 for evt in request.events if evt.status == "completed")
    missed = sum(1 for evt in request.events if evt.status == "missed")
    adjustments = evaluator_agent.update_profile_based_on_feedback(
        storage.get_profile(), completed, missed
    )
    # Apply adjustments if present
    if adjustments.daily_load_multiplier is not None:
        profile = storage.get_profile()
        profile.daily_load_multiplier = adjustments.daily_load_multiplier
        profile.last_updated = profile.last_updated  # touch timestamp
    return {"message": "Feedback received"}
