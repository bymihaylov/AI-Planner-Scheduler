from fastapi import FastAPI

from api.goal import router as goal_router
from api.plan import router as plan_router
from api.schedule import router as schedule_router
from api.feedback import router as feedback_router

from services.calendar_service import calendar_service

app = FastAPI(title="AI Planner MVP")

app.include_router(goal_router, prefix="/api")
app.include_router(plan_router, prefix="/api")
app.include_router(schedule_router, prefix="/api")
app.include_router(feedback_router, prefix="/api")

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/api/gcalender_events")
def google_calender_events():
    return calendar_service.get_events()