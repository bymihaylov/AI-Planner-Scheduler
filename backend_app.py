from fastapi import FastAPI

from api.goal import router as goal_router
from api.plan import router as plan_router
from api.schedule import router as schedule_router
from api.feedback import router as feedback_router
from api.calendar import router as calendar_router
from api.improve import router as improve_router
app = FastAPI(title="AI Planner API")

app.include_router(goal_router, prefix="/api")
app.include_router(plan_router, prefix="/api")
app.include_router(schedule_router, prefix="/api")
app.include_router(feedback_router, prefix="/api")
app.include_router(calendar_router, prefix="/api")
app.include_router(improve_router, prefix="/api")

@app.get("/health")
def health():
    return {"ok": True}
