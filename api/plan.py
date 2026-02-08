from __future__ import annotations

from fastapi import APIRouter, HTTPException
from uuid import UUID

from models.schemas import Plan
from services.storage import storage

router = APIRouter(tags=["plan"])

@router.get("/plan/{plan_id}", response_model=Plan)
def get_plan(plan_id: UUID) -> Plan:
    try:
        return storage.get_plan(plan_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Plan not found")