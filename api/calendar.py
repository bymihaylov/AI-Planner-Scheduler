from __future__ import annotations

from datetime import datetime
from typing import Optional, List, Dict

from fastapi import APIRouter

from services.calendar_service import calendar_service

router = APIRouter(tags=["calendar"])

@router.get("/calendar/events")
def google_calender_events(max_results: Optional[int]= None, time_min: Optional[datetime] = None, time_max: Optional[datetime] = None) -> List[dict]:
    return calendar_service.list_events(max_results=max_results, time_min=time_min, time_max=time_max)

@router.get("/calendar/{event_id}")
def google_calender_events(event_id: str) -> Optional[dict]:
    return calendar_service.get_event_by_id(event_id=event_id)

@router.post("/calendar/event/create")
def google_calender_event_create(summary: str, start: datetime, end: datetime, description: Optional[str] = None,
                                 metadata: Optional[Dict[str, str]] = None) -> Optional[Dict]:
    return calendar_service.create_event(summary, start, end, description, metadata)

@router.delete("/calendar/event/{event_id}")
def google_calender_event_delete(event_id: str) -> Optional[bool]:
    return calendar_service.delete_event(event_id=event_id)

@router.patch("/calendar/event/{event_id}")
def google_calender_event_update(event_id: Optional[str] = None, summary: Optional[str] = None,
                                 start: Optional[datetime] = None, end: Optional[datetime] = None, description: Optional[str] = None) -> bool:
    return calendar_service.update_event(event_id=event_id, summary=summary, start=start, end=end, description=description)