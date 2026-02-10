from dataclasses import dataclass, field
from typing import Dict, List, Optional
from uuid import UUID, uuid4

from models.schemas import FeedbackEvent, Plan, ScheduleResult, UserProfile


@dataclass
class Storage:
    plans: Dict[UUID, Plan] = field(default_factory=dict)
    schedules: Dict[UUID, ScheduleResult] = field(default_factory=dict)
    feedback: List[FeedbackEvent] = field(default_factory=list)
    profiles: Dict[UUID, UserProfile] = field(default_factory=dict)

    def get_or_create_profile(self, user_id: Optional[UUID] = None) -> UserProfile:
        uid = user_id or uuid4()
        if uid not in self.profiles:
            self.profiles[uid] = UserProfile(user_id=uid)
        return self.profiles[uid]

    def save_profile(self, profile: UserProfile) -> None:
        self.profiles[profile.user_id] = profile

    def save_plan(self, plan: Plan) -> None:
        self.plans[plan.plan_id] = plan

    def get_plan(self, plan_id: UUID) -> Plan:
        return self.plans[plan_id]

    def save_schedule(self, schedule: ScheduleResult) -> None:
        self.schedules[schedule.plan_id] = schedule

    def get_schedule(self, plan_id: UUID) -> Optional[ScheduleResult]:
        return self.schedules.get(plan_id)

    def add_feedback(self, event: FeedbackEvent) -> None:
        self.feedback.append(event)

    def list_feedback(self) -> List[FeedbackEvent]:
        return list(self.feedback)


storage = Storage()