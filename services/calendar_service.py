from typing import List, Optional, Dict
import datetime
import os.path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

SCOPES = ["https://www.googleapis.com/auth/calendar"]


def ensure_tz(dt: datetime.datetime, default_tz: datetime.tzinfo) -> datetime.datetime:
    """Ensure dt is timezone-aware. If naive, attach default timezone."""
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=default_tz)
    return dt


class CalendarService:
    def __init__(self) -> None:
        self._service = None

    def _get_service(self):
        creds = None
        if os.path.exists("token.json"):
            creds = Credentials.from_authorized_user_file("token.json", SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    "SECRETS/credentials.json", SCOPES
                )
                creds = flow.run_local_server(port=0)

            with open("token.json", "w") as token:
                token.write(creds.to_json())

        return build("calendar", "v3", credentials=creds)

    def get_event_by_id(self, event_id: str) -> Optional[dict]:
        try:
            service = self._get_service()
            event = (
                service.events()
                .get(calendarId="primary", eventId=event_id)
                .execute()
            )
            return event

        except HttpError as error:
            # 404 = event not found, others = API issue
            print(f"get_event_by_id error: {error}")
            return None

    def list_events(
        self,
        max_results: int = 10,
        time_min: Optional[datetime.datetime] = None,
        time_max: Optional[datetime.datetime] = None,
    ) -> List[dict]:
        """
        Returns upcoming events from the user's primary calendar.
        Output is simplified to fields needed by the scheduler/UI.
        """
        try:
            service = self._get_service()

            now_utc = datetime.datetime.now(tz=datetime.timezone.utc)
            tmin = (time_min or now_utc).astimezone(datetime.timezone.utc).isoformat()

            req = {
                "calendarId": "primary",
                "timeMin": tmin,
                "maxResults": max_results,
                "singleEvents": True,
                "orderBy": "startTime",
            }
            if time_max:
                req["timeMax"] = time_max.astimezone(datetime.timezone.utc).isoformat()

            events_result = service.events().list(**req).execute()
            events = events_result.get("items", [])

            # Simplify output
            simplified = []
            for e in events:
                simplified.append({
                    "id": e.get("id"),
                    "summary": e.get("summary"),
                    "start": e["start"].get("dateTime", e["start"].get("date")),
                    "end": e["end"].get("dateTime", e["end"].get("date")),
                })
            return simplified

        except HttpError:
            return []

    def create_event(
            self,
            summary: str,
            start: datetime.datetime,
            end: datetime.datetime,
            description: Optional[str] = None,
            metadata: Optional[Dict[str, str]] = None,
            time_zone: str = "Europe/Sofia"
    ) -> Optional[dict]:
        try:
            service = self._get_service()

            try:
                from zoneinfo import ZoneInfo
                default_tz = ZoneInfo(time_zone)
            except Exception:
                default_tz = datetime.timezone.utc
                time_zone = "UTC"

            start = ensure_tz(start, default_tz)
            end = ensure_tz(end, default_tz)

            if end <= start:
                raise ValueError("end must be after start")

            body = {
                "summary": summary,
                "description": description,
                "start": {"dateTime": start.isoformat()},
                "end": {"dateTime": end.isoformat()},
            }

            if metadata:
                body["extendedProperties"] = {"private": metadata}

            created = service.events().insert(calendarId="primary", body=body).execute()
            return created
        except HttpError as e:
            print("create_event error:", e)
            return None
        except ValueError as e:
            print("create_event error:", e)
            return None

    def delete_event(self, event_id: str) -> bool:
        try:
            service = self._get_service()
            service.events().delete(calendarId="primary", eventId=event_id).execute()
            return True
        except HttpError as e:
            print("delete_event error:", e)
            return False

    def update_event(
            self,
            event_id: str,
            summary: Optional[str] = None,
            start: Optional[datetime.datetime] = None,
            end: Optional[datetime.datetime] = None,
            description: Optional[str] = None,
            metadata: Optional[Dict[str, str]] = None,
            time_zone: str = "Europe/Sofia",
    ) -> bool:
        """
        Partially update a Google Calendar event.

        Only fields explicitly provided are modified.
        If start/end are naive datetimes, they are assumed to be in `time_zone`.
        """
        try:
            service = self._get_service()
            try:
                from zoneinfo import ZoneInfo
                default_tz = ZoneInfo(time_zone)
            except Exception:
                # Fallback: UTC if ZoneInfo is unavailable or timezone string invalid
                default_tz = datetime.timezone.utc
                time_zone = "UTC"

            # Normalize times to timezone-aware
            if start is not None:
                start = ensure_tz(start, default_tz)
            if end is not None:
                end = ensure_tz(end, default_tz)

            if start is not None and end is not None and end <= start:
                raise ValueError("end must be after start")

            body: Dict = {}

            if summary is not None:
                body["summary"] = summary

            if description is not None:
                body["description"] = description

            if start is not None:
                body["start"] = {
                    "dateTime": start.isoformat(),
                    "timeZone": time_zone,
                }

            if end is not None:
                body["end"] = {
                    "dateTime": end.isoformat(),
                    "timeZone": time_zone,
                }

            if metadata is not None:
                body["extendedProperties"] = {"private": metadata}

            # No changes -> no-op
            if not body:
                return True

            service.events().patch(
                calendarId="primary",
                eventId=event_id,
                body=body,
            ).execute()

            return True

        except (HttpError, ValueError) as e:
            print("update_event error:", e)
            return False
        except ValueError as e:
            print("update_event error:", e)
            return False



calendar_service = CalendarService()
