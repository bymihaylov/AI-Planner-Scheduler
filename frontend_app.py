import requests
import streamlit as st
from datetime import datetime

def pretty_dt(dt_str : str) -> str:
    """
    Convert ISO datetime string to human-readable format.
    Example:
    2026-02-10T09:00:00+02:00 → Tue 10 Feb, 09:00
    """
    try:
        dt = datetime.fromisoformat(dt_str)
        return dt.strftime("%a %d %b, %H:%M")
    except Exception:
        return dt_str

from config import backend_url as BACKEND_URL

st.set_page_config(page_title="AI Planner", layout="wide")

st.title("AI Planner")

# -----------------------------
# Session state
# -----------------------------
if "plan_id" not in st.session_state:
    st.session_state.plan_id = None

if "plan" not in st.session_state:
    st.session_state.plan = None

if "schedule" not in st.session_state:
    st.session_state.schedule = None

# -----------------------------
# Goal creation
# -----------------------------
st.header("1️⃣ Create a Goal")

goal_text = st.text_area(
    "What do you want to achieve?",
    placeholder="Example: Learn data structures in one week",
)

start_date = st.date_input("Start date", datetime.today())
days = st.number_input("Planning horizon (days)", min_value=1, max_value=14, value=7)
range_event = st.selectbox("Pick range", ["daily", "weekly"])
max_minutes_per_day = st.number_input("Maximum number of minutes per day", min_value=1, max_value=480 ,value=15)

# print(f"[DBG] {start_date=}, {days=}, {range_event=}, {max_minutes_per_day=}")
# print(f"[DBG] {type(start_date)=}, {type(days)=}, {type(range_event)=}, {type(max_minutes_per_day)=}")

if st.button("Generate Plan"):
    if not goal_text.strip():
        st.warning("Please enter a goal.")
    else:
        json = {
                "goal_text": goal_text,
                "days": int(days),
                "range": range_event,
                "max_minutes_per_day": int(max_minutes_per_day),
                "start_date": start_date.isoformat() if start_date else None,
            }
        print(f"[DBG] {json=}")
        resp = requests.post(
            f"{BACKEND_URL}/goal",
            json=json,
        )

        if resp.status_code != 200:
            st.error(f"Backend error: {resp.text}")
        else:
            print(resp.text)
            data = resp.json()
            st.session_state.plan = data["plan"]
            st.session_state.plan_id = data["plan"]["plan_id"]
            st.session_state.plan_eval = data["evaluation"]
            st.session_state.schedule = None
            st.success("Plan generated!")

# -----------------------------
# Display plan
# -----------------------------
if st.session_state.plan:
    st.header("2️⃣ Generated Plan")

    plan = st.session_state.plan

    for day in plan["days"]:
        with st.expander(f"📅 {day['date']}"):
            if not day["tasks"]:
                st.caption("No tasks")
            for task in day["tasks"]:
                st.markdown(
                    f"""
**{task['title']}**
- ⏱ {task['estimated_minutes']} min
- 🧠 Difficulty: {task['difficulty']}
- 🏷 {task['type']}
""")
    score = (st.session_state.plan_eval or {}).get("plan_score", 0) or 0
    st.subheader(f"Plan score: {score}")
# ------------
# Improve plan
# -------------
if st.session_state.plan_id and st.session_state.plan_eval:
    score = st.session_state.plan_eval.get("plan_score", 0) or 0

    st.subheader("Improve Plan")

    target = st.slider("Target plan score", 50, 100, 85)
    max_attempts = st.slider("Max improvement attempts", 1, 5, 3)

    if st.button("✨ Improve plan using evaluation feedback"):
        resp = requests.post(
            f"{BACKEND_URL}/plan/improve",
            json={
                "plan_id": st.session_state.plan_id,
                "target_plan_score": target,
                "max_attempts": max_attempts,
            },
        )

        if resp.status_code != 200:
            st.error(resp.text)
        else:
            data = resp.json()
            st.session_state.plan = data["plan"]
            st.session_state.plan_id = data["plan"]["plan_id"]
            st.session_state.plan_eval = data["evaluation"]
            st.success(f"Improvement done in {data['attempts']} attempts. Best score: {st.session_state.plan_eval.get('plan_score')}")
            st.rerun()
# -----------------------------
# Scheduling
# -----------------------------
if st.session_state.plan_id:
    st.header("3️⃣ Schedule Plan")

    if st.button("Schedule & Create Calendar Events"):
        resp = requests.post(
            f"{BACKEND_URL}/schedule",
            json={"plan_id": st.session_state.plan_id},
        )

        if resp.status_code != 200:
            st.error(f"Scheduling failed: {resp.text}")
        else:
            st.session_state.schedule = resp.json()
            st.success("Schedule created and pushed to Google Calendar!")

# -----------------------------
# Show schedule
# -----------------------------
if st.session_state.schedule:
    st.header("4️⃣ Schedule Result")

    schedule = st.session_state.schedule["schedule"]
    evaluation = st.session_state.schedule["evaluation"]

    st.subheader("📌 Scheduled Events")

    for e in schedule["scheduled_events"]:
        st.markdown(
            f"""
- 🗓 **{pretty_dt(e['start'])} → {pretty_dt(e['end'])}**
- 🔗 Event ID: `{e['calendar_event_id']}`
"""
        )

    if schedule["unscheduled_tasks"]:
        st.subheader("⚠️ Unscheduled Tasks")
        for task_id, reason in schedule["unscheduled_tasks"].items():
            st.markdown(f"- `{task_id}` → {reason}")

    st.subheader("📊 Evaluation")
    st.json(evaluation)

# -----------------------------
# Calendar viewer
# -----------------------------
if st.session_state.schedule:
    st.header("5️⃣ Google Calendar (read-only)")

    if st.button("Refresh Calendar Events"):
        resp = requests.get(f"{BACKEND_URL}/calendar/events")

        if resp.status_code != 200:
            st.error("Failed to fetch calendar events")
        else:
            events = resp.json()
            for e in events:
                st.markdown(
                    f"""
    - 🗓 **{pretty_dt(e['start'])} → {pretty_dt(e['end'])}**
    - 📌 {e['summary']}
    """)
