# AI Planner & Scheduler

AI Planner & Scheduler is a web-based application that uses large language models to transform a user-defined goal into a structured plan, an executable schedule, and calendar events.

The system follows an agent-based approach, where different AI agents are responsible for planning, evaluating, improving, and scheduling tasks.

## Features

Natural language goal input

Automatic plan generation

Iterative plan improvement using AI evaluation

Schedule generation with time constraints

Google Calendar integration

Web-based user interface

## Architecture Overview

The application is composed of:

A FastAPI backend that exposes REST endpoints

A Streamlit frontend for user interaction

Multiple AI agents (Planning, Evaluator, Scheduling)

Integration with Google Calendar via OAuth 2.0

The workflow is:

Goal → Plan → Improve → Schedule → Google Calendar

## Installation

Clone the repository

Install dependencies:

```pip install -r requirements.txt```


Run the application:

```python app.py```

## Configuration

API keys and credentials should be provided via environment variables or configuration files.

Google Calendar integration requires valid OAuth credentials.

Example credential files are provided in the SECRETS/ directory.
