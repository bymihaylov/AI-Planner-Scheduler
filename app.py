import subprocess
import sys
import signal
import time
from config import backend_port, frontend_port, backend_url, frontend_url


def run_backend():
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend_app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            f"{backend_port}",
        ]
    )


def run_frontend():
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "frontend_app.py",
            "--server.port",
            f"{frontend_port}",
            "--server.headless",
            "true",
        ]
    )


if __name__ == "__main__":
    print("Starting AI Planner backend + frontend")

    backend = run_backend()
    time.sleep(2)  # give backend time to boot
    frontend = run_frontend()

    print("----------------------------------------")
    print(f"Frontend URL: {frontend_url}")
    print(f"Backend URL: {backend_url}")
    print("----------------------------------------")
    try:
        backend.wait()
        frontend.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
        backend.send_signal(signal.SIGINT)
        frontend.send_signal(signal.SIGINT)
        backend.wait()
        frontend.wait()
        print("Bye")
