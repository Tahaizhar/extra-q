import json
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


DATA_DIR = Path("data")
STATE_FILE = DATA_DIR / "latest_output.json"
EVENTS_FILE = DATA_DIR / "events.json"
COMMANDS_FILE = DATA_DIR / "commands.json"


class DeviceCommand(BaseModel):
    command: str
    duration_ms: int | None = None
    pin: str | None = None
    value: str | int | bool | None = None
    source: str = "remote-dashboard"


app = FastAPI(title="Home Vision Node Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_json(path: Path, fallback: Any):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def write_json(path: Path, payload: Any):
    DATA_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.get("/health")
def health():
    return {"ok": True, "service": "home-vision-node-bridge"}


@app.get("/state")
def state():
    return read_json(
        STATE_FILE,
        {
            "status": "waiting",
            "message": "No camera frame has been published yet.",
        },
    )


@app.get("/events")
def events():
    return read_json(EVENTS_FILE, [])


@app.get("/commands")
def commands():
    return read_json(COMMANDS_FILE, [])


@app.post("/command")
def command(command_payload: DeviceCommand):
    commands_payload = read_json(COMMANDS_FILE, [])
    command_item = command_payload.model_dump()
    command_item["received_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    commands_payload.append(command_item)
    commands_payload = commands_payload[-30:]
    write_json(COMMANDS_FILE, commands_payload)
    return {"accepted": True, "command": command_item}


@app.delete("/commands")
def clear_commands():
    write_json(COMMANDS_FILE, [])
    return {"cleared": True}
