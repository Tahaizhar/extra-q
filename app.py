import base64
import json
import math
import time
import wave
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st


st.set_page_config(page_title="Home Vision Node", layout="wide")

DATA_DIR = Path("data")
STATE_FILE = DATA_DIR / "latest_output.json"
EVENTS_FILE = DATA_DIR / "events.json"
COMMANDS_FILE = DATA_DIR / "commands.json"


@st.cache_resource
def load_detectors():
    cascade_path = cv2.data.haarcascades
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return {
        "face": cv2.CascadeClassifier(cascade_path + "haarcascade_frontalface_default.xml"),
        "eyes": cv2.CascadeClassifier(cascade_path + "haarcascade_eye_tree_eyeglasses.xml"),
        "hog": hog,
    }


def wav_beep_data_uri(frequency=880, duration=0.18, sample_rate=22050):
    samples = np.arange(int(sample_rate * duration))
    audio = 0.35 * np.sin(2 * np.pi * frequency * samples / sample_rate)
    pcm = np.int16(audio * 32767)
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


def box_object(kind, box, confidence=None):
    x, y, w, h = [int(v) for v in box]
    item = {
        "type": kind,
        "box": {"x": x, "y": y, "width": w, "height": h},
        "center": {"x": x + w // 2, "y": y + h // 2},
    }
    if confidence is not None:
        item["confidence"] = round(float(confidence), 3)
    return item


def preprocess_frame(uploaded_image):
    image_array = np.frombuffer(uploaded_image.getvalue(), np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    return cv2.flip(frame, 1)


def alignment_from_previous(gray):
    previous = st.session_state.get("previous_gray")
    if previous is None or previous.shape != gray.shape:
        st.session_state.previous_gray = gray
        return {
            "available": False,
            "shift_x": 0.0,
            "shift_y": 0.0,
            "movement_score": 0.0,
            "stability": "calibrating",
        }, []

    shift, response = cv2.phaseCorrelate(np.float32(previous), np.float32(gray))
    diff = cv2.absdiff(previous, gray)
    threshold = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)[1]
    threshold = cv2.dilate(threshold, None, iterations=2)
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = gray.shape[0] * gray.shape[1]
    movement_area = sum(cv2.contourArea(c) for c in contours)
    score = min(1.0, movement_area / max(frame_area * 0.22, 1))
    magnitude = math.sqrt(shift[0] ** 2 + shift[1] ** 2)
    stability = "stable"
    if score > 0.35 or magnitude > 18:
        stability = "major_motion"
    elif score > 0.12 or magnitude > 7:
        stability = "movement"

    st.session_state.previous_gray = gray
    motion_regions = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
        area = cv2.contourArea(contour)
        if area < frame_area * 0.01:
            continue
        motion_regions.append(box_object("motion_region", cv2.boundingRect(contour), area / frame_area))

    return {
        "available": True,
        "shift_x": round(float(shift[0]), 2),
        "shift_y": round(float(shift[1]), 2),
        "phase_response": round(float(response), 3),
        "movement_score": round(float(score), 3),
        "stability": stability,
    }, motion_regions


def detect_hand_regions(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 22, 45], dtype=np.uint8)
    upper_skin = np.array([25, 190, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.medianBlur(mask, 7)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame.shape[0] * frame.shape[1]
    hands = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < frame_area * 0.018:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        if 0.35 <= aspect <= 2.8:
            hands.append(box_object("hand_region", (x, y, w, h), area / frame_area))
    return hands[:2]


def detect_people(frame, detectors):
    resized = cv2.resize(frame, (min(420, frame.shape[1]), int(frame.shape[0] * min(420, frame.shape[1]) / frame.shape[1])))
    scale_x = frame.shape[1] / resized.shape[1]
    scale_y = frame.shape[0] / resized.shape[0]
    boxes, weights = detectors["hog"].detectMultiScale(
        resized,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )
    people = []
    for box, weight in zip(boxes[:4], weights[:4]):
        x, y, w, h = box
        people.append(
            box_object(
                "human_body",
                (x * scale_x, y * scale_y, w * scale_x, h * scale_y),
                float(weight),
            )
        )
    return people


def analyze_frame(uploaded_image, device_config):
    frame = preprocess_frame(uploaded_image)
    detectors = load_detectors()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    alignment, motion_regions = alignment_from_previous(gray)
    faces = detectors["face"].detectMultiScale(gray, 1.18, 5, minSize=(72, 72))
    face_objects = [box_object("face", face) for face in faces[:4]]
    eye_objects = []
    for face in faces[:4]:
        x, y, w, h = [int(v) for v in face]
        face_gray = gray[y : y + h, x : x + w]
        eyes = detectors["eyes"].detectMultiScale(face_gray, 1.15, 4, minSize=(18, 18))
        for eye in eyes[:2]:
            ex, ey, ew, eh = [int(v) for v in eye]
            eye_objects.append(box_object("eye", (x + ex, y + ey, ew, eh)))

    hand_objects = detect_hand_regions(frame)
    people_objects = detect_people(frame, detectors)
    blink = bool(face_objects and not eye_objects)
    movement = alignment["movement_score"] >= device_config["motion_threshold"]
    hand_wave = bool(hand_objects and movement)
    intrusion = bool((face_objects or people_objects) and movement)

    if intrusion:
        action = {
            "name": "human_motion_alert",
            "active": True,
            "severity": "high",
            "output_color": "#dc2626",
            "arduino_signal": "D5:HIGH",
            "speaker": "alarm_beep",
            "vibration_ms": [240, 90, 240],
            "device_command": {"buzz": True, "vibrate": True, "relay": "lockdown"},
            "label": "Human movement detected",
        }
    elif hand_wave:
        action = {
            "name": "hand_movement",
            "active": True,
            "severity": "medium",
            "output_color": "#0891b2",
            "arduino_signal": "D4:PULSE",
            "speaker": "soft_beep",
            "vibration_ms": [120],
            "device_command": {"buzz": True, "vibrate": True, "relay": "attention"},
            "label": "Hand movement detected",
        }
    elif blink:
        action = {
            "name": "eye_blink",
            "active": True,
            "severity": "low",
            "output_color": "#f59e0b",
            "arduino_signal": "D3:PULSE",
            "speaker": "none",
            "vibration_ms": [60],
            "device_command": {"buzz": False, "vibrate": True, "relay": "gesture"},
            "label": "Blink gesture detected",
        }
    elif movement:
        action = {
            "name": "frame_motion",
            "active": True,
            "severity": "medium",
            "output_color": "#7c3aed",
            "arduino_signal": "D2:HIGH",
            "speaker": "soft_beep",
            "vibration_ms": [100, 70, 100],
            "device_command": {"buzz": True, "vibrate": True, "relay": "motion"},
            "label": "Frame movement detected",
        }
    else:
        action = {
            "name": "monitoring",
            "active": False,
            "severity": "normal",
            "output_color": "#475569",
            "arduino_signal": "ALL:LOW",
            "speaker": "none",
            "vibration_ms": [],
            "device_command": {"buzz": False, "vibrate": False, "relay": "idle"},
            "label": "Monitoring",
        }

    output = {
        "device": {
            "name": device_config["device_name"],
            "mode": device_config["mode"],
            "room": device_config["room"],
            "deployment": "local-device-or-online-dashboard",
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "objects": {
            "humans": people_objects,
            "faces": face_objects,
            "eyes": eye_objects,
            "hands": hand_objects,
            "movement_regions": motion_regions,
        },
        "alignment": alignment,
        "recognitions": {
            "human_present": bool(people_objects or face_objects),
            "hand_present": bool(hand_objects),
            "blink_detected": blink,
            "movement_detected": movement,
            "hand_movement": hand_wave,
        },
        "action": action,
    }

    annotate_frame(frame, output)
    log_event(output)
    publish_state(output)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), output


def annotate_frame(frame, output):
    action = output["action"]
    bgr = tuple(int(action["output_color"].lstrip("#")[i : i + 2], 16) for i in (4, 2, 0))
    cv2.rectangle(frame, (8, 8), (frame.shape[1] - 8, frame.shape[0] - 8), bgr, 5)
    cv2.putText(frame, action["label"], (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.95, bgr, 2, cv2.LINE_AA)

    styles = {
        "humans": ((220, 80, 80), "HUMAN"),
        "faces": ((255, 150, 40), "FACE"),
        "eyes": ((40, 220, 255), "EYE"),
        "hands": ((80, 220, 120), "HAND"),
        "movement_regions": ((170, 90, 255), "MOVE"),
    }
    for group, (color, label) in styles.items():
        for item in output["objects"][group]:
            box = item["box"]
            x, y, w, h = box["x"], box["y"], box["width"], box["height"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

    alignment = output["alignment"]
    if alignment["available"]:
        h, w = frame.shape[:2]
        center = (w // 2, h // 2)
        end = (
            int(center[0] + alignment["shift_x"] * 3),
            int(center[1] + alignment["shift_y"] * 3),
        )
        cv2.arrowedLine(frame, center, end, bgr, 3, tipLength=0.25)


def log_event(output):
    if "events" not in st.session_state:
        st.session_state.events = []
    event = {
        "time": output["timestamp"],
        "action": output["action"]["name"],
        "label": output["action"]["label"],
        "movement": output["alignment"]["movement_score"],
        "arduino_signal": output["action"]["arduino_signal"],
        "speaker": output["action"]["speaker"],
        "vibration_ms": output["action"]["vibration_ms"],
    }
    if not st.session_state.events or st.session_state.events[-1] != event:
        st.session_state.events.append(event)
    st.session_state.events = st.session_state.events[-12:]
    write_json(EVENTS_FILE, st.session_state.events)


def write_json(path, payload):
    DATA_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def publish_state(output):
    write_json(STATE_FILE, output)


def read_commands():
    return read_json(COMMANDS_FILE, [])


def default_output(device_config):
    return {
        "device": {
            "name": device_config["device_name"],
            "mode": device_config["mode"],
            "room": device_config["room"],
            "deployment": "local-device-or-online-dashboard",
        },
        "timestamp": None,
        "objects": {"humans": [], "faces": [], "eyes": [], "hands": [], "movement_regions": []},
        "alignment": {
            "available": False,
            "shift_x": 0.0,
            "shift_y": 0.0,
            "movement_score": 0.0,
            "stability": "waiting",
        },
        "recognitions": {
            "human_present": False,
            "hand_present": False,
            "blink_detected": False,
            "movement_detected": False,
            "hand_movement": False,
        },
        "action": {
            "name": "monitoring",
            "active": False,
            "severity": "normal",
            "output_color": "#475569",
            "arduino_signal": "ALL:LOW",
            "speaker": "none",
            "vibration_ms": [],
            "device_command": {"buzz": False, "vibrate": False, "relay": "idle"},
            "label": "Waiting for camera frame",
        },
    }


def render_sound(enabled, action):
    if not enabled or action["speaker"] == "none":
        return
    uri = wav_beep_data_uri(1040 if action["severity"] == "high" else 760)
    st.markdown(f'<audio autoplay src="{uri}"></audio>', unsafe_allow_html=True)


def render_vibration(enabled, action):
    if not enabled or not action.get("vibration_ms"):
        return
    pattern = json.dumps(action["vibration_ms"])
    st.markdown(
        f"""
        <script>
        if ("vibrate" in navigator) {{
            navigator.vibrate({pattern});
        }}
        </script>
        """,
        unsafe_allow_html=True,
    )


def css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                linear-gradient(135deg, rgba(241, 245, 249, 0.96), rgba(236, 253, 245, 0.92)),
                #f8fafc;
        }
        [data-testid="stHeader"] { background: transparent; }
        .hero {
            border-bottom: 1px solid rgba(15, 23, 42, 0.12);
            margin-bottom: 1rem;
            padding: 0.4rem 0 1rem;
        }
        .hero h1 {
            color: #0f172a;
            font-size: 2.15rem;
            letter-spacing: 0;
            margin-bottom: 0.25rem;
        }
        .hero p {
            color: #475569;
            font-size: 1rem;
            margin: 0;
        }
        .status-node {
            background: #ffffff;
            border: 1px solid rgba(15, 23, 42, 0.12);
            border-left: 7px solid var(--node-color);
            border-radius: 8px;
            box-shadow: 0 16px 36px rgba(15, 23, 42, 0.08);
            padding: 1rem;
            margin-bottom: 1rem;
        }
        .status-node span {
            color: #64748b;
            display: block;
            font-size: 0.75rem;
            text-transform: uppercase;
        }
        .status-node strong {
            color: #0f172a;
            display: block;
            font-size: 1.25rem;
            line-height: 1.25;
        }
        .metric-grid {
            display: grid;
            gap: 0.65rem;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            margin-bottom: 1rem;
        }
        .metric-card {
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(15, 23, 42, 0.1);
            border-radius: 8px;
            padding: 0.75rem;
        }
        .metric-card span {
            color: #64748b;
            display: block;
            font-size: 0.75rem;
        }
        .metric-card strong {
            color: #0f172a;
            display: block;
            font-size: 1.45rem;
        }
        .device-strip {
            color: #334155;
            background: rgba(255, 255, 255, 0.7);
            border: 1px solid rgba(15, 23, 42, 0.1);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


css()

with st.sidebar:
    st.header("Device Setup")
    device_name = st.text_input("Device name", "HomeCam-01")
    room = st.text_input("Room", "Entry")
    mode = st.selectbox("Node mode", ["CCTV monitor", "Arduino trigger", "Shared online dashboard"])
    motion_threshold = st.slider("Motion threshold", 0.05, 0.6, 0.18, 0.01)
    speaker_enabled = st.toggle("Speaker alert", value=True)
    vibration_enabled = st.toggle("Vibration pulse", value=True)
    if st.button("Reset calibration"):
        st.session_state.pop("previous_gray", None)
        st.session_state.pop("events", None)
        st.session_state.pop("latest_output", None)

device_config = {
    "device_name": device_name,
    "room": room,
    "mode": mode,
    "motion_threshold": motion_threshold,
}

if "latest_output" not in st.session_state:
    st.session_state.latest_output = default_output(device_config)
    publish_state(st.session_state.latest_output)

st.markdown(
    """
    <div class="hero">
      <h1>Home Vision Node</h1>
      <p>Camera frame recorder, motion alignment, human/hand recognition, speaker alert, and Arduino-ready action output.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top_left, top_right = st.columns([0.68, 0.32], gap="large")

with top_left:
    st.markdown(
        f'<div class="device-strip">Device: <strong>{device_name}</strong> · Room: <strong>{room}</strong> · Mode: <strong>{mode}</strong></div>',
        unsafe_allow_html=True,
    )
    camera_image = st.camera_input("Camera recorder frame")
    if camera_image is not None:
        annotated, output = analyze_frame(camera_image, device_config)
        st.session_state.latest_output = output
        st.image(annotated, channels="RGB", use_container_width=True)
    else:
        st.info("Take two or more frames to activate movement alignment. The first frame calibrates the camera.")

with top_right:
    output = st.session_state.latest_output
    action = output["action"]
    render_sound(speaker_enabled, action)
    render_vibration(vibration_enabled, action)
    st.markdown(
        f"""
        <div class="status-node" style="--node-color: {action["output_color"]};">
          <span>Action output</span>
          <strong>{action["label"]}</strong>
          <span>{action["arduino_signal"]} · {action["speaker"]} · vibration {action["vibration_ms"]}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    counts = {key: len(value) for key, value in output["objects"].items()}
    st.markdown(
        f"""
        <div class="metric-grid">
          <div class="metric-card"><span>Humans</span><strong>{counts["humans"]}</strong></div>
          <div class="metric-card"><span>Faces</span><strong>{counts["faces"]}</strong></div>
          <div class="metric-card"><span>Hands</span><strong>{counts["hands"]}</strong></div>
          <div class="metric-card"><span>Move Score</span><strong>{output["alignment"]["movement_score"]}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(float(output["alignment"]["movement_score"]), 1.0))

tab_output, tab_events, tab_bridge, tab_deploy = st.tabs(["Output Object", "Event Log", "Network Bridge", "Deploy / Arduino"])

with tab_output:
    st.json(output)
    st.download_button(
        "Download current output",
        data=json.dumps(output, indent=2),
        file_name=f"{device_name.lower().replace(' ', '-')}-output.json",
        mime="application/json",
    )

with tab_events:
    events = st.session_state.get("events", [])
    st.dataframe(events, use_container_width=True, hide_index=True)
    st.download_button(
        "Download event log",
        data=json.dumps(events, indent=2),
        file_name=f"{device_name.lower().replace(' ', '-')}-events.json",
        mime="application/json",
    )

with tab_bridge:
    commands = read_commands()
    bridge_payload = {
        "read_state": "GET http://<laptop-ip>:8787/state",
        "read_events": "GET http://<laptop-ip>:8787/events",
        "send_command": "POST http://<laptop-ip>:8787/command",
        "latest_action": output["action"],
        "pending_commands": commands,
    }
    st.json(bridge_payload)
    st.code(
        """# Start laptop/device bridge in another terminal:
uvicorn device_bridge:app --host 0.0.0.0 --port 8787

# From online site or another device:
curl http://<laptop-ip>:8787/state

curl -X POST http://<laptop-ip>:8787/command \\
  -H "Content-Type: application/json" \\
  -d '{"command":"buzz","duration_ms":250}'
""",
        language="bash",
    )
    st.write("For real internet access, expose the local bridge with a tunnel such as Cloudflare Tunnel, Tailscale Funnel, or ngrok.")

with tab_deploy:
    st.code(
        """streamlit run app.py

# Deploy online:
# 1. Push this folder to GitHub
# 2. Open Streamlit Community Cloud
# 3. Select app.py as the main file

# Arduino mapping:
# D2 = frame motion
# D3 = blink gesture
# D4 = hand movement
# D5 = human motion alert
""",
        language="bash",
    )
    st.write("Use the JSON output object as the contract between this dashboard and a local device bridge.")
