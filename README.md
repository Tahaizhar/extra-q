# Motion Tracker

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Tahaizhar/extra-q?quickstart=1)

A deployable home camera vision dashboard built with Streamlit and OpenCV.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL that Streamlit prints and allow camera access.

## Run the two-way device bridge

The Streamlit app is the camera/device host. The bridge exposes its latest output to another local device or an online dashboard.

```bash
uvicorn device_bridge:app --host 0.0.0.0 --port 8787
```

Endpoints:

- `GET /state`: latest camera recognition output.
- `GET /events`: recent action events.
- `POST /command`: send a command back to the laptop/device host.
- `GET /commands`: commands waiting for the device side.

Example command:

```bash
curl -X POST http://localhost:8787/command \
  -H "Content-Type: application/json" \
  -d '{"command":"buzz","duration_ms":250}'
```

For access from a real online site, expose the bridge with a secure tunnel such as Cloudflare Tunnel, Tailscale Funnel, or ngrok, then point the online site at that public bridge URL.

## Deploy online with Streamlit Community Cloud

1. Create a GitHub repository for this folder.
2. Push these project files to GitHub.
3. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
4. Choose the repository.
5. Set the main file path to `app.py`.
6. Deploy.

The online app uses each visitor's browser camera through Streamlit camera input. Each capture becomes a CCTV-style event frame with movement alignment, human/face/eye/hand recognition, a speaker alert option, and an Arduino-ready output object.

## Files

- `app.py`: online Streamlit/OpenCV Home Vision Node app.
- `device_bridge.py`: local FastAPI bridge for two-way network control.
- `online_dashboard_example.html`: simple remote dashboard example.
- `requirements.txt`: Python dependencies for deployment.
- `runtime.txt`: pins the Python runtime.
- `.streamlit/config.toml`: Streamlit server and theme settings.
- `bit.py` and `handtrack.py`: original local scripts.

## Hand-tracking versions

`versions/` holds the stand-alone hand-tracking scripts (`handtrack.py`, `handtrack_v4.py`, `handtrack_v5.py`) and `setup.sh` to install their dependencies.


## Run it in the browser

Click **Open in GitHub Codespaces** at the top. The app installs and starts by itself and opens in a new tab (port 8501). Allow camera access in the browser.
