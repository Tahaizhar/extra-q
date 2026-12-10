#!/usr/bin/env bash
# Lightweight setup for the hand-tracking project (macOS, VS Code)
# Usage:  bash setup.sh
set -e

PROJECT="$HOME/handtrack-project"
mkdir -p "$PROJECT/.vscode"
cd "$PROJECT"

# Move handtrack.py into the project if it's on the Desktop / Downloads
for f in "$HOME/Desktop/handtrack.py" "$HOME/Downloads/handtrack.py"; do
  [ -f "$f" ] && [ ! -f "$PROJECT/handtrack.py" ] && cp "$f" "$PROJECT/handtrack.py"
done

# Environment lives INSIDE the project folder -> delete the folder, it's all gone.
# Python 3.11 avoids the 3.13 / TensorFlow / protobuf mess you hit earlier.
if command -v conda >/dev/null 2>&1; then
  conda create -y -p "$PROJECT/.venv" python=3.11 --no-default-packages
  PY="$PROJECT/.venv/bin/python"
elif command -v python3.11 >/dev/null 2>&1; then
  python3.11 -m venv "$PROJECT/.venv"
  PY="$PROJECT/.venv/bin/python"
else
  python3 -m venv "$PROJECT/.venv"
  PY="$PROJECT/.venv/bin/python"
fi

# mediapipe already brings opencv + numpy, so installing it alone avoids duplicate copies.
# --no-cache-dir stops pip keeping a second copy of every download.
"$PY" -m pip install --no-cache-dir mediapipe

cat > requirements.txt <<'EOF'
mediapipe
EOF

cat > .vscode/settings.json <<'EOF'
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
  "python.terminal.activateEnvironment": true,
  "files.exclude": { "**/__pycache__": true }
}
EOF

cat > .vscode/launch.json <<'EOF'
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Run handtrack.py",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/handtrack.py",
      "console": "integratedTerminal"
    }
  ]
}
EOF

echo
echo "Done. Next:"
echo "  1. code \"$PROJECT\"         (opens it in VS Code)"
echo "  2. Cmd+Shift+P -> 'Python: Select Interpreter' -> pick .venv"
echo "  3. Press F5 to run handtrack.py"
