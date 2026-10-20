"""Create the project environment once and launch the real-model application."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]

def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 for the included checkpoint: py -3.12 scripts/start_app.py")
    environment = ROOT / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        print("Creating EMBER's Python environment...", flush=True)
        venv.EnvBuilder(with_pip=True).create(environment)
    fingerprint = hashlib.sha256((ROOT / "requirements-real.txt").read_bytes() + (ROOT / "pyproject.toml").read_bytes()).hexdigest()
    marker = environment / ".ember-dependencies"
    if not marker.exists() or marker.read_text() != fingerprint:
        print("Installing application dependencies (first launch may take a few minutes)...", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", "requirements-real.txt"], cwd=ROOT, check=True)
        marker.write_text(fingerprint)
    print("Opening EMBER at http://localhost:8501. Keep this terminal open; Ctrl+C stops it.", flush=True)
    subprocess.run([str(python), "-m", "streamlit", "run", "app.py", "--server.port", "8501"], cwd=ROOT, check=True)

if __name__ == "__main__":
    main()

