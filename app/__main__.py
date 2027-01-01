"""Start Vocoder on this computer only: uv run python -m app [--port 8765] [--data FOLDER]"""

import argparse
from pathlib import Path

import uvicorn

from app.server import app
from src.vocoder import store

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=store.ROOT, help="folder of the studies")
    args = parser.parse_args()
    store.ROOT = args.data.resolve()
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")  # never another address: EEG of people
