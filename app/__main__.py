"""Start the application on this computer only: uv run python -m app [--port 8765]"""

import argparse

import uvicorn

from app.server import app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m app")
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    print(f"Open http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")  # never another address: licensed EEG data
