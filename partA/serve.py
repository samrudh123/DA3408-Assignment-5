"""Run eta_app with N uvicorn worker processes (Part A3 capacity change)."""
import argparse
import os
import socket
import sys
from pathlib import Path

import uvicorn
from uvicorn.supervisors import Multiprocess

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    sys.path.insert(0, str(HERE))
    config = uvicorn.Config("eta_app:app", host=a.host, port=a.port, workers=a.workers, log_level="warning")
    if a.workers == 1:
        uvicorn.Server(config).run()
        return

    # proto=IPPROTO_TCP so asyncio enables TCP_NODELAY in the workers (uvicorn binds with proto=0)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.set_inheritable(True)
    print(f"eta_app: {a.workers} workers on http://{a.host}:{a.port} "
          f"(model {os.environ.get('ETA_MODEL', 'data/eta_v1.joblib')})", flush=True)
    Multiprocess(config, sockets=[sock]).run()


if __name__ == "__main__":
    main()
