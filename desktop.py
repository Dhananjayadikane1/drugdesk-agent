"""DrugDesk desktop app: starts the API on a free local port and opens the UI in its own window.

Double-click DrugDesk.bat (Windows), or run:  python desktop.py
Closing the window stops the server. Without pywebview installed it falls back to your browser.
"""
import socket
import sys
import threading
import time
import urllib.request

import uvicorn

import api


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until_up(url: str, timeout: float = 60) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return True
        except OSError:
            time.sleep(0.3)
    return False


def main():
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    if not wait_until_up(url):
        sys.exit("DrugDesk server did not start. Run `python api.py` to see the error.")
    print(f"DrugDesk running at {url}", flush=True)

    try:
        import webview
    except ImportError:  # no desktop window library: use the browser instead
        import webbrowser
        webbrowser.open(url)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            thread.join()
        except KeyboardInterrupt:
            pass
    else:
        webview.create_window("DrugDesk", url, width=1280, height=900, min_size=(380, 600))
        webview.start()  # blocks until the window is closed
    server.should_exit = True
    thread.join(timeout=5)


if __name__ == "__main__":
    main()
